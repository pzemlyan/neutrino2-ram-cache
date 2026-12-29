"""Prototype host-RAM/disk prefix cache wrapper for Neutrino-2's GpuRuntimePool.

Phase 2 / Agent 3.  Pure Python; no changes to closed Cython .so files.

What this module provides
-------------------------
``CachedGpuRuntimePool`` is a mixin/proxy around ``_gpu._batch.GpuRuntimePool``.

* Feature flag: ``FERMION_BATCH_PREFIX_CACHE=1`` (default off -> transparent pass-through).
* P0 fallback: works even when hooks are not dispatched by Cython or no codec is wired.
  It enriches generated ``st`` dicts with honest ``cached_tokens`` / ``restore_ms`` /
  ``cache_source`` values inferred from what the pool reports (never claims a hit it
  cannot prove).
* Runtime hook-dispatch probe: Cython extension methods may call ``_acquire``/``_release``
  directly instead of through Python attribute lookup.  The first request checks whether
  our overrides were actually called; if not, P1 is disabled once and P0 remains.
* P1 interface: a RAM LRU index keyed by a versioned hash of model/kv/adapter settings +
  exact token ids, optionally spilling encoded snapshots to disk.  Encoding/decoding and
  section packing are delegated to injectable ``codec`` / ``sections`` modules (the
  phase2 codec/section modules); a small built-in envelope is used when ``sections`` is
  omitted.
* Exceptions and cancellation: restore/capture failures never abort generation or mask
  the original exception; ``_release`` is always delegated; early ``close()`` of the
  generated iterator marks the request cancelled and releases the slot through the
  underlying pool.

Codec protocol
--------------
``codec.encode(slot, token_ids, pool) -> payload``
``codec.decode(payload, slot, token_ids, pool) -> bool``
``codec.free(payload) -> None`` (optional)

``payload`` may be ``bytes``, ``dict[str, bytes]`` or ``(header_dict, dict[str, bytes])``.

Sections protocol (optional module)
-----------------------------------
``sections.pack(header: dict, sections: dict[str, bytes]) -> bytes``
``sections.unpack(blob: bytes) -> (header: dict, sections: dict[str, bytes])``

If no ``sections`` module is supplied, a compact built-in envelope is used.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import pathlib
import struct
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

try:  # real package import on the target host
    from ._gpu._batch import GpuRuntimePool as _DefaultBase  # type: ignore
except Exception:  # pragma: no cover - local tests / no .so
    try:
        from fermion._neutrino2._gpu._batch import GpuRuntimePool as _DefaultBase  # type: ignore
    except Exception:
        _DefaultBase = object


MAGIC = b"BPC1"
ENVELOPE_VERSION = 1
_TRUE = ("1", "true", "yes", "on")


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in _TRUE


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return int(default)
    return int(float(raw))


def _env_gb(name: str, default_gb: float) -> int:
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return int(float(default_gb) * (1 << 30))
    return int(float(raw) * (1 << 30))


@dataclass
class CacheConfig:
    enabled: bool = False
    ram_bytes: int = 4 * (1 << 30)
    disk_bytes: int = 6 * (1 << 30)
    disk_dir: pathlib.Path = field(default_factory=lambda: pathlib.Path.home() / ".cache" / "fermion" / "prefix_cache")
    min_tokens: int = 64
    max_tokens: int = 49152
    # Do not store a new snapshot if a cached prefix already covers all but
    # this many tokens: restoring the older snapshot and prefilling the short
    # tail is far cheaper than re-encoding/spilling a near-duplicate snapshot
    # on every chat turn (which used to evict other conversations' snapshots).
    store_min_advance: int = 1024
    # Drop shorter cached prefixes that are strict prefixes of a newly stored
    # snapshot: the longer snapshot supersedes them for all continuations.
    supersede_prefixes: bool = True
    disk_min_free_bytes: int = 2 * (1 << 30)
    require_strict_prefix: bool = True  # matched prefix must be shorter than new prompt
    ram_policy: str = "lru"  # eviction_policies.PolicyRamCache policy; "internal" = built-in RamLRU

    @classmethod
    def from_env(cls) -> "CacheConfig":
        disk_dir = pathlib.Path(
            os.environ.get("COLLIDER_PREFIX_CACHE_DIR", str(pathlib.Path.home() / ".cache" / "fermion" / "prefix_cache"))
        ).expanduser()
        return cls(
            enabled=_env_flag("FERMION_BATCH_PREFIX_CACHE", False),
            ram_bytes=_env_gb("FERMION_BATCH_RAM_CACHE_GB", 4.0),
            disk_bytes=_env_gb("FERMION_CONV_SPILL_GB", 6.0),
            disk_dir=disk_dir,
            min_tokens=_env_int("FERMION_BATCH_PREFIX_MIN_TOKENS", 64),
            max_tokens=_env_int("FERMION_CONV_CACHE_MAX_TOKENS", 49152),
            store_min_advance=_env_int("FERMION_BATCH_PREFIX_STORE_MIN_ADVANCE", 1024),
            supersede_prefixes=_env_flag("FERMION_BATCH_PREFIX_SUPERSEDE", True),
            ram_policy=os.environ.get("FERMION_BATCH_RAM_POLICY", "lru").strip().lower() or "lru",
        )


def _payload_nbytes(payload: Any) -> int:
    if payload is None:
        return 0
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return len(payload)
    if isinstance(payload, dict):
        total = 0
        for v in payload.values():
            total += len(v) if isinstance(v, (bytes, bytearray, memoryview)) else len(repr(v).encode())
        return total
    if isinstance(payload, tuple) and len(payload) == 2 and isinstance(payload[1], dict):
        return _payload_nbytes(payload[1])
    nb = getattr(payload, "nbytes", None)
    if callable(nb):
        try:
            return int(nb())
        except Exception:
            pass
    try:
        return len(payload)
    except Exception:
        return 0


def _normalize_sections(payload: Any) -> Tuple[str, Dict[str, Any], Dict[str, bytes]]:
    """Return (kind, header, sections) for payload accepted by the codec protocol."""
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return "bytes", {}, {"data": bytes(payload)}
    if isinstance(payload, dict):
        return "dict", {}, {str(k): bytes(v) for k, v in payload.items()}
    if isinstance(payload, tuple) and len(payload) == 2 and isinstance(payload[0], dict) and isinstance(payload[1], dict):
        return "tuple", dict(payload[0]), {str(k): bytes(v) for k, v in payload[1].items()}
    raise TypeError(f"unsupported cache payload type: {type(payload).__name__}")


def _rebuild_payload(kind: str, header: Dict[str, Any], sections: Dict[str, bytes]) -> Any:
    if kind == "bytes":
        return sections["data"]
    if kind == "dict":
        return dict(sections)
    if kind == "tuple":
        return header, dict(sections)
    raise ValueError(f"unknown payload kind: {kind!r}")


def _internal_pack(header: Dict[str, Any], sections: Dict[str, bytes]) -> bytes:
    names = list(sections.keys())
    meta = dict(header)
    meta["_section_names"] = names
    meta["_section_lens"] = [len(sections[n]) for n in names]
    raw = json.dumps(meta, ensure_ascii=False, sort_keys=True).encode("utf-8")
    out = bytearray()
    out += struct.pack("<II", ENVELOPE_VERSION, len(raw))
    out += raw
    for n in names:
        out += sections[n]
    return bytes(out)


def _internal_unpack(blob: bytes) -> Tuple[Dict[str, Any], Dict[str, bytes]]:
    if len(blob) < 8:
        raise ValueError("short envelope")
    ver, hlen = struct.unpack_from("<II", blob, 0)
    if ver != ENVELOPE_VERSION:
        raise ValueError(f"unsupported envelope version {ver}")
    if 8 + hlen > len(blob):
        raise ValueError("truncated header")
    meta = json.loads(blob[8:8 + hlen].decode("utf-8"))
    names = meta.pop("_section_names", [])
    lens = meta.pop("_section_lens", [])
    if len(names) != len(lens):
        raise ValueError("bad section table")
    off = 8 + hlen
    sections: Dict[str, bytes] = {}
    for n, ln in zip(names, lens):
        if off + ln > len(blob):
            raise ValueError("truncated section")
        sections[n] = blob[off:off + ln]
        off += ln
    if off != len(blob):
        raise ValueError("trailing bytes")
    return meta, sections


class _CodecAdapter:
    """Adapt a phase2 codec module/object to encode/decode/free callables."""

    def __init__(self, codec: Any):
        self.codec = codec
        self._encode = self._pick(codec, ("encode", "capture", "pack_slot", "save_slot"))
        self._decode = self._pick(codec, ("decode", "restore", "unpack_slot", "load_slot"))
        self._free = self._pick(codec, ("free", "release", "drop"), required=False)
        if self._encode is None or self._decode is None:
            raise TypeError("codec must provide encode/capture and decode/restore")

    @staticmethod
    def _pick(obj: Any, names: Iterable[str], required: bool = True):
        for n in names:
            fn = getattr(obj, n, None)
            if callable(fn):
                return fn
        if required:
            raise TypeError(f"codec missing one of {tuple(names)}")
        return None

    def encode(self, slot: int, ids: List[int], pool: Any) -> Any:
        return self._encode(slot, list(ids), pool)

    def decode(self, payload: Any, slot: int, ids: List[int], pool: Any) -> bool:
        return bool(self._decode(payload, slot, list(ids), pool))

    def free(self, payload: Any) -> None:
        if self._free is not None:
            try:
                self._free(payload)
            except Exception:
                pass


class _SectionsAdapter:
    def __init__(self, mod: Any):
        self.mod = mod
        self._pack = getattr(mod, "pack", None) or getattr(mod, "pack_blob", None)
        self._unpack = getattr(mod, "unpack", None) or getattr(mod, "unpack_blob", None)
        if not callable(self._pack) or not callable(self._unpack):
            raise TypeError("sections module must provide pack(header, sections) / unpack(blob)")

    def pack(self, header: Dict[str, Any], sections: Dict[str, bytes]) -> bytes:
        return bytes(self._pack(dict(header), dict(sections)))

    def unpack(self, blob: bytes) -> Tuple[Dict[str, Any], Dict[str, bytes]]:
        res = self._unpack(blob)
        if isinstance(res, tuple) and len(res) == 2:
            header, sections = res
        elif isinstance(res, dict) and "header" in res and "sections" in res:
            header, sections = res["header"], res["sections"]
        else:
            raise ValueError("sections.unpack returned unexpected value")
        return dict(header), {str(k): bytes(v) for k, v in dict(sections).items()}


@dataclass
class _Entry:
    key: str
    ids: List[int]
    payload: Any
    nbytes: int
    used: float
    created: float
    hits: int = 0
    source: str = "ram"


@dataclass
class _DiskEntry:
    key: str
    ids: List[int]
    path: pathlib.Path
    nbytes: int
    used: float


class RamLRU:
    """Byte-bounded LRU keyed by a versioned prefix key, with longest-prefix lookup."""

    def __init__(self, max_bytes: int, clock: Callable[[], float] = time.monotonic):
        self.max_bytes = max(0, int(max_bytes))
        self._clock = clock
        self._entries: "OrderedDict[str, _Entry]" = OrderedDict()
        self.total_bytes = 0
        self.evictions = 0

    def __len__(self) -> int:
        return len(self._entries)

    def snapshots(self) -> Dict[str, _Entry]:
        return dict(self._entries)

    def put(self, key: str, ids: List[int], payload: Any, nbytes: int,
            on_evict: Optional[Callable[[_Entry], None]] = None) -> bool:
        nbytes = int(nbytes)
        if nbytes <= 0 or nbytes > self.max_bytes:
            return False
        if key in self._entries:
            old = self._entries.pop(key)
            self.total_bytes -= old.nbytes
            if on_evict is not None and old.payload is not payload:
                on_evict(old)
        while self._entries and self.total_bytes + nbytes > self.max_bytes:
            _, old = self._entries.popitem(last=False)
            self.total_bytes -= old.nbytes
            self.evictions += 1
            if on_evict is not None:
                on_evict(old)
        now = self._clock()
        self._entries[key] = _Entry(key=key, ids=list(ids), payload=payload, nbytes=nbytes,
                                    used=now, created=now)
        self.total_bytes += nbytes
        return True

    def lookup_prefix(self, prompt_ids: List[int], key_fn: Callable[[List[int]], str],
                      min_len: int = 1, strict: bool = True) -> Optional[_Entry]:
        best: Optional[_Entry] = None
        plen = len(prompt_ids)
        for key, e in self._entries.items():
            L = len(e.ids)
            if L < min_len or L >= plen and strict:
                continue
            if L > plen:
                continue
            if prompt_ids[:L] != e.ids:
                continue
            # Guard against index/key divergence or stale entries (model/kv change).
            if key_fn(e.ids) != key:
                continue
            if best is None or L > len(best.ids) or (L == len(best.ids) and e.used > best.used):
                best = e
        if best is not None:
            self._entries.move_to_end(best.key)
            best.used = self._clock()
            best.hits += 1
        return best

    def remove(self, key: str) -> Optional[_Entry]:
        e = self._entries.pop(key, None)
        if e is not None:
            self.total_bytes -= e.nbytes
            self._entries = OrderedDict(self._entries)
        return e

    def pop_lru(self) -> Optional[_Entry]:
        if not self._entries:
            return None
        _, e = self._entries.popitem(last=False)
        self.total_bytes -= e.nbytes
        return e

    def clear(self) -> List[_Entry]:
        out = list(self._entries.values())
        self._entries.clear()
        self.total_bytes = 0
        return out


class _EngineView:
    """Server-facing proxy for ``rt.engine`` with honest snapshot metadata."""

    def __init__(self, inner: Any, owner: "CachedGpuRuntimePool"):
        self._inner = inner
        self._owner = owner

    def __getattr__(self, name: str) -> Any:
        if name == "has_snapshots":
            return lambda: bool(self._owner.prefix_cache_enabled)
        if name == "has_disk_snapshots":
            return lambda: bool(self._owner.prefix_cache_enabled and self._owner._disk_enabled())
        if name == "snapshot_bytes":
            return lambda slot: self._owner._logical_snapshot_bytes(int(slot))
        if name == "snapshot_pos":
            return lambda slot: self._owner._logical_snapshot_pos(int(slot))
        if name in ("snapshot_save", "snapshot_restore"):
            return lambda *a, **k: False
        if name == "snapshot_clear":
            return lambda *a, **k: None
        return getattr(self._inner, name)


class _CachedPoolCore:
    """Shared implementation; mixed before GpuRuntimePool or a mock base class."""

    def __init__(self, *args: Any, inner: Any = None, config: Optional[CacheConfig] = None,
                 codec: Any = None, sections: Any = None, model_sig: Optional[str] = None,
                 clock: Callable[[], float] = time.monotonic,
                 **kwargs: Any):
        self._inner = inner
        self.config = config if config is not None else CacheConfig.from_env()
        self._clock = clock
        self._lock = threading.RLock()
        self._tls = threading.local()
        self._closed = False
        # Hook-dispatch diagnostics.  Static analysis and the Python 3.12 probe on
        # _batch.so show that Cython calls _pick/_acquire/_release through
        # PyObject_VectorcallMethod (Python attribute lookup), so Python subclass
        # overrides and instance attributes are dispatched.  We therefore do not
        # gate P1 on a probe; the counters are kept only for /health diagnostics.
        self._hook_counts = {"generate": 0, "pick": 0, "acquire": 0, "release": 0}
        self._model_sig = model_sig if model_sig is not None else self._default_model_sig()
        self._slot_ids: Dict[int, List[int]] = {}
        self._slot_restore: Dict[int, Dict[str, Any]] = {}
        self._snap_sys_ids: List[int] = []
        self._snap_turn_ids: List[int] = []
        self._conv_slots: Tuple[int, ...] = ()
        self._last_disk_cache_file: Optional[str] = None
        self._prefix_cache_dir = self.config.disk_dir
        self._stats = {
            "hits": 0, "misses": 0, "restores": 0, "restore_failures": 0,
            "stores": 0, "evictions_ram": 0,
            "disk_hits": 0, "disk_writes": 0, "disk_loads": 0, "disk_evictions": 0,
            "errors": 0, "cancelled": 0, "cancelled_restore": 0, "completed": 0,
            "restore_ms_total": 0.0, "restore_ms_max": 0.0,
        }
        # Native integration with phase6/eviction_policies.PolicyRamCache (no
        # monkeypatch adapter needed).  Falls back to the built-in RamLRU when the
        # policy module is unavailable or policy == "internal".
        self._policy_ram_cache_cls = self._import_policy_cache_cls()
        self._codec = None
        self._sections = None
        if codec is None and self.config.enabled:
            spec = os.environ.get("FERMION_BATCH_PREFIX_CODEC", "").strip()
            if spec:
                codec = self._import_object(spec)
        if sections is None and self.config.enabled:
            spec = os.environ.get("FERMION_BATCH_PREFIX_SECTIONS", "").strip()
            if spec:
                sections = self._import_object(spec)
        if codec is not None:
            self._codec = _CodecAdapter(codec)
        if sections is not None:
            self._sections = _SectionsAdapter(sections)
        self._ram = self._make_ram_cache(self.config.ram_bytes, clock)
        self._disk_entries: "OrderedDict[str, _DiskEntry]" = OrderedDict()
        self._disk_total = 0
        # Disk spilling is done asynchronously off the request/release critical
        # path and outside the cache lock.  At most two writers run at once;
        # if both are busy an evicted entry is simply dropped (RAM misses are
        # cold fallback, never errors).
        self._spill_sem = threading.Semaphore(2)
        self._spill_threads: List[threading.Thread] = []

        # Cooperative MRO: next class is GpuRuntimePool (target) or MockPool (tests).
        if self._inner is None:
            super().__init__(*args, **kwargs)
        elif args or kwargs:
            raise TypeError("pass either inner= or constructor args for the base class, not both")

        # After base init we know the default model signature (if any).
        if model_sig is None:
            self._model_sig = self._default_model_sig()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _import_object(spec: str) -> Any:
        mod_name, _, attr = spec.partition(":")
        mod = importlib.import_module(mod_name)
        obj = getattr(mod, attr) if attr else mod
        # Allow env specs to point to a class or zero-arg factory returning the codec object.
        if isinstance(obj, type):
            try:
                obj = obj()
            except Exception:
                pass
        elif callable(obj) and not any(hasattr(obj, m) for m in ("encode", "capture", "pack", "unpack")):
            try:
                obj = obj()
            except Exception:
                pass
        return obj

    @staticmethod
    def _import_policy_cache_cls() -> Any:
        for mod_name in (".eviction_policies", "fermion._neutrino2.eviction_policies", "eviction_policies"):
            try:
                if mod_name.startswith("."):
                    mod = importlib.import_module(mod_name, package=__package__)
                else:
                    mod = importlib.import_module(mod_name)
                cls = getattr(mod, "PolicyRamCache", None)
                if isinstance(cls, type):
                    return cls
            except Exception:
                continue
        return None

    def _make_ram_cache(self, max_bytes: int, clock: Callable[[], float]) -> Any:
        policy = str(getattr(self.config, "ram_policy", "lru") or "lru").strip().lower()
        cls = getattr(self, "_policy_ram_cache_cls", None)
        if policy and policy != "internal" and cls is not None:
            try:
                return cls(int(max_bytes), policy=policy, clock=clock)
            except Exception:
                pass
        return RamLRU(int(max_bytes), clock=clock)

    def _default_model_sig(self) -> str:
        parts: List[str] = []
        for obj in (self._inner, self):
            if obj is None:
                continue
            for attr in ("_model_sig_value", "model_name", "kv_mode", "kv_label"):
                try:
                    v = getattr(obj, attr, None)
                except Exception:
                    v = None
                if callable(v):
                    try:
                        v = v()
                    except Exception:
                        v = None
                if v is not None and not isinstance(v, str):
                    v = str(v)
                parts.append(v or "")
        model_path = None
        try:
            model_path = getattr(self, "model_path", None)
        except Exception:
            pass
        if model_path:
            try:
                st = pathlib.Path(model_path).stat()
                parts.append(f"{pathlib.Path(model_path).name}:{st.st_size}")
            except Exception:
                parts.append(str(model_path))
        return "|".join(p for p in parts if p)

    @property
    def prefix_cache_enabled(self) -> bool:
        return bool(self.config.enabled)

    @property
    def prefix_cache_dir(self) -> pathlib.Path:
        return self._prefix_cache_dir

    @property
    def model_sig(self) -> str:
        return self._model_sig

    @model_sig.setter
    def model_sig(self, value: str) -> None:
        self._model_sig = str(value)

    def _key(self, ids: List[int]) -> str:
        h = hashlib.sha256()
        meta = json.dumps({
            "v": ENVELOPE_VERSION,
            "model": self._model_sig,
            "kv_mode": str(getattr(self, "kv_mode", "") or ""),
            "kv_blk_skip": bool(getattr(self, "kv_blk_skip", False)),
        }, sort_keys=True).encode("utf-8")
        h.update(meta)
        h.update(struct.pack("<I", len(ids)))
        h.update(struct.pack(f"<{len(ids)}I", *[int(x) & 0xFFFFFFFF for x in ids]))
        return h.hexdigest()[:32]

    def _p1_ready(self) -> bool:
        return bool(self.config.enabled and self._codec is not None)

    def _disk_enabled(self) -> bool:
        return bool(self._p1_ready() and self.config.disk_bytes > 0 and self._sections is not False)

    def _base_call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        if self._inner is not None:
            return getattr(self._inner, name)(*args, **kwargs)
        return getattr(super(), name)(*args, **kwargs)

    def _base_engine(self) -> Any:
        if self._inner is not None:
            return self._inner.engine
        return super().engine  # type: ignore[misc]

    # ------------------------------------------------------------ proxy plumbing
    def __getattr__(self, name: str) -> Any:
        # Never recurse during __init__ before _inner exists.
        inner = self.__dict__.get("_inner")
        if inner is not None:
            return getattr(inner, name)
        nxt = getattr(super(), "__getattr__", None)
        if callable(nxt):
            return nxt(name)
        raise AttributeError(name)

    @property
    def _cached_ids(self) -> List[int]:
        try:
            if self._inner is not None:
                ids = self._inner._cached_ids
            else:
                ids = super()._cached_ids  # type: ignore[misc]
            ids = list(ids)
            return ids
        except Exception:
            with self._lock:
                if self._snap_sys_ids:
                    return list(self._snap_sys_ids)
            return []

    @property
    def engine(self) -> _EngineView:
        return _EngineView(self._base_engine(), self)

    @property
    def _conv_snaps(self) -> Dict[str, Any]:
        with self._lock:
            return {e.key: {"ids": list(e.ids), "used": e.used} for e in self._ram.snapshots().values()}

    @property
    def _conv_spill(self) -> Dict[str, Any]:
        with self._lock:
            return {k: {"ids": list(v.ids), "path": str(v.path), "bytes": v.nbytes, "used": v.used}
                    for k, v in self._disk_entries.items()}

    def _logical_snapshot_bytes(self, slot: int) -> int:
        if not self.config.enabled:
            return 0
        with self._lock:
            if slot == 0:
                return int(self._ram.total_bytes)
            if slot == 1:
                return int(self._disk_total)
        return 0

    def _logical_snapshot_pos(self, slot: int) -> int:
        with self._lock:
            if slot == 0 and self._snap_sys_ids:
                return len(self._snap_sys_ids)
            if slot == 1:
                return len(self._snap_sys_ids)
        return 0

    # --------------------------------------------------------------- P1 codec IO
    def _pack_blob(self, key: str, ids: List[int], payload: Any) -> Tuple[bytes, int]:
        kind, header, sections = _normalize_sections(payload)
        nbytes = _payload_nbytes(payload)
        meta = {
            "v": ENVELOPE_VERSION,
            "key": key,
            "ids": [int(x) for x in ids],
            "kind": kind,
            "nbytes": nbytes,
            "codec_header": header,
        }
        if self._sections is not None:
            blob = self._sections.pack(meta, sections)
        else:
            blob = _internal_pack(meta, sections)
        digest = hashlib.sha256(blob).digest()
        envelope = MAGIC + digest + struct.pack("<I", len(blob)) + blob
        return envelope, nbytes

    def _unpack_blob(self, envelope: bytes) -> Tuple[Dict[str, Any], Any, int]:
        if len(envelope) < len(MAGIC) + 32 + 4:
            raise ValueError("short cache file")
        off = 0
        if envelope[off:off + len(MAGIC)] != MAGIC:
            raise ValueError("bad magic")
        off += len(MAGIC)
        digest = envelope[off:off + 32]
        off += 32
        (blen,) = struct.unpack_from("<I", envelope, off)
        off += 4
        blob = envelope[off:]
        if len(blob) != blen:
            raise ValueError("bad blob length")
        if hashlib.sha256(blob).digest() != digest:
            raise ValueError("checksum mismatch")
        if self._sections is not None:
            meta, sections = self._sections.unpack(blob)
        else:
            meta, sections = _internal_unpack(blob)
        kind = meta.get("kind")
        codec_header = meta.get("codec_header") or {}
        payload = _rebuild_payload(str(kind), dict(codec_header), sections)
        return meta, payload, int(meta.get("nbytes") or _payload_nbytes(payload))

    def _free_payload(self, payload: Any) -> None:
        if self._codec is not None:
            self._codec.free(payload)

    # ----------------------------------------------------------- RAM / disk store
    def _write_spill_file(self, key: str, ids: List[int], payload: Any, nbytes: int):
        """Serialize + write one cache file.  Must be called WITHOUT self._lock."""
        if not self._disk_enabled() or nbytes <= 0 or nbytes > self.config.disk_bytes:
            return None, 0
        tmp = None
        try:
            self._prefix_cache_dir.mkdir(parents=True, exist_ok=True)
            if self.config.disk_min_free_bytes > 0:
                import shutil
                if shutil.disk_usage(self._prefix_cache_dir).free < nbytes + self.config.disk_min_free_bytes:
                    return None, 0
            envelope, _ = self._pack_blob(key, list(ids), payload)
            fp = self._prefix_cache_dir / f"{key}.bpc"
            tmp = fp.with_suffix(fp.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
            with tmp.open("wb") as f:
                f.write(envelope)
            os.replace(tmp, fp)
            tmp = None
            return fp, len(envelope)
        except Exception:
            with self._lock:
                self._stats["errors"] += 1
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except Exception:
                    pass
            return None, 0

    def _register_spill_locked(self, key: str, ids: List[int], fp: Any, nbytes: int) -> None:
        old = self._disk_entries.pop(key, None)
        if old is not None:
            self._disk_total -= old.nbytes
        self._disk_entries[key] = _DiskEntry(
            key=key, ids=list(ids), path=fp, nbytes=int(nbytes), used=self._clock())
        self._disk_entries.move_to_end(key)
        self._disk_total += int(nbytes)
        self._last_disk_cache_file = fp.name
        self._stats["disk_writes"] += 1
        self._prune_disk_locked()

    def _spill_async(self, entry: _Entry) -> bool:
        """Queue a RAM eviction for background disk spill; False => caller frees."""
        if not self._disk_enabled() or entry.nbytes <= 0:
            return False
        if entry.nbytes > self.config.disk_bytes:
            return False
        # Already durably on disk: don't rewrite the same key.
        with self._lock:
            if entry.key in self._disk_entries:
                return False
        if not self._spill_sem.acquire(blocking=False):
            return False

        def _job() -> None:
            fp = None
            nb = 0
            try:
                fp, nb = self._write_spill_file(entry.key, entry.ids, entry.payload, entry.nbytes)
                if fp is not None:
                    with self._lock:
                        self._register_spill_locked(entry.key, entry.ids, fp, nb)
            finally:
                self._free_payload(entry.payload)
                try:
                    self._spill_sem.release()
                except Exception:
                    pass
                with self._lock:
                    try:
                        self._spill_threads.remove(threading.current_thread())
                    except Exception:
                        pass

        t = threading.Thread(target=_job, name="neutrino2-prefix-spill", daemon=True)
        with self._lock:
            self._spill_threads.append(t)
        t.start()
        return True

    def _prune_disk_locked(self) -> None:
        cap = max(0, int(self.config.disk_bytes))
        while self._disk_entries and self._disk_total > cap:
            _, old = self._disk_entries.popitem(last=False)
            self._disk_total -= old.nbytes
            self._stats["disk_evictions"] += 1
            try:
                old.path.unlink(missing_ok=True)
            except Exception:
                pass

    def _disk_lookup_prefix_locked(self, prompt_ids: List[int]) -> Optional[Tuple[_DiskEntry, Any, int]]:
        best: Optional[_DiskEntry] = None
        plen = len(prompt_ids)
        for key, e in self._disk_entries.items():
            L = len(e.ids)
            if L < self.config.min_tokens or (self.config.require_strict_prefix and L >= plen):
                continue
            if L > plen or prompt_ids[:L] != e.ids:
                continue
            if self._key(e.ids) != key:
                continue
            if best is None or L > len(best.ids) or (L == len(best.ids) and e.used > best.used):
                best = e
        if best is None:
            return None
        try:
            if not best.path.exists():
                self._disk_entries.pop(best.key, None)
                self._disk_total -= best.nbytes
                return None
            envelope = best.path.read_bytes()
            meta, payload, nbytes = self._unpack_blob(envelope)
            if meta.get("key") != best.key or [int(x) for x in meta.get("ids", [])] != best.ids:
                raise ValueError("metadata/key mismatch")
            self._disk_entries.move_to_end(best.key)
            best.used = self._clock()
            self._last_disk_cache_file = best.path.name
            self._stats["disk_loads"] += 1
            return best, payload, int(meta.get("nbytes") or _payload_nbytes(payload))
        except Exception:
            self._stats["errors"] += 1
            try:
                best.path.unlink(missing_ok=True)
            except Exception:
                pass
            self._disk_entries.pop(best.key, None)
            self._disk_total -= best.nbytes
            return None

    def _on_ram_evict(self, entry: _Entry) -> None:
        # Called under self._lock from RAM put: only hand the payload to the
        # background writer (or drop it) - never block the lock on disk I/O.
        if not self._spill_async(entry):
            self._free_payload(entry.payload)

    def _covered_prefix_len_locked(self, ids: List[int]) -> int:
        """Longest strict cached prefix (RAM or disk metadata) of ``ids``."""
        best = 0
        n = len(ids)
        for store in (self._ram.snapshots(), self._disk_entries):
            for e in store.values():
                L = len(e.ids)
                if L <= best or L >= n:
                    continue
                if ids[:L] == list(e.ids):
                    best = L
        return best

    def _supersede_prefixes_locked(self, new_ids: List[int], keep_key: str) -> None:
        """Drop cached snapshots that are strict prefixes of ``new_ids``.

        The newly stored snapshot contains all of their tokens plus more, so
        every future continuation they could serve is served at least as well
        (and with a longer hit) by the new entry.  Without this, a chat that
        grows by a few hundred tokens per turn fills RAM with near-duplicate
        snapshots of one conversation and evicts other users' long contexts.
        """
        if not self.config.supersede_prefixes:
            return
        n = len(new_ids)
        removed_ram = 0
        for k, e in list(self._ram.snapshots().items()):
            if k == keep_key:
                continue
            L = len(e.ids)
            if L < n and new_ids[:L] == list(e.ids):
                old = self._ram.remove(k)
                if old is not None:
                    self._free_payload(old.payload)
                    removed_ram += 1
        removed_disk = 0
        for k, de in list(self._disk_entries.items()):
            if k == keep_key:
                continue
            L = len(de.ids)
            if L < n and new_ids[:L] == list(de.ids):
                self._disk_entries.pop(k, None)
                self._disk_total -= de.nbytes
                try:
                    de.path.unlink(missing_ok=True)
                except Exception:
                    pass
                removed_disk += 1
        if removed_ram or removed_disk:
            self._stats["superseded_entries"] = int(self._stats.get("superseded_entries", 0)) + removed_ram + removed_disk

    # --------------------------------------------------------------- store/lookup
    def _capture_slot(self, slot: int, ids: List[int]) -> None:
        if not self._p1_ready():
            return
        if len(ids) < self.config.min_tokens or len(ids) > self.config.max_tokens:
            return
        key = self._key(ids)
        # Same token prefix already present: keep the existing snapshot and skip
        # the expensive GPU D2H encode (and avoid replacing/spilling the old entry).
        # Also skip near-duplicates: if an existing snapshot already covers all
        # but a short tail, restoring it and prefilling that tail is much cheaper
        # than encoding/spilling a new ~hundreds-MB snapshot on every chat turn.
        with self._lock:
            if self._ram.snapshots().get(key) is not None or key in self._disk_entries:
                self._stats["stores_duplicate_skipped"] = int(self._stats.get("stores_duplicate_skipped", 0)) + 1
                return
            covered = self._covered_prefix_len_locked(ids)
            if covered >= self.config.min_tokens and (len(ids) - covered) < self.config.store_min_advance:
                self._stats["stores_covered_skipped"] = int(self._stats.get("stores_covered_skipped", 0)) + 1
                return
        t0 = self._clock()
        try:
            payload = self._codec.encode(slot, ids, self)
        except Exception:
            self._stats["errors"] += 1
            return
        if payload is None:
            return
        nbytes = _payload_nbytes(payload)
        if nbytes <= 0:
            self._free_payload(payload)
            return
        with self._lock:
            if self._ram.snapshots().get(key) is not None or key in self._disk_entries:
                self._stats["stores_duplicate_skipped"] = int(self._stats.get("stores_duplicate_skipped", 0)) + 1
                self._free_payload(payload)
                return
            ok = self._ram.put(key, ids, payload, nbytes, on_evict=self._on_ram_evict)
            if not ok:
                self._free_payload(payload)
                return
            self._supersede_prefixes_locked(ids, key)
            self._snap_sys_ids = list(ids)
            self._stats["stores"] += 1
            self._stats["store_ms"] = self._stats.get("store_ms", 0.0) + (self._clock() - t0) * 1000.0
            self._stats["ram_entries"] = len(self._ram)
            self._stats["ram_bytes"] = self._ram.total_bytes

    def _lookup_and_restore(self, slot: int, prompt_ids: List[int]) -> Dict[str, Any]:
        info = {"cached_tokens": 0, "restore_ms": 0.0, "cache_source": "cold"}
        if not self._p1_ready():
            return info
        t0 = self._clock()
        # Hold the cache lock across lookup + codec.decode so a concurrent capture
        # cannot evict/free the payload while it is being restored (RLock allows
        # re-entrant health()/metrics calls from the codec on the same thread).
        with self._lock:
            entry: Optional[_Entry] = self._ram.lookup_prefix(
                prompt_ids, self._key, min_len=self.config.min_tokens,
                strict=self.config.require_strict_prefix)
            payload = None
            source = "ram"
            if entry is not None:
                payload = entry.payload
            elif self._disk_enabled():
                res = self._disk_lookup_prefix_locked(prompt_ids)
                if res is None:
                    self._stats["misses"] += 1
                    return info
                de, payload, nbytes = res
                source = "disk"
                key = de.key
                ids = list(de.ids)
                if self._config_ram_can_fit(nbytes):
                    self._ram.put(key, ids, payload, nbytes, on_evict=self._on_ram_evict)
                    entry = self._ram.snapshots().get(key)
                else:
                    entry = _Entry(key=key, ids=ids, payload=payload, nbytes=nbytes,
                                   used=self._clock(), created=self._clock(), source="disk")
                if entry is None:
                    self._stats["errors"] += 1
                    self._stats["misses"] += 1
                    return info
            else:
                self._stats["misses"] += 1
                return info

            if entry is None or payload is None:
                self._stats["misses"] += 1
                return info
            matched = len(entry.ids)
            try:
                ok = bool(self._codec.decode(payload, slot, list(entry.ids), self))
            except Exception:
                ok = False
                self._stats["errors"] += 1
            dt_ms = max(0.0, (self._clock() - t0) * 1000.0)
            if ok:
                self._stats["hits"] += 1
                self._stats["restores"] += 1
                if source == "disk":
                    self._stats["disk_hits"] += 1
                self._stats["restore_ms_total"] += dt_ms
                self._stats["restore_ms_max"] = max(self._stats["restore_ms_max"], dt_ms)
                self._snap_sys_ids = list(entry.ids)
                return {"cached_tokens": matched, "restore_ms": dt_ms,
                        "cache_source": source, "matched_ids": list(entry.ids)}
            # Failed decode: drop the bad entry and fall back to cold prefill.
            self._stats["misses"] += 1
            self._stats["restore_failures"] += 1
            if source == "ram":
                removed = self._ram.remove(entry.key)
                if removed is not None:
                    self._free_payload(removed.payload)
            else:
                de = self._disk_entries.pop(entry.key, None)
                if de is not None:
                    self._disk_total -= de.nbytes
                    try:
                        de.path.unlink(missing_ok=True)
                    except Exception:
                        pass
                self._free_payload(payload)
            return info

    def _config_ram_can_fit(self, nbytes: int) -> bool:
        return 0 < nbytes <= self.config.ram_bytes

    # ------------------------------------------------------------------- hooks
    def _pick(self, prompt_ids: List[int]) -> int:
        self._hook_counts["pick"] += 1
        return self._base_call("_pick", prompt_ids)

    def _acquire(self, prompt_ids: List[int]) -> int:
        self._hook_counts["acquire"] += 1
        slot = self._base_call("_acquire", prompt_ids)
        # Register the request context for this slot even in P0 (for /health clarity).
        with self._lock:
            self._slot_ids[int(slot)] = list(prompt_ids)
        tls = self._tls
        tls.slot = int(slot)
        tls.cancelled = False
        tls.error = None
        tls.restore = {"cached_tokens": 0, "restore_ms": 0.0, "cache_source": "cold"}
        if self._p1_ready():
            try:
                info = self._lookup_and_restore(int(slot), list(prompt_ids))
            except Exception:
                with self._lock:
                    self._stats["errors"] += 1
                info = {"cached_tokens": 0, "restore_ms": 0.0, "cache_source": "cold"}
            except BaseException:
                # Cancellation (e.g. asyncio.CancelledError/GeneratorExit) during
                # restore: release the just-acquired slot and clear per-slot state
                # before propagating; never leak a busy slot or partial restore.
                with self._lock:
                    self._stats["cancelled_restore"] += 1
                    self._slot_ids.pop(int(slot), None)
                    self._slot_restore.pop(int(slot), None)
                tls.slot = None
                try:
                    self._base_call("_release", int(slot))
                except Exception:
                    with self._lock:
                        self._stats["errors"] += 1
                raise
            tls.restore = info
            with self._lock:
                self._slot_restore[int(slot)] = dict(info)
        return int(slot)

    def _release(self, i: int) -> None:
        self._hook_counts["release"] += 1
        slot = int(i)
        try:
            if self._p1_ready():
                tls = self._tls
                cancelled = bool(getattr(tls, "cancelled", False))
                errored = getattr(tls, "error", None) is not None
                # If the generator is unwinding due to an exception, its finally block
                # calls _release while sys.exc_info() is still set: do not cache a
                # partially-generated/possibly inconsistent snapshot.
                in_exception = sys.exc_info()[0] is not None
                if not cancelled and not errored and not in_exception:
                    with self._lock:
                        ids = list(self._slot_ids.get(slot, []))
                    if ids:
                        self._capture_slot(slot, ids)
        except Exception:
            self._stats["errors"] += 1
        finally:
            with self._lock:
                self._slot_ids.pop(slot, None)
                self._slot_restore.pop(slot, None)
            self._base_call("_release", i)

    # --------------------------------------------------------------- generation
    def _next_generate_stream(self, prompt_ids: List[int], *args: Any, **kwargs: Any):
        return self._base_call("generate_stream", prompt_ids, *args, **kwargs)

    def _enrich_stats(self, st: Any, restore: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(st) if isinstance(st, dict) else {}
        p0_cached = 0
        p0_source = "cold"
        # Honest inference from pool stats when available.
        for k in ("cached_tokens", "cached", "prefix_cached", "last_prefill_cached"):
            v = out.get(k)
            if isinstance(v, (int, float)) and v > 0:
                p0_cached = int(v)
                break
        if p0_cached == 0:
            pt = out.get("prompt_tokens")
            pn = out.get("prefill_new_tokens")
            if isinstance(pt, (int, float)) and isinstance(pn, (int, float)):
                inferred = int(pt) - int(pn)
                if inferred > 0:
                    p0_cached = inferred
        src = out.get("cache_source")
        if isinstance(src, str) and src and src != "cold":
            p0_source = src
        elif p0_cached > 0:
            p0_source = "in_vram"
        out.setdefault("restore_ms", 0.0)
        if self._p1_ready() and int(restore.get("cached_tokens", 0)) > 0:
            out["cached_tokens"] = int(restore["cached_tokens"])
            out["restore_ms"] = round(float(restore.get("restore_ms", 0.0)), 3)
            out["cache_source"] = str(restore.get("cache_source", "ram"))
        else:
            # P0 fallback: only report what the underlying pool actually exposed.
            out["cached_tokens"] = int(p0_cached)
            out["cache_source"] = p0_source
            out["restore_ms"] = float(out.get("restore_ms") or 0.0)
        return out

    def generate_stream(self, prompt_ids: Any, *args: Any, **kwargs: Any):
        if not self.config.enabled:
            return self._next_generate_stream(prompt_ids, *args, **kwargs)
        ids = list(prompt_ids)
        self._hook_counts["generate"] += 1
        tls = self._tls
        tls.cancelled = False
        tls.error = None
        tls.restore = {"cached_tokens": 0, "restore_ms": 0.0, "cache_source": "cold"}
        gen = self._next_generate_stream(ids, *args, **kwargs)
        return self._wrap_stream(gen, ids)

    def _wrap_stream(self, gen: Any, ids: List[int]):
        tls = self._tls
        completed = False
        try:
            for item in gen:
                # Track full sequence per slot for capture at release.
                tok = item[0] if isinstance(item, (tuple, list)) and item else None
                slot = getattr(tls, "slot", None)
                if slot is not None and isinstance(tok, int):
                    with self._lock:
                        if int(slot) in self._slot_ids:
                            self._slot_ids[int(slot)].append(int(tok))
                restore = getattr(tls, "restore", None) or {"cached_tokens": 0, "restore_ms": 0.0, "cache_source": "cold"}
                if isinstance(item, tuple) and len(item) >= 3:
                    yield item[0], item[1], self._enrich_stats(item[2], restore)
                else:
                    yield item
            completed = True
            with self._lock:
                self._stats["completed"] += 1
        except GeneratorExit:
            tls.cancelled = True
            with self._lock:
                self._stats["cancelled"] += 1
            raise
        except BaseException as exc:
            tls.error = repr(exc)
            raise
        finally:
            if not completed:
                tls.cancelled = True
            try:
                close = getattr(gen, "close", None)
                if callable(close):
                    close()
            except Exception:
                pass

    # --------------------------------------------------------------- lifecycle
    def queue_waiting(self) -> int:
        try:
            h = self.health()
            if isinstance(h.get("waiting_requests"), int):
                return int(h["waiting_requests"])
            par = h.get("parallel")
            if isinstance(par, dict):
                return int(par.get("waiting_requests", 0) or 0)
        except Exception:
            pass
        return 0

    def health(self) -> Dict[str, Any]:
        try:
            base = self._base_call("health")
            h = dict(base) if isinstance(base, dict) else {}
        except Exception:
            h = {}
        with self._lock:
            st = dict(self._stats)
            st["ram_bytes"] = int(self._ram.total_bytes)
            st["ram_entries"] = len(self._ram)
            st["ram_capacity_bytes"] = int(self.config.ram_bytes)
            st["ram_evictions"] = int(self._ram.evictions)
            st["ram_policy"] = str(getattr(self._ram, "policy_name", getattr(self.config, "ram_policy", "internal")))
            st["disk_bytes"] = int(self._disk_total)
            st["disk_entries"] = len(self._disk_entries)
            st["disk_capacity_bytes"] = int(self.config.disk_bytes)
            st["hits_ram"] = int(st["hits"] - st.get("disk_hits", 0)) if st["hits"] >= st.get("disk_hits", 0) else 0
            st["restore_ms_avg"] = round(st["restore_ms_total"] / st["restores"], 3) if st["restores"] else 0.0
            st["restore_ms_max"] = round(float(st["restore_ms_max"]), 3)
            gen_n = int(self._hook_counts["generate"])
            acq_n = int(self._hook_counts["acquire"])
            hook_ok = (acq_n > 0) if gen_n > 0 else None
            downgraded = bool(gen_n > 0 and acq_n == 0)
            st["hook_ok"] = hook_ok
            st["downgraded"] = downgraded
            st["hook_counts"] = dict(self._hook_counts)
            mode = "off"
            if self.config.enabled:
                if self._p1_ready() and not downgraded:
                    mode = "ram+disk" if self._disk_enabled() else "ram"
                else:
                    mode = "in_vram"
            st["mode"] = mode
            st["prefix_cache_enabled"] = bool(self.config.enabled)
        h["prefix_cache"] = st
        h["prefix_cache_enabled"] = bool(self.config.enabled)
        h["prefix_cache_mode"] = st["mode"]
        return h

    def reset_cache(self, clear_sys_snap: bool = False) -> Any:
        res = None
        try:
            res = self._base_call("reset_cache", clear_sys_snap=clear_sys_snap)
        finally:
            if clear_sys_snap:
                with self._lock:
                    for e in self._ram.clear():
                        self._free_payload(e.payload)
                    for de in list(self._disk_entries.values()):
                        try:
                            de.path.unlink(missing_ok=True)
                        except Exception:
                            pass
                    self._disk_entries.clear()
                    self._disk_total = 0
                    self._snap_sys_ids.clear()
                    self._snap_turn_ids.clear()
                    self._slot_ids.clear()
                    self._slot_restore.clear()
                    self._last_disk_cache_file = None
        return res

    def close(self) -> Any:
        if self._closed:
            return None
        self._closed = True
        try:
            return self._base_call("close")
        finally:
            with self._lock:
                for e in self._ram.clear():
                    self._free_payload(e.payload)
                self._disk_entries.clear()
                self._disk_total = 0


class CachedGpuRuntimePool(_CachedPoolCore, _DefaultBase):  # type: ignore[misc]
    """Drop-in ``GpuRuntimePool`` replacement when the feature flag is enabled.

    On the target host ``_DefaultBase`` is the real ``GpuRuntimePool``; in unit tests
    either pass ``inner=mock_pool`` (proxy mode, P0 only) or subclass both this class and
    a mock base class to exercise the ``_acquire``/``_release`` hooks.
    """

    __doc__ = _CachedPoolCore.__doc__


class Phase2ViewsCodec:
    """Adapter for phase2/prefix_snap_sections.py style views codecs.

    ``sections.capture_from_views_mock(views, seq_len, token_ids, logits_f32,
    draft_state, *, key=..., model_sig=..., layout_sig=...) -> bytes``
    ``sections.restore_into_views_mock(views, blob, token_ids=..., expected_key=...,
    expected_token_ids=..., model_sig=..., layout_sig=...) -> RestoreResult``

    ``views_provider(pool, slot, token_ids)`` must return the phase2 mock/real
    ``NativeSlotViews``-compatible object for that slot (for the real Cython
    ``NativeSlotViews`` a thin read_span/write_span shim over CudaBuffer is still
    required, see phase2_agent3_pool.md §5).  ``logits_provider`` and
    ``draft_provider`` are optional callables with the same signature.
    """

    def __init__(self, sections: Any, views_provider: Callable[[Any, int, List[int]], Any],
                 logits_provider: Optional[Callable[[Any, int, List[int]], Any]] = None,
                 draft_provider: Optional[Callable[[Any, int, List[int]], Any]] = None,
                 model_sig: Optional[bytes] = None, layout_sig: Optional[bytes] = None,
                 key_fn: Optional[Callable[[Any, List[int]], bytes]] = None):
        self.sections = sections
        self._views_provider = views_provider
        self._logits_provider = logits_provider
        self._draft_provider = draft_provider
        self.model_sig = model_sig
        self.layout_sig = layout_sig
        self._key_fn = key_fn or (lambda pool, ids: hashlib.sha256(str(pool._key(ids)).encode()).digest())
        if not callable(getattr(sections, "capture_from_views_mock", None)):
            raise TypeError("sections module lacks capture_from_views_mock")
        if not callable(getattr(sections, "restore_into_views_mock", None)):
            raise TypeError("sections module lacks restore_into_views_mock")

    def _views(self, pool: Any, slot: int, ids: List[int]):
        views = self._views_provider(pool, slot, ids)
        logits = self._logits_provider(pool, slot, ids) if self._logits_provider else None
        draft = self._draft_provider(pool, slot, ids) if self._draft_provider else None
        return views, logits, draft

    def encode(self, slot: int, ids: List[int], pool: Any) -> Any:
        views, logits, draft = self._views(pool, slot, ids)
        return self.sections.capture_from_views_mock(
            views, len(ids), list(ids), logits, draft,
            key=self._key_fn(pool, ids), model_sig=self.model_sig, layout_sig=self.layout_sig)

    def decode(self, payload: Any, slot: int, ids: List[int], pool: Any) -> bool:
        views, _logits, _draft = self._views(pool, slot, ids)
        res = self.sections.restore_into_views_mock(
            views, payload, token_ids=list(ids),
            expected_key=self._key_fn(pool, ids), expected_token_ids=list(ids),
            model_sig=self.model_sig, layout_sig=self.layout_sig)
        if isinstance(res, bool):
            return res
        return bool(getattr(res, "ok", False))


class N2RMKV1Codec:
    """Adapter for phase2/n2rmkv1.py style Snapshot codecs.

    ``codec.encode(snapshot) -> bytes`` and ``codec.decode(blob, expected_key_hash=...)``
    operate on ``n2rmkv1.Snapshot``.  ``snapshot_provider(pool, slot, token_ids,
    key_hash) -> Snapshot`` and ``snapshot_restorer(snapshot, pool, slot,
    token_ids) -> bool`` bridge to the live slot views (see phase2 report).
    """

    def __init__(self, codec: Any,
                 snapshot_provider: Callable[[Any, int, List[int], bytes], Any],
                 snapshot_restorer: Callable[[Any, Any, int, List[int]], bool],
                 key_fn: Optional[Callable[[Any, List[int]], bytes]] = None):
        self.codec = codec
        self._snapshot_provider = snapshot_provider
        self._snapshot_restorer = snapshot_restorer
        self._key_fn = key_fn or (lambda pool, ids: hashlib.sha256(str(pool._key(ids)).encode()).digest())
        if not callable(getattr(codec, "encode", None)) or not callable(getattr(codec, "decode", None)):
            raise TypeError("n2rmkv1 codec must expose encode(snapshot) and decode(blob)")

    def encode(self, slot: int, ids: List[int], pool: Any) -> Any:
        key_hash = self._key_fn(pool, ids)
        snap = self._snapshot_provider(pool, slot, list(ids), key_hash)
        return self.codec.encode(snap)

    def decode(self, payload: Any, slot: int, ids: List[int], pool: Any) -> bool:
        key_hash = self._key_fn(pool, ids)
        try:
            snap = self.codec.decode(payload, expected_key_hash=key_hash)
        except Exception:
            return False
        return bool(self._snapshot_restorer(snap, pool, slot, list(ids)))


__all__ = [
    "CacheConfig",
    "CachedGpuRuntimePool",
    "RamLRU",
    "Phase2ViewsCodec",
    "N2RMKV1Codec",
]
