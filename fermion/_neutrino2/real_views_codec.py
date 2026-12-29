"""Real GPU slot codec for CachedGpuRuntimePool / PrefixSnapCodec (phase7 P1).

Drop-in codec for ``batch_prefix_cache.CachedGpuRuntimePool``:

    encode(slot, ids, pool) -> (header_dict, sections_dict[str, bytes])
    decode(payload, slot, ids, pool) -> bool
    free(payload) -> None

It serialises the live GPU batch slot through ``_cuda_rt._PrefixSnap`` /
``NativeSlotViews`` / ``CudaBuffer`` primitives (no changes to the closed .so),
and restores the slot's KV/conv/draft state + position + SlotEngine metadata so
that ``GpuRuntimePool.generate_stream`` continues the restored prefix exactly
as if the previous turn were still resident in that slot.

The cached_pool layer already enforces model/kv/token-prefix keys and strict
continuation (matched prefix shorter than the new prompt).  This module adds
geometry/shape/draft validation, atomic-on-read validation of every section
length before touching the slot, fail-safe cold fallback, and diagnostics.

Environment:
    FERMION_BATCH_PREFIX_CODEC = fermion._neutrino2.real_views_codec:RealViewsCodec
    FERMION_BATCH_PREFIX_CODEC_LOG = /tmp/neutrino2_prefix_cache_p1_codec.log (optional)
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

MAGIC = "N2RVIEWS1"
N_PASSES = 48
SLIDE_PASSES = tuple(p for p in range(N_PASSES) if p % 6 != 5)
FULL_PASSES = tuple(p for p in range(N_PASSES) if p % 6 == 5)
CONV_SIZES = (0x3000, 0x3000, 0x6C00, 0x6C00)
LOGITS_BYTES = 200058 * 4
SLIDE_WINDOW = 1024
SLIDE_TOKEN_BYTES = 2048
Q4_KV_BYTES = 512
Q4_SCALE_BYTES = 16


def _load_rt():
    try:
        from ._gpu import _cuda_rt as rt  # type: ignore
    except Exception:
        from fermion._neutrino2._gpu import _cuda_rt as rt  # type: ignore
    return rt


def _env_log_path() -> Optional[str]:
    p = os.environ.get("FERMION_BATCH_PREFIX_CODEC_LOG", "/tmp/neutrino2_prefix_cache_p1_codec.log").strip()
    return p or None


class _Diag:
    def __init__(self):
        self.lock = threading.Lock()
        self.stats: Dict[str, Any] = {
            "encodes_ok": 0, "encodes_failed": 0, "encode_skips": 0,
            "decodes_ok": 0, "decodes_failed": 0,
            "last_error": "", "last_skip": "",
            "d2h_bytes": 0, "h2d_bytes": 0,
            "encode_ms_total": 0.0, "decode_ms_total": 0.0,
        }
        self.path = _env_log_path()

    def inc(self, k: str, v: int = 1):
        with self.lock:
            self.stats[k] = self.stats.get(k, 0) + v

    def event(self, msg: str):
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
        with self.lock:
            p = self.path
            if p:
                try:
                    try:
                        if os.path.getsize(p) > 4 * 1024 * 1024:
                            os.replace(p, p + ".1")
                    except OSError:
                        pass
                    with open(p, "a", encoding="utf-8") as f:
                        f.write(line + "\n")
                except Exception:
                    pass


def _as_int_list(x: Any) -> List[int]:
    try:
        return [int(v) for v in x]
    except Exception:
        return []


def _is_cuda_buf(obj: Any) -> bool:
    return (hasattr(obj, "to_numpy") and hasattr(obj, "copy_from_host")
            and hasattr(obj, "nbytes") and hasattr(obj, "ptr")
            and callable(getattr(obj, "free", None)))


class RealViewsCodec:
    """Host-RAM serializer/restorer over _cuda_rt._PrefixSnap for GpuRuntimePool."""

    def __init__(self, *, debug: bool = True):
        self.debug = bool(debug)
        self._diag = _Diag()
        self._gpu_lock = threading.RLock()
        self.stats = self._diag.stats
        self._logged_init = False

    # ------------------------------------------------------------------ helpers
    def _log(self, msg: str) -> None:
        if self.debug:
            self._diag.event(msg)

    def _fail(self, where: str, reason: str, **kw) -> None:
        self._diag.stats["last_error"] = f"{where}: {reason}"
        extra = " ".join(f"{k}={v}" for k, v in kw.items())
        self._log(f"[{where}] FAIL {reason} {extra}".rstrip())
        if where.startswith("decode"):
            self._diag.inc("decodes_failed")
        else:
            self._diag.inc("encodes_failed")

    def _skip(self, where: str, reason: str, **kw) -> None:
        self._diag.stats["last_skip"] = f"{where}: {reason}"
        extra = " ".join(f"{k}={v}" for k, v in kw.items())
        self._log(f"[{where}] SKIP {reason} {extra}".rstrip())
        self._diag.inc("encode_skips")

    def _model_tag(self, pool: Any) -> str:
        try:
            sig = getattr(pool, "model_sig", "")
            if callable(sig):
                sig = sig()
        except Exception:
            sig = ""
        return hashlib.sha256(str(sig or "").encode("utf-8")).hexdigest()[:32]

    def _resolve(self, pool: Any, slot: int):
        rt = _load_rt()
        base = getattr(pool, "_inner", None) or pool
        core = getattr(base, "core", None)
        if core is None and hasattr(base, "__dict__"):
            core = base.__dict__.get("core")
        if core is None:
            raise RuntimeError("no GpuBatchCore on pool")
        lib = getattr(core, "lib", None)
        handle = getattr(core, "h", None)
        if handle is None:
            handle = getattr(core, "handle", None)
        if lib is None or handle is None:
            raise RuntimeError("core.lib/core.h unavailable")
        views_list = getattr(core, "_views", None)
        if views_list is None:
            views_list = getattr(core, "views", None)
        if views_list is None:
            raise RuntimeError("core._views unavailable")
        views = views_list[int(slot)]
        rts = getattr(base, "rts", None)
        rt_eng = rts[int(slot)] if rts is not None else None
        bdraft = getattr(core, "_bdraft", None)
        if not self._logged_init:
            self._logged_init = True
            try:
                ckeys = sorted(k for k in getattr(core, "__dict__", {}).keys())
            except Exception:
                ckeys = []
            try:
                rkeys = sorted(k for k in getattr(rt_eng, "__dict__", {}).keys()) if rt_eng is not None else []
            except Exception:
                rkeys = []
            self._log(f"[init] core_keys={ckeys} rt_keys={rkeys} kvq={getattr(views,'kv_quant',None)} "
                      f"ring={getattr(views,'ring',None)} max_seq={getattr(core,'max_seq',None)} "
                      f"bdraft={type(bdraft).__name__ if bdraft is not None else None}")
        return rt, core, lib, handle, views, rt_eng, bdraft

    def _d2h(self, buf: Any, expected: Optional[int] = None) -> bytes:
        if np is None:
            raise RuntimeError("numpy unavailable")
        n = int(getattr(buf, "nbytes"))
        if expected is not None and n != int(expected):
            raise ValueError(f"unexpected buffer size {n} != {expected}")
        arr = buf.to_numpy(np.uint8, (n,))
        data = arr.tobytes()
        if len(data) != n:
            raise ValueError(f"short D2H {len(data)} != {n}")
        self._diag.inc("d2h_bytes", n)
        return data

    def _h2d(self, rt: Any, lib: Any, data: bytes, expected: int):
        n = len(data)
        if n != int(expected):
            raise ValueError(f"section size {n} != {expected}")
        if np is None:
            raise RuntimeError("numpy unavailable")
        arr = np.frombuffer(data, dtype=np.uint8)
        buf = rt.CudaBuffer(lib, n)
        try:
            buf.copy_from_host(arr, 0)
        except Exception:
            # Some numpy/Cython paths want a writable contiguous array.
            try:
                buf.copy_from_host(np.ascontiguousarray(arr).copy(), 0)
            except Exception:
                try:
                    buf.free()
                except Exception:
                    pass
                raise
        self._diag.inc("h2d_bytes", n)
        return buf

    # ------------------------------------------------------------ draft (generic)
    def _encode_node(self, obj: Any, sections: Dict[str, bytes], idx: List[int]) -> Any:
        if obj is None or isinstance(obj, (bool, int, float, str)):
            return ["v", obj]
        if isinstance(obj, bytes):
            return ["v", "hex:" + obj.hex()]
        if _is_cuda_buf(obj):
            i = idx[0]; idx[0] += 1
            n = int(obj.nbytes)
            sections[f"dft{i:04d}"] = self._d2h(obj, n)
            return ["b", n, f"dft{i:04d}"]
        if np is not None and isinstance(obj, np.ndarray):
            i = idx[0]; idx[0] += 1
            key = f"dft{i:04d}"
            sections[key] = np.ascontiguousarray(obj).tobytes()
            return ["a", str(obj.dtype), list(obj.shape), key]
        if isinstance(obj, dict):
            items = []
            for k, v in obj.items():
                items.append([self._encode_node(k, sections, idx),
                              self._encode_node(v, sections, idx)])
            return ["d", items]
        if isinstance(obj, (list, tuple)):
            return ["l" if isinstance(obj, list) else "t",
                    [self._encode_node(v, sections, idx) for v in obj]]
        raise TypeError(f"unsupported draft state value: {type(obj).__name__}")

    def _decode_node(self, node: Any, sections: Dict[str, bytes], rt: Any, lib: Any) -> Any:
        tag = node[0]
        if tag == "v":
            v = node[1]
            if isinstance(v, str) and v.startswith("hex:"):
                return bytes.fromhex(v[4:])
            return v
        if tag == "b":
            n = int(node[1]); sec = node[2]
            data = sections.get(sec)
            if data is None or len(data) != n:
                raise ValueError(f"draft buffer {sec} missing/bad length")
            return self._h2d(rt, lib, data, n)
        if tag == "a":
            dtype = np.dtype(node[1]); shape = tuple(int(x) for x in node[2]); sec = node[3]
            data = sections.get(sec)
            if data is None:
                raise ValueError(f"draft array {sec} missing")
            arr = np.frombuffer(data, dtype=dtype).reshape(shape)
            return arr.copy()
        if tag == "l":
            return [self._decode_node(v, sections, rt, lib) for v in node[1]]
        if tag == "t":
            return tuple(self._decode_node(v, sections, rt, lib) for v in node[1])
        if tag == "d":
            out = {}
            for kn, vn in node[1]:
                out[self._decode_node(kn, sections, rt, lib)] = self._decode_node(vn, sections, rt, lib)
            return out
        raise ValueError(f"bad draft node tag {tag!r}")

    def _free_buffers(self, obj: Any, seen: Optional[set] = None) -> None:
        if seen is None:
            seen = set()
        if _is_cuda_buf(obj):
            oid = id(obj)
            if oid in seen:
                return
            seen.add(oid)
            try:
                obj.free()
            except Exception:
                pass
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                self._free_buffers(k, seen)
                self._free_buffers(v, seen)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                self._free_buffers(v, seen)

    def _snap_buffers(self, snap: Any):
        bufs = []
        for attr in ("logits",):
            b = getattr(snap, attr, None)
            if _is_cuda_buf(b):
                bufs.append(b)
        for attr in ("full_bf16", "full_q4", "full_fkv5", "slide_kv", "conv"):
            arr = getattr(snap, attr, None)
            if not arr:
                continue
            for entry in arr:
                if entry is None:
                    continue
                if _is_cuda_buf(entry):
                    bufs.append(entry)
                elif isinstance(entry, (list, tuple)):
                    for b in entry:
                        if _is_cuda_buf(b):
                            bufs.append(b)
        seen = set()
        out = []
        for b in bufs:
            if id(b) not in seen:
                seen.add(id(b)); out.append(b)
        return out

    def _free_snap_own(self, snap: Any) -> None:
        # _PrefixSnap.free() owns its KV/conv/logits buffers; draft_state is separate.
        try:
            snap.free()
        except Exception:
            for b in self._snap_buffers(snap):
                try:
                    b.free()
                except Exception:
                    pass

    # ------------------------------------------------------------------- encode
    def encode(self, slot: int, ids: List[int], pool: Any) -> Any:
        slot = int(slot)
        ids = [int(x) for x in ids]
        t0 = time.perf_counter()
        with self._gpu_lock:
            snap = None
            dummy = None
            ds = None
            snap_freed = False
            try:
                rt, core, lib, handle, views, rt_eng, bdraft = self._resolve(pool, slot)
                S = len(ids)
                if S <= 0:
                    self._skip("encode", "empty ids", slot=slot)
                    return None
                if rt_eng is not None:
                    ahead = getattr(rt_eng, "_ahead", None)
                    try:
                        if ahead is not None and len(ahead) != 0:
                            self._skip("encode", "rt._ahead not empty", slot=slot, n=len(ahead))
                            return None
                    except Exception:
                        pass
                core_ids = _as_int_list(core.slot_ids[slot])
                rt_ids = _as_int_list(getattr(rt_eng, "_ids", [])) if rt_eng is not None else []
                cached_ids = _as_int_list(getattr(rt_eng, "_cached_ids", [])) if rt_eng is not None else []
                if core_ids != ids:
                    d = next((i for i,(a,b) in enumerate(zip(core_ids,ids)) if a!=b), min(len(core_ids),len(ids)))
                    self._skip("encode", "core.slot_ids != tracked ids", slot=slot,
                               core_len=len(core_ids), rt_len=len(rt_ids), c_len=len(cached_ids),
                               ids_len=len(ids), diff=d)
                    return None
                if rt_ids and rt_ids != ids:
                    self._log(f"[encode] note rt._ids len={len(rt_ids)} != {len(ids)} (core.slot_ids matches)")
                try:
                    pos = int(lib.n2_get_slot_pos(handle, slot))
                except Exception:
                    pos = None
                if pos is not None and pos != S:
                    self._skip("encode", "slot pos != len(ids)", slot=slot, pos=pos, S=S)
                    return None
                kvq = int(getattr(views, "kv_quant", -1))
                ring = int(getattr(views, "ring", 0) or 0)
                max_seq = int(getattr(core, "max_seq", 0) or 0)
                n_slide = min(S, SLIDE_WINDOW)
                if kvq not in (0, 1, 2, 3) or ring <= 0 or max_seq <= 0:
                    self._skip("encode", "bad geometry", slot=slot, kvq=kvq, ring=ring, max_seq=max_seq)
                    return None
                if S > max_seq:
                    self._skip("encode", "S > max_seq", slot=slot, S=S, max_seq=max_seq)
                    return None
                if bdraft is not None:
                    try:
                        ds = bdraft.snapshot_slot(slot)
                    except Exception as exc:
                        self._skip("encode", f"draft snapshot failed: {type(exc).__name__}: {exc}", slot=slot)
                        return None
                # _PrefixSnap requires a logits CudaBuffer; strict-prefix continuation
                # never uses snap.logits, so a zero buffer is enough and cheap.
                import numpy as _np  # noqa: F401
                V_SIZE = int(getattr(rt, "V_SIZE", 200058))
                dummy = rt.CudaBuffer(lib, V_SIZE * 4)
                try:
                    dummy.zero(0)
                except Exception:
                    pass
                snap = rt._PrefixSnap(lib, views, S, dummy, ds)
                try:
                    dummy.free(); dummy = None
                except Exception:
                    pass
                header: Dict[str, Any] = {
                    "fmt": MAGIC,
                    "model": self._model_tag(pool),
                    "kv_quant": kvq,
                    "ring": ring,
                    "max_seq": max_seq,
                    "seq_len": S,
                    "n_slide": n_slide,
                    "n_passes": N_PASSES,
                    "has_draft": ds is not None,
                    "draft_meta": None,
                    "nbytes": 0,
                }
                sections: Dict[str, bytes] = {}

                # slide (40 passes)
                for p in SLIDE_PASSES:
                    ent = snap.slide_kv[p]
                    if ent is None or len(ent) < 2:
                        raise ValueError(f"missing slide_kv[{p}]")
                    kb, vb = ent[0], ent[1]
                    sections[f"slk.{p}"] = self._d2h(kb, n_slide * SLIDE_TOKEN_BYTES)
                    sections[f"slv.{p}"] = self._d2h(vb, n_slide * SLIDE_TOKEN_BYTES)

                # full (8 passes)
                if kvq == 0:
                    for p in FULL_PASSES:
                        ent = snap.full_bf16[p]
                        if ent is None or len(ent) < 2:
                            raise ValueError(f"missing full_bf16[{p}]")
                        sections[f"bfk.{p}"] = self._d2h(ent[0], S * SLIDE_TOKEN_BYTES)
                        sections[f"bfv.{p}"] = self._d2h(ent[1], S * SLIDE_TOKEN_BYTES)
                elif kvq == 1:
                    for p in FULL_PASSES:
                        ent = snap.full_q4[p]
                        if ent is None or len(ent) < 4:
                            raise ValueError(f"missing full_q4[{p}]")
                        sections[f"q4k.{p}"] = self._d2h(ent[0], S * Q4_KV_BYTES)
                        sections[f"q4v.{p}"] = self._d2h(ent[1], S * Q4_KV_BYTES)
                        sections[f"q4ks.{p}"] = self._d2h(ent[2], S * Q4_SCALE_BYTES)
                        sections[f"q4vs.{p}"] = self._d2h(ent[3], S * Q4_SCALE_BYTES)
                else:
                    for p in FULL_PASSES:
                        ent = snap.full_fkv5[p]
                        if ent is None or len(ent) < 1:
                            raise ValueError(f"missing full_fkv5[{p}]")
                        buf = ent[0]
                        sections[f"fk.{p}"] = self._d2h(buf, int(buf.nbytes))

                # conv (48 x 4)
                for p in range(N_PASSES):
                    cp = snap.conv[p]
                    if cp is None or len(cp) < 4:
                        raise ValueError(f"missing conv[{p}]")
                    for j, sz in enumerate(CONV_SIZES):
                        sections[f"cv.{p}.{j}"] = self._d2h(cp[j], sz)

                # draft state
                if ds is not None:
                    didx = [0]
                    header["draft_meta"] = self._encode_node(ds, sections, didx)

                total = sum(len(v) for v in sections.values())
                header["nbytes"] = int(total)

                # free GPU snapshot buffers now.  _PrefixSnap.free() also frees
                # draft_state['last_tap'] if present; the remaining draft buffers
                # are released by refcount when `ds` drops (do not double-free).
                try:
                    snap.draft_state = None
                except Exception:
                    pass
                self._free_snap_own(snap)
                snap_freed = True
                snap = None
                ds = None

                dt = (time.perf_counter() - t0) * 1000.0
                self._diag.inc("encodes_ok")
                self._diag.stats["encode_ms_total"] += dt
                # store payload nbytes is computed by cached_pool from sections; header is tiny
                self._log(f"[encode] ok slot={slot} S={S} kvq={kvq} secs={len(sections)} "
                          f"bytes={total} ms={dt:.1f} draft={header['has_draft']}")
                return header, sections
            except Exception as exc:
                self._fail("encode", f"{type(exc).__name__}: {exc}", slot=slot, S=len(ids))
                return None
            finally:
                if dummy is not None:
                    try:
                        dummy.free()
                    except Exception:
                        pass
                if snap is not None and not snap_freed:
                    try:
                        snap.draft_state = None
                    except Exception:
                        pass
                    self._free_snap_own(snap)
                ds = None

    # ------------------------------------------------------------------- decode
    def _validate_layout(self, header: Dict[str, Any], sections: Dict[str, bytes],
                         S: int, kvq: int, n_slide: int) -> None:
        if header.get("fmt") != MAGIC:
            raise ValueError("bad fmt")
        if int(header.get("seq_len", -1)) != S:
            raise ValueError("seq_len mismatch")
        if int(header.get("kv_quant", -1)) != kvq:
            raise ValueError("kv_quant mismatch")
        if int(header.get("n_slide", -1)) != n_slide:
            raise ValueError("n_slide mismatch")
        if int(header.get("n_passes", -1)) != N_PASSES:
            raise ValueError("n_passes mismatch")
        if len(sections) < 1:
            raise ValueError("empty sections")

        need: Dict[str, int] = {}
        for p in SLIDE_PASSES:
            need[f"slk.{p}"] = n_slide * SLIDE_TOKEN_BYTES
            need[f"slv.{p}"] = n_slide * SLIDE_TOKEN_BYTES
        if kvq == 0:
            for p in FULL_PASSES:
                need[f"bfk.{p}"] = S * SLIDE_TOKEN_BYTES
                need[f"bfv.{p}"] = S * SLIDE_TOKEN_BYTES
        elif kvq == 1:
            for p in FULL_PASSES:
                need[f"q4k.{p}"] = S * Q4_KV_BYTES
                need[f"q4v.{p}"] = S * Q4_KV_BYTES
                need[f"q4ks.{p}"] = S * Q4_SCALE_BYTES
                need[f"q4vs.{p}"] = S * Q4_SCALE_BYTES
        else:
            for p in FULL_PASSES:
                if f"fk.{p}" not in sections:
                    raise ValueError(f"missing fk.{p}")
        for p in range(N_PASSES):
            for j, sz in enumerate(CONV_SIZES):
                need[f"cv.{p}.{j}"] = sz
        for k, sz in need.items():
            sec = sections.get(k)
            if sec is None:
                raise ValueError(f"missing section {k}")
            if len(sec) != sz:
                raise ValueError(f"section {k} len {len(sec)} != {sz}")

    def _reset_slot_after_failure(self, core: Any, lib: Any, handle: Any,
                                  rt_eng: Any, bdraft: Any, slot: int) -> None:
        try:
            core.slot_ids[slot] = []
        except Exception:
            pass
        if rt_eng is not None:
            try:
                rt_eng._ids = []
            except Exception:
                pass
            try:
                rt_eng._cached_ids = []
            except Exception:
                pass
            try:
                rt_eng.prefix_hint = 0
            except Exception:
                pass
            try:
                ahead = getattr(rt_eng, "_ahead", None)
                if ahead is not None:
                    ahead.clear()
            except Exception:
                pass
        if bdraft is not None:
            try:
                bdraft.reset_slot(slot)
            except Exception:
                pass
        try:
            lib.n2_set_slot_pos(handle, slot, 0)
            lib.n2rt_sync()
        except Exception:
            pass

    def decode(self, payload: Any, slot: int, ids: List[int], pool: Any) -> bool:
        slot = int(slot)
        ids = [int(x) for x in ids]
        t0 = time.perf_counter()
        rt = core = lib = handle = rt_eng = bdraft = None
        snap = None
        state = None
        created: List[Any] = []
        with self._gpu_lock:
            try:
                if not (isinstance(payload, tuple) and len(payload) == 2
                        and isinstance(payload[0], dict) and isinstance(payload[1], dict)):
                    raise ValueError("payload must be (header, sections)")
                header = dict(payload[0])
                sections = payload[1]
                rt, core, lib, handle, views, rt_eng, bdraft = self._resolve(pool, slot)
                kvq = int(getattr(views, "kv_quant", -1))
                ring = int(getattr(views, "ring", 0) or 0)
                max_seq = int(getattr(core, "max_seq", 0) or 0)
                S = len(ids)
                if S <= 0 or S > max_seq:
                    raise ValueError("bad ids/max_seq")
                if header.get("model") != self._model_tag(pool):
                    raise ValueError("model signature mismatch")
                if int(header.get("ring", -1)) != ring or int(header.get("max_seq", -1)) != max_seq:
                    raise ValueError("geometry (ring/max_seq) mismatch")
                has_draft = bool(header.get("has_draft"))
                if has_draft != (bdraft is not None):
                    raise ValueError("draft presence mismatch")
                n_slide = min(S, SLIDE_WINDOW)
                self._validate_layout(header, sections, S, kvq, n_slide)

                # Build _PrefixSnap holder without calling __init__ (no GPU->GPU copies).
                snap = rt._PrefixSnap.__new__(rt._PrefixSnap)
                snap.lib = lib
                snap.seq_len = S
                snap.logits = None
                snap.draft_state = None
                snap.full_bf16 = [None] * N_PASSES
                snap.full_q4 = [None] * N_PASSES
                snap.full_fkv5 = [None] * N_PASSES
                snap.slide_kv = [None] * N_PASSES
                snap.conv = [None] * N_PASSES

                def h2d(key: str, expected: int):
                    b = self._h2d(rt, lib, sections[key], expected)
                    created.append(b)
                    return b

                for p in SLIDE_PASSES:
                    kb = h2d(f"slk.{p}", n_slide * SLIDE_TOKEN_BYTES)
                    vb = h2d(f"slv.{p}", n_slide * SLIDE_TOKEN_BYTES)
                    snap.slide_kv[p] = (kb, vb, n_slide)
                if kvq == 0:
                    for p in FULL_PASSES:
                        kb = h2d(f"bfk.{p}", S * SLIDE_TOKEN_BYTES)
                        vb = h2d(f"bfv.{p}", S * SLIDE_TOKEN_BYTES)
                        snap.full_bf16[p] = (kb, vb)
                elif kvq == 1:
                    for p in FULL_PASSES:
                        kq = h2d(f"q4k.{p}", S * Q4_KV_BYTES)
                        vq = h2d(f"q4v.{p}", S * Q4_KV_BYTES)
                        ks = h2d(f"q4ks.{p}", S * Q4_SCALE_BYTES)
                        vs = h2d(f"q4vs.{p}", S * Q4_SCALE_BYTES)
                        snap.full_q4[p] = (kq, vq, ks, vs, S)
                else:
                    for p in FULL_PASSES:
                        raw = sections[f"fk.{p}"]
                        buf = h2d(f"fk.{p}", len(raw))
                        snap.full_fkv5[p] = (buf, S)
                for p in range(N_PASSES):
                    cp = []
                    for j, sz in enumerate(CONV_SIZES):
                        cp.append(h2d(f"cv.{p}.{j}", sz))
                    snap.conv[p] = cp

                # ensure all H2D work is visible before restore kernels
                try:
                    lib.n2rt_sync()
                except Exception:
                    pass

                state = snap.restore_into_slot(views)
                # snap buffers are no longer needed after restore_into_slot synced
                try:
                    state.free()
                except Exception:
                    pass
                state = None
                for b in created:
                    try:
                        b.free()
                    except Exception:
                        pass
                created.clear()
                snap = None

                # draft state restore (generic tree)
                draft_tmp = None
                if has_draft:
                    meta = header.get("draft_meta")
                    if meta is None:
                        raise ValueError("missing draft_meta")
                    draft_tmp = self._decode_node(meta, sections, rt, lib)
                    bdraft.restore_slot(slot, draft_tmp)
                    # let refcount release temp draft buffers; if restore_slot keeps
                    # references they stay alive, otherwise CudaBuffer.__del__ frees.

                rc = lib.n2_set_slot_pos(handle, slot, S)
                if rc not in (0, None):
                    raise RuntimeError(f"n2_set_slot_pos rc={rc}")
                lib.n2rt_sync()

                core.slot_ids[slot] = list(ids)
                if rt_eng is not None:
                    rt_eng._ids = list(ids)
                    try:
                        rt_eng._cached_ids = list(ids)
                    except Exception:
                        pass
                    try:
                        rt_eng.prefix_hint = 0
                    except Exception:
                        pass
                    try:
                        rt_eng.last_prefill_cached = S
                    except Exception:
                        pass
                    try:
                        ahead = getattr(rt_eng, "_ahead", None)
                        if ahead is not None:
                            ahead.clear()
                    except Exception:
                        pass

                dt = (time.perf_counter() - t0) * 1000.0
                self._diag.inc("decodes_ok")
                self._diag.stats["decode_ms_total"] += dt
                self._log(f"[decode] ok slot={slot} S={S} kvq={kvq} has_draft={has_draft} "
                          f"ms={dt:.1f} secs={len(sections)}")
                return True
            except Exception as exc:
                self._fail("decode", f"{type(exc).__name__}: {exc}", slot=slot, S=len(ids))
                # free any temporaries allocated so far
                if state is not None:
                    try:
                        state.free()
                    except Exception:
                        pass
                for b in created:
                    try:
                        b.free()
                    except Exception:
                        pass
                # All snap buffers were created via h2d() and are tracked in
                # `created`; do not free them twice through snap.
                if core is not None and lib is not None and handle is not None:
                    self._reset_slot_after_failure(core, lib, handle, rt_eng, bdraft, slot)
                return False

    def free(self, payload: Any) -> None:
        # Payload is plain (header, dict[str, bytes]); Python GC handles it.
        return None
