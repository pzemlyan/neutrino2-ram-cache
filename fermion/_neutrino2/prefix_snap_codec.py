"""Bridge between phase3/n2rmkv1.py, prefix_snap_sections.py and cached_pool.py.

`PrefixSnapCodec` implements the codec protocol expected by `cached_pool.py`:

    encode(slot, token_ids, pool) -> bytes
    decode(payload, slot, token_ids, pool) -> bool
    free(payload) -> None

Capture path:
    mock views -> prefix_snap_sections.capture_from_views_mock() -> parse_snapshot_bytes()
               -> n2rmkv1.Snapshot -> n2rmkv1.encode() -> N2RMKV1 payload bytes

Restore path:
    N2RMKV1 payload -> n2rmkv1.decode(expected_key_hash=...) -> snapshot-backed mock
                     views -> prefix_snap_sections.capture_from_views_mock()
                     -> prefix_snap_sections.restore_into_views_mock(..., atomic=True)

Both modules are used through their public APIs only (no changes to their APIs).
A wrong model/pool key fails `n2rmkv1.decode`; a wrong prefix key or a target
geometry/draft mismatch fails `prefix_snap_sections` validation; atomic rollback is
provided by `restore_into_views_mock(atomic=True)`; `fail_after_sections` can inject a
mid-restore failure for rollback tests.  `decode` never lets exceptions escape: it
returns False and records the reason in `self.stats["last_error"]`.
"""

from __future__ import annotations

import hashlib
import struct
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import n2rmkv1 as codec
import prefix_snap_sections as pss
from mock_slot import MockBuffer, MockFKV5, MockKV4

_WRAP_FORMAT = "prefix_snap_sections/n2rmkv1-bridge-v1"


def _model_tag(pool: Any) -> str:
    """Return a stable model/key tag string from a pool/mock object."""
    if pool is None:
        return ""
    for obj in (pool, getattr(pool, "_inner", None)):
        if obj is None:
            continue
        for attr in ("model_sig", "_model_sig"):
            try:
                val = getattr(obj, attr, None)
                if callable(val):
                    val = val()
            except Exception:
                val = None
            if val is not None:
                if isinstance(val, (bytes, bytearray)):
                    return "hex:" + bytes(val).hex()
                return str(val)
        for attr in ("model_name", "kv_mode"):
            try:
                val = getattr(obj, attr, None)
                if callable(val):
                    val = val()
            except Exception:
                val = None
            if val:
                return f"{attr}:{val}"
    return ""


def _bytes_key(value: Any, *, name: str) -> bytes:
    if isinstance(value, str):
        return hashlib.sha256(value.encode("utf-8")).digest()
    if isinstance(value, (bytes, bytearray, memoryview)):
        b = bytes(value)
        if len(b) != 32:
            raise ValueError(f"{name} must be 32 bytes, got {len(b)}")
        return b
    raise TypeError(f"{name} must be 32-byte bytes or str")


def _write_ring_logical(buf: MockBuffer, ring: int, token_bytes: int, start: int, data: bytes) -> None:
    if len(data) % token_bytes:
        raise ValueError("ring data length must be a multiple of token_bytes")
    n = len(data) // token_bytes
    off = 0
    done = 0
    while done < n:
        pos = (start + done) % ring
        take = min(ring - pos, n - done)
        chunk = data[off : off + take * token_bytes]
        buf.write_span(pos * token_bytes, chunk)
        off += take * token_bytes
        done += take


class _SnapshotViews:
    """Lightweight mock views backed by an `n2rmkv1.Snapshot` (for restore)."""

    def __init__(
        self,
        *,
        kv_quant: int,
        ring: int,
        max_seq: int,
        slot: int,
        pos: int,
        model_sig: bytes,
        metadata: dict,
        logits: MockBuffer,
        slide: list,
        full: list,
        conv: list,
        draft_state: Optional[dict],
    ):
        self.kv_quant = int(kv_quant)
        self.ring = int(ring)
        self.max_seq = int(max_seq)
        self.slot = int(slot)
        self.pos = int(pos)
        self.key = None
        self.model_sig = bytes(model_sig)
        self.metadata = metadata
        self.logits = logits
        self.slide = slide
        self.full = full
        self.conv = conv
        self.draft_state = draft_state


class PrefixSnapCodec:
    """Codec adapter implementing the cached_pool codec protocol on mock slots."""

    def __init__(
        self,
        views_getter: Optional[Callable[[int, Any], Any]] = None,
        *,
        model_sig: Any = None,
        key_prefix: bytes = b"N2RMKV1|prefix-snap|",
        fail_after_sections: Optional[int] = None,
        verify_mode: str = "full",
        zero_copy: bool = False,
        restore_mode: str = "pss",
        direct_atomic: bool = False,
        integrity: Any = None,
    ):
        if verify_mode not in ("full", "fast"):
            raise ValueError("verify_mode must be 'full' or 'fast'")
        if restore_mode not in ("pss", "direct"):
            raise ValueError("restore_mode must be 'pss' or 'direct'")
        self.views_getter = views_getter
        self.verify_mode = verify_mode
        self.zero_copy = bool(zero_copy)
        self.restore_mode = restore_mode
        self.direct_atomic = bool(direct_atomic)
        self.integrity = integrity if integrity is not None else codec.IntegrityPolicy()
        self.model_sig = (
            _bytes_key(model_sig, name="model_sig")
            if model_sig is not None
            else hashlib.sha256(b"mock-model-v1").digest()
        )
        self.key_prefix = bytes(key_prefix)
        self.fail_after_sections = fail_after_sections
        self._stats_lock = threading.RLock()
        self._slot_locks_guard = threading.Lock()
        self._slot_locks: Dict[int, threading.RLock] = {}
        self.stats: Dict[str, Any] = {
            "encodes": 0,
            "encode_errors": 0,
            "decodes_ok": 0,
            "decodes_failed": 0,
            "key_mismatches": 0,
            "last_error": "",
            "fast_upgraded_to_full": 0,
            "trusted_payloads": 0,
            "frees": 0,
            "scrubs": 0,
            "scrub_failures": 0,
            "full_decodes": 0,
            "fast_decodes": 0,
        }

    # ------------------------------------------------------------ locking/stats
    def _slot_lock(self, slot: int) -> threading.RLock:
        key = int(slot)
        with self._slot_locks_guard:
            lock = self._slot_locks.get(key)
            if lock is None:
                lock = threading.RLock()
                self._slot_locks[key] = lock
            return lock

    def _inc_stat(self, name: str, amount: int = 1) -> None:
        with self._stats_lock:
            self.stats[name] = int(self.stats.get(name, 0)) + int(amount)

    def _set_last_error(self, msg: str) -> None:
        with self._stats_lock:
            self.stats["last_error"] = str(msg)

    # ------------------------------------------------------------------ views/pool
    def _get_views(self, slot: int, pool: Any) -> Any:
        if self.views_getter is not None:
            return self.views_getter(int(slot), pool)
        if pool is not None:
            for attr in ("get_mock_views", "get_views"):
                fn = getattr(pool, attr, None)
                if callable(fn):
                    return fn(int(slot))
            for attr in ("mock_views", "views_by_slot", "_views"):
                obj = getattr(pool, attr, None)
                if isinstance(obj, dict) and int(slot) in obj:
                    return obj[int(slot)]
                if isinstance(obj, (list, tuple)) and 0 <= int(slot) < len(obj):
                    return obj[int(slot)]
            inner = getattr(pool, "_inner", None)
            if inner is not None and inner is not pool:
                return self._get_views(slot, inner)
        raise KeyError(f"no mock views for slot {slot}")

    def key_hash_for(self, ids: Sequence[int], slot: int, pool: Any) -> bytes:
        """Model/pool-bound 32-byte key stored in N2RMKV1's key_hash."""
        toks = [int(t) & 0xFFFFFFFF for t in ids]
        h = hashlib.sha256()
        h.update(self.key_prefix)
        h.update(_model_tag(pool).encode("utf-8"))
        h.update(struct.pack("<I", len(toks)))
        if toks:
            h.update(struct.pack(f"<{len(toks)}I", *toks))
        return h.digest()

    def _prefix_key(self, ids: Sequence[int]) -> bytes:
        return pss.token_key([int(t) for t in ids])

    def _effective_model_sig(self, views: Any) -> bytes:
        ms = getattr(views, "model_sig", None)
        if ms is None:
            return self.model_sig
        return _bytes_key(ms, name="views.model_sig")

    # -------------------------------------------------------------- capture bridge
    def _snapshot_from_parsed(self, parsed: Any, *, key_hash: bytes) -> codec.Snapshot:
        h = parsed.header
        meta = parsed.meta

        def data(tag: int, pass_idx: int = 0xFFFF, sub: int = 0) -> bytes:
            d = parsed.get_section(tag, pass_idx, sub)
            if d is None:
                raise ValueError(f"missing section tag={tag} pass={pass_idx} sub={sub}")
            return parsed.section_data(d)

        logits = data(pss.TAG_LOGITS, 0xFFFF, 0)
        slide: Dict[int, Tuple[bytes, bytes]] = {}
        for p in pss.SLIDE_PASSES:
            slide[p] = (
                data(pss.TAG_SLIDE_K, p, 0),
                data(pss.TAG_SLIDE_V, p, 1),
            )
        full: Dict[int, Tuple[bytes, ...]] = {}
        q = int(h.kv_quant)
        for p in pss.FULL_PASSES:
            if q == 0:
                full[p] = (
                    data(pss.TAG_FULL_BF16_K, p, 0),
                    data(pss.TAG_FULL_BF16_V, p, 1),
                )
            elif q == 1:
                full[p] = (
                    data(pss.TAG_Q4_K, p, 0),
                    data(pss.TAG_Q4_V, p, 1),
                    data(pss.TAG_Q4_KS, p, 2),
                    data(pss.TAG_Q4_VS, p, 3),
                )
            else:
                full[p] = (data(pss.TAG_FKV5, p, 0),)
        conv: List[List[bytes]] = []
        for p in range(pss.N_PASSES):
            conv.append([data(pss.TAG_CONV, p, j) for j in range(4)])

        has_draft = bool(h.flags & pss.FLAG_HAS_DRAFT)
        draft_state: Optional[codec.DraftState] = None
        draft_scalars: Dict[str, Any] = {}
        draft_layout: List[Any] = []
        if has_draft:
            # The authoritative draft scalars/layout live in TAG_DRAFT_META JSON
            # (parsed.meta["draft_layout"] is a JSON list of tuples, not dicts).
            dmeta_desc = parsed.get_section(pss.TAG_DRAFT_META, 0xFFFF, 0)
            if dmeta_desc is None:
                raise ValueError("missing TAG_DRAFT_META section")
            import json as _json

            dmeta = _json.loads(parsed.section_data(dmeta_desc).decode("utf-8"))
            draft_scalars = dict(dmeta.get("scalars", {}) or {})
            draft_layout = list(dmeta.get("buffers", []) or [])
            lists: Dict[str, List[bytes]] = {"ck": [], "cv": [], "mask": []}
            tag_map = {
                "ck": (pss.TAG_DRAFT_CK, 0),
                "cv": (pss.TAG_DRAFT_CV, 1),
                "mask": (pss.TAG_DRAFT_MASK, 2),
            }
            for entry in draft_layout:
                key = str(entry["key"])
                idx = int(entry["index"])
                nb = int(entry["nbytes"])
                tag, sub = tag_map[key]
                blob = data(tag, idx, sub)
                if len(blob) != nb:
                    raise ValueError(f"draft {key}[{idx}] length {len(blob)} != {nb}")
                # Layout entries are normally ordered by index; place by index.
                while len(lists[key]) <= idx:
                    lists[key].append(b"")
                lists[key][idx] = blob
            ctx_len = draft_scalars.get("ctx_len", 0)
            last_tap = draft_scalars.get("last_tap", -1)
            if not isinstance(ctx_len, int) or isinstance(ctx_len, bool):
                ctx_len = 0
            if not isinstance(last_tap, int) or isinstance(last_tap, bool):
                last_tap = -1
            draft_state = codec.DraftState(
                ck=lists["ck"],
                cv=lists["cv"],
                mask=lists["mask"],
                ctx_len=ctx_len,
                last_tap=last_tap,
            )
        metadata_wrapper = {
            "format": _WRAP_FORMAT,
            "user": meta.get("metadata", {}),
            "pos": int(h.pos),
            "slot": int(h.slot),
            "source_slot": int(meta.get("source_slot", h.slot)),
            "model_sig": bytes(h.model_sig).hex(),
            "layout_sig": bytes(h.layout_sig).hex(),
            "draft_scalars": draft_scalars,
            "draft_layout": draft_layout,
            "fkv5_sizes": list(meta.get("fkv5_sizes", []) or []),
        }
        return codec.Snapshot(
            key_hash=key_hash,
            kv_quant=q,
            ring=int(h.ring),
            max_seq=int(h.max_seq),
            seq_len=int(h.seq_len),
            token_ids=list(meta["token_ids"]),
            metadata=metadata_wrapper,
            logits=logits,
            slide=slide,
            full=full,
            conv=conv,
            draft_state=draft_state,
            exact_match_ok=True,
        )

    def capture_prefix_snapshot(
        self,
        views: Any,
        seq_len: int,
        token_ids: Sequence[int],
        *,
        metadata: Optional[dict] = None,
        draft_state: Any = "__from_views__",
        model_sig: Optional[bytes] = None,
        layout_sig: Optional[bytes] = None,
        key: Optional[bytes] = None,
    ) -> Tuple[Any, Dict[Tuple[int, int, int], bytes]]:
        """Capture views through prefix_snap_sections and return (ParsedSnapshot, sections)."""
        ids = [int(t) for t in token_ids]
        if metadata is None:
            metadata = dict(getattr(views, "metadata", {}) or {})
        if draft_state == "__from_views__":
            draft_state = getattr(views, "draft_state", None)
        ms = model_sig if model_sig is not None else self._effective_model_sig(views)
        blob = pss.capture_from_views_mock(
            views,
            int(seq_len),
            ids,
            logits_f32=getattr(views, "logits", None),
            draft_state=draft_state,
            metadata=dict(metadata),
            model_sig=ms,
            layout_sig=layout_sig,
            key=self._prefix_key(ids) if key is None else bytes(key),
        )
        parsed = pss.parse_snapshot_bytes(blob)
        sections = {
            (d.tag, d.pass_idx, d.sub): parsed.section_data(d) for d in parsed.sections
        }
        return parsed, sections

    # -------------------------------------------------------------- restore bridge
    def _snapshot_to_views(self, snap: codec.Snapshot) -> _SnapshotViews:
        """Rebuild mock capture views from a decoded N2RMKV1 Snapshot."""
        meta = snap.metadata
        if not isinstance(meta, dict) or meta.get("format") != _WRAP_FORMAT:
            raise ValueError("snapshot metadata is not a prefix_snap_sections bridge envelope")
        try:
            model_sig = bytes.fromhex(str(meta["model_sig"]))
            layout_sig = bytes.fromhex(str(meta["layout_sig"]))
            user = dict(meta.get("user", {}))
            pos = int(meta.get("pos", snap.seq_len))
            slot = int(meta.get("slot", 0))
            draft_scalars = dict(meta.get("draft_scalars", {}) or {})
            draft_layout = list(meta.get("draft_layout", []) or [])
            fkv5_sizes = list(meta.get("fkv5_sizes", []) or [])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"bad bridge metadata: {exc}") from exc
        if len(model_sig) != 32 or len(layout_sig) != 32:
            raise ValueError("bridge model_sig/layout_sig must be 32 bytes")
        if len(snap.logits) != pss.LOGITS_BYTES:
            raise ValueError(f"logits length {len(snap.logits)} != {pss.LOGITS_BYTES}")

        s = int(snap.seq_len)
        nsl = pss.slides_tokens(s)
        slide_tokens_bytes = nsl * pss.SLIDE_TOKEN_BYTES
        ring = int(snap.ring)
        if ring <= 0:
            raise ValueError("ring must be > 0")

        ring_buffers: Dict[int, Tuple[MockBuffer, MockBuffer]] = {}
        slide_start = s - nsl
        for p in pss.SLIDE_PASSES:
            if p not in snap.slide or len(snap.slide[p]) != 2:
                raise ValueError(f"missing slide pass {p}")
            k_bytes, v_bytes = snap.slide[p]
            if len(k_bytes) != slide_tokens_bytes or len(v_bytes) != slide_tokens_bytes:
                raise ValueError(
                    f"slide pass {p} length mismatch: "
                    f"K={len(k_bytes)} V={len(v_bytes)} expected={slide_tokens_bytes}"
                )
            kb = MockBuffer(nbytes=ring * pss.SLIDE_TOKEN_BYTES)
            vb = MockBuffer(nbytes=ring * pss.SLIDE_TOKEN_BYTES)
            _write_ring_logical(kb, ring, pss.SLIDE_TOKEN_BYTES, slide_start, k_bytes)
            _write_ring_logical(vb, ring, pss.SLIDE_TOKEN_BYTES, slide_start, v_bytes)
            ring_buffers[p] = (kb, vb)

        slide: List[Optional[Tuple[MockBuffer, MockBuffer, int]]] = [None] * pss.N_PASSES
        for p, (kb, vb) in ring_buffers.items():
            slide[p] = (kb, vb, ring)

        full: List[Any] = [None] * pss.N_PASSES
        q = int(snap.kv_quant)
        for i, p in enumerate(pss.FULL_PASSES):
            if p not in snap.full:
                raise ValueError(f"missing full pass {p}")
            blobs = tuple(bytes(x) for x in snap.full[p])
            if q == 0:
                if len(blobs) != 2 or len(blobs[0]) != s * pss.SLIDE_TOKEN_BYTES or len(blobs[1]) != s * pss.SLIDE_TOKEN_BYTES:
                    raise ValueError(f"full bf16 pass {p} length mismatch")
                full[p] = (
                    MockBuffer(blobs[0]),
                    MockBuffer(blobs[1]),
                    int(snap.max_seq),
                )
            elif q == 1:
                kv_len = s * pss.Q4_KV_BYTES
                sc_len = s * pss.Q4_SCALE_BYTES
                if len(blobs) != 4 or len(blobs[0]) != kv_len or len(blobs[1]) != kv_len or len(blobs[2]) != sc_len or len(blobs[3]) != sc_len:
                    raise ValueError(f"full q4 pass {p} length mismatch")
                full[p] = MockKV4(
                    MockBuffer(blobs[0]),
                    MockBuffer(blobs[1]),
                    MockBuffer(blobs[2]),
                    MockBuffer(blobs[3]),
                    cap=int(snap.max_seq),
                )
            else:
                if len(blobs) != 1:
                    raise ValueError(f"full fkv5 pass {p} must have 1 blob")
                if len(fkv5_sizes) == len(pss.FULL_PASSES) and len(blobs[0]) != int(fkv5_sizes[i]):
                    raise ValueError(
                        f"full fkv5 pass {p} length {len(blobs[0])} != meta {fkv5_sizes[i]}"
                    )
                full[p] = MockFKV5.from_data(blobs[0])

        conv: List[List[MockBuffer]] = []
        if len(snap.conv) != pss.N_PASSES:
            raise ValueError("conv row count mismatch")
        for p in range(pss.N_PASSES):
            row = snap.conv[p]
            if len(row) != 4:
                raise ValueError(f"conv[{p}] must have 4 buffers")
            conv_row: List[MockBuffer] = []
            for j, expected_sz in enumerate(pss.CONV_SIZES):
                blob = bytes(row[j])
                if len(blob) != expected_sz:
                    raise ValueError(
                        f"conv[{p}][{j}] length {len(blob)} != {expected_sz}"
                    )
                conv_row.append(MockBuffer(blob))
            conv.append(conv_row)

        draft_state: Optional[dict] = None
        if snap.draft_state is not None:
            ds = snap.draft_state
            # Verify buffer counts/lengths against stored draft_layout metadata.
            if draft_layout:
                exp: Dict[str, Dict[int, int]] = {"ck": {}, "cv": {}, "mask": {}}
                for entry in draft_layout:
                    exp[str(entry["key"])][int(entry["index"])] = int(entry["nbytes"])
                for key, seq in (("ck", ds.ck), ("cv", ds.cv), ("mask", ds.mask)):
                    idx_map = exp[key]
                    if len(seq) != (max(idx_map) + 1 if idx_map else 0):
                        raise ValueError(f"draft {key} count mismatch")
                    for i, blob in enumerate(seq):
                        if len(blob) != idx_map.get(i, -1):
                            raise ValueError(f"draft {key}[{i}] length mismatch")
            draft_state = {
                "ck": [MockBuffer(x) for x in ds.ck],
                "cv": [MockBuffer(x) for x in ds.cv],
                "mask": [MockBuffer(x) for x in ds.mask],
            }
            # Preserve scalar metadata exactly as captured (including extra keys).
            if draft_scalars:
                draft_state.update(draft_scalars)
            else:
                draft_state.update({"ctx_len": ds.ctx_len, "last_tap": ds.last_tap})

        return _SnapshotViews(
            kv_quant=q,
            ring=ring,
            max_seq=int(snap.max_seq),
            slot=slot,
            pos=pos,
            model_sig=model_sig,
            metadata=user,
            logits=MockBuffer(snap.logits),
            slide=slide,
            full=full,
            conv=conv,
            draft_state=draft_state,
        )

    # ------------------------------------------------------- direct fast restore
    @staticmethod
    def _as_mv(x: Any, *, name: str) -> memoryview:
        if isinstance(x, memoryview):
            mv = x
        elif isinstance(x, (bytes, bytearray)):
            mv = memoryview(x)
        else:
            raise ValueError(f"{name}: expected bytes/memoryview, got {type(x).__name__}")
        if mv.ndim != 1 or mv.format != "B":
            mv = mv.cast("B")
        return mv

    @staticmethod
    def _ring_chunks(ring: int, token_bytes: int, start: int, n: int) -> list[tuple[int, int]]:
        if n <= 0:
            return []
        if ring <= 0:
            raise ValueError("ring must be > 0")
        out: list[tuple[int, int]] = []
        done = 0
        while done < n:
            pos = (start + done) % ring
            take = min(ring - pos, n - done)
            out.append((pos, take))
            done += take
        return out

    @staticmethod
    def _target_nbytes(buf: Any) -> int:
        nb = getattr(buf, "nbytes", None)
        if nb is not None:
            return int(nb)
        return len(buf)

    @staticmethod
    def _read_target(buf: Any, offset: int, length: int) -> bytes:
        if hasattr(buf, "read_span"):
            return bytes(buf.read_span(offset, length))
        if isinstance(buf, (bytes, bytearray, memoryview)):
            return bytes(memoryview(buf)[offset : offset + length])
        raise TypeError(f"cannot read from {type(buf).__name__}")

    @staticmethod
    def _write_target(buf: Any, offset: int, data: Any) -> None:
        if hasattr(buf, "write_span"):
            buf.write_span(offset, data)
            return
        if isinstance(buf, bytearray):
            buf[offset : offset + len(data)] = data
            return
        if isinstance(buf, memoryview) and not buf.readonly:
            buf[offset : offset + len(data)] = data
            return
        raise TypeError(f"cannot write to {type(buf).__name__}")

    @staticmethod
    def _slide_buffers(entry: Any) -> Tuple[Any, Any]:
        if isinstance(entry, (tuple, list)) and len(entry) >= 2:
            return entry[0], entry[1]
        if hasattr(entry, "K") and hasattr(entry, "V"):
            return entry.K, entry.V
        if hasattr(entry, "k") and hasattr(entry, "v"):
            return entry.k, entry.v
        raise ValueError("slide entry must be (K,V,cap) or expose K/V")

    @staticmethod
    def _full_buffers(entry: Any) -> Tuple[Any, Any]:
        if isinstance(entry, (tuple, list)) and len(entry) >= 2:
            return entry[0], entry[1]
        if hasattr(entry, "K") and hasattr(entry, "V"):
            return entry.K, entry.V
        if hasattr(entry, "k") and hasattr(entry, "v"):
            return entry.k, entry.v
        raise ValueError("full bf16 entry must be (K,V,cap) or expose K/V")

    def _restore_direct(
        self,
        snap: Any,
        views: Any,
        token_ids: List[int],
        prefix_key: bytes,
        slot: int,
    ) -> bool:
        """Zero-copy direct restore from a decoded Snapshot/SnapshotView into mock views.

        Validates all target shapes and all snapshot section sizes before writing any
        byte (so validation failures never partially mutate target views).  When
        ``direct_atomic`` is True or ``fail_after_sections`` is set, old target spans are
        saved up-front and restored on failure (same transactional semantics as the pss
        restore path); the default trusted-RAM fast path writes directly with no old-data
        copy (minimum 1x destination write, 0 extra snapshot copy).
        """
        try:
            meta = snap.metadata
            if not isinstance(meta, dict) or meta.get("format") != _WRAP_FORMAT:
                raise ValueError("snapshot metadata is not a bridge envelope")
            model_sig = bytes.fromhex(str(meta["model_sig"]))
            layout_sig = bytes.fromhex(str(meta["layout_sig"]))
            if len(model_sig) != 32 or len(layout_sig) != 32:
                raise ValueError("model_sig/layout_sig must be 32 bytes")
            user = dict(meta.get("user", {}))
            pos = int(meta.get("pos", snap.seq_len))
            draft_scalars = dict(meta.get("draft_scalars", {}) or {})
            draft_layout = list(meta.get("draft_layout", []) or [])
            fkv5_sizes = list(meta.get("fkv5_sizes", []) or [])

            # Geometry / model / layout compatibility with the target slot.
            vq = int(getattr(views, "kv_quant", -1))
            vr = int(getattr(views, "ring", -1))
            vmax = int(getattr(views, "max_seq", -1))
            if vq != int(snap.kv_quant):
                raise ValueError(f"kv_quant mismatch: views={vq} snapshot={snap.kv_quant}")
            if vr != int(snap.ring):
                raise ValueError(f"ring mismatch: views={vr} snapshot={snap.ring}")
            if vmax != int(snap.max_seq):
                raise ValueError(f"max_seq mismatch: views={vmax} snapshot={snap.max_seq}")
            vms = getattr(views, "model_sig", None)
            if vms is not None and bytes(vms) != model_sig:
                raise ValueError("views.model_sig mismatch")
            expected_layout = hashlib.sha256(
                struct.pack(
                    "<13I",
                    pss.VERSION,
                    vq,
                    pss.N_PASSES,
                    pss.H_DIM,
                    pss.KV_DIM,
                    pss.V_SIZE,
                    pss.HKV,
                    pss.HD,
                    pss.SLIDE_WINDOW,
                    pss.SLIDE_TOKEN_BYTES,
                    pss.CONV_SIZES[0],
                    pss.CONV_SIZES[2],
                    vr & 0xFFFFFFFF,
                )
            ).digest()
            if expected_layout != layout_sig:
                raise ValueError("layout_sig mismatch")

            s = int(snap.seq_len)
            if s != len(token_ids):
                raise ValueError("seq_len/token_ids mismatch")
            nsl = pss.slides_tokens(s)
            slide_bytes = nsl * pss.SLIDE_TOKEN_BYTES
            slide_start = s - nsl

            # ops: (target, offset, payload_memoryview, label)
            ops: List[Tuple[Any, int, Any, str]] = []

            logits_mv = self._as_mv(snap.logits, name="logits")
            if len(logits_mv) != pss.LOGITS_BYTES:
                raise ValueError(f"logits length {len(logits_mv)} != {pss.LOGITS_BYTES}")
            logits_target = getattr(views, "logits", None)
            if logits_target is not None:
                if self._target_nbytes(logits_target) < pss.LOGITS_BYTES:
                    raise ValueError("target logits buffer too small")
                ops.append((logits_target, 0, logits_mv, "logits"))

            for p in pss.SLIDE_PASSES:
                kb, vb = self._slide_buffers(views.slide[p])
                k_mv = self._as_mv(snap.slide[p][0], name=f"slide[{p}].K")
                v_mv = self._as_mv(snap.slide[p][1], name=f"slide[{p}].V")
                if len(k_mv) != slide_bytes or len(v_mv) != slide_bytes:
                    raise ValueError(f"slide pass {p} length mismatch")
                for tag, buf, data_mv in (("slide_k", kb, k_mv), ("slide_v", vb, v_mv)):
                    off_in = 0
                    for ring_pos, take in self._ring_chunks(vr, pss.SLIDE_TOKEN_BYTES, slide_start, nsl):
                        nbytes = take * pss.SLIDE_TOKEN_BYTES
                        ops.append(
                            (buf, ring_pos * pss.SLIDE_TOKEN_BYTES, data_mv[off_in : off_in + nbytes], f"{tag}[{p}]")
                        )
                        off_in += nbytes

            q = int(snap.kv_quant)
            for i, p in enumerate(pss.FULL_PASSES):
                blobs = tuple(self._as_mv(x, name=f"full[{p}]") for x in snap.full[p])
                if q == 0:
                    if len(blobs) != 2 or len(blobs[0]) != s * pss.SLIDE_TOKEN_BYTES or len(blobs[1]) != s * pss.SLIDE_TOKEN_BYTES:
                        raise ValueError(f"full bf16 pass {p} length mismatch")
                    kb, vb = self._full_buffers(views.full[p])
                    ops.append((kb, 0, blobs[0], f"full_bf16_k[{p}]"))
                    ops.append((vb, 0, blobs[1], f"full_bf16_v[{p}]"))
                elif q == 1:
                    kv_len, sc_len = s * pss.Q4_KV_BYTES, s * pss.Q4_SCALE_BYTES
                    if len(blobs) != 4 or len(blobs[0]) != kv_len or len(blobs[1]) != kv_len or len(blobs[2]) != sc_len or len(blobs[3]) != sc_len:
                        raise ValueError(f"full q4 pass {p} length mismatch")
                    entry = views.full[p]
                    ops.append((entry.kq, 0, blobs[0], f"q4_k[{p}]"))
                    ops.append((entry.vq, 0, blobs[1], f"q4_v[{p}]"))
                    ops.append((entry.ks, 0, blobs[2], f"q4_ks[{p}]"))
                    ops.append((entry.vs, 0, blobs[3], f"q4_vs[{p}]"))
                else:
                    if len(blobs) != 1:
                        raise ValueError(f"full fkv5 pass {p} must have 1 blob")
                    if len(fkv5_sizes) == len(pss.FULL_PASSES) and len(blobs[0]) != int(fkv5_sizes[i]):
                        raise ValueError(f"full fkv5 pass {p} length mismatch")
                    entry = views.full[p]
                    if hasattr(entry, "snapshot_nbytes_mock"):
                        exp = int(entry.snapshot_nbytes_mock(s))
                        if exp != len(blobs[0]):
                            raise ValueError(f"target fkv5 pass {p} expects {exp}, got {len(blobs[0])}")
                    if not (hasattr(entry, "restore_mock") or hasattr(entry, "restore")):
                        raise ValueError(f"target fkv5 pass {p} missing restore")
                    ops.append((entry, 0, blobs[0], f"fkv5[{p}]"))

            if len(snap.conv) != pss.N_PASSES:
                raise ValueError("conv row count mismatch")
            for p in range(pss.N_PASSES):
                row = snap.conv[p]
                if len(row) != 4:
                    raise ValueError(f"conv[{p}] must have 4 buffers")
                for j, sz in enumerate(pss.CONV_SIZES):
                    mv = self._as_mv(row[j], name=f"conv[{p}][{j}]")
                    if len(mv) != sz:
                        raise ValueError(f"conv[{p}][{j}] length {len(mv)} != {sz}")
                    target = views.conv[p][j]
                    if self._target_nbytes(target) < sz:
                        raise ValueError(f"target conv[{p}][{j}] too small")
                    ops.append((target, 0, mv, f"conv[{p}][{j}]"))

            draft_target = getattr(views, "draft_state", None)
            has_draft = snap.draft_state is not None
            if has_draft:
                if not isinstance(draft_target, dict):
                    raise ValueError("target_missing_draft_state")
                ds = snap.draft_state
                if draft_layout:
                    exp_map: Dict[str, Dict[int, int]] = {"ck": {}, "cv": {}, "mask": {}}
                    for entry in draft_layout:
                        exp_map[str(entry["key"])][int(entry["index"])] = int(entry["nbytes"])
                else:
                    exp_map = {"ck": {}, "cv": {}, "mask": {}}
                    for key, seq in (("ck", ds.ck), ("cv", ds.cv), ("mask", ds.mask)):
                        exp_map[key] = {i: len(x) for i, x in enumerate(seq)}
                for key, seq in (("ck", ds.ck), ("cv", ds.cv), ("mask", ds.mask)):
                    target_seq = draft_target.get(key, [])
                    if not isinstance(target_seq, (list, tuple)):
                        raise ValueError(f"target draft {key} bad list")
                    idx_map = exp_map[key]
                    exp_count = (max(idx_map) + 1) if idx_map else 0
                    if len(seq) != exp_count or len(target_seq) != exp_count:
                        raise ValueError(f"target draft {key} count mismatch")
                    for i, blob in enumerate(seq):
                        nb = len(blob)
                        if idx_map.get(i, -1) != nb:
                            raise ValueError(f"draft {key}[{i}] length metadata mismatch")
                        buf = target_seq[i]
                        if self._target_nbytes(buf) != nb:
                            raise ValueError(f"target draft {key}[{i}] size mismatch")
                        ops.append((buf, 0, self._as_mv(blob, name=f"draft_{key}[{i}]"), f"draft_{key}[{i}]"))
            else:
                if draft_target not in (None, {}):
                    nonempty = any(bool(draft_target.get(k)) for k in ("ck", "cv", "mask")) if isinstance(draft_target, dict) else True
                    if nonempty:
                        raise ValueError("snapshot_missing_draft_state")

            # All validation passed. Save rollback state only for atomic/failure tests.
            do_atomic = bool(self.direct_atomic or self.fail_after_sections is not None)
            _MISSING = object()
            old_pos = getattr(views, "pos", _MISSING)
            old_slot = getattr(views, "slot", _MISSING)
            old_metadata = getattr(views, "metadata", _MISSING)
            old_key = getattr(views, "key", _MISSING)
            old_draft_scalars: Dict[str, Any] = {}
            if isinstance(draft_target, dict):
                old_draft_scalars = {
                    k: v for k, v in draft_target.items() if k not in ("ck", "cv", "mask")
                }
            old_data: List[Any] = []
            # FKV5 opaque state size depends on the *target's current* seq_len, not
            # the incoming snapshot length.  Snapshot old state with views.pos so a
            # rollback restores the exact pre-call FKV5 bytes (calling snapshot_mock(s)
            # with the restored length would regenerate/mutate the old state).
            old_seq = int(getattr(views, "pos", s))
            if old_seq < 0:
                old_seq = s
            if do_atomic:
                for target, offset, payload, label in ops:
                    if label.startswith("fkv5["):
                        if hasattr(target, "snapshot_mock"):
                            old_data.append(bytes(target.snapshot_mock(old_seq)))
                        elif hasattr(target, "snapshot"):
                            old_data.append(bytes(target.snapshot(old_seq)))
                        else:
                            old_data.append(b"")
                    else:
                        old_data.append(self._read_target(target, offset, len(payload)))

            written: List[int] = []
            try:
                for n_done, (target, offset, payload, label) in enumerate(ops):
                    if self.fail_after_sections is not None and n_done >= int(self.fail_after_sections):
                        raise RuntimeError(f"injected failure after {n_done} section writes")
                    if label.startswith("fkv5["):
                        p = int(label[label.index("[") + 1 : -1])
                        if hasattr(target, "restore_mock"):
                            target.restore_mock(bytes(payload), s)
                        else:
                            target.restore(bytes(payload), s)
                    else:
                        self._write_target(target, offset, payload)
                    written.append(n_done)
                views.pos = pos
                views.metadata = user
                views.key = prefix_key
                views.slot = int(slot)
                if has_draft and isinstance(draft_target, dict) and draft_scalars:
                    draft_target.update(draft_scalars)
                return True
            except Exception as exc:
                if do_atomic:
                    for idx in reversed(written):
                        target, offset, payload, label = ops[idx]
                        try:
                            if label.startswith("fkv5["):
                                old = old_data[idx]
                                if old:
                                    if hasattr(target, "restore_mock"):
                                        target.restore_mock(old, old_seq)
                                    else:
                                        target.restore(old, old_seq)
                            else:
                                self._write_target(target, offset, old_data[idx])
                        except Exception:
                            pass
                    if isinstance(draft_target, dict):
                        for k in list(draft_target.keys()):
                            if k not in ("ck", "cv", "mask") and k not in old_draft_scalars:
                                draft_target.pop(k, None)
                        draft_target.update(old_draft_scalars)
                    if old_pos is _MISSING:
                        try:
                            delattr(views, "pos")
                        except Exception:
                            pass
                    else:
                        views.pos = old_pos
                    if old_slot is _MISSING:
                        try:
                            delattr(views, "slot")
                        except Exception:
                            pass
                    else:
                        views.slot = old_slot
                    if old_metadata is _MISSING:
                        try:
                            delattr(views, "metadata")
                        except Exception:
                            pass
                    else:
                        views.metadata = old_metadata
                    if old_key is _MISSING:
                        try:
                            delattr(views, "key")
                        except Exception:
                            pass
                    else:
                        views.key = old_key
                self._set_last_error(f"direct restore failed: {type(exc).__name__}: {exc}")
                return False
        except Exception as exc:
            self._set_last_error(f"direct restore validation error: {type(exc).__name__}: {exc}")
            return False

    # ------------------------------------------------------------ cached_pool API
    def encode(self, slot: int, ids: Sequence[int], pool: Any) -> bytes:
        """Capture the slot's mock views and return an N2RMKV1 payload.

        The returned immutable bytes payload is registered as trusted in-process RAM
        so that a configured fast decoder may use the no-rehash path for this exact
        object only; copies/disk-loaded payloads remain untrusted and get full SHA/CRC.
        """
        with self._slot_lock(slot):
            try:
                views = self._get_views(slot, pool)
                token_ids = [int(x) for x in ids]
                if len(token_ids) != int(getattr(views, "pos", len(token_ids))):
                    raise ValueError(
                        f"slot {slot}: views.pos={getattr(views, 'pos', None)} != len(ids)={len(token_ids)}"
                    )
                metadata = dict(getattr(views, "metadata", {}) or {})
                draft_state = getattr(views, "draft_state", None)
                parsed, _sections = self.capture_prefix_snapshot(
                    views,
                    len(token_ids),
                    token_ids,
                    metadata=metadata,
                    draft_state=draft_state,
                )
                snap = self._snapshot_from_parsed(
                    parsed, key_hash=self.key_hash_for(token_ids, slot, pool)
                )
                payload = codec.encode(snap)
                self.integrity.register_trusted(payload)
                self._inc_stat("encodes")
                self._inc_stat("trusted_payloads")
                return payload
            except Exception as exc:
                self._inc_stat("encode_errors")
                self._set_last_error(f"encode: {type(exc).__name__}: {exc}")
                raise

    def decode(self, payload: Any, slot: int, ids: Sequence[int], pool: Any) -> bool:
        """Validate an N2RMKV1 payload and transactionally restore mock views.

        Hybrid integrity policy is enforced here: a requested fast path is only used
        for an exact in-process RAM payload object registered by ``encode``; copied,
        disk-loaded, cold or untrusted payloads are automatically validated with full
        SHA-256 + CRC32 (counter ``stats["fast_upgraded_to_full"]``).
        """
        with self._slot_lock(slot):
            try:
                token_ids = [int(x) for x in ids]
                expected_key = self.key_hash_for(token_ids, slot, pool)
                wanted = self.verify_mode
                effective = self.integrity.verify_mode_for(payload, wanted, source="ram")
                if wanted == "fast" and effective != "fast":
                    self._inc_stat("fast_upgraded_to_full")
                if effective == "fast":
                    self._inc_stat("fast_decodes")
                else:
                    self._inc_stat("full_decodes")
                try:
                    snap = codec.decode(
                        payload,
                        expected_key_hash=expected_key,
                        verify=effective,
                        zero_copy=self.zero_copy,
                    )
                except codec.KeyMismatchError as exc:
                    self._inc_stat("key_mismatches")
                    self._set_last_error(f"decode key mismatch: {exc}")
                    self._inc_stat("decodes_failed")
                    return False
                except (codec.N2RMKV1Error, TypeError, ValueError) as exc:
                    self._set_last_error(f"decode codec error: {type(exc).__name__}: {exc}")
                    self._inc_stat("decodes_failed")
                    return False

                if snap.token_ids != token_ids or snap.seq_len != len(token_ids):
                    self._set_last_error("decode: token_ids/seq_len mismatch")
                    self._inc_stat("decodes_failed")
                    return False
                views = self._get_views(slot, pool)
                if (
                    snap.kv_quant != int(getattr(views, "kv_quant", -1))
                    or snap.ring != int(getattr(views, "ring", -1))
                    or snap.max_seq != int(getattr(views, "max_seq", -1))
                ):
                    self._set_last_error("decode: geometry mismatch with target views")
                    self._inc_stat("decodes_failed")
                    return False

                prefix_key = self._prefix_key(token_ids)
                if self.restore_mode == "direct":
                    ok = self._restore_direct(snap, views, token_ids, prefix_key, int(slot))
                    # Release zero-copy memoryviews before leaving this call; never retain
                    # a view/Snapshot beyond decode() (ownership rule: eviction/free may
                    # run immediately after this returns).
                    if isinstance(snap, codec.SnapshotView):
                        try:
                            snap.close()
                        except Exception:
                            pass
                    if not ok:
                        self._inc_stat("decodes_failed")
                        return False
                    self._inc_stat("decodes_ok")
                    self._set_last_error("")
                    return True

                snap_views = self._snapshot_to_views(snap)
                meta = snap.metadata
                user = dict(meta.get("user", {}))
                model_sig = bytes.fromhex(str(meta["model_sig"]))
                layout_sig = bytes.fromhex(str(meta["layout_sig"]))
                blob = pss.capture_from_views_mock(
                    snap_views,
                    snap.seq_len,
                    token_ids,
                    logits_f32=snap_views.logits,
                    draft_state=snap_views.draft_state,
                    metadata=user,
                    model_sig=model_sig,
                    layout_sig=layout_sig,
                    key=prefix_key,
                )
                res = pss.restore_into_views_mock(
                    views,
                    blob,
                    token_ids=token_ids,
                    expected_key=prefix_key,
                    expected_token_ids=token_ids,
                    model_sig=model_sig,
                    layout_sig=None,  # recompute from target geometry and verify h.layout_sig
                    target_slot=int(slot),
                    atomic=True,
                    fail_after_sections=self.fail_after_sections,
                )
                if isinstance(snap, codec.SnapshotView):
                    try:
                        snap.close()
                    except Exception:
                        pass
                if not res.ok:
                    self._set_last_error(
                        f"restore failed: reason={res.reason} error={res.error}"
                    )
                    self._inc_stat("decodes_failed")
                    return False
                self._inc_stat("decodes_ok")
                self._set_last_error("")
                return True
            except Exception as exc:
                self._set_last_error(f"decode: {type(exc).__name__}: {exc}")
                self._inc_stat("decodes_failed")
                return False

    # ----------------------------------------------------------- scrub/ownership
    def scrub_payload(self, payload: Any, expected_key_hash: bytes | None = None) -> Any:
        """Per-entry full SHA-256/CRC scrub (always full, never fast)."""
        res = self.integrity.scrub(payload, expected_key_hash)
        self._inc_stat("scrubs")
        if not res.ok:
            self._inc_stat("scrub_failures")
        return res

    def _pool_ram_entries(self, pool: Any) -> List[Any]:
        for obj in (pool, getattr(pool, "_inner", None)):
            if obj is None:
                continue
            ram = getattr(obj, "_ram", None)
            if ram is not None and hasattr(ram, "snapshots"):
                try:
                    return list(ram.snapshots().values())
                except Exception:
                    return []
        return []

    def scrub_pool_ram(self, pool: Any) -> List[Any]:
        """Scrub every RAM entry of a CachedGpuRuntimePool-backed pool (full)."""
        out: List[Any] = []
        for entry in self._pool_ram_entries(pool):
            try:
                key = self.key_hash_for(list(entry.ids), 0, pool)
                out.append(self.scrub_payload(entry.payload, key))
            except Exception as exc:
                res = codec.ScrubResult(
                    ok=False, error_type=type(exc).__name__, error=str(exc)
                )
                self._inc_stat("scrubs")
                self._inc_stat("scrub_failures")
                out.append(res)
        return out

    def start_pool_scrubber(
        self,
        pool: Any,
        *,
        interval_s: float = 60.0,
        on_result: Any = None,
    ) -> Any:
        """Start an optional background scrub thread over the pool's RAM entries."""
        def _provider():
            entries = self._pool_ram_entries(pool)
            out = []
            for entry in entries:
                try:
                    out.append((entry.payload, self.key_hash_for(list(entry.ids), 0, pool)))
                except Exception:
                    out.append((entry.payload, None))
            return out

        worker = codec.ScrubWorker(
            self.integrity, _provider, interval_s=interval_s, on_result=on_result
        )
        return worker.start()

    def free(self, payload: Any) -> None:
        """Drop trust registration for an evicted payload object.

        Payload bytes themselves are immutable; in-flight decodes hold a Python
        reference/memoryview, so eviction/free cannot cause use-after-free.
        """
        self.integrity.unregister_trusted(payload)
        self._inc_stat("frees")
        return None
