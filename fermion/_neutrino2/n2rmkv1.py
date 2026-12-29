"""N2RMKV1 — host-RAM snapshot codec for Neutrino-2 `_PrefixSnap`/`NativeSlotViews`.

This module is deliberately pure-Python (stdlib only; accepts bytes-like objects and
objects exposing ``tobytes()`` such as ``numpy.ndarray``).  It serializes the logical
contents of a `_PrefixSnap`-compatible host snapshot into a self-describing,
integrity-checked binary container:

    Header (256 B, little-endian)
    SectionDesc[n_sections] (40 B each)
    payloads (16-byte alignment, zero padding)
    Footer (48 B: sha256 of everything before footer, total_bytes, magic)

Every section has a CRC32 in its descriptor; the footer has a full SHA-256 over the
whole preceding file.  The header binds:
  * ``key_hash`` (32 B) — model/config/key identity supplied by the caller;
  * ``tokens_sig`` (32 B) — SHA-256 over the little-endian uint32 token id array;
  * ``flags_sig`` (32 B) — SHA-256 over geometry fields + SHA-256(meta payload).

``decode`` validates the complete buffer (magic, version, sizes, bounds, footer hash,
key, token/flags signatures, descriptor order/bounds/CRC, metadata and section shapes)
*before* building and returning a ``Snapshot``.  Any failure raises an
``N2RMKV1Error`` subclass and never mutates caller state or returns a partial result.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import struct
import threading
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

__all__ = [
    "MAGIC",
    "VERSION",
    "HEADER_BYTES",
    "SECTION_DESC_BYTES",
    "FOOTER_BYTES",
    "ALIGN",
    "N_PASSES",
    "SLIDE_PASSES",
    "FULL_PASSES",
    "N_SLIDE_PASSES",
    "N_FULL_PASSES",
    "CONV_SIZES",
    "TAG_META",
    "TAG_LOGITS",
    "TAG_SLIDE_K",
    "TAG_SLIDE_V",
    "TAG_FULL_BF16_K",
    "TAG_FULL_BF16_V",
    "TAG_Q4_K",
    "TAG_Q4_V",
    "TAG_Q4_KS",
    "TAG_Q4_VS",
    "TAG_FKV5",
    "TAG_CONV",
    "TAG_DRAFT_CK",
    "TAG_DRAFT_CV",
    "TAG_DRAFT_MASK",
    "TAG_DRAFT_META",
    "N2RMKV1Error",
    "InvalidMagicError",
    "UnsupportedVersionError",
    "TruncatedError",
    "ExtraDataError",
    "ChecksumError",
    "SectionChecksumError",
    "KeyMismatchError",
    "LayoutError",
    "BoundsError",
    "DraftState",
    "DraftStateView",
    "Snapshot",
    "SnapshotView",
    "ValidationResult",
    "ScrubResult",
    "IntegrityPolicy",
    "ScrubWorker",
    "encode",
    "decode",
    "decode_full",
    "decode_fast",
    "decode_zero_copy",
    "validate",
    "write_n2rmkv1",
    "read_n2rmkv1",
]

MAGIC = b"N2RMKV1\x00"
VERSION = 1
HEADER_BYTES = 256
SECTION_DESC_BYTES = 40
FOOTER_BYTES = 48  # sha256[32] + total_bytes u64 + magic[8]
ALIGN = 16

N_PASSES = 48
#: 40 sliding-window passes: every pass except p % 6 == 5.
SLIDE_PASSES: tuple[int, ...] = tuple(p for p in range(N_PASSES) if p % 6 != 5)
#: 8 full/global-attention passes: p == 5 (mod 6).
FULL_PASSES: tuple[int, ...] = tuple(p for p in range(N_PASSES) if p % 6 == 5)
N_SLIDE_PASSES = len(SLIDE_PASSES)  # 40
N_FULL_PASSES = len(FULL_PASSES)  # 8
assert N_SLIDE_PASSES == 40 and N_FULL_PASSES == 8

#: Raw conv buffer sizes per pass (slot layout): 2 x 0x3000 and 2 x 0x6c00.
CONV_SIZES: tuple[int, int, int, int] = (0x3000, 0x3000, 0x6C00, 0x6C00)

# Section tags (match the design in agent2_batch_kv_layout_re.md §8.2).
TAG_META = 0
TAG_LOGITS = 1
TAG_SLIDE_K = 2
TAG_SLIDE_V = 3
TAG_FULL_BF16_K = 4
TAG_FULL_BF16_V = 5
TAG_Q4_K = 6
TAG_Q4_V = 7
TAG_Q4_KS = 8
TAG_Q4_VS = 9
TAG_FKV5 = 10
TAG_CONV = 11
TAG_DRAFT_CK = 12
TAG_DRAFT_CV = 13
TAG_DRAFT_MASK = 14
TAG_DRAFT_META = 15

_KNOWN_TAGS = set(range(TAG_META, TAG_DRAFT_META + 1))

# flag bits
FLAG_HAS_DRAFT = 1 << 0
FLAG_HAS_LOGITS = 1 << 1
FLAG_EXACT_MATCH_OK = 1 << 2
_ALLOWED_FLAGS = FLAG_HAS_DRAFT | FLAG_HAS_LOGITS | FLAG_EXACT_MATCH_OK

_HEADER_STRUCT = struct.Struct(
    "<8sIIIIIIIIIIIQ32s32s32s96s4x"
)  # 8 + 11*4 + 8 + 3*32 + 96 + 4 = 256
_SECTION_STRUCT = struct.Struct("<IHBBQQII8x")  # 40 bytes
_FOOTER_STRUCT = struct.Struct("<32sQ8s")  # 48 bytes
assert _HEADER_STRUCT.size == HEADER_BYTES
assert _SECTION_STRUCT.size == SECTION_DESC_BYTES
assert _FOOTER_STRUCT.size == FOOTER_BYTES

# draft_state scalar serialisation uses fixed-width signed int64.
_DRAFT_SCALAR_STRUCT = struct.Struct("<qq")
assert _DRAFT_SCALAR_STRUCT.size == 16


# --------------------------------------------------------------------------- errors
class N2RMKV1Error(ValueError):
    """Base class for all N2RMKV1 codec failures."""


class InvalidMagicError(N2RMKV1Error):
    """Buffer does not start with the N2RMKV1 magic."""


class UnsupportedVersionError(N2RMKV1Error):
    """Header/format version is not supported."""


class TruncatedError(N2RMKV1Error):
    """Input ends before the declared/required bytes (or is too short)."""


class ExtraDataError(N2RMKV1Error):
    """Input has bytes beyond the declared total_bytes/footer."""


class ChecksumError(N2RMKV1Error):
    """Global SHA-256, tokens/flags signature, or section integrity mismatch."""


class SectionChecksumError(ChecksumError):
    """Per-section CRC32 mismatch."""


class KeyMismatchError(N2RMKV1Error):
    """Expected key hash does not match header key_hash."""


class LayoutError(N2RMKV1Error):
    """Structurally invalid snapshot layout (sections/shapes/metadata)."""


class BoundsError(LayoutError):
    """A section/table offset or length goes out of bounds."""


# --------------------------------------------------------------------------- model
def _as_bytes(value: Any, *, name: str) -> bytes:
    """Accept bytes/bytearray/memoryview or any object with .tobytes()."""
    if isinstance(value, bytes):
        return value
    if isinstance(value, (bytearray, memoryview)):
        return bytes(value)
    tobytes = getattr(value, "tobytes", None)
    if callable(tobytes):
        out = tobytes()
        if isinstance(out, bytes):
            return out
    raise LayoutError(f"{name}: expected bytes-like or ndarray-like, got {type(value).__name__}")


def _coerce_bytes_list(seq: Any, *, name: str) -> list[bytes]:
    if not isinstance(seq, (list, tuple)):
        raise LayoutError(f"{name}: expected list/tuple of buffers")
    return [_as_bytes(x, name=f"{name}[{i}]") for i, x in enumerate(seq)]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass
class DraftState:
    """Draft-head state (BatchedDraftHead snapshot_slot) stored in the snapshot.

    ``ck``, ``cv``, ``mask`` are sequences of raw buffers (one per draft layer/window).
    ``ctx_len`` and ``last_tap`` are the scalar metadata restored by ``restore_slot``.
    """

    ck: list[bytes] = field(default_factory=list)
    cv: list[bytes] = field(default_factory=list)
    mask: list[bytes] = field(default_factory=list)
    ctx_len: int = 0
    last_tap: int = -1

    def __post_init__(self) -> None:
        self.ck = _coerce_bytes_list(self.ck, name="draft_state.ck")
        self.cv = _coerce_bytes_list(self.cv, name="draft_state.cv")
        self.mask = _coerce_bytes_list(self.mask, name="draft_state.mask")
        if not _is_int(self.ctx_len):
            raise LayoutError("draft_state.ctx_len must be int")
        if not _is_int(self.last_tap):
            raise LayoutError("draft_state.last_tap must be int")
        for label, value in (("ctx_len", self.ctx_len), ("last_tap", self.last_tap)):
            if not -(1 << 63) <= value < (1 << 63):
                raise LayoutError(f"draft_state.{label} out of int64 range")


@dataclass
class Snapshot:
    """Host-RAM snapshot in logical `_PrefixSnap` form.

    Attributes
    ----------
    key_hash: 32-byte caller key (model/kv/adapters/spec signature).
    kv_quant: 0 (bf16 full), 1 (4-bit full), 2/3 (FKV5 full).
    ring, max_seq, seq_len: geometry; ``seq_len <= max_seq``.
    token_ids: prefilled token ids (uint32 range); ``len(token_ids) == seq_len``.
    metadata: arbitrary JSON-compatible dict.
    logits: raw bytes (in production V_SIZE*4 = 800232 B; empty allowed in codec).
    slide: mapping pass -> (K_bytes, V_bytes) for exactly 40 SLIDE_PASSES.
    full: mapping pass -> tuple of bytes for exactly 8 FULL_PASSES:
           kv_quant == 0: (K, V); kv_quant == 1: (kq, vq, ks, vs);
           kv_quant >= 2: (fkv5_blob,).
    conv: list of 48 lists, each 4 byte buffers.
    draft_state: optional DraftState.
    exact_match_ok: flag bit2 (whether this snapshot is usable for an exact
           prompt==prefix match; stored in header flags and verified).
    """

    key_hash: bytes
    kv_quant: int
    ring: int
    max_seq: int
    seq_len: int
    token_ids: list[int]
    metadata: dict[str, Any]
    logits: bytes
    slide: dict[int, tuple[bytes, bytes]]
    full: dict[int, tuple[bytes, ...]]
    conv: list[list[bytes]]
    draft_state: DraftState | None = None
    exact_match_ok: bool = True

    def __post_init__(self) -> None:
        self.key_hash = _as_bytes(self.key_hash, name="key_hash")
        self.logits = _as_bytes(self.logits, name="logits")
        if not isinstance(self.token_ids, (list, tuple)):
            raise LayoutError("token_ids: expected list/tuple of ints")
        self.token_ids = list(self.token_ids)
        if not isinstance(self.metadata, dict):
            raise LayoutError("metadata: expected dict")
        if isinstance(self.draft_state, Mapping):
            ds = self.draft_state
            allowed = {"ck", "cv", "mask", "ctx_len", "last_tap"}
            extra = set(ds) - allowed
            missing = {"ck", "cv", "mask"} - set(ds)
            if extra or missing:
                raise LayoutError(
                    f"draft_state dict keys invalid (missing={sorted(missing)}, extra={sorted(extra)})"
                )
            self.draft_state = DraftState(
                ck=ds["ck"],
                cv=ds["cv"],
                mask=ds["mask"],
                ctx_len=ds.get("ctx_len", 0),
                last_tap=ds.get("last_tap", -1),
            )
        elif self.draft_state is not None and not isinstance(self.draft_state, DraftState):
            raise LayoutError("draft_state: expected DraftState, mapping or None")

        # Normalise slide/full maps (accept mapping with int keys or list[48] with None).
        self.slide = _normalise_pass_map(self.slide, SLIDE_PASSES, "slide")
        for p in SLIDE_PASSES:
            pair = self.slide[p]
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise LayoutError(f"slide[{p}]: expected (K, V) pair")
            self.slide[p] = (
                _as_bytes(pair[0], name=f"slide[{p}].K"),
                _as_bytes(pair[1], name=f"slide[{p}].V"),
            )

        self.full = _normalise_pass_map(self.full, FULL_PASSES, "full")
        full_arity = _full_arity(self.kv_quant)
        for p in FULL_PASSES:
            blobs = self.full[p]
            if not isinstance(blobs, (tuple, list)) or len(blobs) != full_arity:
                raise LayoutError(
                    f"full[{p}]: kv_quant={self.kv_quant} expects {full_arity} buffer(s), "
                    f"got {len(blobs) if isinstance(blobs, (tuple, list)) else type(blobs).__name__}"
                )
            self.full[p] = tuple(_as_bytes(b, name=f"full[{p}][{i}]") for i, b in enumerate(blobs))

        if not isinstance(self.conv, (list, tuple)) or len(self.conv) != N_PASSES:
            raise LayoutError(f"conv: expected {N_PASSES} rows")
        norm_conv: list[list[bytes]] = []
        for p, row in enumerate(self.conv):
            if not isinstance(row, (list, tuple)) or len(row) != 4:
                raise LayoutError(f"conv[{p}]: expected 4 buffers")
            norm_conv.append([_as_bytes(x, name=f"conv[{p}][{j}]") for j, x in enumerate(row)])
        self.conv = norm_conv
        if not isinstance(self.exact_match_ok, bool):
            raise LayoutError("exact_match_ok must be bool")


@dataclass
class DraftStateView:
    """Zero-copy variant of :class:`DraftState` (buffers are memoryviews into payload)."""

    ck: list[Any] = field(default_factory=list)
    cv: list[Any] = field(default_factory=list)
    mask: list[Any] = field(default_factory=list)
    ctx_len: int = 0
    last_tap: int = -1


@dataclass
class SnapshotView:
    """Zero-copy decoded N2RMKV1 snapshot.

    Same logical fields as :class:`Snapshot`, but section payloads are read-only
    ``memoryview`` slices into the input buffer (no per-section byte copies).  Use
    :meth:`as_snapshot` when an owning ``bytes`` Snapshot is needed.
    """

    key_hash: bytes
    kv_quant: int
    ring: int
    max_seq: int
    seq_len: int
    token_ids: list[int]
    metadata: dict[str, Any]
    logits: memoryview
    slide: dict[int, tuple[memoryview, memoryview]]
    full: dict[int, tuple[memoryview, ...]]
    conv: list[list[memoryview]]
    draft_state: DraftStateView | None = None
    exact_match_ok: bool = True
    _closed: bool = field(default=False, repr=False, compare=False)

    @property
    def closed(self) -> bool:
        return bool(self._closed)

    def _iter_memoryviews(self):
        yield self.logits
        for p, pair in self.slide.items():
            yield pair[0]
            yield pair[1]
        for p, blobs in self.full.items():
            for b in blobs:
                yield b
        for row in self.conv:
            for b in row:
                yield b
        if self.draft_state is not None:
            for key in ("ck", "cv", "mask"):
                for b in getattr(self.draft_state, key):
                    yield b

    def close(self) -> None:
        """Release all section memoryviews (idempotent).

        Ownership rule: zero-copy views must not be used concurrently with close();
        a closed view raises ValueError on buffer access and RuntimeError from
        ``as_snapshot()``.  Releasing exported memoryviews also allows a caller's
        mutable bytearray input to be resized/reused safely afterwards.
        """
        if self._closed:
            return
        self._closed = True
        for mv in self._iter_memoryviews():
            try:
                if isinstance(mv, memoryview):
                    mv.release()
            except Exception:
                pass

    def __enter__(self) -> "SnapshotView":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def as_snapshot(self) -> "Snapshot":
        """Materialise an owning bytes-backed Snapshot copy."""
        if self._closed:
            raise RuntimeError("SnapshotView is closed/released")
        ds = None
        if self.draft_state is not None:
            src = self.draft_state
            ds = DraftState(
                ck=[bytes(x) for x in src.ck],
                cv=[bytes(x) for x in src.cv],
                mask=[bytes(x) for x in src.mask],
                ctx_len=src.ctx_len,
                last_tap=src.last_tap,
            )
        return Snapshot(
            key_hash=bytes(self.key_hash),
            kv_quant=self.kv_quant,
            ring=self.ring,
            max_seq=self.max_seq,
            seq_len=self.seq_len,
            token_ids=list(self.token_ids),
            metadata=dict(self.metadata),
            logits=bytes(self.logits),
            slide={p: (bytes(v[0]), bytes(v[1])) for p, v in self.slide.items()},
            full={p: tuple(bytes(x) for x in v) for p, v in self.full.items()},
            conv=[[bytes(x) for x in row] for row in self.conv],
            draft_state=ds,
            exact_match_ok=self.exact_match_ok,
        )


@dataclass(frozen=True)
class ValidationResult:
    """Result of :func:`validate` (header/section bounds + optional checksums)."""

    total_bytes: int
    kv_quant: int
    ring: int
    max_seq: int
    seq_len: int
    n_tokens: int
    n_sections: int
    flags: int
    verified: str
    key_hash: bytes
    token_ids: list[int]
    metadata: dict[str, Any]
    has_draft: bool
    draft_lengths: dict[str, list[int]] | None
    section_offsets: tuple[tuple[int, int], ...]

    def __bool__(self) -> bool:
        return True


@dataclass
class _Parsed:
    base: Any
    mv: memoryview
    flags: int
    kv_quant: int
    ring: int
    max_seq: int
    seq_len: int
    n_tokens: int
    n_sections: int
    total_bytes: int
    key_hash: bytes
    meta: dict[str, Any]
    token_ids: list[int]
    metadata: dict[str, Any]
    draft_placeholder: DraftState | None
    draft_lengths: dict[str, list[int]] | None
    spans: list[tuple[int, int]]


_TRUST_MAX_SAMPLE = 80


def _trust_fingerprint(payload: Any) -> tuple[int, bytes]:
    """Cheap identity fingerprint (length + header/footer sample) for trust registry.

    Deliberately does NOT hash the payload body: the registry only proves that the
    exact in-process buffer object was produced by ``encode`` in this process (or
    explicitly registered).  Payload-body integrity is checked by full decode/scrub.
    """
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("payload must be bytes/bytearray/memoryview")
    n = len(payload)
    if n <= 2 * _TRUST_MAX_SAMPLE:
        sample = bytes(payload)
    else:
        sample = bytes(payload[:_TRUST_MAX_SAMPLE]) + bytes(payload[-_TRUST_MAX_SAMPLE:])
    return n, sample


@dataclass
class ScrubResult:
    """Result of one full-integrity scrub of a payload (always SHA-256 + CRC32)."""

    ok: bool
    total_bytes: int = 0
    verified: str = "full"
    duration_s: float = 0.0
    error_type: str = ""
    error: str = ""

    def __bool__(self) -> bool:
        return self.ok


class _TrustRegistry:
    """Bounded process-local registry of exact payload objects trusted for fast mode."""

    def __init__(self, max_entries: int = 4096):
        self.max_entries = max(1, int(max_entries))
        self._lock = threading.RLock()
        self._trusted: "OrderedDict[int, tuple[int, int, bytes]]" = OrderedDict()

    def _prune_locked(self) -> None:
        pid = os.getpid()
        if any(rec[0] != pid for rec in self._trusted.values()):
            self._trusted.clear()
        while len(self._trusted) > self.max_entries:
            self._trusted.popitem(last=False)

    def register(self, payload: Any) -> bool:
        try:
            n, sample = _trust_fingerprint(payload)
        except Exception:
            return False
        key = id(payload)
        with self._lock:
            self._trusted[key] = (os.getpid(), n, sample)
            self._trusted.move_to_end(key)
            self._prune_locked()
        return True

    def unregister(self, payload: Any) -> None:
        key = id(payload)
        with self._lock:
            rec = self._trusted.get(key)
            if rec is None:
                return
            pid, n, sample = rec
            if pid != os.getpid():
                self._trusted.pop(key, None)
                return
            try:
                cur_n, cur_sample = _trust_fingerprint(payload)
            except Exception:
                self._trusted.pop(key, None)
                return
            if cur_n == n and cur_sample == sample:
                self._trusted.pop(key, None)

    def is_trusted(self, payload: Any) -> bool:
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            return False
        key = id(payload)
        with self._lock:
            rec = self._trusted.get(key)
            if rec is None:
                return False
            pid, n, sample = rec
            if pid != os.getpid():
                self._trusted.pop(key, None)
                return False
            try:
                cur_n, cur_sample = _trust_fingerprint(payload)
            except Exception:
                return False
            if cur_n != n or cur_sample != sample:
                return False
            self._trusted.move_to_end(key)
            return True


_DEFAULT_TRUST_REGISTRY = _TrustRegistry(4096)


@dataclass
class ScrubResult:
    """Result of one full-integrity scrub of a payload (always SHA-256 + CRC32)."""

    ok: bool
    total_bytes: int = 0
    verified: str = "full"
    duration_s: float = 0.0
    error_type: str = ""
    error: str = ""

    def __bool__(self) -> bool:
        return self.ok


class IntegrityPolicy:
    """Hybrid integrity policy for N2RMKV1 payloads.

    * **Full** (footer SHA-256 + every section CRC32) is mandatory for disk, cold,
      network or any payload not created/registered in this process.
    * **Fast** (header/key/lengths/bounds/order/signatures/META, no payload rehash) is
      allowed only when the caller requests ``"fast"``, ``allow_fast_ram`` is True,
      ``source == "ram"``, and the *exact payload object* was encoded/registered in
      this same process (checked by process PID + object id + length + header/footer
      sample, bounded LRU).  A copied/disk-loaded payload is a new object and therefore
      always upgrades to full validation.
    * ``scrub()`` always runs full validation and catches payload-body corruption that
      fast mode intentionally does not detect for trusted RAM entries.
    """

    def __init__(
        self,
        *,
        allow_fast_ram: bool = True,
        trusted_max_entries: int = 4096,
        shared_registry: bool = True,
        registry: Any = None,
    ):
        self.allow_fast_ram = bool(allow_fast_ram)
        self.trusted_max_entries = max(1, int(trusted_max_entries))
        self._lock = threading.RLock()
        if registry is not None:
            self._registry = registry
        elif shared_registry:
            # Process-wide registry: any payload encoded in this process is trusted
            # for fast mode; disk/cold/copied payloads are distinct objects and not.
            self._registry = _DEFAULT_TRUST_REGISTRY
        else:
            self._registry = _TrustRegistry(self.trusted_max_entries)
        self.scrub_stats: dict[str, Any] = {
            "entries": 0,
            "ok": 0,
            "failures": 0,
            "bytes": 0,
            "last_error": "",
        }

    def register_trusted(self, payload: Any) -> bool:
        """Register an exact payload object as trusted in-process RAM."""
        return bool(self._registry.register(payload))

    def unregister_trusted(self, payload: Any) -> None:
        self._registry.unregister(payload)

    def is_trusted(self, payload: Any) -> bool:
        """True only for the exact in-process object registered by encode()."""
        return bool(self._registry.is_trusted(payload))

    def verify_mode_for(self, payload: Any, requested: str = "full", *, source: str = "ram") -> str:
        if requested not in ("full", "fast"):
            raise LayoutError(f"unknown verify mode: {requested!r}")
        if requested == "full":
            return "full"
        if not self.allow_fast_ram:
            return "full"
        if source != "ram":
            return "full"
        return "fast" if self.is_trusted(payload) else "full"

    def validate(
        self,
        payload: bytes | bytearray | memoryview,
        expected_key_hash: bytes | None = None,
        *,
        requested: str = "full",
        source: str = "ram",
    ) -> ValidationResult:
        """Policy-enforced validation (fast is upgraded to full when not trusted)."""
        mode = self.verify_mode_for(payload, requested, source=source)
        return validate(payload, expected_key_hash, verify=mode)

    def scrub(self, payload: Any, expected_key_hash: bytes | None = None) -> ScrubResult:
        """Per-entry full SHA-256/CRC scrub; never raises on codec errors."""
        t0 = time.perf_counter()
        try:
            res = validate(payload, expected_key_hash, verify="full")
            out = ScrubResult(
                ok=True,
                total_bytes=res.total_bytes,
                verified="full",
                duration_s=round(time.perf_counter() - t0, 6),
            )
        except N2RMKV1Error as exc:
            out = ScrubResult(
                ok=False,
                verified="full",
                duration_s=round(time.perf_counter() - t0, 6),
                error_type=type(exc).__name__,
                error=str(exc),
            )
        except Exception as exc:  # defensive: malformed input types etc.
            out = ScrubResult(
                ok=False,
                verified="full",
                duration_s=round(time.perf_counter() - t0, 6),
                error_type=type(exc).__name__,
                error=str(exc),
            )
        with self._lock:
            st = self.scrub_stats
            st["entries"] += 1
            if out.ok:
                st["ok"] += 1
                st["bytes"] += out.total_bytes
            else:
                st["failures"] += 1
                st["last_error"] = f"{out.error_type}: {out.error}"
        return out

    def scrub_all(self, entries: Any) -> list[ScrubResult]:
        """Scrub an iterable of payloads or (payload, expected_key_hash) tuples."""
        results: list[ScrubResult] = []
        for item in entries:
            if isinstance(item, tuple) and len(item) == 2:
                payload, key = item
            else:
                payload, key = item, None
            results.append(self.scrub(payload, key))
        return results


class ScrubWorker:
    """Optional background or one-shot scrubber over a payload provider.

    ``provider()`` returns an iterable of payloads or ``(payload, expected_key_hash)``
    tuples (for example ``[(e.payload, key) for e in pool._ram.snapshots().values()]``).
    The thread is daemon; call :meth:`stop` on shutdown.  Scrub failures are recorded
    in ``stats`` and passed to ``on_result(result, payload)`` when supplied.
    """

    def __init__(
        self,
        policy: IntegrityPolicy,
        provider: Any,
        *,
        interval_s: float = 60.0,
        on_result: Any = None,
        name: str = "n2rmkv1-scrubber",
    ):
        self.policy = policy
        self.provider = provider
        self.interval_s = max(0.001, float(interval_s))
        self.on_result = on_result
        self.name = name
        self._stop = threading.Event()
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self.stats: dict[str, Any] = {
            "runs": 0,
            "entries": 0,
            "ok": 0,
            "failures": 0,
            "provider_errors": 0,
            "last_error": "",
        }

    def run_once(self) -> list[ScrubResult]:
        try:
            entries = self.provider()
            if callable(entries):
                entries = entries()
            entries = list(entries)
        except Exception as exc:
            with self._lock:
                self.stats["provider_errors"] += 1
                self.stats["last_error"] = f"provider: {type(exc).__name__}: {exc}"
            return []
        results: list[ScrubResult] = []
        for item in entries:
            if isinstance(item, tuple) and len(item) == 2:
                payload, key = item
            else:
                payload, key = item, None
            res = self.policy.scrub(payload, key)
            results.append(res)
            with self._lock:
                self.stats["entries"] += 1
                if res.ok:
                    self.stats["ok"] += 1
                else:
                    self.stats["failures"] += 1
                    self.stats["last_error"] = f"{res.error_type}: {res.error}"
            if self.on_result is not None:
                try:
                    self.on_result(res, payload)
                except Exception:
                    pass
        with self._lock:
            self.stats["runs"] += 1
        return results

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.run_once()
            except Exception as exc:
                with self._lock:
                    self.stats["provider_errors"] += 1
                    self.stats["last_error"] = f"loop: {type(exc).__name__}: {exc}"
            self._stop.wait(self.interval_s)

    def start(self) -> "ScrubWorker":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name=self.name, daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=timeout)
        self._thread = None


def _full_arity(kv_quant: int) -> int:
    if kv_quant == 0:
        return 2
    if kv_quant == 1:
        return 4
    return 1


def _normalise_pass_map(value: Any, passes: tuple[int, ...], name: str) -> dict[int, Any]:
    expected = set(passes)
    out: dict[int, Any] = {}
    if isinstance(value, Mapping):
        if set(value.keys()) != expected:
            missing = sorted(expected - set(value.keys()))
            extra = sorted(set(value.keys()) - expected)
            raise LayoutError(f"{name}: pass keys mismatch (missing={missing}, extra={extra})")
        for p in passes:
            out[p] = value[p]
        return out
    if isinstance(value, (list, tuple)) and len(value) == N_PASSES:
        for p in passes:
            out[p] = value[p]
        return out
    raise LayoutError(f"{name}: expected mapping with {len(passes)} passes or length-{N_PASSES} list")


# --------------------------------------------------------------------------- helpers
def _sha256(data: Any) -> bytes:
    return hashlib.sha256(data).digest()


def _align_up(value: int, align: int = ALIGN) -> int:
    return (value + align - 1) // align * align


def _tokens_signature(token_ids: Sequence[int]) -> bytes:
    h = hashlib.sha256()
    # Stream uint32 little-endian without requiring a huge concatenated bytes object.
    buf = bytearray(4 * 1024)
    pos = 0
    for tok in token_ids:
        struct.pack_into("<I", buf, pos, tok)
        pos += 4
        if pos == len(buf):
            h.update(buf)
            pos = 0
    if pos:
        h.update(memoryview(buf)[:pos])
    return h.digest()


def _flags_signature(
    *,
    version: int,
    kv_quant: int,
    n_passes: int,
    ring: int,
    max_seq: int,
    seq_len: int,
    n_tokens: int,
    flags: int,
    meta_payload_sha256: bytes,
) -> bytes:
    h = hashlib.sha256()
    h.update(
        struct.pack(
            "<IIIIIIIII",
            version,
            kv_quant,
            n_passes,
            ring,
            max_seq,
            seq_len,
            n_tokens,
            flags,
            # explicit meta digest length prefix is unnecessary (fixed 32 B), but bind type
            0x4E32524D,
        )
    )
    h.update(meta_payload_sha256)
    return h.digest()


def _validate_int_range(value: Any, *, name: str, lo: int, hi: int) -> int:
    if not _is_int(value):
        raise LayoutError(f"{name}: expected int, got {type(value).__name__}")
    if not lo <= value <= hi:
        raise LayoutError(f"{name}: {value} out of range [{lo}, {hi}]")
    return value


def _validate_snapshot_for_encode(snap: Snapshot) -> tuple[bytes, dict[str, Any], int, bytes]:
    """Return (key_hash, meta_dict, flags, meta_payload)."""
    if len(snap.key_hash) != 32:
        raise LayoutError(f"key_hash: expected 32 bytes, got {len(snap.key_hash)}")
    kv_quant = _validate_int_range(snap.kv_quant, name="kv_quant", lo=0, hi=2**32 - 1)
    ring = _validate_int_range(snap.ring, name="ring", lo=0, hi=2**32 - 1)
    max_seq = _validate_int_range(snap.max_seq, name="max_seq", lo=0, hi=2**32 - 1)
    seq_len = _validate_int_range(snap.seq_len, name="seq_len", lo=0, hi=2**32 - 1)
    if seq_len > max_seq:
        raise LayoutError(f"seq_len ({seq_len}) > max_seq ({max_seq})")
    if len(snap.token_ids) != seq_len:
        raise LayoutError(f"len(token_ids)={len(snap.token_ids)} != seq_len={seq_len}")
    for i, tok in enumerate(snap.token_ids):
        _validate_int_range(tok, name=f"token_ids[{i}]", lo=0, hi=2**32 - 1)
    # metadata must be JSON serialisable, deterministic, finite (no NaN/Inf).
    try:
        # Validate metadata JSON with strict settings; we embed it in meta payload below.
        meta_json = json.dumps(
            snap.metadata,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise LayoutError(f"metadata is not JSON-serialisable: {exc}") from exc

    flags = 0
    if snap.draft_state is not None:
        flags |= FLAG_HAS_DRAFT
    if len(snap.logits) > 0:
        flags |= FLAG_HAS_LOGITS
    if snap.exact_match_ok:
        flags |= FLAG_EXACT_MATCH_OK

    draft_meta: dict[str, Any] | None = None
    if snap.draft_state is not None:
        ds = snap.draft_state
        draft_meta = {
            "ctx_len": ds.ctx_len,
            "last_tap": ds.last_tap,
            "ck_len": [len(b) for b in ds.ck],
            "cv_len": [len(b) for b in ds.cv],
            "mask_len": [len(b) for b in ds.mask],
        }
    meta_obj = {
        "token_ids": snap.token_ids,
        "metadata": snap.metadata,
        "draft": draft_meta,
        "n_slide": min(seq_len, 1024),
        "layout": "N2RMKV1",
    }
    meta_payload = json.dumps(
        meta_obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    # Snapshot.metadata is already validated; meta_obj is derived deterministically.
    return snap.key_hash, meta_obj, flags, meta_payload


def _build_sections(snap: Snapshot, meta_payload: bytes) -> list[tuple[int, int, int, bytes]]:
    """Canonical ordered list of (tag, pass, sub, payload)."""
    sections: list[tuple[int, int, int, bytes]] = [(TAG_META, 0, 0, meta_payload)]
    sections.append((TAG_LOGITS, 0, 0, snap.logits))
    for p in SLIDE_PASSES:
        k, v = snap.slide[p]
        sections.append((TAG_SLIDE_K, p, 0, k))
        sections.append((TAG_SLIDE_V, p, 0, v))
    for p in FULL_PASSES:
        blobs = snap.full[p]
        if snap.kv_quant == 0:
            tags = (TAG_FULL_BF16_K, TAG_FULL_BF16_V)
        elif snap.kv_quant == 1:
            tags = (TAG_Q4_K, TAG_Q4_V, TAG_Q4_KS, TAG_Q4_VS)
        else:
            tags = (TAG_FKV5,)
        for sub, (tag, blob) in enumerate(zip(tags, blobs)):
            sections.append((tag, p, sub, blob))
    for p in range(N_PASSES):
        for j in range(4):
            sections.append((TAG_CONV, p, j, snap.conv[p][j]))
    if snap.draft_state is not None:
        ds = snap.draft_state
        for key_tag, seq in (
            (TAG_DRAFT_CK, ds.ck),
            (TAG_DRAFT_CV, ds.cv),
            (TAG_DRAFT_MASK, ds.mask),
        ):
            for i, blob in enumerate(seq):
                sections.append((key_tag, i, 0, blob))
    return sections


# --------------------------------------------------------------------------- encode
def encode(snapshot: Snapshot) -> bytes:
    """Serialize ``snapshot`` into an N2RMKV1 byte string.

    Raises ``LayoutError`` on invalid snapshot shapes/values.
    """
    if isinstance(snapshot, SnapshotView):
        snapshot = snapshot.as_snapshot()
    if not isinstance(snapshot, Snapshot):
        raise LayoutError("encode() expects a Snapshot instance")
    # Re-normalise through Snapshot.__post_init__ so callers that assigned ndarray/bytes-like
    # objects after construction (or mutated containers) are still validated consistently,
    # and so len(payload) is always a byte length (never numpy element count).
    norm = Snapshot(
        key_hash=snapshot.key_hash,
        kv_quant=snapshot.kv_quant,
        ring=snapshot.ring,
        max_seq=snapshot.max_seq,
        seq_len=snapshot.seq_len,
        token_ids=snapshot.token_ids,
        metadata=snapshot.metadata,
        logits=snapshot.logits,
        slide=snapshot.slide,
        full=snapshot.full,
        conv=snapshot.conv,
        draft_state=snapshot.draft_state,
        exact_match_ok=snapshot.exact_match_ok,
    )
    snapshot = norm
    key_hash, _meta_obj, flags, meta_payload = _validate_snapshot_for_encode(snapshot)
    sections = _build_sections(snapshot, meta_payload)
    n_sections = len(sections)
    if n_sections > 0xFFFFFFFF:
        raise LayoutError("too many sections")

    table_end = HEADER_BYTES + n_sections * SECTION_DESC_BYTES
    payload_cursor = _align_up(table_end, ALIGN)

    descriptors: list[tuple[int, int, int, int, int, int, int]] = []
    payloads: list[bytes] = []
    pads: list[int] = []
    cursor = payload_cursor
    for tag, pass_idx, sub, payload in sections:
        if not (0 <= tag <= 0xFFFFFFFF):
            raise LayoutError(f"tag out of range: {tag}")
        if not (0 <= pass_idx <= 0xFFFF):
            raise LayoutError(f"pass out of range: {pass_idx}")
        if not (0 <= sub <= 0xFF):
            raise LayoutError(f"sub out of range: {sub}")
        aligned = _align_up(cursor, ALIGN)
        pad = aligned - cursor
        offset = aligned
        length = len(payload)
        if offset + length > (1 << 64) - 1:
            raise LayoutError("snapshot too large")
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        descriptors.append((tag, pass_idx, sub, 0, offset, length, crc, 0))
        payloads.append(payload)
        pads.append(pad)
        cursor = offset + length

    footer_offset = cursor
    total_bytes = footer_offset + FOOTER_BYTES
    if total_bytes > (1 << 64) - 1:
        raise LayoutError("snapshot too large")
    if total_bytes > 100 << 30:
        # Safety guard against accidentally trying to materialise absurd snapshots.
        raise LayoutError(f"snapshot too large: {total_bytes} bytes")

    n_tokens = snapshot.seq_len
    tokens_sig = _tokens_signature(snapshot.token_ids)
    flags_sig = _flags_signature(
        version=VERSION,
        kv_quant=snapshot.kv_quant,
        n_passes=N_PASSES,
        ring=snapshot.ring,
        max_seq=snapshot.max_seq,
        seq_len=snapshot.seq_len,
        n_tokens=n_tokens,
        flags=flags,
        meta_payload_sha256=_sha256(meta_payload),
    )

    header = _HEADER_STRUCT.pack(
        MAGIC,
        VERSION,
        HEADER_BYTES,
        flags,
        snapshot.kv_quant,
        N_PASSES,
        snapshot.ring,
        snapshot.max_seq,
        snapshot.seq_len,
        n_tokens,
        n_sections,
        0,  # reserved
        total_bytes,
        key_hash,
        tokens_sig,
        flags_sig,
        b"\x00" * 96,  # reserved2 (must be zero)
    )
    assert len(header) == HEADER_BYTES

    # Single-pass assembly: hash incrementally and join once, avoiding redundant
    # full-size intermediate copies of the payload region.
    pad0 = payload_cursor - table_end
    if pad0 < 0:
        raise LayoutError("internal cursor error")
    hasher = hashlib.sha256()
    parts: list[bytes] = []

    def _add(chunk: bytes) -> None:
        hasher.update(chunk)
        parts.append(chunk)

    _add(header)
    for desc in descriptors:
        _add(_SECTION_STRUCT.pack(*desc))
    if pad0:
        _add(b"\x00" * pad0)
    for payload, pad in zip(payloads, pads):
        if pad:
            _add(b"\x00" * pad)
        _add(payload)
    digest = hasher.digest()
    footer = _FOOTER_STRUCT.pack(digest, total_bytes, MAGIC)
    parts.append(footer)
    result = b"".join(parts)
    assert len(result) == total_bytes
    return result


# --------------------------------------------------------------------------- decode
def _parse_meta(payload: bytes) -> dict[str, Any]:
    def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise LayoutError(f"duplicate key in META JSON: {k!r}")
            out[k] = v
        return out

    payload_bytes = payload if isinstance(payload, bytes) else bytes(payload)
    try:
        obj = json.loads(
            payload_bytes.decode("utf-8"),
            object_pairs_hook=_no_dup_pairs,
            parse_constant=lambda c: (_ for _ in ()).throw(LayoutError(f"invalid JSON constant {c!r}")),
        )
    except LayoutError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LayoutError(f"invalid META JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise LayoutError("META payload must be a JSON object")
    expected_keys = {"token_ids", "metadata", "draft", "n_slide", "layout"}
    if set(obj.keys()) != expected_keys:
        raise LayoutError(
            f"META keys mismatch: missing={sorted(expected_keys - set(obj))}, "
            f"extra={sorted(set(obj) - expected_keys)}"
        )
    if obj.get("layout") != "N2RMKV1":
        raise LayoutError(f"META layout mismatch: {obj.get('layout')!r}")
    return obj


def _validate_meta(
    meta: dict[str, Any], *, seq_len: int, n_tokens: int, has_draft_flag: bool
) -> tuple[list[int], dict[str, Any], DraftState | None]:
    token_ids = meta["token_ids"]
    if not isinstance(token_ids, list):
        raise LayoutError("META.token_ids must be a list")
    if len(token_ids) != n_tokens or len(token_ids) != seq_len:
        raise LayoutError(
            f"META.token_ids length {len(token_ids)} != n_tokens={n_tokens}/seq_len={seq_len}"
        )
    clean_tokens: list[int] = []
    for i, tok in enumerate(token_ids):
        clean_tokens.append(_validate_int_range(tok, name=f"token_ids[{i}]", lo=0, hi=2**32 - 1))
    metadata = meta["metadata"]
    if not isinstance(metadata, dict):
        raise LayoutError("META.metadata must be an object")
    try:
        json.dumps(metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise LayoutError(f"META.metadata not JSON-serialisable: {exc}") from exc

    n_slide = meta["n_slide"]
    try:
        expected_slide = min(seq_len, 1024)
    except Exception as exc:  # pragma: no cover
        raise LayoutError(f"META.n_slide invalid: {exc}") from exc
    if not _is_int(n_slide) or n_slide != expected_slide:
        raise LayoutError(f"META.n_slide={n_slide!r} != min(seq_len,1024)={expected_slide}")

    draft = meta["draft"]
    if draft is None:
        if has_draft_flag:
            raise LayoutError("FLAG_HAS_DRAFT set but META.draft is null")
        return clean_tokens, metadata, None

    if not has_draft_flag:
        raise LayoutError("META.draft present but FLAG_HAS_DRAFT is not set")
    if not isinstance(draft, dict):
        raise LayoutError("META.draft must be an object or null")
    expected_draft_keys = {"ctx_len", "last_tap", "ck_len", "cv_len", "mask_len"}
    if set(draft.keys()) != expected_draft_keys:
        raise LayoutError(
            f"META.draft keys mismatch: missing={sorted(expected_draft_keys - set(draft))}, "
            f"extra={sorted(set(draft) - expected_draft_keys)}"
        )
    ctx_len = draft["ctx_len"]
    last_tap = draft["last_tap"]
    if not _is_int(ctx_len) or not -(1 << 63) <= ctx_len < (1 << 63):
        raise LayoutError("META.draft.ctx_len invalid")
    if not _is_int(last_tap) or not -(1 << 63) <= last_tap < (1 << 63):
        raise LayoutError("META.draft.last_tap invalid")
    lengths: dict[str, list[int]] = {}
    for key in ("ck_len", "cv_len", "mask_len"):
        arr = draft[key]
        if not isinstance(arr, list):
            raise LayoutError(f"META.draft.{key} must be a list")
        clean: list[int] = []
        for i, length in enumerate(arr):
            clean.append(
                _validate_int_range(length, name=f"draft.{key}[{i}]", lo=0, hi=1 << 63)
            )
        lengths[key] = clean
    # DraftState construction happens later after reading buffers; validate scalar ranges here.
    return clean_tokens, metadata, DraftState(
        ck=[b""] * len(lengths["ck_len"]),
        cv=[b""] * len(lengths["cv_len"]),
        mask=[b""] * len(lengths["mask_len"]),
        ctx_len=ctx_len,
        last_tap=last_tap,
    )


def _expected_descriptors(
    *,
    kv_quant: int,
    draft_meta: DraftState | None,
    draft_lengths: dict[str, list[int]] | None,
) -> list[tuple[int, int, int]]:
    out: list[tuple[int, int, int]] = [(TAG_META, 0, 0), (TAG_LOGITS, 0, 0)]
    for p in SLIDE_PASSES:
        out.append((TAG_SLIDE_K, p, 0))
        out.append((TAG_SLIDE_V, p, 0))
    for p in FULL_PASSES:
        if kv_quant == 0:
            tags = (TAG_FULL_BF16_K, TAG_FULL_BF16_V)
        elif kv_quant == 1:
            tags = (TAG_Q4_K, TAG_Q4_V, TAG_Q4_KS, TAG_Q4_VS)
        else:
            tags = (TAG_FKV5,)
        for sub, tag in enumerate(tags):
            out.append((tag, p, sub))
    for p in range(N_PASSES):
        for j in range(4):
            out.append((TAG_CONV, p, j))
    if draft_meta is not None:
        assert draft_lengths is not None
        for key_tag, lens_key in (
            (TAG_DRAFT_CK, "ck_len"),
            (TAG_DRAFT_CV, "cv_len"),
            (TAG_DRAFT_MASK, "mask_len"),
        ):
            for i in range(len(draft_lengths[lens_key])):
                out.append((key_tag, i, 0))
    return out


def _validate_buffer(
    data: bytes | bytearray | memoryview,
    expected_key_hash: bytes | None,
    verify: str,
) -> _Parsed:
    """Parse and validate an N2RMKV1 buffer without materialising payload copies.

    ``verify="full"`` checks the global footer SHA-256 and every section CRC32 (as
    before).  ``verify="fast"`` skips payload hashing/CRC (trusted in-process RAM entry)
    but keeps all header/key/length/bounds/order/signature/META checks.
    """
    if verify not in ("full", "fast"):
        raise LayoutError(f"unknown verify mode: {verify!r}")
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise LayoutError(f"decode() expects bytes-like, got {type(data).__name__}")
    base = data
    mv = memoryview(base)
    if mv.ndim != 1 or mv.format != "B":
        try:
            mv = mv.cast("B")
        except Exception as exc:
            raise LayoutError(f"unsupported buffer view: {exc}") from exc
    n = len(mv)
    if n < HEADER_BYTES + FOOTER_BYTES:
        raise TruncatedError(f"input too short: {n} < {HEADER_BYTES + FOOTER_BYTES}")

    (
        magic,
        version,
        header_bytes,
        flags,
        kv_quant,
        n_passes,
        ring,
        max_seq,
        seq_len,
        n_tokens,
        n_sections,
        reserved,
        total_bytes,
        key_hash,
        tokens_sig,
        flags_sig,
        reserved2,
    ) = _HEADER_STRUCT.unpack_from(mv, 0)

    if magic != MAGIC:
        raise InvalidMagicError(f"bad magic: {magic!r}")
    if version != VERSION:
        raise UnsupportedVersionError(f"unsupported version: {version}")
    if header_bytes != HEADER_BYTES:
        raise LayoutError(f"header_bytes={header_bytes} != {HEADER_BYTES}")
    if reserved != 0 or reserved2 != b"\x00" * 96:
        raise LayoutError("reserved header fields must be zero")
    if flags & ~_ALLOWED_FLAGS:
        raise LayoutError(f"unknown flag bits: 0x{flags & ~_ALLOWED_FLAGS:x}")
    if kv_quant not in (0, 1, 2, 3):
        raise LayoutError(f"unsupported kv_quant={kv_quant}")
    if n_passes != N_PASSES:
        raise LayoutError(f"n_passes={n_passes} != {N_PASSES}")
    if seq_len > max_seq:
        raise LayoutError(f"seq_len ({seq_len}) > max_seq ({max_seq})")
    if n_tokens != seq_len:
        raise LayoutError(f"n_tokens={n_tokens} != seq_len={seq_len}")

    if total_bytes > n:
        raise TruncatedError(f"buffer shorter than total_bytes: {n} < {total_bytes}")
    if total_bytes < n:
        raise ExtraDataError(f"buffer has extra bytes: {n} > total_bytes={total_bytes}")
    if total_bytes < HEADER_BYTES + FOOTER_BYTES:
        raise LayoutError(f"total_bytes too small: {total_bytes}")
    if n_sections > 100_000:
        raise LayoutError(f"unreasonable n_sections: {n_sections}")

    footer_offset = n - FOOTER_BYTES
    footer_sha, footer_total, footer_magic = _FOOTER_STRUCT.unpack_from(mv, footer_offset)
    if footer_magic != MAGIC:
        raise InvalidMagicError(f"bad footer magic: {footer_magic!r}")
    if footer_total != total_bytes:
        raise LayoutError(f"footer total_bytes={footer_total} != header total_bytes={total_bytes}")
    if verify == "full":
        if not hmac.compare_digest(footer_sha, hashlib.sha256(mv[:footer_offset]).digest()):
            raise ChecksumError("global SHA-256 mismatch")

    if len(key_hash) != 32:  # structural; always 32 with fixed struct
        raise LayoutError("key_hash length invalid")
    if expected_key_hash is not None:
        if not isinstance(expected_key_hash, (bytes, bytearray, memoryview)):
            raise KeyMismatchError("expected_key_hash must be bytes")
        expected = bytes(expected_key_hash)
        if len(expected) != 32:
            raise KeyMismatchError(f"expected_key_hash must be 32 bytes, got {len(expected)}")
        if not hmac.compare_digest(key_hash, expected):
            raise KeyMismatchError("key hash mismatch")

    table_end = HEADER_BYTES + n_sections * SECTION_DESC_BYTES
    if table_end > footer_offset:
        raise BoundsError(f"section table ends at {table_end} > footer at {footer_offset}")

    descriptors: list[tuple[int, int, int, int, int, int, int]] = []
    for i in range(n_sections):
        off = HEADER_BYTES + i * SECTION_DESC_BYTES
        tag, pass_idx, sub, sec_reserved, sec_off, sec_len, crc, sec_flags = _SECTION_STRUCT.unpack_from(
            mv, off
        )
        pad_bytes = bytes(mv[off + 32 : off + SECTION_DESC_BYTES])
        if tag not in _KNOWN_TAGS:
            raise LayoutError(f"section[{i}]: unknown tag {tag}")
        if sec_reserved != 0 or sec_flags != 0 or pad_bytes != b"\x00" * 8:
            raise LayoutError(f"section[{i}]: reserved fields must be zero")
        if sec_off % ALIGN != 0:
            raise LayoutError(f"section[{i}]: offset {sec_off} not {ALIGN}-byte aligned")
        descriptors.append((tag, pass_idx, sub, sec_off, sec_len, crc, sec_flags))

    cursor = _align_up(table_end, ALIGN)
    spans: list[tuple[int, int]] = []
    for i, (tag, pass_idx, sub, sec_off, sec_len, crc, _flags) in enumerate(descriptors):
        if sec_off != cursor:
            raise BoundsError(
                f"section[{i}]: offset {sec_off} != expected cursor {cursor} "
                "(non-canonical/overlapping/out-of-order payload)"
            )
        if sec_off < table_end:
            raise BoundsError(f"section[{i}]: offset {sec_off} overlaps section table")
        if sec_len > footer_offset - sec_off:
            raise BoundsError(
                f"section[{i}]: length {sec_len} at offset {sec_off} exceeds footer {footer_offset}"
            )
        if verify == "full":
            crc_calc = zlib.crc32(mv[sec_off : sec_off + sec_len]) & 0xFFFFFFFF
            if crc != crc_calc:
                raise SectionChecksumError(
                    f"section[{i}] (tag={tag}, pass={pass_idx}, sub={sub}): CRC mismatch"
                )
        spans.append((sec_off, sec_len))
        cursor = sec_off + sec_len
        if i + 1 < len(descriptors):
            next_aligned = _align_up(cursor, ALIGN)
            if next_aligned > footer_offset:
                raise BoundsError(f"alignment of section[{i + 1}] exceeds footer")
            if any(mv[cursor:next_aligned]):
                raise LayoutError(f"non-zero alignment padding after section[{i}]")
            cursor = next_aligned
    if cursor != footer_offset:
        raise BoundsError(f"payload region ends at {cursor} != footer offset {footer_offset}")

    if not descriptors or descriptors[0][0] != TAG_META:
        raise LayoutError("first section must be META")

    moff, mlen = spans[0]
    meta_payload_mv = mv[moff : moff + mlen]
    meta = _parse_meta(meta_payload_mv)
    if not hmac.compare_digest(tokens_sig, _tokens_signature(meta["token_ids"])):
        raise ChecksumError("tokens_sig mismatch")
    flags_sig_calc = _flags_signature(
        version=version,
        kv_quant=kv_quant,
        n_passes=n_passes,
        ring=ring,
        max_seq=max_seq,
        seq_len=seq_len,
        n_tokens=n_tokens,
        flags=flags,
        meta_payload_sha256=hashlib.sha256(meta_payload_mv).digest(),
    )
    if not hmac.compare_digest(flags_sig, flags_sig_calc):
        raise ChecksumError("flags_sig mismatch")

    has_draft_flag = bool(flags & FLAG_HAS_DRAFT)
    token_ids, metadata, draft_placeholder = _validate_meta(
        meta, seq_len=seq_len, n_tokens=n_tokens, has_draft_flag=has_draft_flag
    )
    draft_lengths: dict[str, list[int]] | None = None
    if draft_placeholder is not None:
        draft = meta["draft"]
        draft_lengths = {
            "ck_len": draft["ck_len"],
            "cv_len": draft["cv_len"],
            "mask_len": draft["mask_len"],
        }
    expected = _expected_descriptors(
        kv_quant=kv_quant, draft_meta=draft_placeholder, draft_lengths=draft_lengths
    )
    if len(descriptors) != len(expected):
        raise LayoutError(f"n_sections={len(descriptors)} != expected {len(expected)}")
    for i, ((tag, pass_idx, sub, *_rest), exp) in enumerate(zip(descriptors, expected)):
        if (tag, pass_idx, sub) != exp:
            raise LayoutError(
                f"section[{i}] layout mismatch: got (tag={tag}, pass={pass_idx}, sub={sub}), "
                f"expected {exp}"
            )
    if bool(flags & FLAG_HAS_LOGITS) != (spans[1][1] > 0):
        raise LayoutError("FLAG_HAS_LOGITS inconsistent with logits section length")
    return _Parsed(
        base=base,
        mv=mv,
        flags=flags,
        kv_quant=kv_quant,
        ring=ring,
        max_seq=max_seq,
        seq_len=seq_len,
        n_tokens=n_tokens,
        n_sections=n_sections,
        total_bytes=total_bytes,
        key_hash=key_hash,
        meta=meta,
        token_ids=token_ids,
        metadata=metadata,
        draft_placeholder=draft_placeholder,
        draft_lengths=draft_lengths,
        spans=spans,
    )


def _build_snapshot(parsed: _Parsed, *, zero_copy: bool) -> Snapshot | SnapshotView:
    spans = parsed.spans
    mv = parsed.mv
    idx = 0

    def take():
        nonlocal idx
        off, ln = spans[idx]
        idx += 1
        if zero_copy:
            return mv[off : off + ln]
        return bytes(mv[off : off + ln])

    _ = take()  # META
    logits = take()
    slide: dict[int, Any] = {}
    for p in SLIDE_PASSES:
        k = take()
        v = take()
        slide[p] = (k, v)
    full: dict[int, Any] = {}
    for p in FULL_PASSES:
        arity = _full_arity(parsed.kv_quant)
        full[p] = tuple(take() for _ in range(arity))
    conv: list[list[Any]] = []
    for _p in range(N_PASSES):
        conv.append([take() for _j in range(4)])
    draft_state: Any = None
    if parsed.draft_placeholder is not None:
        assert parsed.draft_lengths is not None
        ck = []
        for expected_len in parsed.draft_lengths["ck_len"]:
            blob = take()
            if len(blob) != expected_len:
                raise LayoutError(f"draft ck buffer length {len(blob)} != meta {expected_len}")
            ck.append(blob)
        cv = []
        for expected_len in parsed.draft_lengths["cv_len"]:
            blob = take()
            if len(blob) != expected_len:
                raise LayoutError(f"draft cv buffer length {len(blob)} != meta {expected_len}")
            cv.append(blob)
        mask = []
        for expected_len in parsed.draft_lengths["mask_len"]:
            blob = take()
            if len(blob) != expected_len:
                raise LayoutError(f"draft mask buffer length {len(blob)} != meta {expected_len}")
            mask.append(blob)
        if zero_copy:
            draft_state = DraftStateView(
                ck=ck,
                cv=cv,
                mask=mask,
                ctx_len=parsed.draft_placeholder.ctx_len,
                last_tap=parsed.draft_placeholder.last_tap,
            )
        else:
            draft_state = DraftState(
                ck=ck,
                cv=cv,
                mask=mask,
                ctx_len=parsed.draft_placeholder.ctx_len,
                last_tap=parsed.draft_placeholder.last_tap,
            )
    assert idx == len(spans)
    if zero_copy:
        return SnapshotView(
            key_hash=parsed.key_hash,
            kv_quant=parsed.kv_quant,
            ring=parsed.ring,
            max_seq=parsed.max_seq,
            seq_len=parsed.seq_len,
            token_ids=parsed.token_ids,
            metadata=parsed.metadata,
            logits=logits,
            slide=slide,
            full=full,
            conv=conv,
            draft_state=draft_state,
            exact_match_ok=bool(parsed.flags & FLAG_EXACT_MATCH_OK),
        )
    return Snapshot(
        key_hash=parsed.key_hash,
        kv_quant=parsed.kv_quant,
        ring=parsed.ring,
        max_seq=parsed.max_seq,
        seq_len=parsed.seq_len,
        token_ids=parsed.token_ids,
        metadata=parsed.metadata,
        logits=logits,
        slide=slide,
        full=full,
        conv=conv,
        draft_state=draft_state,
        exact_match_ok=bool(parsed.flags & FLAG_EXACT_MATCH_OK),
    )


def decode(
    data: bytes | bytearray | memoryview,
    expected_key_hash: bytes | None = None,
    *,
    verify: str = "full",
    zero_copy: bool = False,
) -> Snapshot | SnapshotView:
    """Validate and deserialize an N2RMKV1 buffer.

    Parameters
    ----------
    verify: "full" (default; global SHA-256 + every section CRC32) or "fast"
        (trusted in-process RAM snapshot: header/key/lengths/bounds/order/signatures
        and META are verified, payload SHA-256/CRC32 are skipped).
    zero_copy: if True, return a ``SnapshotView`` whose section buffers are
        ``memoryview`` slices into ``data`` (no payload copies).  If False, return an
        owning ``bytes``-backed ``Snapshot`` (bytes-compatible with phase2/phase3).
    """
    parsed = _validate_buffer(data, expected_key_hash, verify)
    return _build_snapshot(parsed, zero_copy=zero_copy)


def decode_full(
    data: bytes | bytearray | memoryview,
    expected_key_hash: bytes | None = None,
    *,
    zero_copy: bool = False,
) -> Snapshot | SnapshotView:
    """Decode with full SHA-256 + CRC32 validation (mode a)."""
    return decode(data, expected_key_hash, verify="full", zero_copy=zero_copy)


def decode_fast(
    data: bytes | bytearray | memoryview,
    expected_key_hash: bytes | None = None,
    *,
    zero_copy: bool = False,
) -> Snapshot | SnapshotView:
    """Decode trusted RAM snapshot with header/key/bounds checks only (mode b)."""
    return decode(data, expected_key_hash, verify="fast", zero_copy=zero_copy)


def decode_zero_copy(
    data: bytes | bytearray | memoryview,
    expected_key_hash: bytes | None = None,
    *,
    verify: str = "fast",
) -> SnapshotView:
    """Decode into zero-copy memoryview sections (mode c)."""
    return decode(data, expected_key_hash, verify=verify, zero_copy=True)  # type: ignore[return-value]


def validate(
    data: bytes | bytearray | memoryview,
    expected_key_hash: bytes | None = None,
    *,
    verify: str = "full",
) -> ValidationResult:
    """Run N2RMKV1 validation without copying section payloads.

    ``verify="full"`` hashes the file (SHA-256) and every section (CRC32);
    ``verify="fast"`` checks header/key/lengths/bounds/order/signatures/META only.
    Raises the same ``N2RMKV1Error`` hierarchy as :func:`decode`.
    """
    parsed = _validate_buffer(data, expected_key_hash, verify)
    return ValidationResult(
        total_bytes=parsed.total_bytes,
        kv_quant=parsed.kv_quant,
        ring=parsed.ring,
        max_seq=parsed.max_seq,
        seq_len=parsed.seq_len,
        n_tokens=parsed.n_tokens,
        n_sections=parsed.n_sections,
        flags=parsed.flags,
        verified=verify,
        key_hash=parsed.key_hash,
        token_ids=list(parsed.token_ids),
        metadata=dict(parsed.metadata),
        has_draft=parsed.draft_placeholder is not None,
        draft_lengths=parsed.draft_lengths,
        section_offsets=tuple(parsed.spans),
    )


# --------------------------------------------------------------------------- files
def write_n2rmkv1(path: str | Path, snapshot: Snapshot) -> int:
    """Encode and atomically write ``snapshot`` to ``path``. Returns bytes written."""
    blob = encode(snapshot)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + f".tmp.{id(snapshot):x}")
    try:
        tmp.write_bytes(blob)
        tmp.replace(target)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
    return len(blob)


def read_n2rmkv1(
    path: str | Path, expected_key_hash: bytes | None = None
) -> Snapshot:
    """Read and strictly validate an N2RMKV1 file."""
    data = Path(path).read_bytes()
    return decode(data, expected_key_hash=expected_key_hash)
