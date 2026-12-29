"""N2RMKV1: portable, sectioned, bit-exact representation of `_PrefixSnap`.

Phase-2 prototype, derived from the local reverse engineering in
`agent2_batch_kv_layout_re.md` and the geometry recorded in agent1/agent3
reports.  This module is pure Python (stdlib only); it never loads
`libneutrino2_gpu.so` and never calls CUDA/ctypes.  All buffer access goes
through small, duck-typed mock protocols so the same code can later be wired
to real device buffers with `n2rt_memcpy_d2h_async` / `h2d_async`.

Geometry (Neutrino-2, Fermion-KV):
  * N_PASSES = 48; global/full passes are p % 6 == 5:
    [5, 11, 17, 23, 29, 35, 41, 47] (8 passes).
  * slide passes are the other 40.
  * logits: V_SIZE * 4 = 200058 * 4 = 800232 bytes (f32).
  * slide section (one K or one V array, per pass): min(seq_len, 1024) * 2048
    bytes.  The 1024-token clamp is the one hardcoded in `_PrefixSnap`, not
    `views.ring`.
  * full, kv_quant == 0 (bf16/fp16): K and V each seq_len * 2048.
  * full, kv_quant == 1 (4-bit): kq/vq each seq_len * 512, ks/vs each
    seq_len * 16 (8 heads * 64 B + 8 heads * 2 B fp16 scale).
  * full, kv_quant >= 2 (FKV5): opaque native snapshot blob per pass; size is
    supplied by the mock/FKV5 provider (`snapshot_nbytes_mock(seq_len)`).
  * conv, all 48 passes: four buffers per pass of sizes
    (0x3000, 0x3000, 0x6c00, 0x6c00) = 3 * (1024, 1024, 2304, 2304) f32.
  * draft_state: dict with buffer sequences `ck`, `cv`, `mask` plus scalar
    metadata such as `ctx_len`, `last_tap` (preserved verbatim).

N2RMKV1 container (little-endian):
  Header (256 bytes, padded):
    magic[8]="N2RMKV1\\0", version, header_bytes, flags, kv_quant, n_passes,
    ring, max_seq, seq_len, pos, n_tokens, n_sections, slot, reserved,
    draft_bytes(u64), total_bytes(u64), key[32], model_sig[32], layout_sig[32]
  SectionDesc[n_sections] (64 bytes each):
    tag(u32), pass_idx(u16), sub(u8), flags(u8), offset(u64), length(u64),
    crc32(u32), reserved(4), sha256[32]
  Payload (section offsets aligned to 8; first section aligned to 256)
  META section (JSON): token_ids and all scalar/pos/slot/key/draft metadata.
  Footer (48 bytes): sha256(all bytes before footer)[32], total_bytes(u64),
    footer_magic[8]="N2RMKV1F".

Mock buffer protocol:
  A mock buffer may be bytes/bytearray/memoryview, or an object exposing:
    `.nbytes` (int), `.read_span(offset, length) -> bytes`,
    `.write_span(offset, data)`  (or `.read()/`.write()` / mutable bytearray).
  For kv_quant >= 2 a full-pass entry must expose
    `.snapshot_mock(seq_len) -> bytes` and `.restore_mock(data, seq_len)`,
    and either `.snapshot_nbytes_mock(seq_len)` or a sized buffer.
  Mock views expose `.kv_quant`, `.ring`, `.max_seq`, `.slot`, `.full[48]`,
  `.slide[48]`, `.conv[48][4]`, optional `.logits`, optional `.draft_state`.
  Slide entries are `(Kbuf, Vbuf, cap)`; K/V buffers are physical rings of
  `ring * 2048` bytes (logical token j at ring index j % ring).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import struct
import zlib
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

# ---------------------------------------------------------------------------
# Geometry constants (verified against libneutrino2_gpu.so / _cuda_rt.so)
# ---------------------------------------------------------------------------

N_PASSES = 48
N_LAYERS = 24
H_DIM = 2304
KV_DIM = 1024
V_SIZE = 200058
HKV = 8
HD = 128

LOGITS_BYTES = V_SIZE * 4  # 800232
SLIDE_TOKEN_BYTES = 2048  # per K or V array, per token
SLIDE_WINDOW = 1024
CONV_SIZES = (0x3000, 0x3000, 0x6C00, 0x6C00)  # 12288, 12288, 27648, 27648
CONV_BYTES_PER_PASS = sum(CONV_SIZES)  # 79872
CONV_BYTES_TOTAL = N_PASSES * CONV_BYTES_PER_PASS  # 3833856
FULL_PASSES = tuple(p for p in range(N_PASSES) if p % 6 == 5)
SLIDE_PASSES = tuple(p for p in range(N_PASSES) if p % 6 != 5)
assert len(FULL_PASSES) == 8 and len(SLIDE_PASSES) == 40

Q4_KV_BYTES = 512  # 8 heads * 64 packed nibbles
Q4_SCALE_BYTES = 16  # 8 heads * 2 bytes fp16 scale
Q4_PER_TOKEN_TOTAL = 2 * Q4_KV_BYTES + 2 * Q4_SCALE_BYTES  # 1056

# ---------------------------------------------------------------------------
# Container constants
# ---------------------------------------------------------------------------

MAGIC = b"N2RMKV1\x00"
FOOTER_MAGIC = b"N2RMKV1F"
VERSION = 1
HEADER_BYTES = 256
SECTION_DESC_BYTES = 64
FOOTER_BYTES = 48
SECTION_ALIGN = 8

# Header field order: 13 x u32, 2 x u64, 3 x 32s = 172 bytes, padded to 256.
_HEADER_FMT = "<8s" + "I" * 13 + "QQ" + "32s" * 3
_HEADER_STRUCT = struct.Struct(_HEADER_FMT)
assert _HEADER_STRUCT.size == 172
_SECTION_STRUCT = struct.Struct("<IHBBQQI4s32s")
assert _SECTION_STRUCT.size == SECTION_DESC_BYTES
_FOOTER_STRUCT = struct.Struct("<32sQ8s")
assert _FOOTER_STRUCT.size == FOOTER_BYTES

# Section tags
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
TAG_CONV = 20
TAG_DRAFT_CK = 30
TAG_DRAFT_CV = 31
TAG_DRAFT_MASK = 32
TAG_DRAFT_META = 33
TAG_META = 40

TAG_NAMES = {
    TAG_LOGITS: "logits",
    TAG_SLIDE_K: "slide_k",
    TAG_SLIDE_V: "slide_v",
    TAG_FULL_BF16_K: "full_bf16_k",
    TAG_FULL_BF16_V: "full_bf16_v",
    TAG_Q4_K: "q4_k",
    TAG_Q4_V: "q4_v",
    TAG_Q4_KS: "q4_ks",
    TAG_Q4_VS: "q4_vs",
    TAG_FKV5: "fkv5",
    TAG_CONV: "conv",
    TAG_DRAFT_CK: "draft_ck",
    TAG_DRAFT_CV: "draft_cv",
    TAG_DRAFT_MASK: "draft_mask",
    TAG_DRAFT_META: "draft_meta",
    TAG_META: "meta",
}

FLAG_HAS_DRAFT = 1 << 0
FLAG_HAS_LOGITS = 1 << 1
FLAG_FKV5 = 1 << 2


# ---------------------------------------------------------------------------
# Errors / result types
# ---------------------------------------------------------------------------

class SnapshotError(ValueError):
    """Validation/parse error for N2RMKV1."""

    def __init__(self, reason: str, message: str = ""):
        self.reason = reason
        super().__init__(f"{reason}: {message}" if message else reason)


@dataclasses.dataclass
class SectionSpec:
    tag: int
    pass_idx: int
    sub: int
    flags: int
    offset: int
    length: int
    crc32: int = 0
    sha256: bytes = b"\x00" * 32

    @property
    def name(self) -> str:
        return TAG_NAMES.get(self.tag, f"tag{self.tag}")


@dataclasses.dataclass
class SectionDesc:
    tag: int
    pass_idx: int
    sub: int
    flags: int
    offset: int
    length: int
    crc32: int
    sha256: bytes

    @property
    def name(self) -> str:
        return TAG_NAMES.get(self.tag, f"tag{self.tag}")


@dataclasses.dataclass
class SnapshotHeader:
    version: int
    header_bytes: int
    flags: int
    kv_quant: int
    n_passes: int
    ring: int
    max_seq: int
    seq_len: int
    pos: int
    n_tokens: int
    n_sections: int
    slot: int
    reserved: int
    draft_bytes: int
    total_bytes: int
    key: bytes
    model_sig: bytes
    layout_sig: bytes

    @property
    def key_hex(self) -> str:
        return self.key.hex()


@dataclasses.dataclass
class SnapshotPlan:
    header: SnapshotHeader
    sections: List[SectionSpec]
    payload_bytes: int          # raw section bytes, excluding container overhead
    prefix_snap_nbytes: int     # == _PrefixSnap.nbytes() geometry (payload without META section)
    meta: Dict[str, Any]
    meta_json: bytes
    total_bytes: int

    @property
    def meta_bytes(self) -> int:
        return len(self.meta_json)


@dataclasses.dataclass
class ParsedSnapshot:
    header: SnapshotHeader
    sections: List[SectionDesc]
    meta: Dict[str, Any]
    blob: bytes                 # full container (kept for payload access)
    payload_start: int
    footer_offset: int
    by_tag_pass: Dict[Tuple[int, int], SectionDesc]

    def section_data(self, desc: SectionDesc) -> bytes:
        return self.blob[desc.offset:desc.offset + desc.length]

    def get_section(self, tag: int, pass_idx: int = 0xFFFF, sub: int = 0) -> Optional[SectionDesc]:
        for d in self.sections:
            if d.tag == tag and d.pass_idx == pass_idx and d.sub == sub:
                return d
        return None


@dataclasses.dataclass
class RestoreResult:
    ok: bool
    reason: str = ""
    error: str = ""
    restored_sections: int = 0
    bytes_written: int = 0
    key: bytes = b""
    pos: int = 0
    slot: int = 0
    logits: Optional[bytes] = None
    draft_restored: bool = False


# ---------------------------------------------------------------------------
# Size / geometry formulas
# ---------------------------------------------------------------------------

def token_key(token_ids: Sequence[int]) -> bytes:
    """Same key as NativePrefixCache: sha256(array('I', tokens).tobytes())."""
    arr = struct.pack(f"<{len(token_ids)}I", *(int(t) & 0xFFFFFFFF for t in token_ids))
    return hashlib.sha256(arr).digest()


def slides_tokens(seq_len: int) -> int:
    return min(int(seq_len), SLIDE_WINDOW)


def fkv5_sizes_from_views(views: Any, seq_len: int) -> List[int]:
    """Length of the FKV5 snapshot blob for each of the 8 full passes."""
    sizes: List[int] = []
    for p in FULL_PASSES:
        obj = views.full[p]
        n: Optional[int] = None
        if hasattr(views, "fkv5_snapshot_nbytes"):
            n = int(views.fkv5_snapshot_nbytes(p, seq_len))
        elif obj is not None and hasattr(obj, "snapshot_nbytes_mock"):
            n = int(obj.snapshot_nbytes_mock(seq_len))
        elif obj is not None and hasattr(obj, "snapshot_nbytes"):
            n = int(obj.snapshot_nbytes(seq_len))
        elif obj is not None and hasattr(obj, "snapshot_size"):
            n = int(obj.snapshot_size(seq_len))
        if n is None or n < 0:
            raise ValueError(f"cannot determine FKV5 snapshot size for pass {p}")
        sizes.append(n)
    return sizes


def full_section_bytes(seq_len: int, kv_quant: int, fkv5_sizes: Optional[Sequence[int]] = None) -> int:
    q = int(kv_quant)
    if q == 0:
        return 8 * 2 * seq_len * SLIDE_TOKEN_BYTES
    if q == 1:
        return 8 * seq_len * Q4_PER_TOKEN_TOTAL
    if q in (2, 3):
        if fkv5_sizes is None or len(fkv5_sizes) != len(FULL_PASSES):
            raise ValueError("fkv5_sizes (8 values) are required for kv_quant>=2")
        return sum(int(x) for x in fkv5_sizes)
    raise ValueError(f"unsupported kv_quant {kv_quant}")


def prefix_snap_nbytes(
    seq_len: int,
    kv_quant: int,
    fkv5_sizes: Optional[Sequence[int]] = None,
    draft_bytes: int = 0,
) -> int:
    """Exact `_PrefixSnap.nbytes()` formula from agent2 report section 3.2.

    Includes LOGITS + SLIDE + FULL + CONV + DRAFT; excludes N2RMKV1 container
    header/table/footer and the JSON META section.
    """
    s = int(seq_len)
    if s < 0:
        raise ValueError("seq_len must be >= 0")
    if int(kv_quant) not in (0, 1, 2, 3):
        raise ValueError(f"unsupported kv_quant {kv_quant}")
    slide = len(SLIDE_PASSES) * 2 * slides_tokens(s) * SLIDE_TOKEN_BYTES
    full = full_section_bytes(s, kv_quant, fkv5_sizes)
    return LOGITS_BYTES + slide + full + CONV_BYTES_TOTAL + int(draft_bytes)


def expected_section_count(kv_quant: int, has_draft: bool = False, draft_buffers: int = 0, has_draft_meta: bool = False) -> int:
    q = int(kv_quant)
    if q not in (0, 1, 2, 3):
        raise ValueError(f"unsupported kv_quant {kv_quant}")
    slide = len(SLIDE_PASSES) * 2  # K and V
    full = len(FULL_PASSES) * (2 if q == 0 else 4 if q == 1 else 1)
    conv = N_PASSES * 4
    meta = 1
    draft = 0
    if has_draft:
        draft = int(draft_buffers) + (1 if has_draft_meta else 0)
    return 1 + slide + full + conv + draft + meta


# ---------------------------------------------------------------------------
# Mock buffer helpers
# ---------------------------------------------------------------------------

def _align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def _buf_nbytes(buf: Any) -> int:
    if buf is None:
        raise TypeError("buffer is None")
    if hasattr(buf, "nbytes"):
        return int(buf.nbytes)
    if isinstance(buf, (bytes, bytearray, memoryview)):
        return len(buf)
    if hasattr(buf, "data"):
        return len(buf.data)
    if hasattr(buf, "__len__"):
        return len(buf)
    raise TypeError(f"cannot determine nbytes of {type(buf)!r}")


def _read_span(buf: Any, offset: int, length: int) -> bytes:
    if length == 0:
        return b""
    if hasattr(buf, "read_span"):
        out = buf.read_span(offset, length)
        out = bytes(out)
        if len(out) != length:
            raise ValueError(f"short read: wanted {length}, got {len(out)}")
        return out
    if isinstance(buf, (bytes, bytearray, memoryview)):
        b = bytes(buf)
        if offset < 0 or offset + length > len(b):
            raise ValueError("span out of range")
        return b[offset:offset + length]
    if hasattr(buf, "data"):
        b = bytes(buf.data)
        if offset < 0 or offset + length > len(b):
            raise ValueError("span out of range")
        return b[offset:offset + length]
    if hasattr(buf, "read"):
        # only sequential whole-buffer read is supported
        if offset != 0 or length != _buf_nbytes(buf):
            raise TypeError("buffer .read() only supports whole-buffer reads")
        out = buf.read()
        return bytes(out)
    raise TypeError(f"cannot read from {type(buf)!r}")


def _write_span(buf: Any, offset: int, data: bytes) -> None:
    if not data:
        return
    if hasattr(buf, "write_span"):
        buf.write_span(offset, data)
        return
    if isinstance(buf, bytearray):
        if offset < 0 or offset + len(data) > len(buf):
            raise ValueError("span out of range")
        buf[offset:offset + len(data)] = data
        return
    if isinstance(buf, memoryview):
        if not buf.readonly:
            buf[offset:offset + len(data)] = data
            return
    if hasattr(buf, "data") and isinstance(buf.data, bytearray):
        if offset < 0 or offset + len(data) > len(buf.data):
            raise ValueError("span out of range")
        buf.data[offset:offset + len(data)] = data
        return
    if hasattr(buf, "write") and offset == 0 and len(data) == _buf_nbytes(buf):
        buf.write(data)
        return
    raise TypeError(f"cannot write to {type(buf)!r}")


def _ring_chunks(ring: int, token_bytes: int, start: int, n: int) -> List[Tuple[int, int]]:
    """Return [(ring_token_index, token_count)] contiguous chunks."""
    if n <= 0:
        return []
    if ring <= 0:
        raise ValueError("ring must be > 0")
    out: List[Tuple[int, int]] = []
    done = 0
    while done < n:
        pos = (start + done) % ring
        take = min(ring - pos, n - done)
        out.append((pos, take))
        done += take
    return out


def _read_ring_logical(buf: Any, ring: int, token_bytes: int, start: int, n: int) -> bytes:
    parts = []
    for pos, take in _ring_chunks(ring, token_bytes, start, n):
        parts.append(_read_span(buf, pos * token_bytes, take * token_bytes))
    return b"".join(parts)


def _write_ring_logical(buf: Any, ring: int, token_bytes: int, start: int, data: bytes) -> None:
    if len(data) % token_bytes:
        raise ValueError("ring data must be a multiple of token_bytes")
    n = len(data) // token_bytes
    off = 0
    for pos, take in _ring_chunks(ring, token_bytes, start, n):
        chunk = data[off:off + take * token_bytes]
        _write_span(buf, pos * token_bytes, chunk)
        off += take * token_bytes
    assert off == len(data)


def _full_kv_buffers(entry: Any) -> Tuple[Any, Any]:
    if isinstance(entry, (tuple, list)) and len(entry) >= 2:
        return entry[0], entry[1]
    if hasattr(entry, "K") and hasattr(entry, "V"):
        return entry.K, entry.V
    if hasattr(entry, "k") and hasattr(entry, "v"):
        return entry.k, entry.v
    raise TypeError("full bf16 entry must be (K,V,cap) or expose K/V (k/v)")


def _slide_kv_buffers(entry: Any) -> Tuple[Any, Any]:
    if isinstance(entry, (tuple, list)) and len(entry) >= 2:
        return entry[0], entry[1]
    if hasattr(entry, "K") and hasattr(entry, "V"):
        return entry.K, entry.V
    if hasattr(entry, "k") and hasattr(entry, "v"):
        return entry.k, entry.v
    raise TypeError("slide entry must be (K,V,cap) or expose K/V (k/v)")


def _get_logits_buffer(views: Any, logits_f32: Any) -> Any:
    if logits_f32 is None:
        logits_f32 = getattr(views, "logits", None)
    if logits_f32 is None:
        raise ValueError("logits_f32 is required (or views.logits must exist)")
    return logits_f32


def _draft_layout(draft_state: Optional[Dict[str, Any]]) -> Tuple[List[Tuple[str, int, int]], Dict[str, Any]]:
    """Return list of (key, index, nbytes) and scalar metadata dict."""
    if draft_state is None:
        return [], {}
    if not isinstance(draft_state, dict):
        raise TypeError("draft_state must be a dict")
    layout: List[Tuple[str, int, int]] = []
    scalars: Dict[str, Any] = {}
    for k in ("ck", "cv", "mask"):
        if k not in draft_state:
            continue
        seq = draft_state[k]
        if not isinstance(seq, (list, tuple)):
            raise TypeError(f"draft_state[{k!r}] must be a list/tuple of buffers")
        for i, buf in enumerate(seq):
            layout.append((k, i, _buf_nbytes(buf)))
    for k, v in draft_state.items():
        if k in ("ck", "cv", "mask"):
            continue
        # scalar metadata (int/float/str/bool/None or JSON-compatible small containers)
        json.dumps(v)
        scalars[k] = v
    return layout, scalars


DRAFT_TAGS = {"ck": TAG_DRAFT_CK, "cv": TAG_DRAFT_CV, "mask": TAG_DRAFT_MASK}
DRAFT_KEYS = {v: k for k, v in DRAFT_TAGS.items()}


# ---------------------------------------------------------------------------
# Layout planning / capture
# ---------------------------------------------------------------------------

def _compute_layout(
    views: Any,
    seq_len: int,
    token_ids: Sequence[int],
    *,
    logits_nbytes: int = LOGITS_BYTES,
    draft_state: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    model_sig: Optional[bytes] = None,
    layout_sig: Optional[bytes] = None,
    key: Optional[bytes] = None,
    fkv5_sizes: Optional[Sequence[int]] = None,
) -> Tuple[SnapshotHeader, List[SectionSpec], Dict[str, Any], bytes, int, int]:
    """Build header/section offsets and META JSON without touching buffers.

    Returns (header, sections_without_checksums, meta, meta_bytes, payload_bytes,
             prefix_snap_nbytes).
    """
    s = int(seq_len)
    if s < 0:
        raise ValueError("seq_len must be >= 0")
    if len(token_ids) != s:
        raise ValueError(f"len(token_ids)={len(token_ids)} != seq_len={s}")
    toks = [int(t) for t in token_ids]
    kv_quant = int(getattr(views, "kv_quant"))
    ring = int(getattr(views, "ring"))
    max_seq = int(getattr(views, "max_seq", max(s, 1)))
    slot = int(getattr(views, "slot", 0))
    if kv_quant not in (0, 1, 2, 3):
        raise ValueError(f"unsupported kv_quant {kv_quant}")
    if ring <= 0:
        raise ValueError("views.ring must be > 0")
    md = dict(metadata or {})
    # Keep user metadata verbatim (adapters such as Phase2ViewsCodec round-trip
    # views.metadata byte-for-byte); pos/slot live in top-level META/header.
    pos = int(md.get("pos", s))
    if pos < 0 or pos > max_seq:
        raise ValueError(f"pos {pos} outside [0,{max_seq}]")
    slot_meta = int(md.get("slot", slot))

    key_b = bytes(key) if key is not None else token_key(toks)
    if len(key_b) != 32:
        raise ValueError("key must be 32 bytes")
    if model_sig is None:
        ms = getattr(views, "model_sig", None)
        if ms is None:
            ms = hashlib.sha256(b"mock-model-v1").digest()
        model_sig = bytes(ms)
    if len(model_sig) != 32:
        raise ValueError("model_sig must be 32 bytes")
    if layout_sig is None:
        layout_sig = hashlib.sha256(
            struct.pack(
                "<13I",
                VERSION, kv_quant, N_PASSES, H_DIM, KV_DIM, V_SIZE, HKV, HD,
                SLIDE_WINDOW, SLIDE_TOKEN_BYTES, CONV_SIZES[0], CONV_SIZES[2], ring & 0xFFFFFFFF,
            )
        ).digest()
    if len(layout_sig) != 32:
        raise ValueError("layout_sig must be 32 bytes")

    # FKV5 sizes
    if kv_quant in (2, 3):
        if fkv5_sizes is None:
            fkv5_sizes = fkv5_sizes_from_views(views, s)
        if len(fkv5_sizes) != len(FULL_PASSES):
            raise ValueError("fkv5_sizes must have 8 entries")
        fkv5_sizes = [int(x) for x in fkv5_sizes]
    else:
        fkv5_sizes = []

    # Section specs in deterministic order.  Offsets are computed after META
    # length is known, but section byte sizes are known here.
    specs: List[SectionSpec] = []

    def add(tag: int, pass_idx: int, sub: int, length: int, flags: int = 0) -> None:
        if length < 0:
            raise ValueError("negative section length")
        specs.append(SectionSpec(tag, pass_idx, sub, flags, 0, int(length)))

    add(TAG_LOGITS, 0xFFFF, 0, LOGITS_BYTES, 0)
    nsl = slides_tokens(s)
    for p in SLIDE_PASSES:
        add(TAG_SLIDE_K, p, 0, nsl * SLIDE_TOKEN_BYTES)
        add(TAG_SLIDE_V, p, 1, nsl * SLIDE_TOKEN_BYTES)
    if kv_quant == 0:
        for p in FULL_PASSES:
            add(TAG_FULL_BF16_K, p, 0, s * SLIDE_TOKEN_BYTES)
            add(TAG_FULL_BF16_V, p, 1, s * SLIDE_TOKEN_BYTES)
    elif kv_quant == 1:
        for p in FULL_PASSES:
            add(TAG_Q4_K, p, 0, s * Q4_KV_BYTES)
            add(TAG_Q4_V, p, 1, s * Q4_KV_BYTES)
            add(TAG_Q4_KS, p, 2, s * Q4_SCALE_BYTES)
            add(TAG_Q4_VS, p, 3, s * Q4_SCALE_BYTES)
    else:
        for p, sz in zip(FULL_PASSES, fkv5_sizes):
            add(TAG_FKV5, p, 0, sz)
    for p in range(N_PASSES):
        for j, sz in enumerate(CONV_SIZES):
            add(TAG_CONV, p, j, sz)

    draft_layout, draft_scalars = _draft_layout(draft_state)
    draft_total = 0
    for k, i, nb in draft_layout:
        add(DRAFT_TAGS[k], i, {"ck": 0, "cv": 1, "mask": 2}[k], nb)
        draft_total += nb
    if draft_state is not None:
        draft_meta = {
            "keys": list(draft_scalars.keys()),
            "scalars": draft_scalars,
            "buffers": [
                {"key": k, "index": i, "nbytes": nb} for (k, i, nb) in draft_layout
            ],
        }
        dm_bytes = json.dumps(draft_meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
        add(TAG_DRAFT_META, 0xFFFF, 0, len(dm_bytes), FLAG_HAS_DRAFT)

    # META JSON (includes token_ids, key and all metadata/pos/slot).
    flags = FLAG_HAS_LOGITS | (FLAG_HAS_DRAFT if draft_state is not None else 0) | (
        FLAG_FKV5 if kv_quant in (2, 3) else 0
    )
    meta: Dict[str, Any] = {
        "format": "N2RMKV1",
        "version": VERSION,
        "key": key_b.hex(),
        "token_key": token_key(toks).hex(),
        "token_ids": toks,
        "seq_len": s,
        "pos": pos,
        "slot": slot_meta,
        "source_slot": int(getattr(views, "slot", 0)),
        "kv_quant": kv_quant,
        "n_passes": N_PASSES,
        "ring": ring,
        "max_seq": max_seq,
        "flags": flags,
        "draft_nbytes": draft_total if draft_state is not None else 0,
        "draft_scalars": draft_scalars if draft_state is not None else {},
        "draft_layout": draft_layout if draft_state is not None else [],
        "fkv5_sizes": list(fkv5_sizes),
        "metadata": md,
        "model_sig": model_sig.hex(),
        "layout_sig": layout_sig.hex(),
    }
    meta_bytes = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    add(TAG_META, 0xFFFF, 0, len(meta_bytes))

    # Container layout.
    payload_start = _align_up(HEADER_BYTES + len(specs) * SECTION_DESC_BYTES, 256)
    cur = payload_start
    payload_bytes = 0
    for spec in specs:
        cur = _align_up(cur, SECTION_ALIGN)
        spec.offset = cur
        cur += spec.length
        payload_bytes += spec.length
    footer_offset = _align_up(cur, SECTION_ALIGN)
    total_bytes = footer_offset + FOOTER_BYTES

    header = SnapshotHeader(
        version=VERSION,
        header_bytes=HEADER_BYTES,
        flags=flags,
        kv_quant=kv_quant,
        n_passes=N_PASSES,
        ring=ring,
        max_seq=max_seq,
        seq_len=s,
        pos=pos,
        n_tokens=s,
        n_sections=len(specs),
        slot=slot_meta,
        reserved=0,
        draft_bytes=draft_total if draft_state is not None else 0,
        total_bytes=total_bytes,
        key=key_b,
        model_sig=model_sig,
        layout_sig=layout_sig,
    )
    psn = prefix_snap_nbytes(
        s, kv_quant,
        fkv5_sizes if kv_quant in (2, 3) else None,
        draft_total,
    )
    return header, specs, meta, meta_bytes, payload_bytes, psn


def plan_snapshot_from_views_mock(
    views: Any,
    seq_len: int,
    token_ids: Sequence[int],
    logits_f32: Any = None,
    draft_state: Optional[Dict[str, Any]] = None,
    *,
    metadata: Optional[Dict[str, Any]] = None,
    model_sig: Optional[bytes] = None,
    layout_sig: Optional[bytes] = None,
    key: Optional[bytes] = None,
    fkv5_sizes: Optional[Sequence[int]] = None,
) -> SnapshotPlan:
    """Plan N2RMKV1 layout and exact sizes without reading any payload.

    Useful for 32k-context size checks (N2RMKV1 total is ~428.7 MiB for
    seq_len=32768, kv_quant=1, while `_PrefixSnap.nbytes()` payload is
    449,230,312 B = 428.42 MiB).
    """
    if logits_f32 is not None:
        lb = _buf_nbytes(logits_f32)
        if lb < LOGITS_BYTES:
            raise ValueError(f"logits buffer {lb} < {LOGITS_BYTES}")
    if draft_state is None:
        # Compatibility with adapters (e.g. cached_pool.Phase2ViewsCodec) that
        # pass draft_state only via the views object.
        draft_state = getattr(views, "draft_state", None)
    if metadata is None:
        # Same for slot metadata: preserve views.metadata verbatim when the
        # caller does not pass an explicit metadata override.
        metadata = getattr(views, "metadata", None)
    header, specs, meta, meta_bytes, payload_bytes, psn = _compute_layout(
        views, seq_len, token_ids,
        logits_nbytes=LOGITS_BYTES,
        draft_state=draft_state,
        metadata=metadata,
        model_sig=model_sig,
        layout_sig=layout_sig,
        key=key,
        fkv5_sizes=fkv5_sizes,
    )
    return SnapshotPlan(
        header=header,
        sections=specs,
        payload_bytes=payload_bytes,
        prefix_snap_nbytes=psn,
        meta=meta,
        meta_json=meta_bytes,
        total_bytes=header.total_bytes,
    )


def _pack_header(h: SnapshotHeader) -> bytes:
    raw = _HEADER_STRUCT.pack(
        MAGIC,
        h.version, h.header_bytes, h.flags, h.kv_quant, h.n_passes,
        h.ring, h.max_seq, h.seq_len, h.pos, h.n_tokens, h.n_sections,
        h.slot, h.reserved, h.draft_bytes, h.total_bytes,
        h.key, h.model_sig, h.layout_sig,
    )
    if len(raw) != 172:
        raise AssertionError("bad header struct size")
    return raw + b"\x00" * (HEADER_BYTES - len(raw))


def _unpack_header(buf: bytes) -> SnapshotHeader:
    vals = _HEADER_STRUCT.unpack_from(buf, 0)
    magic = vals[0]
    if magic != MAGIC:
        raise SnapshotError("bad_magic", f"got {magic!r}")
    return SnapshotHeader(*vals[1:])
    # note: dataclass field order matches header format after magic


def _pack_section(d: SectionDesc) -> bytes:
    return _SECTION_STRUCT.pack(
        d.tag, d.pass_idx, d.sub, d.flags, d.offset, d.length,
        d.crc32 & 0xFFFFFFFF, b"\x00" * 4, d.sha256,
    )


def _parse_section_at(buf: bytes, off: int) -> SectionDesc:
    tag, p, sub, flags, offset, length, crc, _res, sha = _SECTION_STRUCT.unpack_from(buf, off)
    return SectionDesc(tag, p, sub, flags, offset, length, crc, sha)


def capture_from_views_mock(
    views: Any,
    seq_len: int,
    token_ids: Sequence[int],
    logits_f32: Any = None,
    draft_state: Optional[Dict[str, Any]] = None,
    *,
    metadata: Optional[Dict[str, Any]] = None,
    model_sig: Optional[bytes] = None,
    layout_sig: Optional[bytes] = None,
    key: Optional[bytes] = None,
    fkv5_sizes: Optional[Sequence[int]] = None,
    materialize: bool = True,
) -> Union[bytes, SnapshotPlan]:
    """Capture a mock `NativeSlotViews` into an N2RMKV1 container.

    materialize=True returns `bytes`; materialize=False returns SnapshotPlan
    (no payload reads; useful for huge contexts).
    """
    if not materialize:
        return plan_snapshot_from_views_mock(
            views, seq_len, token_ids, logits_f32, draft_state,
            metadata=metadata, model_sig=model_sig, layout_sig=layout_sig,
            key=key, fkv5_sizes=fkv5_sizes,
        )

    logits_buf = _get_logits_buffer(views, logits_f32)
    if _buf_nbytes(logits_buf) < LOGITS_BYTES:
        raise ValueError("logits buffer is shorter than V_SIZE*4")
    if draft_state is None:
        draft_state = getattr(views, "draft_state", None)
    if metadata is None:
        metadata = getattr(views, "metadata", None)
    header, specs, meta, meta_bytes, payload_bytes, _psn = _compute_layout(
        views, seq_len, token_ids,
        logits_nbytes=LOGITS_BYTES,
        draft_state=draft_state,
        metadata=metadata,
        model_sig=model_sig,
        layout_sig=layout_sig,
        key=key,
        fkv5_sizes=fkv5_sizes,
    )

    # Build payload for each spec in order.
    payloads: List[bytes] = []
    spec_iter = iter(specs)
    q = int(getattr(views, "kv_quant"))
    s = int(seq_len)
    ring = int(getattr(views, "ring"))
    nsl = slides_tokens(s)
    slide_start = s - nsl

    def expect(tag: int, p: int = 0xFFFF, sub: Optional[int] = None) -> SectionSpec:
        sp = next(spec_iter)
        if sp.tag != tag or sp.pass_idx != p or (sub is not None and sp.sub != sub):
            raise AssertionError(f"internal layout order mismatch: {sp} expected {(tag, p, sub)}")
        return sp

    # logits
    expect(TAG_LOGITS)
    payloads.append(_read_span(logits_buf, 0, LOGITS_BYTES))

    # slide passes
    for p in SLIDE_PASSES:
        kbuf, vbuf = _slide_kv_buffers(views.slide[p])
        expect(TAG_SLIDE_K, p)
        payloads.append(_read_ring_logical(kbuf, ring, SLIDE_TOKEN_BYTES, slide_start, nsl))
        expect(TAG_SLIDE_V, p)
        payloads.append(_read_ring_logical(vbuf, ring, SLIDE_TOKEN_BYTES, slide_start, nsl))

    # full passes
    if q == 0:
        for p in FULL_PASSES:
            kbuf, vbuf = _full_kv_buffers(views.full[p])
            expect(TAG_FULL_BF16_K, p)
            payloads.append(_read_span(kbuf, 0, s * SLIDE_TOKEN_BYTES))
            expect(TAG_FULL_BF16_V, p)
            payloads.append(_read_span(vbuf, 0, s * SLIDE_TOKEN_BYTES))
    elif q == 1:
        for p in FULL_PASSES:
            entry = views.full[p]
            expect(TAG_Q4_K, p)
            payloads.append(_read_span(entry.kq, 0, s * Q4_KV_BYTES))
            expect(TAG_Q4_V, p)
            payloads.append(_read_span(entry.vq, 0, s * Q4_KV_BYTES))
            expect(TAG_Q4_KS, p)
            payloads.append(_read_span(entry.ks, 0, s * Q4_SCALE_BYTES))
            expect(TAG_Q4_VS, p)
            payloads.append(_read_span(entry.vs, 0, s * Q4_SCALE_BYTES))
    else:
        for p in FULL_PASSES:
            entry = views.full[p]
            sp = expect(TAG_FKV5, p)
            if hasattr(entry, "snapshot_mock"):
                data = bytes(entry.snapshot_mock(s))
            elif hasattr(entry, "snapshot"):
                data = bytes(entry.snapshot(s))
            else:
                raise TypeError(f"FKV5 pass {p} has no snapshot_mock/snapshot")
            if len(data) != sp.length:
                raise ValueError(f"FKV5 pass {p}: got {len(data)} bytes, expected {sp.length}")
            payloads.append(data)

    # conv
    for p in range(N_PASSES):
        for j, sz in enumerate(CONV_SIZES):
            expect(TAG_CONV, p, j)
            payloads.append(_read_span(views.conv[p][j], 0, sz))

    # draft buffers
    if draft_state is not None:
        for k in ("ck", "cv", "mask"):
            seq = draft_state.get(k, [])
            for i, buf in enumerate(seq):
                sp = expect(DRAFT_TAGS[k], i, {"ck": 0, "cv": 1, "mask": 2}[k])
                payloads.append(_read_span(buf, 0, sp.length))
        expect(TAG_DRAFT_META)
        draft_layout, draft_scalars = _draft_layout(draft_state)
        dm = {"keys": list(draft_scalars.keys()), "scalars": draft_scalars,
              "buffers": [{"key": k, "index": i, "nbytes": nb} for (k, i, nb) in draft_layout]}
        dm_bytes = json.dumps(dm, sort_keys=True, separators=(",", ":")).encode("utf-8")
        payloads.append(dm_bytes)

    # META
    expect(TAG_META)
    payloads.append(meta_bytes)
    try:
        extra = next(spec_iter)
        raise AssertionError(f"unexpected extra section {extra}")
    except StopIteration:
        pass

    # Build container.
    descs: List[SectionDesc] = []
    header_bytes = _pack_header(header)
    table = bytearray()
    payload_start = _align_up(HEADER_BYTES + len(specs) * SECTION_DESC_BYTES, 256)
    buf = bytearray(header.total_bytes)
    buf[:HEADER_BYTES] = header_bytes
    for i, (sp, data) in enumerate(zip(specs, payloads)):
        if len(data) != sp.length:
            raise ValueError(f"section {sp.name}[{sp.pass_idx}/{sp.sub}] length mismatch {len(data)} != {sp.length}")
        # zero padding before section
        if sp.offset > len(buf):
            pass
        buf[sp.offset:sp.offset + sp.length] = data
        crc = zlib.crc32(data) & 0xFFFFFFFF
        sha = hashlib.sha256(data).digest()
        desc = SectionDesc(sp.tag, sp.pass_idx, sp.sub, sp.flags, sp.offset, sp.length, crc, sha)
        descs.append(desc)
    # write table after header
    for i, d in enumerate(descs):
        off = HEADER_BYTES + i * SECTION_DESC_BYTES
        buf[off:off + SECTION_DESC_BYTES] = _pack_section(d)
    footer_offset = header.total_bytes - FOOTER_BYTES
    pre = bytes(buf[:footer_offset])
    digest = hashlib.sha256(pre).digest()
    buf[footer_offset:footer_offset + FOOTER_BYTES] = _FOOTER_STRUCT.pack(digest, header.total_bytes, FOOTER_MAGIC)
    out = bytes(buf)
    if len(out) != header.total_bytes:
        raise AssertionError("total_bytes mismatch")
    return out


# ---------------------------------------------------------------------------
# Parsing / validation
# ---------------------------------------------------------------------------

def parse_snapshot_bytes(blob: Union[bytes, bytearray, memoryview]) -> ParsedSnapshot:
    """Parse and fully checksum-validate an N2RMKV1 container."""
    b = bytes(blob)
    if len(b) < HEADER_BYTES + SECTION_DESC_BYTES + FOOTER_BYTES:
        raise SnapshotError("too_short", f"file is {len(b)} bytes")
    h = _unpack_header(b)
    if h.version != VERSION:
        raise SnapshotError("bad_version", f"version={h.version}")
    if h.header_bytes != HEADER_BYTES:
        raise SnapshotError("bad_header_bytes", f"header_bytes={h.header_bytes}")
    if h.n_passes != N_PASSES:
        raise SnapshotError("bad_n_passes", f"n_passes={h.n_passes}")
    if h.kv_quant not in (0, 1, 2, 3):
        raise SnapshotError("bad_kv_quant", f"kv_quant={h.kv_quant}")
    if h.seq_len != h.n_tokens or h.n_tokens != h.seq_len:
        raise SnapshotError("bad_token_count", f"seq_len={h.seq_len}, n_tokens={h.n_tokens}")
    if h.seq_len > h.max_seq:
        raise SnapshotError("seq_len_gt_max_seq", f"{h.seq_len}>{h.max_seq}")
    if h.total_bytes != len(b):
        raise SnapshotError("bad_total_bytes", f"header={h.total_bytes}, actual={len(b)}")
    table_end = HEADER_BYTES + h.n_sections * SECTION_DESC_BYTES
    if table_end > len(b) - FOOTER_BYTES:
        raise SnapshotError("table_overflow", f"n_sections={h.n_sections}")
    # Footer + global hash
    footer_offset = len(b) - FOOTER_BYTES
    digest, footer_total, fmagic = _FOOTER_STRUCT.unpack_from(b, footer_offset)
    if fmagic != FOOTER_MAGIC:
        raise SnapshotError("bad_footer_magic", repr(fmagic))
    if footer_total != len(b):
        raise SnapshotError("bad_footer_total", f"{footer_total}!={len(b)}")
    if hashlib.sha256(b[:footer_offset]).digest() != digest:
        raise SnapshotError("global_sha256_mismatch")
    # Sections
    sections: List[SectionDesc] = []
    seen: Dict[Tuple[int, int, int], int] = {}
    payload_start = _align_up(table_end, 256)
    for i in range(h.n_sections):
        off = HEADER_BYTES + i * SECTION_DESC_BYTES
        d = _parse_section_at(b, off)
        if d.offset < payload_start or d.offset + d.length > footer_offset:
            raise SnapshotError("section_out_of_bounds", f"{d.name} offset={d.offset} len={d.length}")
        if d.offset % SECTION_ALIGN != 0:
            raise SnapshotError("section_unaligned", f"{d.name} offset={d.offset}")
        key = (d.tag, d.pass_idx, d.sub)
        if key in seen:
            raise SnapshotError("duplicate_section", repr(key))
        seen[key] = i
        data = b[d.offset:d.offset + d.length]
        if (zlib.crc32(data) & 0xFFFFFFFF) != d.crc32:
            raise SnapshotError("section_crc32_mismatch", f"{d.name}[{d.pass_idx}/{d.sub}]")
        if hashlib.sha256(data).digest() != d.sha256:
            raise SnapshotError("section_sha256_mismatch", f"{d.name}[{d.pass_idx}/{d.sub}]")
        sections.append(d)
    # META must exist and be valid
    meta_desc = next((d for d in sections if d.tag == TAG_META), None)
    if meta_desc is None:
        raise SnapshotError("missing_meta")
    try:
        meta = json.loads(b[meta_desc.offset:meta_desc.offset + meta_desc.length].decode("utf-8"))
    except Exception as exc:
        raise SnapshotError("bad_meta_json", str(exc)) from None
    if not isinstance(meta, dict):
        raise SnapshotError("bad_meta_type")
    if meta.get("format") != "N2RMKV1" or meta.get("version") != VERSION:
        raise SnapshotError("bad_meta_format")
    if meta.get("key") != h.key.hex():
        raise SnapshotError("meta_key_mismatch")
    file_tokens = meta.get("token_ids")
    if not isinstance(file_tokens, list) or len(file_tokens) != h.seq_len:
        raise SnapshotError("bad_meta_tokens")
    # `key` may be a caller-provided model/pool-bound key (Phase2ViewsCodec/
    # cached_pool); `token_key` always binds the exact token sequence.
    meta_tokkey = meta.get("token_key")
    calc_tokkey = token_key(file_tokens).hex()
    if meta_tokkey is not None:
        if meta_tokkey != calc_tokkey:
            raise SnapshotError("key_tokens_mismatch")
    elif calc_tokkey != h.key.hex():
        raise SnapshotError("key_tokens_mismatch")
    if meta.get("model_sig") != h.model_sig.hex():
        raise SnapshotError("model_sig_mismatch")
    if meta.get("layout_sig") != h.layout_sig.hex():
        raise SnapshotError("layout_sig_mismatch")
    if int(meta.get("pos", -1)) != h.pos or int(meta.get("slot", -1)) != h.slot:
        raise SnapshotError("meta_pos_slot_mismatch")
    # Section completeness against kv_quant / draft flags.
    expected: Dict[Tuple[int, int, int], int] = {}
    expected[(TAG_LOGITS, 0xFFFF, 0)] = LOGITS_BYTES
    nsl = slides_tokens(h.seq_len)
    for p in SLIDE_PASSES:
        expected[(TAG_SLIDE_K, p, 0)] = nsl * SLIDE_TOKEN_BYTES
        expected[(TAG_SLIDE_V, p, 1)] = nsl * SLIDE_TOKEN_BYTES
    if h.kv_quant == 0:
        for p in FULL_PASSES:
            expected[(TAG_FULL_BF16_K, p, 0)] = h.seq_len * SLIDE_TOKEN_BYTES
            expected[(TAG_FULL_BF16_V, p, 1)] = h.seq_len * SLIDE_TOKEN_BYTES
    elif h.kv_quant == 1:
        for p in FULL_PASSES:
            expected[(TAG_Q4_K, p, 0)] = h.seq_len * Q4_KV_BYTES
            expected[(TAG_Q4_V, p, 1)] = h.seq_len * Q4_KV_BYTES
            expected[(TAG_Q4_KS, p, 2)] = h.seq_len * Q4_SCALE_BYTES
            expected[(TAG_Q4_VS, p, 3)] = h.seq_len * Q4_SCALE_BYTES
    else:
        fs = meta.get("fkv5_sizes")
        if not isinstance(fs, list) or len(fs) != len(FULL_PASSES):
            raise SnapshotError("bad_fkv5_sizes")
        for p, sz in zip(FULL_PASSES, fs):
            expected[(TAG_FKV5, p, 0)] = int(sz)
    for p in range(N_PASSES):
        for j, sz in enumerate(CONV_SIZES):
            expected[(TAG_CONV, p, j)] = sz
    draft_total = 0
    has_draft = bool(h.flags & FLAG_HAS_DRAFT)
    if has_draft:
        dmeta_desc = next((d for d in sections if d.tag == TAG_DRAFT_META), None)
        if dmeta_desc is None:
            raise SnapshotError("missing_draft_meta")
        try:
            dmeta = json.loads(b[dmeta_desc.offset:dmeta_desc.offset + dmeta_desc.length].decode("utf-8"))
        except Exception:
            raise SnapshotError("bad_draft_meta") from None
        for entry in dmeta.get("buffers", []):
            k, idx, nb = entry["key"], int(entry["index"]), int(entry["nbytes"])
            expected[(DRAFT_TAGS[k], idx, {"ck": 0, "cv": 1, "mask": 2}[k])] = nb
            draft_total += nb
        if draft_total != h.draft_bytes:
            raise SnapshotError("draft_bytes_mismatch", f"{draft_total}!={h.draft_bytes}")
        expected[(TAG_DRAFT_META, 0xFFFF, 0)] = dmeta_desc.length
    elif any(d.tag in (TAG_DRAFT_CK, TAG_DRAFT_CV, TAG_DRAFT_MASK, TAG_DRAFT_META) for d in sections):
        raise SnapshotError("unexpected_draft_sections")
    if h.draft_bytes != (draft_total if has_draft else 0):
        raise SnapshotError("bad_header_draft_bytes")
    expected[(TAG_META, 0xFFFF, 0)] = meta_desc.length
    actual_keys = set(seen.keys())
    exp_keys = set(expected.keys())
    if actual_keys != exp_keys:
        missing = sorted(exp_keys - actual_keys)[:5]
        extra = sorted(actual_keys - exp_keys)[:5]
        raise SnapshotError("section_set_mismatch", f"missing={missing} extra={extra}")
    for key, d in ((k, sections[i]) for k, i in seen.items()):
        if d.length != expected[key]:
            raise SnapshotError("section_length_mismatch", f"{d.name}[{d.pass_idx}/{d.sub}] {d.length}!={expected[key]}")
    # payload bytes without META (and without container overhead) sanity
    calc_payload = sum(d.length for d in sections if d.tag not in (TAG_META, TAG_DRAFT_META))
    if calc_payload != prefix_snap_nbytes(h.seq_len, h.kv_quant, meta.get("fkv5_sizes") if h.kv_quant >= 2 else None, h.draft_bytes):
        raise SnapshotError("prefix_snap_nbytes_mismatch")
    by_tag_pass = {(d.tag, d.pass_idx): d for d in sections}
    return ParsedSnapshot(
        header=h,
        sections=sections,
        meta=meta,
        blob=b,
        payload_start=payload_start,
        footer_offset=footer_offset,
        by_tag_pass=by_tag_pass,
    )


# ---------------------------------------------------------------------------
# Transactional restore
# ---------------------------------------------------------------------------

def _validate_compat(views: Any, parsed: ParsedSnapshot, *,
                     expected_key: Optional[bytes], expected_token_ids: Optional[Sequence[int]],
                     model_sig: Optional[bytes], layout_sig: Optional[bytes]) -> None:
    h = parsed.header
    if expected_key is not None and bytes(expected_key) != h.key:
        raise SnapshotError("wrong_key", f"expected {bytes(expected_key).hex()}, got {h.key.hex()}")
    if expected_token_ids is not None:
        toks = [int(t) for t in expected_token_ids]
        if toks != parsed.meta["token_ids"]:
            raise SnapshotError("token_ids_mismatch")
    if model_sig is not None and bytes(model_sig) != h.model_sig:
        raise SnapshotError("wrong_model_sig")
    vms = getattr(views, "model_sig", None)
    if vms is not None and bytes(vms) != h.model_sig:
        raise SnapshotError("views_model_sig_mismatch")
    if layout_sig is not None and bytes(layout_sig) != h.layout_sig:
        raise SnapshotError("wrong_layout_sig")
    vq = getattr(views, "kv_quant", None)
    if vq is None or int(vq) != h.kv_quant:
        raise SnapshotError("kv_quant_mismatch", f"views={vq} snapshot={h.kv_quant}")
    vr = getattr(views, "ring", None)
    if vr is None or int(vr) != h.ring:
        raise SnapshotError("ring_mismatch", f"views={vr} snapshot={h.ring}")
    vmax = getattr(views, "max_seq", None)
    if vmax is not None and int(vmax) != h.max_seq:
        raise SnapshotError("max_seq_mismatch", f"views={vmax} snapshot={h.max_seq}")
    # layout signature derived from views
    expected_layout = hashlib.sha256(
        struct.pack(
            "<13I",
            VERSION, int(vq), N_PASSES, H_DIM, KV_DIM, V_SIZE, HKV, HD,
            SLIDE_WINDOW, SLIDE_TOKEN_BYTES, CONV_SIZES[0], CONV_SIZES[2], int(vr) & 0xFFFFFFFF,
        )
    ).digest()
    if layout_sig is None and expected_layout != h.layout_sig:
        # Allow explicit custom layout_sig at capture only if caller passes it;
        # by default strict validation protects against geometry drift.
        raise SnapshotError("layout_sig_mismatch")


def _draft_target_precheck(views: Any, parsed: ParsedSnapshot) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Validate target draft structure and return (target_dict, draft_meta)."""
    has_draft = bool(parsed.header.flags & FLAG_HAS_DRAFT)
    target = getattr(views, "draft_state", None)
    if has_draft:
        if not isinstance(target, dict):
            raise SnapshotError("target_missing_draft_state")
        dmeta_desc = next(d for d in parsed.sections if d.tag == TAG_DRAFT_META)
        dmeta = json.loads(parsed.blob[dmeta_desc.offset:dmeta_desc.offset + dmeta_desc.length].decode("utf-8"))
        # check counts/sizes of buffer lists
        by_key: Dict[str, List[Tuple[int, int]]] = {"ck": [], "cv": [], "mask": []}
        for entry in dmeta.get("buffers", []):
            by_key[entry["key"]].append((int(entry["index"]), int(entry["nbytes"])))
        for k, entries in by_key.items():
            seq = target.get(k, [])
            if not isinstance(seq, (list, tuple)):
                raise SnapshotError("target_draft_bad_list", k)
            if len(seq) != len(entries):
                raise SnapshotError("target_draft_count_mismatch", f"{k}: {len(seq)}!={len(entries)}")
            for (idx, nb), buf in zip(entries, seq):
                if idx < 0:
                    raise SnapshotError("bad_draft_index")
                if _buf_nbytes(buf) != nb:
                    raise SnapshotError("target_draft_size_mismatch", f"{k}[{idx}]: {_buf_nbytes(buf)}!={nb}")
        return target, dmeta
    else:
        if target not in (None, {},):
            # If target has a live draft state but snapshot does not, fail safely:
            # restoring would leave draft state from a different context.
            nonempty = any(bool(target.get(k)) for k in ("ck", "cv", "mask")) if isinstance(target, dict) else True
            if nonempty:
                raise SnapshotError("snapshot_missing_draft_state")
        return target, {}


def _build_write_ops(views: Any, parsed: ParsedSnapshot) -> Tuple[List[Tuple[Any, int, bytes, str]], List[Tuple[Any, int, bytes]], Dict[str, Any]]:
    """Return (ops, saved_old, draft_scalars).  No writes are performed yet."""
    h = parsed.header
    s = h.seq_len
    q = h.kv_quant
    nsl = slides_tokens(s)
    slide_start = s - nsl
    ring = h.ring
    ops: List[Tuple[Any, int, bytes, str]] = []
    old: List[Tuple[Any, int, bytes, str]] = []
    by = parsed.by_tag_pass
    # Draft compatibility must be validated regardless of whether the snapshot
    # carries draft state: a snapshot without draft must not leave a live target
    # draft state from another conversation in place.
    draft_target, dmeta = _draft_target_precheck(views, parsed)

    def data(tag: int, p: int) -> bytes:
        d = by[(tag, p)]
        return parsed.blob[d.offset:d.offset + d.length]

    def add_write(target: Any, offset: int, payload: bytes, label: str) -> None:
        ops.append((target, offset, payload, label))
        old.append((target, offset, _read_span(target, offset, len(payload)), label))

    # logits (write if views.logits exists; otherwise return it in result)
    logits_payload = parsed.blob[by[(TAG_LOGITS, 0xFFFF)].offset:][:LOGITS_BYTES]
    logits_target = getattr(views, "logits", None)
    logits_for_result: Optional[bytes] = logits_payload
    if logits_target is not None:
        if _buf_nbytes(logits_target) < LOGITS_BYTES:
            raise SnapshotError("target_logits_too_small")
        add_write(logits_target, 0, logits_payload, "logits")
        logits_for_result = None

    # slide
    for p in SLIDE_PASSES:
        kbuf, vbuf = _slide_kv_buffers(views.slide[p])
        # write in ring-indexed chunks; record old spans for each chunk
        for tag, buf in ((TAG_SLIDE_K, kbuf), (TAG_SLIDE_V, vbuf)):
            payload = data(tag, p)
            off = 0
            for pos, take in _ring_chunks(ring, SLIDE_TOKEN_BYTES, slide_start, nsl):
                chunk = payload[off:off + take * SLIDE_TOKEN_BYTES]
                add_write(buf, pos * SLIDE_TOKEN_BYTES, chunk, f"{TAG_NAMES[tag]}[{p}]")
                off += take * SLIDE_TOKEN_BYTES

    # full
    if q == 0:
        for p in FULL_PASSES:
            kbuf, vbuf = _full_kv_buffers(views.full[p])
            add_write(kbuf, 0, data(TAG_FULL_BF16_K, p), f"full_bf16_k[{p}]")
            add_write(vbuf, 0, data(TAG_FULL_BF16_V, p), f"full_bf16_v[{p}]")
    elif q == 1:
        for p in FULL_PASSES:
            entry = views.full[p]
            add_write(entry.kq, 0, data(TAG_Q4_K, p), f"q4_k[{p}]")
            add_write(entry.vq, 0, data(TAG_Q4_V, p), f"q4_v[{p}]")
            add_write(entry.ks, 0, data(TAG_Q4_KS, p), f"q4_ks[{p}]")
            add_write(entry.vs, 0, data(TAG_Q4_VS, p), f"q4_vs[{p}]")
    else:
        # Snapshot old FKV5 state at the target's *current* sequence length: its
        # opaque size is a function of that length, not of the incoming snapshot's.
        try:
            old_seq = int(getattr(views, "pos", s))
        except Exception:
            old_seq = s
        if old_seq < 0:
            old_seq = s
        for p in FULL_PASSES:
            entry = views.full[p]
            payload = data(TAG_FKV5, p)
            # FKV5 restore is a nested device operation; validate size first.
            if hasattr(entry, "restore_mock"):
                n_expected = None
                if hasattr(entry, "snapshot_nbytes_mock"):
                    n_expected = int(entry.snapshot_nbytes_mock(s))
                if n_expected is not None and n_expected != len(payload):
                    raise SnapshotError("fkv5_size_mismatch", f"pass {p}: {n_expected}!={len(payload)}")
                old_payload = bytes(entry.snapshot_mock(old_seq))
                label = f"fkv5[{p}]"
                ops.append((entry, 0, payload, label))
                old.append((entry, 0, old_payload, label))
            elif hasattr(entry, "restore"):
                old_payload = b""
                if hasattr(entry, "snapshot"):
                    try:
                        old_payload = bytes(entry.snapshot(old_seq))
                    except Exception:
                        old_payload = b""
                label = f"fkv5[{p}]"
                ops.append((entry, 0, payload, label))
                old.append((entry, 0, old_payload, label))
            else:
                raise SnapshotError("target_fkv5_missing_restore", f"pass {p}")

    # conv
    for p in range(N_PASSES):
        for j, sz in enumerate(CONV_SIZES):
            d = parsed.get_section(TAG_CONV, p, j)
            if d is None:
                raise SnapshotError("missing_conv_section", f"{p}/{j}")
            add_write(views.conv[p][j], 0, parsed.blob[d.offset:d.offset + d.length], f"conv[{p}][{j}]")

    # draft
    draft_scalars: Dict[str, Any] = {}
    has_draft = bool(h.flags & FLAG_HAS_DRAFT)
    if has_draft:
        target = draft_target
        assert isinstance(target, dict)
        # Validate all draft sections exist already by parser; write buffers.
        for entry in dmeta.get("buffers", []):
            k, idx = entry["key"], int(entry["index"])
            d = by[(DRAFT_TAGS[k], idx)]
            add_write(target[k][idx], 0, parsed.blob[d.offset:d.offset + d.length], f"draft_{k}[{idx}]")
        draft_scalars = dict(dmeta.get("scalars", {}))
    return ops, old, draft_scalars


def restore_into_views_mock(
    views: Any,
    snapshot: Union[bytes, bytearray, memoryview, ParsedSnapshot],
    token_ids: Optional[Sequence[int]] = None,
    *,
    expected_key: Optional[bytes] = None,
    expected_token_ids: Optional[Sequence[int]] = None,
    model_sig: Optional[bytes] = None,
    layout_sig: Optional[bytes] = None,
    target_slot: Optional[int] = None,
    atomic: bool = True,
    fail_after_sections: Optional[int] = None,
) -> RestoreResult:
    """Parse/validate and transactionally restore a mock `NativeSlotViews`.

    Returns RestoreResult(ok=False, reason=...) on validation/parse/write
    failures; with atomic=True (default) all target buffers and metadata are
    rolled back if any write fails midway.
    """
    try:
        parsed = snapshot if isinstance(snapshot, ParsedSnapshot) else parse_snapshot_bytes(snapshot)
        if token_ids is not None:
            expected_token_ids = token_ids if expected_token_ids is None else expected_token_ids
        _validate_compat(
            views, parsed,
            expected_key=expected_key,
            expected_token_ids=expected_token_ids,
            model_sig=model_sig,
            layout_sig=layout_sig,
        )
        ops, old, draft_scalars = _build_write_ops(views, parsed)
    except SnapshotError as exc:
        return RestoreResult(ok=False, reason=exc.reason, error=str(exc))
    except Exception as exc:
        return RestoreResult(ok=False, reason="validation_error", error=f"{type(exc).__name__}: {exc}")

    # Snapshot metadata state for rollback.
    _MISSING = object()
    old_pos = getattr(views, "pos", _MISSING)
    old_slot = getattr(views, "slot", _MISSING)
    old_metadata = getattr(views, "metadata", _MISSING)
    old_key = getattr(views, "key", _MISSING)
    draft_target = getattr(views, "draft_state", None) if (parsed.header.flags & FLAG_HAS_DRAFT) else None
    old_draft_scalars: Dict[str, Any] = {}
    if isinstance(draft_target, dict):
        old_draft_scalars = {k: v for k, v in draft_target.items() if k not in ("ck", "cv", "mask")}

    written_ops: List[Tuple[Any, int, bytes, str]] = []
    bytes_written = 0
    try:
        for n_done, (target, offset, payload, label) in enumerate(ops):
            if fail_after_sections is not None and n_done >= int(fail_after_sections):
                raise RuntimeError(f"injected failure after {n_done} section writes")
            if label.startswith("fkv5["):
                # device-like nested operation
                p = int(label[label.index("[") + 1:-1])
                if hasattr(target, "restore_mock"):
                    target.restore_mock(payload, parsed.header.seq_len)
                else:
                    target.restore(payload, parsed.header.seq_len)
            else:
                _write_span(target, offset, payload)
            written_ops.append((target, offset, payload, label))
            bytes_written += len(payload)
        # commit metadata
        views.pos = parsed.header.pos
        views.metadata = dict(parsed.meta.get("metadata", {}))
        views.key = parsed.header.key
        if target_slot is not None:
            views.slot = int(target_slot)
        if draft_target is not None:
            # Exact scalar restore: remove target scalar keys absent from the
            # snapshot (e.g. stale metadata from a different conversation).
            for k in list(draft_target.keys()):
                if k not in ("ck", "cv", "mask") and k not in draft_scalars:
                    draft_target.pop(k, None)
            draft_target.update(draft_scalars)
        _logits_result = None
        if getattr(views, "logits", None) is None:
            _ld = parsed.by_tag_pass[(TAG_LOGITS, 0xFFFF)]
            _logits_result = parsed.blob[_ld.offset:_ld.offset + _ld.length]
        return RestoreResult(
            ok=True,
            restored_sections=len(ops),
            bytes_written=bytes_written,
            key=parsed.header.key,
            pos=parsed.header.pos,
            slot=int(getattr(views, "slot", parsed.header.slot)),
            logits=_logits_result,
            draft_restored=bool(parsed.header.flags & FLAG_HAS_DRAFT),
        )
    except Exception as exc:
        # Roll back in reverse order.  `old` is parallel to `ops`.
        if atomic:
            rollback_seq = parsed.header.seq_len
            try:
                if old_pos is not _MISSING and int(old_pos) >= 0:
                    rollback_seq = int(old_pos)
            except Exception:
                pass
            for idx in range(len(written_ops) - 1, -1, -1):
                target, offset, payload, label = written_ops[idx]
                try:
                    old_target, old_off, old_data, old_label = old[idx]
                    if old_label.startswith("fkv5["):
                        if old_data:
                            if hasattr(old_target, "restore_mock"):
                                old_target.restore_mock(old_data, rollback_seq)
                            elif hasattr(old_target, "restore"):
                                old_target.restore(old_data, rollback_seq)
                    else:
                        _write_span(old_target, old_off, old_data)
                except Exception:
                    pass
            if draft_target is not None:
                for k in list(draft_target.keys()):
                    if k not in ("ck", "cv", "mask") and k not in old_draft_scalars:
                        draft_target.pop(k, None)
                draft_target.update(old_draft_scalars)
            for attr, old_val in (("pos", old_pos), ("slot", old_slot),
                                  ("metadata", old_metadata), ("key", old_key)):
                if old_val is _MISSING:
                    try:
                        delattr(views, attr)
                    except Exception:
                        pass
                else:
                    setattr(views, attr, old_val)
        return RestoreResult(
            ok=False,
            reason="write_error",
            error=f"{type(exc).__name__}: {exc}",
            restored_sections=0,
            bytes_written=0,
        )


# ---------------------------------------------------------------------------
# Convenience helpers
# ---------------------------------------------------------------------------

def describe_sections(plan_or_parsed: Union[SnapshotPlan, ParsedSnapshot]) -> List[Dict[str, Any]]:
    out = []
    for s in plan_or_parsed.sections:
        out.append({
            "tag": s.tag,
            "name": s.name,
            "pass": s.pass_idx,
            "sub": s.sub,
            "offset": s.offset,
            "length": s.length,
        })
    return out


__all__ = [
    "N_PASSES", "FULL_PASSES", "SLIDE_PASSES", "FULL_PASSES", "SLIDE_PASSES",
    "LOGITS_BYTES", "SLIDE_TOKEN_BYTES", "SLIDE_WINDOW", "CONV_SIZES",
    "CONV_BYTES_TOTAL", "Q4_KV_BYTES", "Q4_SCALE_BYTES", "Q4_PER_TOKEN_TOTAL",
    "V_SIZE", "H_DIM", "KV_DIM", "HKV", "HD",
    "MAGIC", "FOOTER_MAGIC", "VERSION", "HEADER_BYTES", "SECTION_DESC_BYTES",
    "FOOTER_BYTES", "TAG_LOGITS", "TAG_SLIDE_K", "TAG_SLIDE_V",
    "TAG_FULL_BF16_K", "TAG_FULL_BF16_V", "TAG_Q4_K", "TAG_Q4_V",
    "TAG_Q4_KS", "TAG_Q4_VS", "TAG_FKV5", "TAG_CONV", "TAG_DRAFT_CK",
    "TAG_DRAFT_CV", "TAG_DRAFT_MASK", "TAG_DRAFT_META", "TAG_META",
    "TAG_NAMES", "FLAG_HAS_DRAFT", "FLAG_HAS_LOGITS", "FLAG_FKV5",
    "SnapshotError", "SnapshotHeader", "SectionSpec", "SectionDesc",
    "SnapshotPlan", "ParsedSnapshot", "RestoreResult",
    "token_key", "slides_tokens", "fkv5_sizes_from_views", "full_section_bytes",
    "prefix_snap_nbytes", "expected_section_count", "plan_snapshot_from_views_mock",
    "capture_from_views_mock", "parse_snapshot_bytes", "restore_into_views_mock",
    "describe_sections",
]
