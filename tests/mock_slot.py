"""Synthetic mock slot views compatible with `prefix_snap_sections.py`.

The mock mirrors the parts of `NativeSlotViews` / `_PrefixSnap` that
`prefix_snap_sections.capture_from_views_mock` and `restore_into_views_mock`
touch:

  * scalar attributes: kv_quant, ring, max_seq, slot, pos, key, metadata,
    model_sig, logits, draft_state
  * slide[48]: 40 non-None entries (Kbuf, Vbuf, cap) with physical ring
    buffers of ring * 2048 bytes
  * full[48]: 8 non-None entries:
      kv_quant=0 -> (Kbuf, Vbuf, cap)
      kv_quant=1 -> MockKV4(kq, vq, ks, vs, cap)
      kv_quant>=2 -> MockFKV5(snapshot_nbytes_mock/snapshot_mock/restore_mock)
  * conv[48][4]: raw slot-layout buffers sizes (0x3000, 0x3000, 0x6c00, 0x6c00)
  * draft_state: dict(ck=[...], cv=[...], mask=[...], ctx_len=..., last_tap=...)
    or None

No GPU/native calls are made; all buffers are bounded bytearrays.
"""

from __future__ import annotations

import copy
import hashlib
import random
from typing import Any, List, Optional, Sequence, Tuple

try:
    import numpy as _np
except Exception:  # pragma: no cover
    _np = None

# Geometry constants mirrored from prefix_snap_sections (avoid import cycle in
# type-only contexts; values are asserted at import time in prefix_snap_sections).
N_PASSES = 48
SLIDE_PASSES = tuple(p for p in range(N_PASSES) if p % 6 != 5)
FULL_PASSES = tuple(p for p in range(N_PASSES) if p % 6 == 5)
CONV_SIZES = (0x3000, 0x3000, 0x6C00, 0x6C00)
LOGITS_BYTES = 200058 * 4  # 800232
SLIDE_TOKEN_BYTES = 2048
SLIDE_WINDOW = 1024
Q4_KV_BYTES = 512
Q4_SCALE_BYTES = 16


def pattern_bytes(n: int, seed: int = 0) -> bytes:
    """Deterministic pseudo-random bytes of length n."""
    n = int(n)
    if n <= 0:
        return b""
    if _np is not None:
        rng = _np.random.default_rng(int(seed) & 0xFFFFFFFF)
        return rng.integers(0, 256, size=n, dtype=_np.uint8).tobytes()
    rng = random.Random(int(seed) & 0xFFFFFFFF)
    return rng.randbytes(n)


class MockBuffer:
    """Bytearray-backed mock device buffer implementing prefix_snap_sections protocol."""

    __slots__ = ("data",)

    def __init__(self, data: Any = b"", *, nbytes: Optional[int] = None):
        if nbytes is not None:
            data = bytes(int(nbytes))
        if isinstance(data, MockBuffer):
            data = data.data
        if isinstance(data, (bytes, bytearray, memoryview)):
            self.data = bytearray(data)
        elif hasattr(data, "tobytes"):
            self.data = bytearray(data.tobytes())
        else:
            raise TypeError(f"unsupported MockBuffer data: {type(data).__name__}")

    @property
    def nbytes(self) -> int:
        return len(self.data)

    def read_span(self, offset: int, length: int) -> bytes:
        offset = int(offset)
        length = int(length)
        if length == 0:
            return b""
        if offset < 0 or length < 0 or offset + length > len(self.data):
            raise ValueError(
                f"read_span out of range: off={offset} len={length} size={len(self.data)}"
            )
        return bytes(self.data[offset : offset + length])

    def write_span(self, offset: int, data: Any) -> None:
        offset = int(offset)
        if not isinstance(data, (bytes, bytearray, memoryview)):
            data = bytes(data)
        n = len(data)
        if not n:
            return
        if offset < 0 or offset + n > len(self.data):
            raise ValueError(
                f"write_span out of range: off={offset} len={n} size={len(self.data)}"
            )
        # bytearray slice assignment accepts memoryview directly: one destination copy only.
        self.data[offset : offset + n] = data

    def to_bytes(self) -> bytes:
        return bytes(self.data)

    def clone(self) -> "MockBuffer":
        return MockBuffer(bytes(self.data))

    def __len__(self) -> int:
        return len(self.data)

    def __repr__(self) -> str:
        return f"MockBuffer(nbytes={len(self.data)})"


class MockKV4:
    """Mock of a QuantKVRT full-attention entry (kq/vq/ks/vs buffers)."""

    __slots__ = ("kq", "vq", "ks", "vs", "cap")

    def __init__(self, kq: Any, vq: Any, ks: Any, vs: Any, cap: int = 32):
        self.kq = kq if isinstance(kq, MockBuffer) else MockBuffer(kq)
        self.vq = vq if isinstance(vq, MockBuffer) else MockBuffer(vq)
        self.ks = ks if isinstance(ks, MockBuffer) else MockBuffer(ks)
        self.vs = vs if isinstance(vs, MockBuffer) else MockBuffer(vs)
        self.cap = int(cap)

    def clone(self) -> "MockKV4":
        return MockKV4(self.kq.clone(), self.vq.clone(), self.ks.clone(), self.vs.clone(), self.cap)


class MockFKV5:
    """Mock of an Fkv5KVRT full-attention entry with an opaque snapshot blob."""

    __slots__ = ("_base", "_seq_step", "seed", "_state")

    def __init__(self, base: int = 16, seq_step: int = 8, seed: int = 0):
        self._base = int(base)
        self._seq_step = int(seq_step)
        self.seed = int(seed)
        # Initial state is materialised lazily for the requested seq_len; restore_mock
        # stores the exact restored bytes.
        self._state = bytearray(pattern_bytes(max(1, self._base), self.seed))

    @classmethod
    def from_data(cls, data: bytes) -> "MockFKV5":
        obj = cls(base=max(1, len(data)), seq_step=0, seed=0)
        obj._state = bytearray(data)
        return obj

    def snapshot_nbytes_mock(self, seq_len: int) -> int:
        if self._seq_step == 0:
            # Entry created via from_data(): its fixed restored length wins.
            return max(1, len(self._state))
        return max(1, self._base + int(seq_len) * self._seq_step)

    # The size is a deterministic geometry function for normal mock entries;
    # snapshot_mock/restore_mock then carry the actual opaque state bytes.
    def snapshot_mock(self, seq_len: int) -> bytes:
        n = self.snapshot_nbytes_mock(seq_len)
        if len(self._state) != n:
            self._state = bytearray(pattern_bytes(n, self.seed + int(seq_len)))
        return bytes(self._state)

    def restore_mock(self, data: bytes, seq_len: int) -> None:
        data = bytes(data)
        expected = self.snapshot_nbytes_mock(seq_len)
        if len(data) != expected:
            raise ValueError(f"FKV5 restore size mismatch: got {len(data)}, expected {expected}")
        self._state = bytearray(data)

    def clone(self) -> "MockFKV5":
        obj = MockFKV5(self._base, self._seq_step, self.seed)
        obj._state = bytearray(self._state)
        return obj


class MockViews:
    """Mock `NativeSlotViews` + `_PrefixSnap`-compatible slot state."""

    def __init__(
        self,
        *,
        kv_quant: int = 1,
        seq_len: int = 4,
        ring: int = 8,
        max_seq: int = 32,
        slot: int = 0,
        seed: int = 0,
        logits_nbytes: int = LOGITS_BYTES,
        draft: bool = True,
        model_sig: Optional[bytes] = None,
        metadata: Optional[dict] = None,
        fkv5_base: int = 24,
        fkv5_step: int = 7,
    ):
        if int(kv_quant) not in (0, 1, 2, 3):
            raise ValueError("kv_quant must be 0, 1, 2 or 3")
        if int(ring) <= 0:
            raise ValueError("ring must be > 0")
        if int(seq_len) < 0 or int(seq_len) > int(max_seq):
            raise ValueError("require 0 <= seq_len <= max_seq")
        self.kv_quant = int(kv_quant)
        self.ring = int(ring)
        self.max_seq = int(max_seq)
        self.slot = int(slot)
        self.pos = int(seq_len)
        self.key: Optional[bytes] = None
        self.metadata: dict = dict(metadata or {})
        self.model_sig = (
            bytes(model_sig) if model_sig is not None else hashlib.sha256(b"mock-model-v1").digest()
        )
        if len(self.model_sig) != 32:
            raise ValueError("model_sig must be 32 bytes")
        self.logits = MockBuffer(pattern_bytes(logits_nbytes, seed + 1))

        self.slide: List[Optional[Tuple[MockBuffer, MockBuffer, int]]] = [None] * N_PASSES
        ring_bytes = self.ring * SLIDE_TOKEN_BYTES
        for i, p in enumerate(SLIDE_PASSES):
            self.slide[p] = (
                MockBuffer(pattern_bytes(ring_bytes, seed + 100 + 2 * i)),
                MockBuffer(pattern_bytes(ring_bytes, seed + 101 + 2 * i)),
                self.ring,
            )

        self.full: List[Any] = [None] * N_PASSES
        for i, p in enumerate(FULL_PASSES):
            if self.kv_quant == 0:
                # Buffers have slot capacity max_seq tokens; capture reads only seq_len.
                size = self.max_seq * SLIDE_TOKEN_BYTES
                self.full[p] = (
                    MockBuffer(pattern_bytes(size, seed + 1000 + 2 * i)),
                    MockBuffer(pattern_bytes(size, seed + 1001 + 2 * i)),
                    self.max_seq,
                )
            elif self.kv_quant == 1:
                size_kv = self.max_seq * Q4_KV_BYTES
                size_sc = self.max_seq * Q4_SCALE_BYTES
                self.full[p] = MockKV4(
                    kq=MockBuffer(pattern_bytes(size_kv, seed + 1000 + 4 * i)),
                    vq=MockBuffer(pattern_bytes(size_kv, seed + 1001 + 4 * i)),
                    ks=MockBuffer(pattern_bytes(size_sc, seed + 1002 + 4 * i)),
                    vs=MockBuffer(pattern_bytes(size_sc, seed + 1003 + 4 * i)),
                    cap=self.max_seq,
                )
            else:
                self.full[p] = MockFKV5(
                    base=fkv5_base + i * fkv5_step,
                    seq_step=8,
                    seed=seed + 1000 + i,
                )

        self.conv: List[List[MockBuffer]] = []
        for p in range(N_PASSES):
            row = []
            for j, sz in enumerate(CONV_SIZES):
                row.append(MockBuffer(pattern_bytes(sz, seed + 4000 + 4 * p + j)))
            self.conv.append(row)

        if draft:
            self.draft_state: Optional[dict] = {
                "ck": [
                    MockBuffer(pattern_bytes(8, seed + 9000)),
                    MockBuffer(pattern_bytes(12, seed + 9001)),
                ],
                "cv": [MockBuffer(pattern_bytes(5, seed + 9002))],
                "mask": [MockBuffer(pattern_bytes(2, seed + 9003))],
                "ctx_len": self.pos,
                "last_tap": 3,
            }
        else:
            self.draft_state = None


def clone_views(views: MockViews) -> MockViews:
    """Deep-copy a MockViews (all buffers, metadata, scalar fields)."""
    nv = MockViews.__new__(MockViews)
    nv.kv_quant = views.kv_quant
    nv.ring = views.ring
    nv.max_seq = views.max_seq
    nv.slot = views.slot
    nv.pos = views.pos
    nv.key = views.key
    nv.metadata = copy.deepcopy(views.metadata)
    nv.model_sig = bytes(views.model_sig)
    nv.logits = views.logits.clone()
    nv.slide = [
        None if e is None else (e[0].clone(), e[1].clone(), e[2]) for e in views.slide
    ]
    full = []
    for e in views.full:
        if e is None:
            full.append(None)
        elif isinstance(e, MockKV4):
            full.append(e.clone())
        elif isinstance(e, MockFKV5):
            full.append(e.clone())
        elif isinstance(e, (tuple, list)):
            full.append(tuple(x.clone() if isinstance(x, MockBuffer) else x for x in e))
        else:
            full.append(copy.deepcopy(e))
    nv.full = full
    nv.conv = [[b.clone() for b in row] for row in views.conv]
    if views.draft_state is None:
        nv.draft_state = None
    else:
        ds = views.draft_state
        nv.draft_state = {
            k: ([b.clone() for b in v] if isinstance(v, list) else copy.deepcopy(v))
            for k, v in ds.items()
        }
    return nv


def raw_view_state(views: MockViews) -> dict:
    """Return a comparable snapshot of raw scalar fields and selected buffers."""
    return {
        "kv_quant": views.kv_quant,
        "ring": views.ring,
        "max_seq": views.max_seq,
        "slot": views.slot,
        "pos": views.pos,
        "key": views.key,
        "metadata": copy.deepcopy(views.metadata),
        "model_sig": bytes(views.model_sig),
    }
