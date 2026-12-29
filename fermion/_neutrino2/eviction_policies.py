#!/usr/bin/env python3
"""Eviction policies for cached_pool.py's RAM prefix-snapshot cache.

Two layers are provided:

1. `EvictionPolicy` classes with an explicit ``add(key, nbytes, ids=..., meta=...)``,
   ``touch(key)`` and ``evict(needed_bytes=..., protected=...)`` interface:
     * `LRUPolicy`                - classic least-recently-used.
     * `PrefixAwareLRUPolicy`     - LRU biased to keep shared/system prefixes and
                                    groups with high aggregate prefix demand.
     * `LFUPolicy`                - least-frequently-used (tie: LRU).
     * `SizeAwareLFUPolicy`       - size-aware/LFU: evicts lowest ``freq / nbytes``
                                    density (GreedyDual-Size-like; prefers small,
                                    frequently used snapshots).

2. `PolicyRamCache` - a drop-in replacement for ``cached_pool.RamLRU`` with the
   exact same public API (``put``, ``lookup_prefix``, ``remove``, ``pop_lru``,
   ``clear``, ``snapshots``, ``max_bytes``, ``total_bytes``, ``evictions``,
   ``__len__``), but backed by one of the policy classes above.  It creates
   entry objects with the same fields cached_pool expects (``key, ids, payload,
   nbytes, used, created, hits, source``).

No GPU / cuda / network calls and no import of cached_pool is required, so the
module can be imported by cached_pool.py or by an external wrapper.

Integration examples
--------------------
Drop-in factory::

    from eviction_policies import PolicyRamCache
    ram = PolicyRamCache(max_bytes, policy="prefix_lru", clock=time.monotonic)

Patch cached_pool.RamLRU for an experiment/replay::

    from eviction_policies import patched_cached_pool_ram_lru
    with patched_cached_pool_ram_lru(cached_pool_module, "size_aware"):
        ... construct CachedGpuRuntimePool / replay_trace.run_replay(...) ...
"""

from __future__ import annotations

import contextlib
import dataclasses
import threading
import time
from collections import OrderedDict
from fractions import Fraction
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple


# ---------------------------------------------------------------------------
# Policy metadata
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class PolicyEntry:
    key: str
    nbytes: int
    ids: Tuple[int, ...] = ()
    meta: Dict[str, Any] = dataclasses.field(default_factory=dict)
    group_key: Any = None
    shared: bool = False
    prefix_len: int = 0
    freq: int = 1
    last_used: float = 0.0
    created: float = 0.0
    seq: int = 0

    def copy(self) -> "PolicyEntry":
        return dataclasses.replace(self, ids=tuple(self.ids), meta=dict(self.meta))


def _derive_group_and_shared(key: str, ids: Optional[Sequence[int]],
                             meta: Optional[Dict[str, Any]]) -> Tuple[Any, bool, int]:
    md = dict(meta or {})
    ids_t = tuple(int(x) for x in (ids or ()))
    prefix_len = int(md.get("prefix_len", md.get("snapshot_tokens", len(ids_t))))
    if "group_id" in md and md["group_id"] is not None:
        group = md["group_id"]
    elif "group" in md and md["group"] is not None:
        group = md["group"]
    elif "prefix_group" in md and md["prefix_group"] is not None:
        group = md["prefix_group"]
    elif ids_t:
        # Conversations sharing the same initial prompt/system prefix share a
        # group even when callers do not pass explicit metadata.
        group = ids_t[: min(len(ids_t), 32)]
    else:
        group = key
    shared = bool(md.get("shared", False) or md.get("system", False) or
                  md.get("shared_prefix", False) or md.get("full_global", False))
    if md.get("group_id") is not None or md.get("prefix_group") is not None:
        shared = True
    return group, shared, prefix_len


# ---------------------------------------------------------------------------
# Base policy
# ---------------------------------------------------------------------------

class EvictionPolicy:
    """Byte-bounded metadata policy with add/touch/evict API.

    Policy instances hold only metadata (no payload).  ``add`` and ``touch``
    return deterministic results; ``evict(needed_bytes)`` returns the list of
    evicted keys in victim order.  ``add`` auto-evicts by default to stay under
    ``max_bytes``; pass ``auto_evict=False`` when the cache wrapper wants to
    free payloads itself before updating the policy.
    """

    name = "base"

    def __init__(self, max_bytes: int, clock: Optional[Callable[[], float]] = None,
                 **kwargs: Any):
        self.max_bytes = max(0, int(max_bytes))
        self._clock = clock if clock is not None else (lambda: 0.0)
        self._records: "OrderedDict[str, PolicyEntry]" = OrderedDict()
        self._total_bytes = 0
        self._seq = 0
        self._evictions = 0
        self._last_evicted: List[str] = []
        self._group_access: Dict[Any, int] = {}
        self._group_active: Dict[Any, int] = {}
        self._lock = threading.RLock()

    # -- helpers -----------------------------------------------------------
    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _now(self) -> float:
        try:
            return float(self._clock())
        except Exception:
            return 0.0

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def evictions(self) -> int:
        return self._evictions

    @property
    def last_evicted(self) -> List[str]:
        return list(self._last_evicted)

    def __len__(self) -> int:
        return len(self._records)

    def __contains__(self, key: str) -> bool:
        return key in self._records

    def keys(self) -> List[str]:
        return list(self._records.keys())

    def get(self, key: str) -> Optional[PolicyEntry]:
        e = self._records.get(key)
        return e.copy() if e is not None else None

    def snapshots(self) -> Dict[str, PolicyEntry]:
        return {k: e.copy() for k, e in self._records.items()}

    def group_access(self, group: Any) -> int:
        return int(self._group_access.get(group, 0))

    def stats(self) -> Dict[str, Any]:
        return {
            "policy": self.name,
            "max_bytes": self.max_bytes,
            "total_bytes": self._total_bytes,
            "entries": len(self._records),
            "evictions": self._evictions,
            "last_evicted": list(self._last_evicted),
        }

    # -- mutation ----------------------------------------------------------
    def add(self, key: str, nbytes: int, *, ids: Optional[Sequence[int]] = None,
            meta: Optional[Dict[str, Any]] = None, auto_evict: bool = True) -> bool:
        nbytes = int(nbytes)
        if nbytes <= 0 or nbytes > self.max_bytes:
            return False
        with self._lock:
            if key in self._records:
                old = self._records.pop(key)
                self._total_bytes -= old.nbytes
                self._group_active[old.group_key] = max(0, self._group_active.get(old.group_key, 1) - 1)
                # updating an existing key is not an eviction; group stats stay
            evicted: List[str] = []
            if auto_evict and self._total_bytes + nbytes > self.max_bytes:
                # evict(needed_bytes) keeps room for an incoming item of
                # `needed_bytes` bytes: total + nbytes <= max.
                evicted = self._evict_locked(nbytes)
            if self._total_bytes + nbytes > self.max_bytes:
                # Cannot fit even after auto eviction (e.g. protected entries);
                # keep the state as it was before this add.
                # (No need to restore old record for the cache-wrapper path; the
                # standalone caller receives False and should not expect rollback
                # of victims already evicted by auto_evict unless needed.)
                if auto_evict:
                    # try one more time without protection (should not happen)
                    pass
                else:
                    # restore old record if auto_evict was disabled and failed
                    # (not reachable under normal capacity accounting)
                    return False
            group, shared, prefix_len = _derive_group_and_shared(key, ids, meta)
            seq = self._next_seq()
            now = self._now()
            rec = PolicyEntry(
                key=key, nbytes=nbytes, ids=tuple(int(x) for x in (ids or ())),
                meta=dict(meta or {}), group_key=group, shared=shared,
                prefix_len=prefix_len, freq=1, last_used=now, created=now, seq=seq,
            )
            self._records[key] = rec
            self._total_bytes += nbytes
            self._group_access[group] = int(self._group_access.get(group, 0)) + 1
            self._group_active[group] = int(self._group_active.get(group, 0)) + 1
            self._last_evicted = evicted
            return True

    def touch(self, key: str) -> bool:
        with self._lock:
            e = self._records.get(key)
            if e is None:
                return False
            e.freq += 1
            e.last_used = self._now()
            e.seq = self._next_seq()
            self._group_access[e.group_key] = int(self._group_access.get(e.group_key, 0)) + 1
            return True

    def remove(self, key: str) -> Optional[PolicyEntry]:
        with self._lock:
            e = self._records.pop(key, None)
            if e is not None:
                self._total_bytes -= e.nbytes
                self._group_active[e.group_key] = max(0, self._group_active.get(e.group_key, 1) - 1)
                return e.copy()
            return None

    def clear(self) -> List[str]:
        with self._lock:
            keys = list(self._records.keys())
            self._records.clear()
            self._total_bytes = 0
            self._group_access.clear()
            self._group_active.clear()
            return keys

    # -- victim selection / eviction --------------------------------------
    def _victim_sort_key(self, e: PolicyEntry) -> Any:
        return (e.last_used, e.seq, e.key)

    def choose_victim(self, protected: Optional[Iterable[str]] = None) -> Optional[str]:
        prot: Set[str] = set(protected or ())
        with self._lock:
            candidates = [e for k, e in self._records.items() if k not in prot]
            if not candidates:
                return None
            best = min(candidates, key=self._victim_sort_key)
            return best.key

    def evict(self, needed_bytes: int = 0, *, protected: Optional[Iterable[str]] = None) -> List[str]:
        """Evict victims.

        * needed_bytes > 0: evict until total_bytes + needed_bytes <= max_bytes.
        * needed_bytes <= 0: evict exactly one victim (if any).
        Returns evicted keys in victim order.
        """
        needed_bytes = int(needed_bytes)
        with self._lock:
            return self._evict_locked(needed_bytes, protected=protected)

    def _evict_locked(self, needed_bytes: int, protected: Optional[Iterable[str]] = None) -> List[str]:
        prot: Set[str] = set(protected or ())
        out: List[str] = []
        if needed_bytes <= 0:
            key = self.choose_victim(prot)
            if key is None:
                return out
            rec = self._records.pop(key)
            self._total_bytes -= rec.nbytes
            self._group_active[rec.group_key] = max(0, self._group_active.get(rec.group_key, 1) - 1)
            self._evictions += 1
            out.append(key)
            self._last_evicted = out
            return out
        while self._total_bytes + needed_bytes > self.max_bytes:
            key = self.choose_victim(prot)
            if key is None:
                break
            rec = self._records.pop(key)
            self._total_bytes -= rec.nbytes
            self._group_active[rec.group_key] = max(0, self._group_active.get(rec.group_key, 1) - 1)
            self._evictions += 1
            out.append(key)
        self._last_evicted = out
        return out


# ---------------------------------------------------------------------------
# Concrete policies
# ---------------------------------------------------------------------------

class LRUPolicy(EvictionPolicy):
    name = "lru"

    def _victim_sort_key(self, e: PolicyEntry) -> Any:
        # smallest recency (oldest) is evicted; seq breaks clock ties
        return (e.last_used, e.seq, e.key)


class PrefixAwareLRUPolicy(EvictionPolicy):
    """LRU that protects shared/system prefixes, otherwise behaves as LRU.

    An entry is considered shared when:
      * its metadata explicitly marks it shared/system/full_global/group_id, or
      * at least two active entries share the same prefix group (derived from
        metadata ``group_id``/``prefix_group`` or from the first 32 token ids).

    Victim is the entry minimizing:
      (shared_rank, group_access, last_used, seq, key)
    where shared_rank is 0 for ordinary entries and 1 for protected shared
    prefixes.  Hence non-shared entries are always evicted before shared ones,
    and LRU order is preserved within each class; among shared-only entries the
    least-used/MRU-aware group and oldest entry go first.  Unlike a plain
    length-priority policy this does not keep arbitrarily long unique
    conversations at the expense of short ones.
    """

    name = "prefix_lru"

    def __init__(self, max_bytes: int, clock: Optional[Callable[[], float]] = None,
                 shared_bonus: float = 1.0, **kwargs: Any):
        super().__init__(max_bytes, clock=clock, **kwargs)
        self.shared_bonus = float(shared_bonus)

    def _is_shared_entry(self, e: PolicyEntry) -> bool:
        return bool(e.shared or self._group_active.get(e.group_key, 0) > 1)

    def _victim_sort_key(self, e: PolicyEntry) -> Any:
        if self._is_shared_entry(e):
            return (self.shared_bonus, int(self._group_access.get(e.group_key, 0)),
                    e.last_used, e.seq, e.key)
        return (0.0, 0, e.last_used, e.seq, e.key)


class LFUPolicy(EvictionPolicy):
    name = "lfu"

    def _victim_sort_key(self, e: PolicyEntry) -> Any:
        return (e.freq, e.last_used, e.seq, e.key)


class SizeAwareLFUPolicy(EvictionPolicy):
    """GreedyDual-Size-like policy: lowest freq/nbytes density is evicted first."""

    name = "size_aware"

    def _victim_sort_key(self, e: PolicyEntry) -> Any:
        density = Fraction(int(e.freq), max(1, int(e.nbytes)))
        return (density, e.last_used, e.seq, e.key)


# Aliases for convenient imports / policy strings.
SizeAwarePolicy = SizeAwareLFUPolicy
PrefixAwareLRU = PrefixAwareLRUPolicy
LRU = LRUPolicy
LFU = LFUPolicy

POLICY_CLASSES: Dict[str, Any] = {
    "lru": LRUPolicy,
    "prefix_lru": PrefixAwareLRUPolicy,
    "prefix_aware_lru": PrefixAwareLRUPolicy,
    "prefix-aware-lru": PrefixAwareLRUPolicy,
    "prefix": PrefixAwareLRUPolicy,
    "prefix-aware": PrefixAwareLRUPolicy,
    "lfu": LFUPolicy,
    "size": SizeAwareLFUPolicy,
    "size_aware": SizeAwareLFUPolicy,
    "size-aware": SizeAwareLFUPolicy,
    "size_aware_lfu": SizeAwareLFUPolicy,
    "size-aware-lfu": SizeAwareLFUPolicy,
    "size_aware_lfu_policy": SizeAwareLFUPolicy,
}


def normalize_policy_name(name: Any) -> str:
    if isinstance(name, type) and issubclass(name, EvictionPolicy):
        return getattr(name, "name", name.__name__)
    s = str(name or "lru").strip().lower().replace(" ", "_")
    if s not in POLICY_CLASSES:
        raise ValueError(f"unknown eviction policy {name!r}; choose from {sorted(set(POLICY_CLASSES))}")
    return s


def make_policy(name: Any = "lru", max_bytes: int = 0, *,
                clock: Optional[Callable[[], float]] = None, **kwargs: Any) -> EvictionPolicy:
    if isinstance(name, EvictionPolicy):
        return name
    s = normalize_policy_name(name)
    cls = POLICY_CLASSES[s]
    return cls(max_bytes, clock=clock, **kwargs)


# ---------------------------------------------------------------------------
# Drop-in RamLRU-compatible cache wrapper
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class CacheEntry:
    key: str
    ids: List[int]
    payload: Any
    nbytes: int
    used: float
    created: float
    hits: int = 0
    source: str = "ram"


class PolicyRamCache:
    """Byte-bounded RAM prefix cache compatible with ``cached_pool.RamLRU``.

    Same methods/signature as RamLRU:
      put(key, ids, payload, nbytes, on_evict=None) -> bool
      lookup_prefix(prompt_ids, key_fn, min_len=1, strict=True) -> CacheEntry|None
      remove(key) -> CacheEntry|None
      pop_lru() -> CacheEntry|None
      clear() -> List[CacheEntry]
      snapshots() -> Dict[str, CacheEntry]
      __len__, max_bytes, total_bytes, evictions
    """

    def __init__(self, max_bytes: int, policy: Any = "lru",
                 clock: Optional[Callable[[], float]] = None, **policy_kwargs: Any):
        self.max_bytes = max(0, int(max_bytes))
        self._clock = clock if clock is not None else time.monotonic
        self.policy = make_policy(policy, self.max_bytes, clock=self._clock, **policy_kwargs)
        self._entries: Dict[str, CacheEntry] = {}
        self.total_bytes = 0
        self.evictions = 0
        self._lock = threading.RLock()
        self._last_evicted: List[str] = []
        self.hits = 0
        self.lookups = 0

    @property
    def policy_name(self) -> str:
        return getattr(self.policy, "name", str(self.policy))

    def __len__(self) -> int:
        return len(self._entries)

    def snapshots(self) -> Dict[str, CacheEntry]:
        with self._lock:
            return dict(self._entries)

    def keys(self) -> List[str]:
        with self._lock:
            return list(self._entries.keys())

    def put(self, key: str, ids: List[int], payload: Any, nbytes: int,
            on_evict: Optional[Callable[[CacheEntry], None]] = None) -> bool:
        nbytes = int(nbytes)
        if nbytes <= 0 or nbytes > self.max_bytes:
            return False
        evicted: List[str] = []
        with self._lock:
            if key in self._entries:
                old = self._entries.pop(key)
                self.total_bytes -= old.nbytes
                self.policy.remove(key)
                if on_evict is not None and old.payload is not payload:
                    on_evict(old)
            if self.total_bytes + nbytes > self.max_bytes:
                victims = self.policy.evict(nbytes, protected={key})
                for vk in victims:
                    old = self._entries.pop(vk, None)
                    if old is None:
                        continue
                    self.total_bytes -= old.nbytes
                    self.evictions += 1
                    evicted.append(vk)
                    if on_evict is not None:
                        on_evict(old)
            now = float(self._clock())
            if not self.policy.add(key, nbytes, ids=list(ids), meta=None, auto_evict=False):
                # Should only happen for invalid sizes already filtered above.
                return False
            entry = CacheEntry(key=key, ids=list(ids), payload=payload, nbytes=nbytes,
                               used=now, created=now, hits=0, source="ram")
            self._entries[key] = entry
            self.total_bytes += nbytes
            self._last_evicted = evicted
            return True

    def lookup_prefix(self, prompt_ids: List[int], key_fn: Callable[[List[int]], str],
                      min_len: int = 1, strict: bool = True) -> Optional[CacheEntry]:
        with self._lock:
            self.lookups += 1
            best: Optional[CacheEntry] = None
            plen = len(prompt_ids)
            for key, e in self._entries.items():
                L = len(e.ids)
                if L < min_len or (strict and L >= plen):
                    continue
                if L > plen:
                    continue
                if prompt_ids[:L] != e.ids:
                    continue
                if key_fn(e.ids) != key:
                    continue
                if best is None or L > len(best.ids) or (
                    L == len(best.ids) and e.used > best.used
                ):
                    best = e
            if best is not None:
                best.used = float(self._clock())
                best.hits += 1
                self.policy.touch(best.key)
                self.hits += 1
            return best

    def remove(self, key: str) -> Optional[CacheEntry]:
        with self._lock:
            e = self._entries.pop(key, None)
            if e is not None:
                self.total_bytes -= e.nbytes
                self.policy.remove(key)
            return e

    def pop_lru(self) -> Optional[CacheEntry]:
        """Remove one victim according to the active policy (compat name)."""
        with self._lock:
            key = self.policy.choose_victim()
            if key is None:
                return None
            e = self._entries.pop(key, None)
            self.policy.remove(key)
            if e is not None:
                self.total_bytes -= e.nbytes
            return e

    def clear(self) -> List[CacheEntry]:
        with self._lock:
            out = list(self._entries.values())
            self._entries.clear()
            self.total_bytes = 0
            self.policy.clear()
            return out

    def set_policy(self, policy: Any, **policy_kwargs: Any) -> None:
        """Switch eviction policy while keeping current entries."""
        with self._lock:
            newp = make_policy(policy, self.max_bytes, clock=self._clock, **policy_kwargs)
            for key, e in self._entries.items():
                if not newp.add(key, e.nbytes, ids=list(e.ids), meta=None, auto_evict=False):
                    raise RuntimeError(f"new policy cannot hold entry {key!r}")
            self.policy = newp

    def stats(self) -> Dict[str, Any]:
        return {
            "policy": self.policy_name,
            "max_bytes": self.max_bytes,
            "total_bytes": self.total_bytes,
            "entries": len(self._entries),
            "evictions": self.evictions,
            "hits": self.hits,
            "lookups": self.lookups,
            "last_evicted": list(self._last_evicted),
            "policy_stats": self.policy.stats(),
        }


def make_ram_cache(max_bytes: int, policy: Any = "lru",
                   clock: Optional[Callable[[], float]] = None, **kwargs: Any) -> PolicyRamCache:
    return PolicyRamCache(max_bytes, policy=policy, clock=clock, **kwargs)


@contextlib.contextmanager
def patched_cached_pool_ram_lru(cached_pool_module: Any, policy: Any = "lru",
                                clock: Optional[Callable[[], float]] = None,
                                **policy_kwargs: Any):
    """Temporarily replace `cached_pool.RamLRU` with a policy-backed cache.

    cached_pool constructs its RAM store as ``RamLRU(max_bytes, clock=clock)``;
    the replacement has the same signature and forwards to PolicyRamCache.
    """
    original = getattr(cached_pool_module, "RamLRU")

    def _factory(max_bytes: int, clock: Optional[Callable[[], float]] = None):
        return PolicyRamCache(max_bytes, policy=policy,
                              clock=clock if clock is not None else time.monotonic,
                              **policy_kwargs)

    cached_pool_module.RamLRU = _factory
    try:
        yield _factory
    finally:
        cached_pool_module.RamLRU = original


__all__ = [
    "PolicyEntry", "CacheEntry", "EvictionPolicy",
    "LRUPolicy", "PrefixAwareLRUPolicy", "LFUPolicy", "SizeAwareLFUPolicy",
    "LRU", "LFU", "PrefixAwareLRU", "SizeAwarePolicy",
    "POLICY_CLASSES", "normalize_policy_name", "make_policy",
    "PolicyRamCache", "make_ram_cache", "patched_cached_pool_ram_lru",
]
