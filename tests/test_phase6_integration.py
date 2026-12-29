#!/usr/bin/env python3
"""Offline integration tests: batch_prefix_cache + fastpath codec + policies + patch."""

from __future__ import annotations

import importlib
import pathlib
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
MODS = ROOT / "fermion" / "_neutrino2"
for p in (str(HERE), str(MODS)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Expose the repo's modules under the same package path as the installed
# fermion-research runtime, so dynamic imports resolve to one module instance.
import types  # noqa: E402
for pkg_name, pkg_path in (("fermion", ROOT / "fermion"), ("fermion._neutrino2", MODS)):
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(pkg_path)]
    sys.modules.setdefault(pkg_name, pkg)

cp = importlib.import_module("fermion._neutrino2.batch_prefix_cache")  # noqa: E402
ep = importlib.import_module("fermion._neutrino2.eviction_policies")  # noqa: E402
codec = importlib.import_module("fermion._neutrino2.n2rmkv1")  # noqa: E402
psc = importlib.import_module("fermion._neutrino2.prefix_snap_codec")  # noqa: E402
pss = importlib.import_module("fermion._neutrino2.prefix_snap_sections")  # noqa: E402
from mock_slot import MockViews  # noqa: E402


class MockPool6:
    def __init__(self, *args, slots=6, **kwargs):
        self.slots = int(slots)
        self.busy = [False] * self.slots
        self.cond = threading.Condition()
        self.views = [MockViews(kv_quant=1, seq_len=2, ring=8, max_seq=32,
                                slot=i, seed=i + 1) for i in range(self.slots)]
        self._rr = 0
        self.model_name = "phase6-mock"
        self.kv_mode = "k4v2"

    def _pick(self, ids):
        for off in range(self.slots):
            i = (self._rr + off) % self.slots
            if not self.busy[i]:
                self._rr = (i + 1) % self.slots
                return i
        return -1

    def _acquire(self, ids):
        with self.cond:
            while True:
                slot = self._pick(ids)
                if slot >= 0:
                    self.busy[slot] = True
                    return slot
                self.cond.wait(timeout=0.05)

    def _release(self, i):
        with self.cond:
            self.busy[int(i)] = False
            self.cond.notify_all()

    def close(self):
        return None

    @property
    def _cached_ids(self):
        return []

    def health(self):
        return {"slots": self.slots, "busy_slots": sum(self.busy), "waiting_requests": 0}

    def generate_stream(self, prompt_ids, *args, **kwargs):
        ids = list(prompt_ids)
        slot = self._acquire(ids)
        try:
            v = self.views[int(slot)]
            v.pos = len(ids)
            v.tokens = list(ids)
            for tok in (7, 8):
                v.pos += 1
                v.tokens.append(tok)
                yield tok, "", {"prompt_tokens": len(ids),
                                "prefill_new_tokens": len(ids),
                                "completion_tokens": 1}
        finally:
            self._release(slot)


class Phase6IntegrationTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def _make_pool(self, *, codec_obj=None, ram_policy="prefix_lru", ram_bytes=200_000_000):
        class Wrapped(cp.CachedGpuRuntimePool, MockPool6):
            pass
        cfg = cp.CacheConfig(
            enabled=True, ram_bytes=ram_bytes, disk_bytes=0,
            disk_dir=self.tmp, min_tokens=2, max_tokens=64,
            ram_policy=ram_policy, disk_min_free_bytes=0)
        return Wrapped(config=cfg, codec=codec_obj, slots=6, model_sig="phase6-model|k4v2")

    def test_imports_and_branch_files_present(self):
        mods = ROOT / "fermion" / "_neutrino2"
        for name in ("batch_prefix_cache.py", "real_views_codec.py", "n2rmkv1.py",
                     "prefix_snap_codec.py", "prefix_snap_sections.py", "eviction_policies.py"):
            self.assertTrue((mods / name).exists(), name)
        self.assertTrue((ROOT / "patches" / "server_prefix_cache.diff").exists())
        self.assertTrue(hasattr(codec, "encode") and hasattr(codec, "decode_fast"))
        self.assertTrue(hasattr(psc, "PrefixSnapCodec"))
        self.assertTrue(hasattr(pss, "capture_from_views_mock"))

    def test_native_policy_ram_cache_no_monkeypatch_adapter(self):
        self.assertIs(cp.RamLRU.__name__, "RamLRU")
        pool = self._make_pool(ram_policy="prefix_lru")
        self.assertIsInstance(pool._ram, ep.PolicyRamCache)
        self.assertEqual(pool._ram.policy_name, "prefix_lru")
        pc = pool.health()["prefix_cache"]
        self.assertEqual(pc["ram_policy"], "prefix_lru")
        # internal fallback still possible
        pool_builtin = self._make_pool(ram_policy="internal")
        self.assertIsInstance(pool_builtin._ram, cp.RamLRU)
        self.assertEqual(pool_builtin.health()["prefix_cache"]["ram_policy"], "internal")
        pool_builtin.close()
        pool.close()

    def test_full_stack_fastpath_codec_and_policy_hit(self):
        probe = self._make_pool(ram_policy="prefix_lru")
        views = probe.views[0]
        codec_obj = psc.PrefixSnapCodec(
            views_getter=lambda slot, pool: views,
            verify_mode="fast", zero_copy=True, restore_mode="direct")
        # use the same views via pool getter; pool not strictly needed by codec except hash
        pool = self._make_pool(codec_obj=codec_obj, ram_policy="prefix_lru")
        # point codec at the pool's slot views
        codec_obj.views_getter = lambda slot, p: p.views[int(slot)]

        out1 = list(pool.generate_stream([1, 2]))
        self.assertEqual(len(out1), 2)
        self.assertEqual(out1[0][2]["cache_source"], "cold")
        pc = pool.health()["prefix_cache"]
        self.assertEqual(pc["stores"], 1)
        self.assertEqual(pc["errors"], 0)
        self.assertEqual(pc["ram_policy"], "prefix_lru")
        self.assertGreater(codec_obj.stats["encodes"], 0)

        out2 = list(pool.generate_stream([1, 2, 7, 8, 9]))
        self.assertEqual(len(out2), 2)
        st = out2[0][2]
        self.assertEqual(st["cache_source"], "ram")
        self.assertEqual(st["cached_tokens"], 4)
        self.assertGreaterEqual(st["restore_ms"], 0.0)
        self.assertEqual(pool.health()["prefix_cache"]["hits"], 1)
        self.assertEqual(codec_obj.stats["decodes_ok"], 1)
        self.assertEqual(codec_obj.stats["decodes_failed"], 0)
        # fast/direct path was actually used (not full PSS path)
        self.assertGreaterEqual(codec_obj.stats.get("fast_decodes", 0), 1)
        self.assertTrue(all(not b for b in pool.busy))
        pool.close()
        probe.close()

    def test_policy_ram_cache_eviction_with_pool(self):
        class ByteCodec:
            def __init__(self):
                self.frees = 0

            def encode(self, slot, ids, pool):
                return b"X" * 64

            def decode(self, payload, slot, ids, pool):
                return True

            def free(self, payload):
                self.frees += 1

        codec_obj = ByteCodec()
        # 64-byte payloads, 128-byte budget => 2 entries, constant eviction
        pool = self._make_pool(codec_obj=codec_obj, ram_policy="prefix_lru", ram_bytes=128)
        for i in range(5):
            list(pool.generate_stream([100 + i, i]))
        pc = pool.health()["prefix_cache"]
        self.assertEqual(pc["ram_policy"], "prefix_lru")
        self.assertGreaterEqual(pc["ram_evictions"], 1)
        self.assertEqual(pc["ram_entries"], 2)
        self.assertLessEqual(pc["ram_bytes"], 128)
        self.assertGreaterEqual(codec_obj.frees, 1)
        self.assertEqual(pc["errors"], 0)
        pool.close()

    def test_n2rmkv1_fast_and_full_decode_equivalent(self):
        import hashlib
        key = hashlib.sha256(b"phase6-test").digest()
        ids = [11, 22, 33, 44]
        snap = codec.Snapshot(
            key_hash=key, kv_quant=0, ring=1024, max_seq=1024, seq_len=len(ids),
            token_ids=list(ids), metadata={"phase": 6}, logits=b"",
            slide={p: (b"K" * 4, b"V" * 4) for p in codec.SLIDE_PASSES},
            full={p: (b"K" * 8, b"V" * 8) for p in codec.FULL_PASSES},
            conv=[[b"c" * 4] * 4 for _ in range(codec.N_PASSES)])
        blob = codec.encode(snap)
        full = codec.decode(blob, expected_key_hash=key)
        fast = codec.decode_fast(blob, key, zero_copy=True)
        self.assertEqual(full.token_ids, ids)
        self.assertEqual(list(fast.token_ids), ids)
        self.assertEqual(bytes(fast.full[codec.FULL_PASSES[0]][0]), b"K" * 8)

    def test_server_patch_selects_pool_under_feature_flag(self):
        patch_text = (ROOT / "patches" / "server_prefix_cache.diff").read_text()
        self.assertIn("CachedGpuRuntimePool", patch_text)
        self.assertIn("FERMION_BATCH_PREFIX_CACHE", patch_text)
        self.assertIn("GpuRuntimePool", patch_text)
        # Dry-run against a pristine upstream server.py if available locally.
        orig = pathlib.Path("/tmp/opencode/re/_neutrino2/server.py")
        if orig.exists():
            tree = self.tmp / "tree" / "fermion" / "_neutrino2"
            tree.mkdir(parents=True)
            shutil.copy2(orig, tree / "server.py")
            r = subprocess.run(["patch", "-p1", "--dry-run", "-d", str(self.tmp / "tree")],
                               input=patch_text, text=True, capture_output=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
