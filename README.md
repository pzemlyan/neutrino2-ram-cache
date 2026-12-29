# Neutrino-2 RAM/disk prefix cache patch

Additive, no-`.so`-rebuild host-RAM + disk prefix snapshot cache for **Neutrino-2**
(`fermion-research` 0.3.42) running in CUDA batch mode
(`fermion serve neutrino-2 --parallel N`).

In upstream batch mode (`GpuRuntimePool` / `GpuBatchCore`) the prefix cache lives
only in VRAM, and the single-slot RAM/disk spill settings
(`COLLIDER_PREFIX_CACHE_DIR`, `FERMION_CONV_SPILL_GB`, …) have no effect:
after an eviction or a server restart a 121K-token shared prefix has to be
re-prefilled from scratch (~59 s on one L4). This patch captures the live slot
state (`_PrefixSnap` / `NativeSlotViews`, all 48 passes + speculative draft
state) into a host-RAM LRU with asynchronous disk spill, and restores it into
whichever slot is acquired next.

**Production status:** deployed on `neutrino2` (L4, `--parallel 6 --ctx 131k`)
since 2026-12-28. Bit-exact warm-vs-cold output verified on 3.3K / 8K / 32K /
121K-token prompts; `errors=0`, `restore_failures=0`; reuse ~92–99%, queue wait 0.

## Contents

| Path | Purpose |
|---|---|
| `fermion/_neutrino2/batch_prefix_cache.py` | `CachedGpuRuntimePool` wrapper: feature flag, RAM LRU, disk spill, churn hotfix |
| `fermion/_neutrino2/real_views_codec.py` | Real GPU codec (`RealViewsCodec`) over `_PrefixSnap` / `NativeSlotViews` / `CudaBuffer` |
| `fermion/_neutrino2/eviction_policies.py` | LRU / prefix-aware LRU / LFU / size-aware LFU policies |
| `fermion/_neutrino2/n2rmkv1.py` | Self-describing, SHA-256-checked snapshot container format (`N2RMKV1`) |
| `fermion/_neutrino2/prefix_snap_codec.py` | Bridge between `n2rmkv1` sections and `cached_pool` codec protocol |
| `fermion/_neutrino2/prefix_snap_sections.py` | Portable, bit-exact `_PrefixSnap` section layout (pure Python) |
| `patches/server_prefix_cache.diff` | 11-line feature-gated patch for upstream `fermion/_neutrino2/server.py` |
| `scripts/install.sh` | Install modules into the fermion venv and apply the `server.py` patch |
| `deploy/docker-compose.snippet.yml` | Environment variables and bind mounts |
| `tests/` | Offline mock-slot integration tests (no GPU, no model weights) |
| `docs/` | Architecture, measurements, license analysis |

## Quick start (Docker, tested on `fermion-neutrino2:latest` / 0.3.42)

1. Put the cache on a host path with enough free space (RAM budget + disk budget;
   `/tmp` inside the container is often on a nearly full root FS):

   ```sh
   mkdir -p /var/cache/neutrino2-prefix
   ```

2. Mount the modules and set the environment (see `deploy/docker-compose.snippet.yml`):

   ```yaml
   volumes:
     - /path/to/this/repo/fermion/_neutrino2/batch_prefix_cache.py:/opt/fermion/lib/python3.12/site-packages/fermion/_neutrino2/batch_prefix_cache.py:ro
     - /path/to/this/repo/fermion/_neutrino2/eviction_policies.py:/opt/fermion/lib/python3.12/site-packages/fermion/_neutrino2/eviction_policies.py:ro
     - /path/to/this/repo/fermion/_neutrino2/real_views_codec.py:/opt/fermion/lib/python3.12/site-packages/fermion/_neutrino2/real_views_codec.py:ro
     - /var/cache/neutrino2-prefix:/var/cache/neutrino2-prefix
   environment:
     - FERMION_BATCH_PREFIX_CACHE=1
     - FERMION_BATCH_PREFIX_CODEC=fermion._neutrino2.real_views_codec:RealViewsCodec
     - FERMION_BATCH_RAM_POLICY=prefix_lru
     - FERMION_BATCH_RAM_CACHE_GB=12
     - FERMION_CONV_SPILL_GB=32
     - FERMION_CONV_CACHE_MAX_TOKENS=131072
     - FERMION_BATCH_PREFIX_STORE_MIN_ADVANCE=1024
     - FERMION_BATCH_PREFIX_SUPERSEDE=1
     - COLLIDER_PREFIX_CACHE_DIR=/var/cache/neutrino2-prefix
   ```

3. Patch upstream `server.py` once inside the image (alternative to mounting a
   pre-patched `server.py`):

   ```sh
   ./scripts/install.sh /opt/fermion/lib/python3.12/site-packages/fermion/_neutrino2
   ```

   With `FERMION_BATCH_PREFIX_CACHE` unset, upstream `GpuRuntimePool` is used
   unchanged — the patch is a transparent pass-through.

4. Run offline tests:

   ```sh
   python3 -m unittest discover -s tests -v
   ```

## Key environment variables

| Variable | Default | Meaning |
|---|---:|---|
| `FERMION_BATCH_PREFIX_CACHE` | off | `1` / `true` / `yes` selects `CachedGpuRuntimePool` |
| `FERMION_BATCH_PREFIX_CODEC` | none | `module:Class` implementing `encode/decode/free` |
| `FERMION_BATCH_RAM_POLICY` | `prefix_lru` | RAM eviction policy |
| `FERMION_BATCH_RAM_CACHE_GB` | 4 | Host RAM snapshot budget (GiB) |
| `FERMION_CONV_SPILL_GB` | 1 | Disk spill budget (GiB) |
| `FERMION_CONV_CACHE_MAX_TOKENS` | 49152 | Max snapshot length; set ≥ context (131072 for 131k) |
| `FERMION_BATCH_PREFIX_STORE_MIN_ADVANCE` | 1024 | Skip near-duplicate store if cached prefix covers all but N tokens |
| `FERMION_BATCH_PREFIX_SUPERSEDE` | off | Drop shorter strict-prefix snapshots when a longer one is stored |
| `COLLIDER_PREFIX_CACHE_DIR` | `/tmp/…` | Disk spill directory (must be host-mounted) |

## Known limitations

- Tied to the `fermion-research` 0.3.42 runtime layout (48 passes, `kv_quant=1`
  4-bit, `ring=1024`, `max_seq=131072`, `_PrefixSnap` / `NativeSlotViews`);
  verify on a canary before upgrading Fermion.
- `max_input_tokens=131072` (131K context). Very long prompts (>100K with
  heavy churn) still need a large RAM/disk budget.
- Disk spill is asynchronous (background thread, max 2); a corrupted entry
  falls back to a cold prefill cleanly (`restore_failures` counter).
- Does **not** change any closed `.so` or model weights.

## Авторство / AI attribution

Идея и допуск к продакшену — **Peter Zemlyanukha (`pzemlyan`)**. **Всё остальное
(код, тесты, документация, лицензионный анализ, подготовка репозиториев)
выполнено AI-агентом** OpenCode (Glimmer) с делегированием части задач
субагенту Neutrino-2; человек не писал код вручную. Подробно —
[`AI_ATTRIBUTION.md`](AI_ATTRIBUTION.md).

## License

**Apache-2.0** for our original code, patch and documentation (see `LICENSE`,
`NOTICE`, `docs/LICENSE_NOTES.md`). This repository does **not** include
Neutrino-2 weights, the Fermion SDK, or compiled runtime libraries, which are
governed by the **Fermion Community License 1.1** (copied for reference in
`third_party/`). Running this patch with Neutrino-2 Materials requires
compliance with FCL 1.1, including the "Powered by Neutrino, Fermion Research"
attribution and the publication naming requirement.

---

### Кратко по-русски

Аддитивный патч к батч-режиму Neutrino-2 (`--parallel > 1`): кэш префиксов в
host RAM + асинхронный сброс на диск поверх существующих нативных API
(`_PrefixSnap`, `.so` не трогаются). На проде с 2026-12-28: bit-exact warm/cold
на 3.3K–121K, reuse 92–99%, 0 ошибок. Лицензия нашего кода и патча —
**Apache-2.0** (совместима с upstream `fermion-research` Apache-2.0);
веса/скомпилированный рантайм Neutrino-2 остаются под **Fermion Community
License 1.1** и в репозиторий не входят.
