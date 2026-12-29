# Результаты: P0 / P1 и hotfix против cache churn

Прод-стенд: `10.62.6.5`, контейнер `neutrino2`, GPU2 NVIDIA L4 24 GiB,
`fermion-research 0.3.42`, `fermion serve neutrino-2 --parallel 6 --ctx 131k
--temperature 0.2`. Методика canary: greedy `temperature=0`, `top_p=1`,
`reasoning_effort=none`, `max_tokens=16`, streaming `/v1/chat/completions`;
сравнение SSE-дельт, `content`, `usage`, `finish_reason`.

## P1: bit-exactness cold vs warm (RAM, 2026-12-28)

| Кейс | prompt tokens | cached_tokens | source | restore_ms | prefill warm / cold | speedup | bit-exact |
|---|---:|---:|---|---:|---:|---:|---|
| short | 3354 | 3341 | `ram` | 110.4 | 0.088 / 1.178 s | 13.4× | PASS |
| 8K | 7644 | 7631 | `ram` | 118.4 | 0.103 / 2.693 s | 26.1× | PASS |
| 32K | 30414 | 30401 | `ram` | 175.2 | 0.150 / 10.721 s | 71.5× | PASS |
| 131K | 121454 | 121441 | `ram` | 400.0 | 0.280 / 58.9 s | ~210× | PASS |

Concurrent requests, multi-turn, cancel/disconnect, disk spill/hit и повреждённая
запись (cold fallback) — `errors=0`, `restore_failures=0`.

## P0 → P1 → hotfix

- **P0** (`CachedGpuRuntimePool` + `PrefixSnapCodec` + mock views): 6/6
  интеграционных тестов; `/health` показывает `cached_tokens` / `restore_ms` /
  `cache_source`, но реального GPU-снапшота нет.
- **P1** (`RealViewsCodec`): реальные 48 passes + draft state через `_PrefixSnap`;
  исправлен `_env_gb` (раньше игнорировал env → RAM 4 GiB / disk 1 GiB);
  добавлен пропуск дубликата ключа в `_capture_slot`.
- **Hotfix 2026-12-28 ~17:18 UTC** (cache churn / starvation):
  в проде один растущий 25K-чат сохранял новый ~420 MB снапшот на каждый ход
  (133-токеновые ходы, +176 prompt tokens), вытесняя чужие 100K-префиксы;
  синхронный spill под глобальным локом держал слоты занятыми (120+ записей).
  Исправления:
  - не сохранять снапшот, если существующий кэш покрывает все токены кроме
    `FERMION_BATCH_PREFIX_STORE_MIN_ADVANCE=1024`;
  - при сохранении более длинного снапшота удалять более короткие строгие
    префиксы (`FERMION_BATCH_PREFIX_SUPERSEDE=1`);
  - асинхронный spill на диск (фоновый поток, макс. 2, вне лока кэша);
  - бюджеты: RAM **12 GiB** (`prefix_lru`), диск **32 GiB** на host bind mount
    `/datastore/betelgeuse/docker/neutrino2-prefix-cache` →
    `/var/cache/neutrino2-prefix`.
  После деплоя: `stores=6`, `stores_covered_skipped=10`, `superseded_entries=2`,
  `disk_writes=0`, `errors=0`; 33K-ход мэтчится в 3–9 с вместо сохранения каждый раз.

## Прод-метрики (окно 2026-12-29)

- P1 cache: `hits=2741`, `misses=118`, `stores=971`, `errors=0`,
  `restore_failures=0`, `mode=ram+disk`, RAM 11.1 GiB / disk 34.2 GiB.
- Reuse ~92–99% (10-минутные окна 92–98%), `wait_p95=0` по Neutrino.
- Сравнение с 2×L4 Qwen4/Strata и эффект лимитов мощности GPU — в
  `Dept180/Common-Promts/DELEGATION.md` и локальных отчётах RFX-LLM
  (в этот репозиторий пользовательские логи/промпты не включены).

## Воспроизводимость

Оффлайн: `python3 -m unittest discover -s tests -v` (мок-слоты, без GPU и весов).
На проде: `/health` возвращает `parallel.prefix_cache` (счётчики), логи контейнера —
диагностику codec в `/tmp/neutrino2_prefix_cache_p1_codec.log` (ротация 4 MiB,
без токенов промпта и секретов).
