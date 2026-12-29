# Архитектура патча

## Зачем

В CUDA batch-режиме (`--parallel > 1`) `fermion-research 0.3.42` использует
`GpuRuntimePool` / `GpuBatchCore`. Внутри VRAM есть живой префикс-кэш, но
настройки сброса снапшотов в host RAM / disk для однослотового рантайма
(`COLLIDER_PREFIX_CACHE_DIR`, `FERMION_CONV_SPILL_GB`, …) в батч-режиме не
активны: `/health` отдаёт `prefix_cache_active: false`, `prefix_cache_file: null`,
а после рестарта или вытеснения длинный общий префикс пересчитывается заново.

## Слои

```
OpenAI API (server.py)                       [Apache-2.0, 11-строчный дифф]
  └─ FERMION_BATCH_PREFIX_CACHE=1
       CachedGpuRuntimePool                   [batch_prefix_cache.py]
         ├─ RAM LRU (prefix_lru / LFU / size-aware LFU)   [eviction_policies.py]
         ├─ disk spill (async, max 2 threads)             [COLLIDER_PREFIX_CACHE_DIR]
         ├─ churn guard: skip near-duplicate, supersede shorter prefixes
         └─ codec protocol: encode/decode/free
              RealViewsCodec                  [real_views_codec.py]
                ├─ capture: core._views[slot] → _PrefixSnap(48 passes + draft)
                │            → CudaBuffer.to_numpy() → sections
                ├─ restore: validate → CudaBuffer.copy_from_host()
                │            → _PrefixSnap.restore_into_slot()
                │            → BatchedDraftHead.restore_slot()
                │            → n2_set_slot_pos + slot metadata
                └─ errors → reset slot metadata → False → cold fallback
              [опционально, оффлайн/мок]
                PrefixSnapCodec → prefix_snap_sections → n2rmkv1 (N2RMKV1)
```

## Ключевые инварианты `RealViewsCodec`

- **Строгий префикс**: `matched_len < len(prompt)`, поэтому logits в снапшот не
  попадают (проверено декомпиляцией `_cuda_rt`: `_PrefixSnap.restore_into_slot`
  logits не читает).
- **Валидация до записи в GPU**: формат `N2RVIEWS1`, `model_sig`, `kv_quant=1`,
  `ring=1024`, `max_seq=131072`, `seq_len == len(ids)`, `n_passes=48`, наличие и
  размеры всех 314 секций, presence draft state.
- **Снимок на `_release`**: до вызова оригинального `_release(i)`, пока
  `_busy[i] == True` и `rt._ahead` пуст; иначе другой поток успеет переиспользовать слот.
- **Восстановление метаданных**: `core.slot_ids[slot]`, `rt._ids`,
  `rt._cached_ids`, `rt.prefix_hint = 0`, `n2_set_slot_pos(handle, slot, S)` —
  штатный `_start_prefill` продолжает префикс без изменений в `.so`.
- **Чистый откат**: при любой ошибке временные буферы освобождаются, метаданные
  слота сбрасываются, возвращается `False` → cold prefill.

## Геометрия (наблюдение интерфейса 0.3.42)

- `N_PASSES = 48`; полные проходы `p % 6 == 5` → `[5, 11, 17, 23, 29, 35, 41, 47]` (8);
  40 sliding-window проходов через `n2rt_pf_ring_read`, `ring=1024`, `kv_quant=1` (4-bit),
  `k4v2` (`kq/vq/ks/vs`), 48×4 conv-буферов.
- Сырая раскладка slot-conv используется и для decode, и для снапшота;
  transpose выполняется только внутри `NativePrefillState` на время prefill.

## Cache churn: почему нужны guard'ы

Растущий диалог даёт новый снапшот каждый ход. Без ограничений:
1. RAM заполняется почти одинаковыми копиями одного и того же диалога,
   вытесняя чужие длинные префиксы;
2. синхронный spill под глобальным локом блокирует слоты.

Решение: `FERMION_BATCH_PREFIX_STORE_MIN_ADVANCE=1024`,
`FERMION_BATCH_PREFIX_SUPERSEDE=1`, асинхронный spill вне лока.
Подробные цифры — `docs/RESULTS.md`.
