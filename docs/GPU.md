# GPU-бэкенд (Vulkan compute)

VULPES умеет обучать LLaMA на GPU через Vulkan compute (RTX 5060, 8 ГБ).
CPU-бэкенд остаётся нетронутым: без флага `--gpu` всё работает как раньше
(чистый Rust / OpenBLAS, тег `cpu-backend-v1`).

## Запуск

```powershell
vulpes train --config configs\ru-base-32m.kv --tokens models\ru_32m_train.ids ^
  --tokenizer models\ru_base.vbt --val-data models\ru_base_val.txt --text ^
  --resume models\ru-base-32m-trained.vpm --steps 3333 --lr 7e-4 --warmup 300 ^
  --batch 64 --gpu --gpu-micro-batch 8 ^
  --save-every 200 --eval-every 1000 --log-every 20 --save-best ^
  --log models\ru_32m.csv --out models\ru-base-32m-trained.vpm
```

Нужен только установленный драйвер Vulkan (`vulkan-1.dll`); библиотека
загружается динамически (`LoadLibraryW`), внешних крейтов нет. SPIR-V шейдеры
лежат рядом с исходниками (`crates/vulpes-gpu/shaders/*.spv`, компиляция:
`glslc -O --target-env=vulkan1.1 file.comp -o file.spv`).

## Что внутри

- `crates/vulpes-gpu/src/vk.rs` — минимальная обёртка Vulkan: устройство,
  device-local буферы + staging загрузка/выгрузка, пул descriptor-сетов,
  compute-пайплайны с push-константами, одна записывающая command buffer.
- `crates/vulpes-gpu/shaders/` — GLSL compute-ядра:
  - `gemm_nn/nt/tn` — тайловые 64×64×16 (16×16 потоков × 4×4), батчевые,
    со strides/смещениями, `C = alpha*A*B + beta*C` (beta=1 копит градиенты весов);
  - `rmsnorm_fwd/bwd`, `swiglu`, `swiglu_bwd`, `rope_fwd/bwd`,
    `split_heads/merge_heads/repeat_kv(_bwd)`, `attn_softmax_causal`,
    `attn_delta`, `attn_ds`, `ce_fwd` (in-place probs + loss rows), `ce_bwd`,
    `embed_fwd/bwd`, `sumsq_partial` + `norm_scale` (глобальный grad clip),
    `adamw` (один диспатч на все 32.4M параметров).
- `crates/vulpes-gpu/src/llama.rs` — полный шаг обучения: веса/грады/AdamW
  m,v в четырёх плоских буферах (порядок = `model.param_list()`), ручной
  backward для LLaMA (attention P сохраняется из forward, как в CPU-версии
  не пересчитывается), микробатчи по `--gpu-micro-batch` с накоплением градиентов.
- `crates/vulpes-cli/src/gpu_train.rs` — цикл обучения для `train --gpu`:
  тот же сэмплинг данных, LR-расписание, логи, eval, чекпоинты и `.opt`
  (VULPESO2) — чекпоинты и оптимизатор совместимы с CPU-прогоном 1:1.

## Проверка корректности

- `cargo test -p vulpes-gpu --test kernels` — каждое ядро против наивного CPU:
  GEMM (nn/nt/tn, батчи, strides, alpha/beta), rmsnorm fwd/bwd, swiglu fwd/bwd,
  rope fwd/bwd, softmax/dS, CE fwd/bwd, embed fwd/bwd, sumsq/norm/adamw.
- `cargo test -p vulpes-gpu --test parity` — шаг обучения крошечной LLaMA
  (2 слоя, dim 64) против CPU autograd + AdamW: loss 4.892873 vs 4.892872,
  градиенты совпадают (< 5e-5 отн.), веса после AdamW — в пределах ошибки
  знака у околонулевых градиентов.
- Параллельный прогон 32M из одного чекпоинта (step 600→601, batch 64):
  CPU `loss 3.2693` == GPU `loss 3.2693`.

## Скорость (RTX 5060, 32.41M, batch 64, micro-batch 8, ctx 384)

| бэкенд | tok/s | шаг (64×384 токенов) | эпоха 71.1M |
|---|---|---|---|
| CPU OpenBLAS, 8 воркеров | ~1300–1700 | ~15–19 с | ~12–15 ч |
| **GPU Vulkan** | **~22 000** | **~1.10 с** | **~55 мин** |

После warp-softmax (32 потока на строку, subgroup-reduce): 0.98 → 0.17 мс на
слой; шаг 1.15 → ~1.10 с (~22.3k tok/s). Tensor-core эксперимент
(`VK_KHR_cooperative_matrix`, fp16) — в `bench/coop/README.md`: изолированный
цикл mma даёт 21–47 TFLOPS, но полноценный coop-GEMM с глобальными загрузками
пока медленнее fp32-ядра (нужен AMP-путь с fp16-буферами и double-buffering).

Профиль GPU-шага (8 микробатчей): ~0.15 с на микробатч, из них ~0.10 с —
запись и разбор очереди CPU (диспатчи), ~0.05 с — реальный GPU-счёт.
Ядра по отдельности: линейный GEMM 3072×1024×384 — 0.30 мс (7.5 TFLOPS),
LM-head 3072×4096×384 — 1.17 мс, softmax attention — 0.98 мс, swiglu 3.1M —
0.08/0.19 мс, rmsnorm — 0.02/0.04 мс, adamw 32.4M — 2.4 мс.
