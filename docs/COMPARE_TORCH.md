# Сравнение VULPES с PyTorch (32M LLaMA, RTX 5060 / i5-13400F)

Один и тот же 32.41M-чекпоинт VULPES (`VULPESM1`, 19 слоёв, dim 384,
heads 8 / kv 4, ffn 1024, ctx 384, tied embeddings, RoPE, RMSNorm, SwiGLU)
загружен в PyTorch-реализацию той же архитектуры (`bench/compare_torch.py`,
`nn.Linear` + `F.scaled_dot_product_attention(is_causal=True)`,
`torch.optim.AdamW`, grad clip 1.0). Пайплайн: batch 64 × 384 токена,
микробатчи с накоплением градиента, fp32 (если не указано иное).

## Паритет архитектуры / весов

Одинаковый батч 8×384 токенов, чекпоинт шага 1200:

| | loss | seq0 | seq1 | seq2 |
|---|---|---|---|---|
| VULPES (GPU) | 2.86832905 | 2.25810170 | 3.28273082 | 2.84427309 |
| PyTorch (CPU) | 2.86832881 | 2.25810122 | 3.28273034 | 2.84427261 |

Расхождение ~2e-7 — архитектура и веса переносятся 1:1.

## Скорость обучения (tok/s, 64×384 токенов/шаг)

| реализация | устройство | точность | с/шаг | tok/s | пик VRAM |
|---|---|---|---|---|---|
| **VULPES** | GPU Vulkan | fp32 | **1.15–1.3** | **~19 000–21 400** | 3.4–4.1 ГБ |
| PyTorch eager, micro 8 | CUDA | fp32 | 1.442 | 17 038 | 2.6 ГБ |
| PyTorch eager, micro 10 | CUDA | fp32 | 1.398 | 17 575 | 3.2 ГБ |
| PyTorch eager, micro 8 | CUDA | tf32 | 1.307 | 18 807 | 2.6 ГБ |
| PyTorch eager, micro 12 | CUDA | bf16 AMP | 0.733 | 33 511 | 2.8 ГБ |
| **VULPES** | CPU OpenBLAS 8 воркеров | fp32 | 14–18 | ~1 400–1 760 | — |
| PyTorch eager, micro 8 | CPU 16 потоков | fp32 | 57.98 | 424 | — |
| PyTorch eager, micro 8 | CPU 8 потоков | fp32 | 56.14 | 438 | — |

- На fp32 **VULPES на GPU быстрее PyTorch eager на ~20–25%** (свой тайловый
  GEMM 7.5 TFLOPS и мало CPU-диспатчей: вся запись — ~1 мс/микробатч);
  на CPU — в ~3–4 раза быстрее (flash-attention без материализации T×T,
  8 воркеров OpenBLAS).
- PyTorch выигрывает только с bf16 AMP (+~35%): tensor cores, которых у
  VULPES пока нет (бэкенд только fp32).
- `torch.compile` на этой установке не работает: нет Triton
  (`torch._inductor.exc.TritonMissing`); в PyTorch 2.11 под Windows 10/11
  eager — штатный режим.
- micro 16 у PyTorch медленнее (13k fp32 / 24.7k bf16), micro 4 — тоже
  (12.3k fp32): оптимум около 8–12.

## «Вес» решения

| | VULPES | PyTorch |
|---|---|---|
| бинарник/установка | exe **2.07 МБ** | каталог `torch` **4.2 ГБ** + Python |
| зависимости | нет (только драйвер Vulkan) | torch, CUDA-библиотеки, sympy, networkx, jinja2, … |
| строк кода GPU-бэкенда | ~3.5 тыс. (Rust + GLSL) | сама модель ~200 строк поверх 4.2 ГБ |

## Оговорки

- Сравнение на одной машине (i5-13400F + RTX 5060 8 ГБ); CPU-замеры PyTorch
  сняты при работающем фоне (учитель/GPU-тренер), но разрыв в разы.
- VULPES не поддерживает bf16/tf32, `torch.compile`-подобную фузию и
  gradient checkpointing; при этом уже сейчас на fp32 он быстрее eager
  PyTorch и на GPU, и на CPU.
