# VULPES

Система обучения языковых моделей с нуля: свой тензорный движок, свой автоград, свой BPE-токенизатор, свой тренер и экспорт в GGUF. Без PyTorch, без внешних зависимостей — только Rust (плюс C и x86-64 ассемблер для горячих ядер).

Модели — архитектура **LLAMA** (RMSNorm, RoPE, GQA, SwiGLU), экспорт в **GGUF v3** с токенизатором `gpt2`, совместимый с `llama.cpp` и, следовательно, с **Minerva**.

## Что уже работает

| Компонент | Крейт | Статус |
|---|---|---|
| Тензоры + AVX2/FMA GEMM (Rust intrinsics), пул потоков | `vulpes-core` | готово |
| C + x86-64 ASM ядра (`--features native-kernels`) | `csrc/`, `asm/` | собираются clang'ом, тесты проходят |
| Reverse-mode autograd (17 операций) | `vulpes-core` | gradcheck: 100 координат, max rel err 0.0083 |
| Byte-level BPE (обучение, encode/decode, specials) | `vulpes-tokenizer` | готово |
| LLAMA-модель, KV-кэш, чекпоинты `.vpm`, сэмплирование (top-k/top-p/min-p/penalty) | `vulpes-nn` | готово |
| GGUF v3 reader/writer: F32, F16, BF16, Q4_0/Q4_1/Q5_0/Q5_1/Q8_0, Q2_K..Q6_K | `vulpes-gguf` | готово, де-квант бит-в-бит с эталоном `gguf` |
| Датасеты диалогов `U:/A:` и текста | `vulpes-data` | готово |
| AdamW, warmup+cosine, CE и KL-дистилляция | `vulpes-train` | готово |
| CLI: tokenizer/train/distill/generate/chat/export-gguf/inspect/dump-tensor | `vulpes-cli` | готово |

## Первая модель

`models/tiny-ru.vpm` в репозиторий не входит (генерируется за ~1 минуту):

- 0.52M параметров: `dim=128`, `layers=2`, `heads=4`, `kv-heads=2`, `ffn=384`, `ctx=128`, `vocab=1024`
- обучение на `data/ru_chat.txt` (129 пар «вопрос-ответ», 20 КБ)
- 400 шагов, loss 6.8 → 0.0094, **47 с** на 16 потоках (≈8700 tok/s; один поток ≈5600 tok/s)
- отвечает по-русски: на «Привет!» выдаёт «Привет! Я — VULPES, небольшая русскоязычная модель. Чем могу помочь?», на остальные вопросы — частично связный русский текст

Итог дистилляции (ученик 0.20M, 150 шагов, `alpha=0.5`, `T=2`): loss 13.56 → 1.86; на «Привет!» отвечает «Привет! Я — VULPES, небольшая русскоязычная модель.».

Это тестовый прогон пайплайна, а не качественная модель. Масштабирование — вопрос данных и шагов.

## Быстрый старт

```powershell
# 1. Сборка
cargo build --release -p vulpes-cli

# 2. Токенизатор
.\target\release\vulpes.exe tokenizer train --data data\ru_chat.txt --vocab 1024 --out models\ru.vbt

# 3. Обучение с нуля
.\target\release\vulpes.exe train --config configs\tiny-ru.kv --data data\ru_chat.txt --tokenizer models\ru.vbt --out models\tiny-ru.vpm

# 4. Генерация (KV-кэш, ~25 мс на 70 токенов вместе со стартом процесса)
.\target\release\vulpes.exe generate --model models\tiny-ru.vpm --tokenizer models\ru.vbt --prompt "Привет!" --tokens 80 --temp 0.2 --top-k 20 --top-p 0.95

# 5. Экспорт в GGUF
.\target\release\vulpes.exe export-gguf --model models\tiny-ru.vpm --tokenizer models\ru.vbt --out models\tiny-ru.gguf

# 6. Проверка в llama.cpp
C:\Work\llama.cpp\build\bin\llama-cli.exe -m models\tiny-ru.gguf -p "Привет!" -n 50 -st --temp 0.2 --top-k 20
```

Всё сразу: `scripts\pipeline.ps1`.

Сэмплирование: `--temp 0.8 --top-k 40 --top-p 0.95 --min-p 0.0 --penalty 1.15 --seed 42`.
`--temp 0` — жадная генерация. Потоки: `VULPES_THREADS=4` (по умолчанию все доступные, до 32; мелкие матрицы сами остаются на одном потоке).

### Дистилляция

Учитель — любой llama-GGUF (F16/F32/BF16, legacy-кванты Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 или K-кванты Q2_K..Q6_K) с тем же токенизатором:

```powershell
vulpes distill --teacher models\teacher-Q4_K_M.gguf --config configs\tiny-ru.kv `
               --data data\ru_chat.txt --tokenizer models\ru.vbt --out models\student.vpm --alpha 0.5 --temp-distill 2.0
```

Лосс: `(1-α)·CE + α·T²·KL(p_teacher/T ‖ q_student/T)`. Если контекст учителя короче контекста ученика, обучение автоматически идёт с `ctx = min(student, teacher)`.

### Нативные ядра

```powershell
cargo test -p vulpes-core --release --features native-kernels
cargo build --release -p vulpes-cli --features vulpes-core/native-kernels
```

`build.rs` ищет `clang`/`gcc` и `ar` в PATH, затем в `C:\msys64` (или `VULPES_CC`/`VULPES_AR`). `gemm_nn` идёт через `asm/matmul_avx2.S` (Win64 ABI), `gemm_nt`/`gemm_tn` — через C с AVX2+FMA. Без фичи — чистый Rust с AVX2-intrinsics. Обе ветки проверяются `tests/simd.rs`; замер на tiny-модели: 8483 против 8135 tok/s (Rust-путь).

### Проверка GGUF

```powershell
# типы тензоров и метаданные
vulpes inspect --model models\tiny-ru-Q4_K_M.gguf

# побитовое сравнение де-кванта с эталонным Python-пакетом gguf (нужен pip install gguf numpy)
python scripts\check_dequant.py target\release\vulpes.exe models\qtest-Q4_K_M.gguf models\qtest-Q2_K.gguf models\qtest-Q3_K_M.gguf models\qtest-Q5_K_M.gguf models\qtest-Q6_K.gguf
```

## Структура

```
crates/
  vulpes-core/       тензоры, simd, пул потоков, autograd, rng
  vulpes-tokenizer/  byte-level BPE
  vulpes-nn/         LLAMA, KV-кэш, чекпоинты, сэмплирование
  vulpes-gguf/       GGUF reader/writer, K-кванты, llama.cpp-метаданные
  vulpes-data/       датасеты и батчи
  vulpes-train/      AdamW, цикл обучения, дистилляция
  vulpes-cli/        бинарь vulpes
csrc/                C-ядра
asm/                 x86-64 ассемблер
configs/             конфиги модели и обучения
data/                русский корпус
scripts/             pipeline.ps1, check_dequant.py
```

## Тесты

```powershell
cargo test --release
cargo test -p vulpes-core --release --features native-kernels
```

- `vulpes-core/tests/grad.rs` — RMSNorm backward численно
- `vulpes-core/tests/loss_grad.rs` — CE и KL backward численно
- `vulpes-core/tests/simd.rs` — GEMM против наивной реализации (размеры не кратны 8, большой размер для многопоточного пути)
- `vulpes-train/tests/gradcheck.rs` — сквозной gradcheck всей LLAMA: CE + KL, 100 координат
- `vulpes-nn/tests/kv_cache.rs` — инкрементальный декод с KV-кэшем против полного forward (по токену, неравномерными чанками, после reset)
- `vulpes-gguf` unit-тест — реальный Q5_K-блок из llama-quantize против эталона

## Совместимость с LLAMA / GGUF

- Имена тензоров как в llama.cpp: `token_embd`, `blk.N.attn_{q,k,v,output}`, `blk.N.ffn_{gate,up,down}`, `output_norm`
- Веса хранятся `[out, in]`, в GGUF пишутся в ggml-порядке `ne[0]=in`
- Нормы всегда F32 (fused-операции llama.cpp не принимают F16-нормы)
- Токенизатор: `tokenizer.ggml.model=gpt2`, `pre=gpt-2`, GPT-2 byte-to-unicode, типы токенов NORMAL/CONTROL
- Проверено: экспортированный `tiny-ru.gguf` загружается `llama-cli` (b12430) и генерирует русский текст
- Проверено: **Minerva** `analyze` и `plan` читают `tiny-ru.gguf` и `tiny-ru-Q4_K_M.gguf` (llama, F16/Q4_K_M, params 524928, layers 2, ctx 128)
- Проверено: де-квант Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q5_0/Q8_0/F16 совпадает с эталонным пакетом `gguf` с точностью 0.000000

## Ограничения текущей версии

- KV-кэш есть в инференсе (`forward_cached`), но без скользящего окна: когда позиция доходит до `ctx_len`, генерация останавливается; чат при переполнении сбрасывает историю
- Внимание материализует матрицу `[H, T, T]` — для ctx > 2K нужен flash-вариант
- Токенизатор: BPE-энкодер O(n²) на чанк, без инкрементального кэша
- K-кванты поддержаны только на чтение (экспорт — F16/F32); `gemm_tn` в native-режиме однопоточный
- Учитель и ученик должны использовать одинаковый токенизатор
- Модель `tiny-ru` — демо пайплайна, не ассистент

## Дальше

См. `docs/ROADMAP.md`.
