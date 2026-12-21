# VULPES

Система обучения языковых моделей с нуля: свой тензорный движок, свой автоград, свой BPE-токенизатор, свой тренер и экспорт в GGUF. Без PyTorch, без внешних зависимостей — только Rust (плюс C и x86-64 ассемблер для горячих ядер).

Модели — архитектура **LLAMA** (RMSNorm, RoPE, GQA, SwiGLU), экспорт в **GGUF v3** с токенизатором `gpt2`, совместимый с `llama.cpp` и, следовательно, с **Minerva**.

## Что уже работает

| Компонент | Крейт | Статус |
|---|---|---|
| Тензоры + AVX2/FMA GEMM (Rust intrinsics) | `vulpes-core` | готово |
| C + x86-64 ASM ядра (`--features native-kernels`) | `csrc/`, `asm/` | собираются clang'ом, тесты проходят |
| Reverse-mode autograd (17 операций) | `vulpes-core` | gradcheck: 100 координат, max rel err 0.0083 |
| Byte-level BPE (обучение, encode/decode, specials) | `vulpes-tokenizer` | готово |
| LLAMA-модель, чекпоинты `.vpm`, сэмплирование | `vulpes-nn` | готово |
| GGUF v3 reader/writer (F32/F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0) | `vulpes-gguf` | готово |
| Датасеты диалогов `U:/A:` и текста | `vulpes-data` | готово |
| AdamW, warmup+cosine, CE и KL-дистилляция | `vulpes-train` | готово |
| CLI: tokenizer/train/distill/generate/chat/export-gguf/inspect | `vulpes-cli` | готово |

## Первая модель

`models/tiny-ru.vpm` в репозиторий не входит (генерируется за ~2 минуты):

- 0.52M параметров: `dim=128`, `layers=2`, `heads=4`, `kv-heads=2`, `ffn=384`, `ctx=128`, `vocab=1024`
- обучение на `data/ru_chat.txt` (129 пар «вопрос-ответ», 20 КБ)
- 400 шагов, loss 6.8 → 0.0094 (модель запоминает корпус)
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

# 4. Генерация
.\target\release\vulpes.exe generate --model models\tiny-ru.vpm --tokenizer models\ru.vbt --prompt "Привет!" --tokens 80

# 5. Экспорт в GGUF
.\target\release\vulpes.exe export-gguf --model models\tiny-ru.vpm --tokenizer models\ru.vbt --out models\tiny-ru.gguf

# 6. Проверка в llama.cpp
C:\Work\llama.cpp\build\bin\llama-cli.exe -m models\tiny-ru.gguf -p "Привет!" -n 50 -st --temp 0.2
```

Всё сразу: `scripts\pipeline.ps1`.

### Дистилляция

Учитель — любой llama-GGUF (F16/F32/BF16 или legacy-кванты Q4_0/Q4_1/Q5_0/Q5_1/Q8_0) с тем же токенизатором:

```powershell
vulpes distill --teacher models\teacher.gguf --config configs\tiny-ru.kv `
               --data data\ru_chat.txt --tokenizer models\ru.vbt --out models\student.vpm --alpha 0.5 --temp-distill 2.0
```

Лосс: `(1-α)·CE + α·T²·KL(p_teacher/T ‖ q_student/T)`.

### Нативные ядра

```powershell
cargo test -p vulpes-core --release --features native-kernels
cargo build --release -p vulpes-cli --features vulpes-core/native-kernels
```

`build.rs` ищет `clang`/`gcc` и `ar` в PATH, затем в `C:\msys64`. `gemm_nn` идёт через `asm/matmul_avx2.S` (Win64 ABI), `gemm_nt`/`gemm_tn` — через C с AVX2+FMA. Без фичи — чистый Rust с AVX2-intrinsics. Обе ветки проверяются тестом `tests/simd.rs`.

## Структура

```
crates/
  vulpes-core/       тензоры, simd, autograd, rng
  vulpes-tokenizer/  byte-level BPE
  vulpes-nn/         LLAMA, чекпоинты, сэмплирование
  vulpes-gguf/       GGUF reader/writer, llama.cpp-метаданные
  vulpes-data/       датасеты и батчи
  vulpes-train/      AdamW, цикл обучения, дистилляция
  vulpes-cli/        бинарь vulpes
csrc/                C-ядра
asm/                 x86-64 ассемблер
configs/             конфиги модели и обучения
data/                русский корпус
scripts/             pipeline.ps1
```

## Тесты

```powershell
cargo test --release
cargo test -p vulpes-core --release --features native-kernels
```

- `vulpes-core/tests/grad.rs` — RMSNorm backward численно
- `vulpes-core/tests/loss_grad.rs` — CE и KL backward численно
- `vulpes-core/tests/simd.rs` — GEMM против наивной реализации (размеры не кратны 8)
- `vulpes-train/tests/gradcheck.rs` — сквозной gradcheck всей LLAMA: CE + KL, 100 координат

## Совместимость с LLAMA / GGUF

- Имена тензоров как в llama.cpp: `token_embd`, `blk.N.attn_{q,k,v,output}`, `blk.N.ffn_{gate,up,down}`, `output_norm`
- Веса хранятся `[out, in]`, в GGUF пишутся в ggml-порядке `ne[0]=in`
- Нормы всегда F32 (fused-операции llama.cpp не принимают F16-нормы)
- Токенизатор: `tokenizer.ggml.model=gpt2`, `pre=gpt-2`, GPT-2 byte-to-unicode, типы токенов NORMAL/CONTROL
- Проверено: экспортированный `tiny-ru.gguf` загружается `llama-cli` (b12430) и генерирует русский текст

## Ограничения текущей версии

- Инференс пересчитывает окно целиком (KV-кэша нет) — для крошечных моделей приемлемо, для больших нужен кэш
- `vulpes distill` принимает учителя в F16/F32/BF16 или legacy-квантах; K-кванты (Q4_K и т.п.) пока не читаются
- Токенизатор учителя и ученика должны совпадать
- Модель `tiny-ru` — демо пайплайна, не ассистент

## Дальше

См. `docs/ROADMAP.md`.
