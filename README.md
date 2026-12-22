# VULPES

Система обучения языковых моделей с нуля: свой тензорный движок, свой автоград, свой BPE-токенизатор, свой тренер и экспорт в GGUF. Без PyTorch, без внешних зависимостей — только Rust (плюс C и x86-64 ассемблер для горячих ядер).

Модели — архитектура **LLAMA** (RMSNorm, RoPE, GQA, SwiGLU), экспорт в **GGUF v3** с токенизатором `gpt2`, совместимый с `llama.cpp` и, следовательно, с **Minerva**.

## Что уже работает

| Компонент | Крейт | Статус |
|---|---|---|
| Тензоры + tiled AVX2/FMA GEMM (4×16 и 4×2 микрокернели), пул потоков, data-parallel батч | `vulpes-core` | готово |
| C + x86-64 ASM ядра (`--features native-kernels`) | `csrc/`, `asm/` | собираются clang'ом, тесты проходят |
| Reverse-mode autograd (19 операций) | `vulpes-core` | gradcheck: 100 координат, max rel err 0.0083 |
| Byte-level BPE: инкрементальный тренер (куча + пары→слова), энкодер с кэшем слов, `encode-file`; байт-в-байт как наивный | `vulpes-tokenizer` | готово |
| LLAMA-модель, KV-кэш со скользящим окном, flash-attention в обучении (chunk 64) и chunked prefill (chunk 256), чекпоинты `.vpm` v2 (с метаданными обучения), сэмплирование (top-k/top-p/min-p/penalty/mirostat v2) | `vulpes-nn` | готово |
| GGUF v3 reader/writer: F32, F16, BF16, Q4_0/Q4_1/Q5_0/Q5_1/Q8_0, Q2_K..Q6_K; экспорт F32/F16/Q8_0/Q4_0/Q4_K/Q6_K; чтение потоково с диска | `vulpes-gguf` | готово, де-квант бит-в-бит с эталоном `gguf` |
| Датасеты диалогов `U:/A:`, текста, `--tokens` id-файла; плоское хранение (окна — срезы), mmap id-файла (Windows), SFT-маска промпта | `vulpes-data` | готово |
| AdamW (с сохранением состояния), warmup+cosine, CE / masked CE / KL, валидация, CSV-лог, resume | `vulpes-train` | готово |
| CLI: tokenizer/train/distill/generate/chat/serve/export-gguf/inspect/eval/bench/dump-tensor; JSON-грамматика (`--grammar json|json-object`) | `vulpes-cli` | готово |
| HTTP-сервер OpenAI API: `/v1/chat/completions`, `/v1/completions` (+SSE `stream: true`), `/v1/models`, `/health`; поток на соединение | `vulpes-cli` | готово |

## Первая модель

`models/tiny-ru.vpm` в репозиторий не входит (генерируется за ~1 минуту):

- 0.52M параметров: `dim=128`, `layers=2`, `heads=4`, `kv-heads=2`, `ffn=384`, `ctx=128`, `vocab=1024`
- обучение на `data/ru_chat.txt` (129 пар «вопрос-ответ», 20 КБ)
- 400 шагов, loss 6.8 → 0.0006 (SFT-маска: лосс только по ответам ассистента), **9.3 с** на 16 потоках (≈44 000 tok/s с data-parallel батчем; один воркер ≈8 400 tok/s)
  - здесь же исправлен баг: градиенты параметров не обнулялись между шагами и накапливались (Adam к этому частично устойчив, поэтому потери росли плавно, но loss был 0.0042 вместо 0.0006); теперь `zero_grads()` вызывается на каждом шаге
- отвечает по-русски: на «Привет!» выдаёт «Привет! Я — VULPES, небольшая русскоязычная модель. Чем могу помочь?», на остальные вопросы — фразы из корпуса, часто по теме («SIMD — это параллельная обработка нескольких чисел одной инструкцией», «Столица Германии — Берлин»)

`--mask-prompt 0` (или `mask-prompt = 0` в конфиге) возвращает обычный LM-лосс по всем токенам.

Итог дистилляции (ученик 0.20M, 150 шагов, `alpha=0.5`, `T=2`): loss 13.56 → 1.86; на «Привет!» отвечает «Привет! Я — VULPES, небольшая русскоязычная модель.».

Это тестовый прогон пайплайна, а не качественная модель. Масштабирование — вопрос данных и шагов.

### Первый прогон на реальном корпусе (8M, русская Википедия)

См. `docs/EXPERIMENT_8M.md`: 32 статьи (2.03M символов → 606k токенов, vocab 4096), модель 8.06M
параметров (dim 384, 4 слоя, ffn 1024, ctx 128), 500 шагов за **313 с**, loss 6.90 → **5.93**.
Генерация даёт кириллицу и обрывки энциклопедического стиля («Он родился в России…»), но не связный
текст — 0.85 эпохи на 606k токенов мало; для осмысленных продолжений нужны десятки миллионов токенов.
Экспорт F16 (16.36 МБ) и Q8_0 (8.81 МБ): `llama-cli` и Minerva читают, `cargo test -p vulpes-gguf` подтверждает декодирование квантов.

### Дистилляция TinyStories у Qwen3-4B (Minerva-корпус)

См. `docs/EXPERIMENT_DISTILL.md`: учитель Qwen3-4B-Q4_K_M запускается только через Minerva
(`python -m minerva.cli serve`, флаги планировщика Minerva), корпус историй генерирует `vulpes corpus gen`
(на Rust, возобновляемый, параллельный); нагенерировано 756 историй / 302 266 токенов (~107 tok/s на GPU,
peak RSS ~2.9 ГБ); ученик 4.20M (dim 256, 4 слоя, ffn 768, ctx 384, vocab 4096) обучен 650 шагов за
311 с (SFT-маска, лосс по completion учителя): train loss 3.26, val loss 3.85 (ppl 47). Отвечает
по-английски в стиле TinyStories («Once upon a time…» → «She lived very kind and started a little
village…»), но логика плывёт; как чат-ассистент не работает. Экспорт Q4_K 2.50 МБ — llama.cpp и Minerva читают.

### Скорость инференса (`vulpes bench`, tiny 0.52M, ctx 128)

| Режим | Замер |
|---|---|
| prefill 16 токенов | 0.4 мс (≈40 000 tok/s) |
| prefill 128 токенов | 4.3 мс (≈29 600 tok/s) |
| decode (по токену, KV-кэш) | ≈12 500 tok/s (64 токена за 5.1 мс) |

Precision: время указано как минимум из нескольких прогонов на этом ПК.

### Скорость обучения (этот ПК, 16 потоков, ctx 256)

| Модель | До tiled GEMM / batch workers | Сейчас (`--workers 0`) | Ускорение |
|---|---|---|---|
| tiny 0.52M, ctx 128 (400 шагов) | 111 с (≈3 700 tok/s) | **9 с** (≈44 000 tok/s) | ~5× |
| 1.84M (dim 256, 2 слоя, ffn 768) | 3 544 tok/s | **10 268 tok/s** | 2.9× |
| 3.41M (dim 256, 4 слоя, ffn 768) | 1 926 tok/s | **5 571 tok/s** | 2.9× |
| 10.13M (dim 384, 6 слоёв, ffn 1024) | 909 tok/s | **2 059 tok/s** | 2.3× |
| 6.88M, ctx 1024 (dim 384, 4 слоя, ffn 1024) | ~1 040 tok/s | **1 431 tok/s** | 1.4× |

Складывается из: tiled AVX2-микрокернели (×1.35–1.4) + data-parallel по сэмплам батча (×1.4–1.8)
+ flash-attention в обучении (+10–18% скорости и память O(H·T·D) вместо O(H·T²) на слой)
+ кэш RoPE-таблиц (+2–4%). На 10M модели 100M токенов теперь ≈ 13.5 часов CPU вместо ≈ 30.

## Быстрый старт

```powershell
# 1. Сборка
cargo build --release -p vulpes-cli

# 2. Токенизатор
.\target\release\vulpes.exe tokenizer train --data data\ru_chat.txt --vocab 1024 --out models\ru.vbt

# 3. Обучение с нуля (+ валидация, CSV-лог, resume с состоянием AdamW)
.\target\release\vulpes.exe train --config configs\tiny-ru.kv --data data\ru_chat.txt --tokenizer models\ru.vbt --out models\tiny-ru.vpm --val-data data\ru_val.txt --eval-every 50 --log models\train_log.csv
.\target\release\vulpes.exe train --config configs\tiny-ru.kv --data data\ru_chat.txt --tokenizer models\ru.vbt --resume models\tiny-ru.vpm --steps 100 --out models\tiny-ru-2.vpm   # подхватит models\tiny-ru.vpm.opt

# 4. Генерация (KV-кэш, ~25 мс на 70 токенов вместе со стартом процесса)
.\target\release\vulpes.exe generate --model models\tiny-ru.vpm --tokenizer models\ru.vbt --prompt "Привет!" --tokens 80 --temp 0.2 --top-k 20 --top-p 0.95

# 5. Экспорт в GGUF (f16 по умолчанию; q8_0/q4_0 — квантизация при экспорте, нормы остаются F32)
.\target\release\vulpes.exe export-gguf --model models\tiny-ru.vpm --tokenizer models\ru.vbt --out models\tiny-ru.gguf
.\target\release\vulpes.exe export-gguf --model models\tiny-ru.vpm --tokenizer models\ru.vbt --out models\tiny-ru-Q8_0.gguf --quant q8_0
# K-кванты (тензоры с длиной строки, кратной 256; остальные остаются F16)
.\target\release\vulpes.exe export-gguf --model models\qtest.vpm --tokenizer models\ru.vbt --out models\qtest-Q6_K.gguf --quant q6_k

# 6. Проверка в llama.cpp
C:\Work\llama.cpp\build\bin\llama-cli.exe -m models\tiny-ru.gguf -p "Привет!" -n 50 -st --temp 0.2 --top-k 20

# 7. HTTP-сервер с OpenAI-совместимым API (по умолчанию 127.0.0.1:8080)
.\target\release\vulpes.exe serve --model models\tiny-ru.vpm --tokenizer models\ru.vbt --port 8080
.\target\release\vulpes.exe test-server http://127.0.0.1:8080
```

Пример запроса к серверу:

```powershell
$body = @{ model = "vulpes"; messages = @(@{ role = "user"; content = "Привет!" }); max_tokens = 40; temperature = 0.2 } | ConvertTo-Json -Depth 5
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8080/v1/chat/completions -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body))
```

Поддержаны `temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `seed`, `max_tokens`, `mirostat` (2 = v2, плюс `tau`, `eta`), `grammar` (`"json"` / `"json-object"`), многоходовые `messages` и `stream: true` (SSE: чанки `chat.completion.chunk` / `text_completion`, финальный `finish_reason` и `data: [DONE]`). Соединения обслуживаются параллельно, по потоку на запрос; генерация читает модель без блокировок (KV-кэш и RNG — локальные).

Всё сразу: `scripts\pipeline.ps1`.

### Мониторинг обучения в реальном времени

```powershell
.\target\release\vulpes.exe dashboard --csv models\stories_cont.csv --log models\stories_cont.log `
  --corpus C:\Work\Minerva\training\data\teacher_qwen3_4b.jsonl --corpus-target 1000000 --port 8088 --open
```

Открывает `http://127.0.0.1:8088/` — локальную страницу без внешних ресурсов: статус (обучается /
завершено / нет активности), шаг и прогресс-бар с ETA, train loss / val loss / лучший val с ppl,
скорость tok/s, lr, график кривых обучения (сырой train, скользящее среднее, val-точки, лучший val;
подсказка по наведению), график lr, хвост журнала и (если задан `--corpus`) счётчик историй/токенов
корпуса учителя. Страница опрашивает `/api/state` раз в секунду; сервер парсит живой лог обучения
(строки `step`/`val`/`checkpoint`/`done`), а при отсутствии живого лога берёт CSV. Пока идёт обучение,
CSV ещё не пишется (он пишется по завершении прогона) — поэтому живой ряд строится из лога.

На странице есть панель **«Учитель · генерация корпуса»**: эндпоинт, API-ключ, модель, путь к корпусу
и цель в токенах, файл промптов, число воркеров, системный промпт и шаблон; кнопки «Запустить учителя»
(`POST /api/teacher/start` — запускает `vulpes corpus gen` дочерним процессом) и «Остановить»
(`POST /api/teacher/stop`). Настройки хранятся в `models\_dashboard_config.json` (не в git), ключ в
интерфейс не возвращается (только признак `has_key`).

Панель **«Обучение на корпусе учителя»** запускает второй этап: `POST /api/train/start` конвертирует
корпус учителя в `U:/A:`-файлы (`corpus chat`), копирует базовые веса без `.opt` и запускает `vulpes train`
(конфиг, шаги, lr, выходная модель, val-примеров редактируются; лог и CSV идут в те же файлы, что читает
дашборд), `POST /api/train/stop` останавливает обучение.

Сэмплирование: `--temp 0.8 --top-k 40 --top-p 0.95 --min-p 0.0 --penalty 1.15 --seed 42` или `--mirostat 2 --tau 5 --eta 0.1` (mirostat v2 вместо top-k/top-p). Грамматика: `--grammar json` (любое JSON-значение) или `--grammar json-object` (корень — объект `{...}`) — на каждом шаге маскируются токены, чьи байты нарушают RFC 8259; генерация останавливается, когда значение достроено.
`--temp 0` — жадная генерация. Потоки: `VULPES_THREADS=4` (по умолчанию все доступные, до 32; мелкие матрицы сами остаются на одном потоке).
Обучение: `--workers 0` (авто: `min(потоки, batch)` воркеров, каждый считает свои сэмплы с однопоточными GEMM и возвращает градиенты) или `--workers 1` (один батч, GEMM параллелятся пулом потоков). Дистилляция всегда идёт через `--workers 1`.

Большие корпуса: `vulpes tokenizer encode-file --tokenizer models\ru.vbt --input corpus.txt --output corpus.ids` (u32 LE, ~18 МБ/с), затем `vulpes train --tokens corpus.ids ...` — корпус грузится сразу как плоский `Vec<u32>` (4 байта/токен), окна нарезаются срезами при сэмплировании, без копий (обычный LM-лосс, без SFT-маски и специальных токенов).

Оценка на отложенном наборе: `vulpes eval --model models\tiny-ru.vpm --tokenizer models\ru.vbt --val-data data\ru_val.txt [--ctx N]` — val loss, perplexity, число последовательностей и tok/s (работает и с `.gguf`). Пробы качества генерацией: `vulpes eval --model ... --tokenizer ... --probe data\eval_probes.txt [--tokens 48] [--temp 0.2]` — по каждой паре `Q:/K:` генерирует ответ и проверяет вхождение ключевых слов (сейчас `tiny-ru`: **6/8**, 75%; промахи — «Что такое VULPES?» и «столица России»). Замер скорости инференса: `vulpes bench --model ... --tokenizer ... [--tokens 64]` (prefill на длинах 16..1024 и decode tok/s). `vulpes inspect --model m.vpm` показывает метаданные обучения (шаги, loss, seed, lr, токенизатор и его хэш, `data_fingerprint` датасета, val_loss, …).
При заполнении `ctx_len` генерация и чат не останавливаются: половина окна отбрасывается, KV-кэш перебазируется (RoPE-поворот на `-drop`), история чата сдвигается вместе с ним.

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

### Данные и корпус (всё на Rust, без Python-скриптов)

```powershell
# начала историй из TinyStories как промпты для учителя: {"prompt": "..."} на строку
vulpes corpus prompts --train C:\Work\Minerva\training\data\TinyStoriesV2-GPT4-train.txt --out prompts.jsonl --limit 200000
# генерация корпуса учителя: Minerva сама поднимает и останавливает учителя (python -m minerva.cli serve)
vulpes corpus gen --prompts C:\Work\Minerva\training\data\prompts.jsonl `
  --out C:\Work\Minerva\training\data\teacher_qwen3_4b.jsonl --target-tokens 1000000 --workers 2 `
  --minerva-dir C:\Work\Minerva --teacher-model C:\Work\gguf\Qwen3-4B-Q4_K_M.gguf `
  --llama-bin-dir C:\Work\llama.cpp\build-vulkan\bin --ctx 2048 --threads 8 --port 8091
# jsonl учителя -> SFT-файлы ученика (U:/A:, последние N историй — валидация)
vulpes corpus chat --teacher C:\Work\Minerva\training\data\teacher_qwen3_4b.jsonl `
  --train-out models\teacher_train.txt --val-out models\teacher_val.txt --val-count 40
# русская Википедия через HF datasets-server (HTTPS через системный curl)
vulpes corpus fetch-ru --mb 2.0 --out models\corpus_ru.txt
# любой датасет Hugging Face по dataset/config/split/field: база для предобучения
vulpes corpus fetch-hf --dataset wikimedia/wikipedia --config 20231101.ru --split train `
  --field text --mb 50 --out models\ru_base.txt --val-out models\ru_base_val.txt --val-docs 50
```

База (эксперимент `configs/ru-base.kv`): русская Википедия 50 МБ символов (4188 статей, 88.9M символов → 16.44M
токенов vocab 4096), модель 4.20M учится обычным LM-лоссом 8000 шагов (~24.6M токенов, ~1.5 эпохи).

`corpus gen` возобновляемый (уже готовые промпты пропускаются), пишет каждую строку сразу, ждёт
`/health` при недоступном учителе и перезапрошивает промпт после ошибки; Ctrl+C останавливает и
сохраняет прогресс. Учителя можно поднять и отдельно через `minerva serve`, тогда вместо
`--minerva-dir/--teacher-model` передайте `--url http://127.0.0.1:8091`.

Учителей может быть несколько — например, основной на ПК и лёгкая модель на телефоне через Minerva:
`--extra-urls http://127.0.0.1:8092 --extra-workers 2`. Телефон поднимает `minerva serve model.gguf
--port 8080` в Termux, порт пробрасывается на ПК `adb reverse tcp:8092 tcp:8080` (или используется
LAN-адрес телефона). Все учителя берут промпты из общей очереди; при недоступном эндпоинте его воркеры
ждут `/health`, а остальные продолжают работу. Каждая строка jsonl получает `"source": "<url>"` —
`corpus chat` это поле игнорирует, а для анализа/фильтрации по источнику оно доступно.

### Проверка GGUF

```powershell
# типы тензоров и метаданные
vulpes inspect --model models\tiny-ru-Q4_K_M.gguf

# roundtrip и эталонные блоки квантов (Q4_K/Q6_K/C-совместимость)
cargo test -p vulpes-gguf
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
  vulpes-corpus/     HTTP-клиент, JSON, prompts/gen/chat/fetch-ru, запуск учителя через Minerva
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
- `vulpes-core/tests/simd.rs` — GEMM против наивной реализации (размеры не кратны 8, большой размер для многопоточного пути)
- `vulpes-train/tests/gradcheck.rs` — сквозной gradcheck всей LLAMA: CE + KL, 100 координат
- `vulpes-core/tests/flash.rs` — flash-attention forward против эталонных ops, backward численно, независимость от размера блока (5 против 64)
- `vulpes-core/tests/rope.rs` — кэш RoPE-таблиц против прямой формулы sin/cos, рост таблицы, поворот на −drop == RoPE на `p−drop`
- `vulpes-nn/tests/sampler.rs` — mirostat v2: доминирующий токен побеждает, mu конечна; temp 0 — жадный
- `vulpes-nn/tests/checkpoint.rs` — чекпоинт v2: метаданные и веса переживают save/load, пустые метаданные, обычный `load`
- `vulpes-data/tests/window.rs` — плоские окна-срезы, маска выровнена по target, disable_mask, короткий корпус, `load_ids` через mmap, стабильность `fingerprint()` и чувствительность к маске/токенам
- `vulpes-cli` unit-тест — разбор файла проб `Q:/K:`
- `vulpes-train/tests/parallel_batch.rs` — обучение с 3 воркерами совпадает с последовательным (loss и веса)
- `vulpes-train/tests/resume.rs` — прерывание через stop-флаг после шага 3 и продолжение с `.opt` дают те же loss и веса, что непрерывный прогон из 6 шагов
- `vulpes-tokenizer/tests/bpe_equiv.rs` — инкрементальный BPE-тренер даёт байт-в-байт тот же словарь и список merge, что наивный (на `data/ru_chat.txt` и синтетике)
- `vulpes-nn/tests/kv_cache.rs` — префилл длиннее `ATTN_CHUNK` (300 токенов) и хвост после него совпадают с полным forward; `shift` окна
- `vulpes-nn` unit-тест — K после сдвига окна совпадает со свежим префиллом окна
- `vulpes-core/tests/loss_grad.rs::masked_ce_grad` — masked CE численно, нулевой градиент на маскированных позициях
- `vulpes-gguf` unit-тест — реальный Q5_K-блок из llama-quantize против эталона
- `vulpes-cli` unit-тесты — разбор/экранирование JSON, инкрементальный UTF-8 декодер для SSE, JSON-грамматика (валидные/невалидные последовательности байт, числа, вложенность); `vulpes test-server http://127.0.0.1:8080` — сквозной smoke-тест HTTP API: non-stream, streaming (совпадает с non-stream при том же seed), 8 параллельных запросов, 400 на битый JSON
- `vulpes-corpus` unit-тесты — JSON-парсер/экранирование, HTTP-клиент (Content-Length и chunked), правила первых предложений и дедупликация промптов, конвертация teacher jsonl → U:/A: с val-хвостом, генератор корпуса против mock-сервера Minerva (resume, target-tokens, параллельные воркеры, повтор при недоступном учителе)

## Совместимость с LLAMA / GGUF

- Имена тензоров как в llama.cpp: `token_embd`, `blk.N.attn_{q,k,v,output}`, `blk.N.ffn_{gate,up,down}`, `output_norm`
- Веса хранятся `[out, in]`, в GGUF пишутся в ggml-порядке `ne[0]=in`
- Нормы всегда F32 (fused-операции llama.cpp не принимают F16-нормы)
- Токенизатор: `tokenizer.ggml.model=gpt2`, `pre=gpt-2`, GPT-2 byte-to-unicode, типы токенов NORMAL/CONTROL
- Проверено: экспортированный `tiny-ru.gguf` загружается `llama-cli` (b12430) и генерирует русский текст
- Проверено: **Minerva** `analyze` и `plan` читают `tiny-ru.gguf` и `tiny-ru-Q4_K_M.gguf` (llama, F16/Q4_K_M, params 524928, layers 2, ctx 128)
- Проверено: де-квант Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q5_0/Q8_0/F16 совпадает с эталонным пакетом `gguf` с точностью 0.000000
- Проверено: собственный экспорт `--quant q4_k|q6_k` читается эталонным `gguf` (0.000000) и `llama-cli`; Q6_K на qtest-модели даёт тот же текст, что F16, Q4_K — в том же диапазоне деградации, что и Q4_K_M от llama-quantize на этой крошечной модели

## Ограничения текущей версии

- Скользящее окно: RoPE-перебазирование точно для ключей первого слоя; на глубоких слоях скрытые состояния хранимых токенов посчитаны со старым контекстом (стандартное приближение KV-cache shift)
- Внимание нигде не материализует `[H, T, T]`: обучение — flash-attention (forward сохраняет `o` и `lse`, backward пересчитывает вероятности блоками по 64), инференс/префилл — chunked attention блоками по 256; `lse` хранится в варианте `Op`, поэтому `Op` клонируется на шаг
- Batch workers держат копию параметров на воркер (память: `workers × params × 4 байта`); для 10M модели и 4 воркеров это ~160 МБ, для 1B — уже неприемлемо без ZeRO-подобного шаринга
- Токенизатор: тренер инкрементальный (5 МБ / 40K уникальных слов / 4096 vocab: 7.6 с → 3.5 с, результат идентичен); энкодер 0.8–1.0 с → 0.28 с на 5 МБ (18 МБ/с), вывод бит-в-бит; `--tokens` грузит готовые id, но без SFT-маски и специальных токенов
- Датасет хранит плоский поток токенов (100M токенов ≈ 400 МБ); на Windows `--tokens` маппится read-only через `CreateFileMappingW`/`MapViewOfFile` (страницы подгружаются по мере обращения, без копии в RAM), на других ОС файл читается в `Vec<u32>`; маски/SFT для `--tokens` по-прежнему нет
- Mirostat v2 и JSON-грамматика доступны в CLI (`--mirostat 2`, `--grammar json|json-object`) и в HTTP-сервере (`"mirostat": 2, "tau", "eta"`, `"grammar"`); грамматика только JSON, без произвольных CFG
- Кэш RoPE-таблиц растёт геометрически до максимально использованной позиции; для очень длинных контекстов (32K+) таблица занимает ~16 МБ на `(base, head_dim)`
- Экспорт: F32/F16/Q8_0/Q4_0/Q4_K/Q6_K; K-кванты пишутся для тензоров с длиной строки, кратной 256 (иначе F16), нормы всегда F32; квантователи Q4_K/Q6_K — собственная реализация (не побитово как в llama-quantize), де-квант совпадает с эталоном бит-в-бит; `gemm_tn` в native-режиме однопоточный
- Чекпоинт v2: метаданные (шаги, loss, seed, lr, токенизатор и `tokenizer_hash`, `data_fingerprint` датасета, val_loss и т.п.) — свободный набор пар key/value, который пишет CLI; `load` читает и v1, и v2; метаданные не влияют на загрузку весов
- Пробы качества (`--probe`) — эвристика по ключевым словам, не бенчмарк интеллекта; `tiny-ru` на 8 пробах даёт 6/8
- Остаточная детерминированность: `data_fingerprint` (FNV-1a 64 по токенам и маске) и `tokenizer_hash` (FNV файла токенизатора) позволяют сверить данные, но не заменяют хэш криптостойкий
- `--resume model.vpm` продолжает с сохранённой позиции расписания (m, v, t AdamW, `sched_step` и состояние RNG в `VULPESO2`-файле `<out>.opt`); `--steps` — абсолютная цель, поэтому продолжение с теми же параметрами математически совпадает с непрерывным прогоном (тест `resume.rs`, CLI-проверка после kill: loss шагов 21..40 совпал с полным прогоном бит-в-бит)
- Прерывание: `--save-every N` пишет чекпоинт каждые N шагов; Ctrl+C в `train`/`distill` достраивает текущий шаг, сохраняет модель и `.opt` и выходит (второй Ctrl+C — немедленное завершение). Запись `.vpm`/`.opt` атомарна (temp + rename). Для `distill` состояние оптимизатора теперь тоже сохраняется (`--student` + `<student>.opt`)
- `--save-best`: колбэк чекпоинта получает последний val loss и при новом минимуме сохраняет `<out>.best.vpm` + `<out>.best.vpm.opt`; `--patience N` останавливает обучение после N eval-точек без улучшения val
- GGUF-файл читается потоково (`File` + `seek` на тензор), целиком в память не грузится; пик RAM при загрузке учителя ≈ f32-веса (раньше ≈ 3×: файл + f32 + клон)
- HTTP-сервер: поток на соединение без ограничения их числа, без системного токена в словаре; при одновременных запросах пул GEMM отдаёт воркеры одному вызывающему, остальные считают чанки инлайн (корректно, но без внутреннего параллелизма)
- Учитель и ученик должны использовать одинаковый токенизатор
- Модель `tiny-ru` — демо пайплайна, не ассистент

## Дальше

См. `docs/ROADMAP.md`.
