# Дистилляция TinyStories: ученик 4.2M у Qwen3-4B через Minerva

Весь пайплайн — на Rust, без Python-скриптов. Учитель `C:\Work\gguf\Qwen3-4B-Q4_K_M.gguf` (2.4 ГБ)
запускается **только через Minerva**: `vulpes corpus gen` сам вызывает
`python -m minerva.cli serve <model> --ctx ... --port ...` (флаги и планирование — Minerva:
`-lm none -fa on -b 512 -ub 128 -np 1 ...`), ждёт `/health`, а по завершении гасит процесс.
Данные и промпты — `C:\Work\Minerva\training\data\` (`TinyStoriesV2-GPT4-train.txt`, `prompts.jsonl`,
`teacher_qwen3_4b.jsonl`).

Это **sequence-level** дистилляция: ученик учится на тексте, сгенерированном учителем. Логитная
KL-дистилляция (`vulpes distill`) требует общего словаря, а у Qwen3 свой токенизатор (~151k) —
поэтому используется корпус учителя и собственный BPE-токенизатор ученика.

## Команды

```powershell
# 1. Начала историй TinyStories -> промпты: {"prompt": "..."} на строку (951 433 истории в файле)
vulpes corpus prompts --train C:\Work\Minerva\training\data\TinyStoriesV2-GPT4-train.txt `
  --out C:\Work\Minerva\training\data\prompts.jsonl --limit 200000

# 2. Корпус учителя через Minerva (возобновляемый, параллельные воркеры, Ctrl+C сохраняет прогресс)
vulpes corpus gen --prompts C:\Work\Minerva\training\data\prompts.jsonl `
  --out C:\Work\Minerva\training\data\teacher_qwen3_4b.jsonl --target-tokens 1000000 --workers 2 `
  --minerva-dir C:\Work\Minerva --teacher-model C:\Work\gguf\Qwen3-4B-Q4_K_M.gguf `
  --llama-bin-dir C:\Work\llama.cpp\build\bin --ctx 2048 --threads 12 --port 8091 `
  --minerva-log models\teacher_minerva.log

# 3. Корпус учителя -> SFT-файлы ученика (U:/A:, последние 40 историй — валидация)
vulpes corpus chat --teacher C:\Work\Minerva\training\data\teacher_qwen3_4b.jsonl `
  --train-out models\teacher_train.txt --val-out models\teacher_val.txt --val-count 40

# 4. Токенизатор и обучение ученика
vulpes tokenizer train --data models\teacher_train.txt --vocab 4096 --out models\stories.vbt
vulpes train --config configs\distill-stories.kv --data models\teacher_train.txt `
  --tokenizer models\stories.vbt --val-data models\teacher_val.txt `
  --steps 2000 --lr 1.5e-3 --save-every 100 --eval-every 100 --log-every 50 `
  --log models\stories_cont.csv --out models\stories-student.vpm
```

`corpus gen` пропускает промпты, уже присутствующие в выходном jsonl, считает токены в нём,
при недоступном `/health` ждёт и перезапрашивает тот же промпт, каждую строку сбрасывает на диск.
Учитель, поднятый отдельно через `minerva serve`, подхватывается через `--url http://127.0.0.1:8091`
(без `--minerva-dir`). Дополнительные учителя (например, лёгкая модель на телефоне, поднятая через
Minerva в Termux и проброшенная `adb reverse tcp:8092 tcp:8080` или по LAN) подключаются через
`--extra-urls http://127.0.0.1:8092 --extra-workers 2`: общая очередь промптов, отдельные воркеры на
эндпоинт, ожидание `/health` без блокировки остальных, тег `"source": "<url>"` в каждой строке jsonl
(`corpus chat` его игнорирует, статистика по источникам печатается в итоге).

## Учитель: скорость и память

| режим | скорость | примечание |
|---|---|---|
| Minerva + Vulkan-сборка, GPU RTX 5060 свободна | ~107–115 tok/s | `llama.cpp` сам выгружает слои в VRAM |
| Minerva + Vulkan-сборка, GPU занят другой задачей | ~2.4 tok/s | падение на CPU-бэкенд Vulkan-сборки |
| Minerva + CPU-сборка (`build\bin`), GPU занят | ~7.7 tok/s (12 потоков) | стабильный вариант под нагрузкой |

Peak RSS учителя ~2.9 ГБ (hwm Minerva). Первые 756 историй / 302 266 токенов набраны на свободной
GPU (~116 tok/s); фоновая генерация через Minerva довела корпус до **2503 историй / 1 000 567 токенов**
(4.25 МБ jsonl, 110 tok/s, 690 новых промптов за 2518 с, failed=0, учитель остановлен). После этого
`vulpes corpus chat` даёт 2463 train + 40 val (4.25M символов), токенизатор переобучен на новом
корпусе (1 079 789 train-токенов, 17 358 val), ученик обучается с нуля: 1800 шагов, lr 2e-3, warmup 80,
batch 8, ctx 384, `--save-every 100 --save-best --patience 7` — лучший val пишется в
`stories-student.best.vpm`.

## Ученик и обучение

`configs/distill-stories.kv`: dim 256, 4 слоя, 8/4 голов, ffn 768, ctx 384, tied embeddings, vocab 4096 —
**4.20M параметров**. SFT-маска (`mask-prompt = 1`): лосс только по completion учителя + `<|eos|>`.

- Первый прогон: 650 шагов × batch 8 × ctx 384 = 1.997M токенов (~6.4 эпохи), 311 с (~6400 tok/s),
  train loss 4.2 → 3.26, val loss 3.85 (ppl 47).
- Продолжение с шага 650 до 2000 (930 с, `--resume` + `VULPESO2`-состояние, чекпоинт каждые 100 шагов,
  train loss 1.77 на шаге 2000): val loss 3.904 (700) → **3.803 (1100, лучший)** → 3.849 (1300) →
  4.048 (2000, ppl 57.3). После 1100 — переобучение на 716 историях; лучший чекпоинт (1100)
  перезаписан финальным (общий путь `stories-student.vpm`) — вывод: нужны `--save-best` и больше данных.

## Что отвечает ученик (temp 0.7, top-k 40)

- «Once upon a time there was a little girl named Lily.» →
  «She lived very kind and started a little village. One day, he found playing in the city, she saw a big hat on the wall…»
- «The little cat wanted to find some food for her mom.» →
  «He took the baby the bird, and then then ran away together…»
- Шаг 2000: «…She was known for her hand and lived in the middle of a forest. One day, she decided to go
  on an adventure with his way home around her things… "Llor Starky."…»

Английский, простые предложения, стиль TinyStories; логика и местоимения плывут. Это не чат-ассистент,
а LM, обученный на историях; val ppl растёт из-за малого корпуса (716 историй).

## Экспорт

```powershell
vulpes export-gguf --model models\stories-student.vpm --tokenizer models\stories.vbt --out models\stories-student-f16.gguf
vulpes export-gguf --model models\stories-student.vpm --tokenizer models\stories.vbt --out models\stories-student-q4_k.gguf --quant q4_k
```

- F16: 38 тензоров, 8.53 МБ; Q4_K: 29 Q4_K + 9 норм F32, **2.50 МБ**; `cargo test -p vulpes-gguf` +
  внешняя сверка с эталонным декодером `gguf` — 0.000000.
- `llama-cli` грузит Q4_K и продолжает историю; Minerva `analyze`: `llama, Q4_K_M, params=4196608,
  layers=4, context_length=384`.

## Выводы

1. Пайплайн Minerva → VULPES → GGUF работает целиком и целиком на Rust: `vulpes corpus prompts/gen/chat`
   + запуск учителя через Minerva → токенизатор → SFT-тренер → Q4_K → llama.cpp/Minerva.
2. 4.2M ученик за 5 минут CPU выучивает язык TinyStories и стиль учителя; для качества ближе к
   учителю нужны тысячи историй (генерация в фоне до 1M токенов) и early stopping по val.
3. Учитель через Minerva: ~107–115 tok/s при свободной GPU, ~7.7 tok/s на CPU-сборке под нагрузкой;
   RSS ~2.9 ГБ.
