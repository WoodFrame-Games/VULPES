# Дистилляция TinyStories: ученик 4.2M у Qwen3-4B

Использованы материалы Minerva (`C:\Work\Minerva`): генератор учительского корпуса
`tools/distill_gen.py`, промпты `training/data/prompts.jsonl` (200 000 начал историй из TinyStories),
учитель `C:\Work\gguf\Qwen3-4B-Q4_K_M.gguf` (2.4 ГБ) на `llama-server` (Vulkan-сборка).

Это **sequence-level** дистилляция: ученик учится на тексте, сгенерированном учителем. Логитная
KL-дистилляция (`vulpes distill`) требует общего словаря, а у Qwen3 свой токенизатор (~151k) —
поэтому используется корпус учителя и собственный BPE-токенизатор ученика.

## Учитель: конфигурация и замеры

Запуск `llama-server` в конфигурации Minerva: `ctx 2048, f16, b=2048/2048, t=8, gpu=0, mmap`:

```
llama-server.exe -m C:\Work\gguf\Qwen3-4B-Q4_K_M.gguf -c 2048 -t 8 -tb 8 -b 2048 -ub 2048 \
  -np 1 --host 127.0.0.1 --port 8091 --no-webui -lm mmap --temp 0 -s 42
```

| параметр | значение |
|---|---|
| генерация (клиент, 400 токенов) | ~107 tok/s (сервер: 115 tok/s predicted) |
| peak RSS (сэмплы Minerva `sysinfo.process_memory`) | ~2.87 ГБ hwm (текущий ~2.6–2.7 ГБ, vpeak/commit ~3.4 ГБ) |
| PeakWorkingSet64 (включая страницы mmap-файла) | ~10.1 ГБ |
| дообучение корпуса | `distill_gen.py --target-tokens 301513 --workers 2`: +127 историй, +50 753 токена за 437 с (~116 tok/s) |

Итоговый корпус учителя: **756 историй, 302 266 токенов** (было 629 / 251 513; генератор
резюмируемый — дозаписал в `teacher_qwen3_4b.jsonl`).

## Данные ученика

- `scripts/teacher_to_chat.py C:\Work\Minerva\training\data\teacher_qwen3_4b.jsonl models\teacher_train.txt models\teacher_val.txt 40`
  → 716 train + 40 val пар `U: <prompt>` / `A: <completion>` (последние 40 историй — валидация).
- Токенизатор: `vulpes tokenizer train --data models\teacher_train.txt --vocab 4096 --out models\stories.vbt`
  (0.19 с); кодирование train: 311 670 токенов (16 МБ/с).
- Обучение SFT-маской: лосс только по completion учителя + `<|eos|>` (`load_chat`, `mask-prompt = 1`).

## Ученик и обучение

`configs/distill-stories.kv`: dim 256, 4 слоя, 8/4 голов, ffn 768, ctx 384, tied embeddings, vocab 4096 —
**4.20M параметров**.

```
vulpes train --config configs/distill-stories.kv --data models/teacher_train.txt \
  --tokenizer models/stories.vbt --val-data models/teacher_val.txt \
  --steps 650 --eval-every 100 --log models/stories_log.csv --out models/stories-student.vpm
```

- 650 шагов × batch 8 × ctx 384 = 1.997M токенов (~6.4 эпохи), **311 с** (~6 400 tok/s).
- Train loss 4.2 → 3.26 (ppl 26), **val loss 3.85 (ppl 47)**; метаданные в `.vpm`:
  `final_loss = 3.420846`, `val_loss = 3.850773`, `seconds = 311.02`, `data_fingerprint = 9e8f5a854ad32591`.

## Что отвечает ученик (temp 0.7, top-k 40)

- «Once upon a time there was a little girl named Lily.» →
  «She lived very kind and started a little village. One day, he found playing in the city, she saw a big hat on the wall. She was very worried that he could run around it by his human…»
- «Once upon a time there was a little boy named Tim.» →
  «She lived very tired. One day, she decided to go to the fields. She felt happy and saw a small dog with his mother…»
- «The little cat wanted to find some food for her mom.» →
  «He took the baby the bird, and then then ran away together. He tried a boy, and he had some more old…»

То есть: английский, простые предложения, стиль TinyStories, местами связные фразы — но логика
истории и местоимения плывут, на вопрос-ответ модель не отвечает (это не чат-ассистент, а LM,
обученный на историях). Валидационный ppl 47 против ~26 на трейне — переобучение на 716 историях.

## Экспорт

```
vulpes export-gguf --model models/stories-student.vpm --tokenizer models/stories.vbt --out models/stories-student-f16.gguf
vulpes export-gguf --model models/stories-student.vpm --tokenizer models/stories.vbt --out models/stories-student-q4_k.gguf --quant q4_k
```

- F16: 38 тензоров, 8.53 МБ; Q4_K: 29 Q4_K + 9 норм F32, **2.50 МБ**; `check_dequant.py` — 0.000000.
- `llama-cli` грузит Q4_K и продолжает историю («One day, he was very curious and didn't very nervous…»).
- Minerva `analyze`: `llama, Q4_K_M, params=4196608, layers=4, context_length=384`.

## Продолжение обучения (фон)

После доработки resume ученик продолжен с шага 650 до 2000 (тот же корпус, val из 40 историй):

```
vulpes train --resume models\stories-student.vpm --config configs\distill-stories.kv \
  --data models\teacher_train.txt --tokenizer models\stories.vbt --val-data models\teacher_val.txt \
  --steps 2000 --lr 1.5e-3 --save-every 100 --eval-every 100 --log-every 50 \
  --log models\stories_cont.csv --out models\stories-student.vpm
```

- старый `VULPESO1`-optimizer (шаг 650) загружен, расписание и RNG перезапущены; с первого
  чекпоинта (шаг 700) `.opt` пишется уже в `VULPESO2` (m/v/t + sched_step + RNG);
- чекпоинт каждые 100 шагов (`stories-student.vpm` + `.opt`), так что обрыв стоит ≤ 100 шагов;
- val loss: 3.9041 (700) → 3.8513 (800) → 3.8027 (1100), train loss 2.56 (1100);
- при конкуренции за CPU ~4–10 тыс. tok/s (процесс живёт в фоне, PID в `models\train.pid`).

## Выводы

1. Пайплайн Minerva → VULPES → GGUF работает целиком: генератор учителя → корпус → токенизатор →
   SFT-тренер → Q4_K → llama.cpp/Minerva.
2. 4.2M ученик за 5 минут CPU выучивает язык TinyStories и стиль учителя; для качества ближе к
   учителю нужны больше данных (тысячи историй) и/или KL-дистилляция с общим токенизатором.
3. Учитель на CPU (gpu=0, 8 потоков): ~107 tok/s, ~2.9 ГБ RSS — генерация корпуса в 1M токенов
   занимает ~2.6 часа.
