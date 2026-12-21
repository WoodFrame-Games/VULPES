# VULPES Roadmap

## v0.1 (сделано)
- [x] Тензоры, AVX2/FMA GEMM, reverse-mode autograd
- [x] Byte-level BPE + экспорт gpt2-токенизатора в GGUF
- [x] LLAMA (RMSNorm, RoPE, GQA, SwiGLU), tied embeddings
- [x] AdamW, warmup + cosine, grad clip
- [x] CE и KL-дистилляция (teacher из GGUF)
- [x] GGUF v3 writer (F32/F16, нормы F32), reader
- [x] C + ASM ядра за фичей `native-kernels`
- [x] Проверка в llama.cpp: загрузка и генерация

## v0.2 — скорость (сделано)
- [x] KV-кэш в инференсе (`KvCache`, `forward_cached`), тест против полного forward
- [x] Пул потоков (std only) и row-parallel GEMM: 5600 → 8700 tok/s на tiny-модели; `VULPES_THREADS`
- [x] Сэмплирование: top-p, min-p (к top-k, temperature, repetition penalty)
- [x] Скользящее окно: `KvCache::shift` (RoPE-перебазирование на `-drop`), генерация и чат не упираются в `ctx_len`
- [x] Chunked (flash-style) prefill attention в инференсе: блоки по 256 запросов, память O(H·chunk·total), тест на T=300
- [x] Инкрементальный тренер BPE (max-heap + пары→слова): 5 МБ / 40K слов / 4096 vocab 7.6 с → 3.5 с, результат байт-в-байт как у наивного
- [x] Tiled AVX2+FMA микрокернели (nn/tn 4×16, nt 4×2 — под 16 ymm-регистров): ×1.35–1.4 на модель
- [x] Data-parallel по батчу (`--workers`): воркеры со своей копией параметров и однопоточными GEMM, сборка градиентов в главный Ctx; tiny 45 с → 9.3 с, 10M 1275 → 1821 tok/s; тест против последовательного пути
- [x] Flash-attention в обучении: кастомная op `FlashAttention` (forward: `o` + `lse`, backward пересчитывает `p` блоками), без матрицы T×T; 1.84M 8505 → 10076, 10.13M 1821 → 1997 tok/s, тест против эталона и численный
- [x] GGUF-загрузка без клонирования тензоров (`into_tensor_map`): пик RAM учителя/модели вдвое ниже
- [x] Инкрементальный BPE-энкодер: O(1) поиск merge по rank + кэш слов на вызов; 5 МБ: 0.8–1.0 с → 0.28 с (18 МБ/с), вывод бит-в-бит
- [x] Кэш RoPE-таблиц (частоты на `(base, head_dim)`, cos/sin на позицию; общий для forward/backward/shift): +2–4% скорости обучения
- [x] `tokenizer encode-file` (u32 LE) и обучение по `--tokens corpus.ids` без повторной токенизации

## v0.3 — данные и качество (частично сделано)
- [x] SFT-маска: лосс только по ответам ассистента (`mask-prompt`, masked CE в ядре, численный тест)
- [x] Исправлено: градиенты параметров теперь обнуляются перед каждым шагом (раньше накапливались между шагами)
- [x] Валидационный набор (`--val-data`, `--eval-every`), CSV-лог обучения (`--log`), resume (`--resume`) с сохранением/загрузкой состояния AdamW (`<out>.opt`)
- [x] `vulpes eval --model ... --val-data ... [--ctx N]` — отдельная оценка val loss/perplexity (`.vpm` и `.gguf`)
- [x] Плоский датасет: токены и маски хранятся один раз, окно — срез `[s..s+ctx+1]` без копий; 100M токенов ≈ 400 МБ вместо окон-копий
- [ ] Числовой gradcheck через f64-режим (сейчас f32, точность ~1e-2)
- [ ] Загрузка корпусов больше 100 МБ (streaming, меммап)
- [ ] Перемешивание окон с перекрытием
- [ ] Датасеты в формате plain text / JSONL
- [x] Первый прогон на реальном русском корпусе: 8.06M модель (dim 384, 4 слоя, ffn 1024, ctx 128), 606k токенов русской Википедии, 500 шагов за 313 с, loss 6.90 → 5.93; F16/Q8_0 GGUF читают llama.cpp и Minerva (`docs/EXPERIMENT_8M.md`)
- [x] Надёжное прерывание/продолжение обучения: `--save-every N`, Ctrl+C (достройка шага + сохранение), `VULPESO2`-состояние (AdamW m/v/t + `sched_step` + RNG), атомарная запись `.vpm`/`.opt`, resume и для `distill`; тест на точное совпадение с непрерывным прогоном
- [x] Дистилляция TinyStories: учитель Qwen3-4B-Q4_K_M через Minerva (Rust `vulpes corpus gen`, учитель запускается `minerva serve`) (756 историй, 302 266 токенов), ученик 4.20M (650 шагов, 311 с, val ppl 47), Q4_K GGUF 2.50 МБ, проверено llama.cpp и Minerva (`docs/EXPERIMENT_DISTILL.md`)
- [ ] KL-дистилляция с общим токенизатором для больших учителей (сейчас sequence-level на корпусе учителя)

## v0.4 — дистилляция и инференс (частично сделано)
- [x] K-кванты в GGUF reader: Q2_K, Q3_K, Q4_K, Q5_K, Q6_K (+ Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/BF16)
- [x] Сверка де-кванта с эталоном (Python `gguf`, 0.000000; в репо — roundtrip/эталонные тесты `vulpes-gguf`)
- [x] Дистилляция из K-квантованного учителя; авто-ограничение ctx по учителю
- [x] Экспорт Q8_0/Q4_0 в GGUF (`--quant`, нормы F32); проверено llama.cpp и сверкой с эталонным декодером `gguf`
- [x] HTTP-сервер OpenAI API (`vulpes serve`): chat/completions, completions, models, health
- [x] SSE-стриминг (`stream: true`) и параллельные соединения (поток на запрос; пул GEMM безопасен для конкурентных вызовов)
- [x] Потоковое чтение GGUF с диска (файл не грузится целиком) + передача тензоров в `Ctx` без клона (`from_tensor_map_owned`)
- [x] Экспорт Q4_K и Q6_K из VULPES (`--quant q4_k|q6_k`): упаковка scales/mins, нибблов и 6-битных кодов; проверено эталонным `gguf` и `llama-cli`
- [x] Mirostat v2 (`--mirostat 2 --tau --eta`), отдельный `Mirostat`/`Sampler` в `vulpes-nn`, тесты
- [x] `vulpes eval` (val loss / ppl для `.vpm` и `.gguf`, свой `--ctx`); плоский датасет: окна — срезы без копий
- [x] Грамматика JSON для constrained decoding (`--grammar json|json-object`): инкрементальный валидатор RFC 8259, маскирование логитов по байтам токенов, остановка на достроенном значении; юнит-тесты
- [ ] Произвольные грамматики (GBNF/CFG)
- [x] `vulpes bench` (prefill tok/s на 16..1024, decode tok/s)
- [x] Метрики качества генерацией: `vulpes eval --probe data/eval_probes.txt` (ключевые слова, hit-rate; tiny-ru 6/8)
- [ ] Бенчмарки качества на большем наборе проб и сравнение моделей
- [x] mmap id-файла корпуса на Windows (`Dataset::load_ids` через `MapViewOfFile`); на других ОС — чтение в `Vec<u32>`
- [x] Mirostat v2 и JSON-грамматика в HTTP-сервере (`mirostat`, `tau`, `eta`, `grammar`), smoke-тесты

## v1.0 — Minerva
- [x] Проверка экспортированных GGUF через `minerva analyze` / `minerva plan`
- [x] Формат чекпоинтов `.vpm` v2 с метаданными обучения (шаги, loss, seed, lr, токенизатор, val_loss, teacher/alpha для дистилляции); `inspect` их печатает
- [x] Воспроизводимость: `data_fingerprint` (FNV-1a 64 токенов и маски) и `tokenizer_hash` (FNV файла) в метаданных `.vpm`
- [ ] Версия формата токенизатора и криптостойкий хэш данных
- [ ] Документация по обучению моделей 1B+ на нескольких машинах
