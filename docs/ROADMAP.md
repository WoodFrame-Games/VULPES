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
- [ ] Flash-attention в обучении (forward+backward без матрицы T×T)
- [ ] Инкрементальный BPE-энкодер (сейчас O(n²) на чанк)
- [ ] Кэш RoPE-таблиц

## v0.3 — данные и качество (частично сделано)
- [x] SFT-маска: лосс только по ответам ассистента (`mask-prompt`, masked CE в ядре, численный тест)
- [x] Исправлено: градиенты параметров теперь обнуляются перед каждым шагом (раньше накапливались между шагами)
- [x] Валидационный набор (`--val-data`, `--eval-every`), CSV-лог обучения (`--log`), resume (`--resume`) с сохранением/загрузкой состояния AdamW (`<out>.opt`)
- [ ] Числовой gradcheck через f64-режим (сейчас f32, точность ~1e-2)
- [ ] Загрузка корпусов больше 100 МБ (streaming, меммап)
- [ ] Перемешивание окон с перекрытием
- [ ] Датасеты в формате plain text / JSONL
- [ ] Эксперименты: 5M / 20M / 60M параметров на русском корпусе

## v0.4 — дистилляция и инференс (частично сделано)
- [x] K-кванты в GGUF reader: Q2_K, Q3_K, Q4_K, Q5_K, Q6_K (+ Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/BF16)
- [x] Сверка де-кванта с эталоном (`scripts/check_dequant.py`), бит-в-бит
- [x] Дистилляция из K-квантованного учителя; авто-ограничение ctx по учителю
- [x] Экспорт Q8_0/Q4_0 в GGUF (`--quant`, нормы F32); проверено llama.cpp и `check_dequant.py`
- [x] HTTP-сервер OpenAI API (`vulpes serve`): chat/completions, completions, models, health
- [ ] Экспорт K-квантов (Q4_K и т.п.) из VULPES
- [ ] Стриминг (SSE) и многопоточная обработка запросов в сервере
- [ ] Сэмплирование: mirostat, грамматики
- [ ] Метрики качества на валидационном наборе

## v1.0 — Minerva
- [x] Проверка экспортированных GGUF через `minerva analyze` / `minerva plan`
- [ ] Формат чекпоинтов с метаданными обучения (loss, шаги, токенизатор)
- [ ] Воспроизводимость: seed, датафрейм, версия формата
- [ ] Документация по обучению моделей 1B+ на нескольких машинах
