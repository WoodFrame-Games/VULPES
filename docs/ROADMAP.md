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
- [ ] Flash-style attention без материализации матрицы T×T
- [ ] Скользящее окно / context shift в генерации и чате
- [ ] Инкрементальный BPE-энкодер (сейчас O(n²) на чанк)
- [ ] Кэш RoPE-таблиц
- [ ] Параллелизм по батчу в обучении (сейчас параллелятся только GEMM)

## v0.3 — данные и качество
- [ ] Числовой gradcheck через f64-режим (сейчас f32, точность ~1e-2)
- [ ] Загрузка корпусов больше 100 МБ (streaming, меммап)
- [ ] Перемешивание окон с перекрытием, loss masking для промпта пользователя
- [ ] Датасеты в формате plain text / JSONL
- [ ] Эксперименты: 5M / 20M / 60M параметров на русском корпусе

## v0.4 — дистилляция и инференс (частично сделано)
- [x] K-кванты в GGUF reader: Q2_K, Q3_K, Q4_K, Q5_K, Q6_K (+ Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/BF16)
- [x] Сверка де-кванта с эталоном (`scripts/check_dequant.py`), бит-в-бит
- [x] Дистилляция из K-квантованного учителя; авто-ограничение ctx по учителю
- [ ] Экспорт Q8_0/Q4_0/Q4_K в GGUF
- [ ] Сэмплирование: mirostat, грамматики
- [ ] HTTP-сервер совместимый с OpenAI API (chat/completions)
- [ ] Метрики качества на валидационном наборе

## v1.0 — Minerva
- [x] Проверка экспортированных GGUF через `minerva analyze` / `minerva plan`
- [ ] Формат чекпоинтов с метаданными обучения (loss, шаги, токенизатор)
- [ ] Воспроизводимость: seed, датафрейм, версия формата
- [ ] Документация по обучению моделей 1B+ на нескольких машинах
