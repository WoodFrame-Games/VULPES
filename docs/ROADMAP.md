# VULPES Roadmap

## v0.1 (сделано)
- [x] Тензоры, AVX2/FMA GEMM, reverse-mode autograd
- [x] Byte-level BPE + экспорт gpt2-токенизатора в GGUF
- [x] LLAMA (RMSNorm, RoPE, GQA, SwiGLU), GQA, tied embeddings
- [x] AdamW, warmup + cosine, grad clip
- [x] CE и KL-дистилляция (teacher из GGUF)
- [x] GGUF v3 writer (F32/F16, нормы F32), reader (F32/F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0)
- [x] C + ASM ядра за фичей `native-kernels`
- [x] Проверка в llama.cpp: загрузка и генерация

## v0.2 — скорость
- [ ] KV-кэш в инференсе (сейчас окно пересчитывается целиком)
- [ ] Flash-style attention без материализации матрицы T×T
- [ ] Многопоточность (std::thread, разбиение по строкам GEMM и по головам)
- [ ] Инкрементальный BPE-энкодер (сейчас O(n²) на чанк)
- [ ] Кэш RoPE-таблиц
- [ ] Бенчмарк: tok/s forward/backward, сравнение Rust vs C vs ASM ядер

## v0.3 — данные и качество
- [ ] Числовой gradcheck через f64-режим (сейчас f32, точность ~1e-2)
- [ ] Загрузка корпусов больше 100 МБ (streaming, меммап)
- [ ] Перемешивание окон с перекрытием, loss masking для промпта пользователя
- [ ] Датасеты в формате plain text / JSONL
- [ ] Эксперименты: 5M / 20M / 60M параметров на русском корпусе

## v0.4 — дистилляция и инференс
- [ ] K-кванты в GGUF reader (Q4_K, Q6_K) для учителей
- [ ] Экспорт Q8_0/Q4_0 в GGUF
- [ ] Сэмплирование: top-p, min-p, mirostat
- [ ] HTTP-сервер совместимый с OpenAI API (chat/completions)
- [ ] Метрики качества на валидационном наборе

## v1.0 — Minerva
- [ ] Проверка экспортированных GGUF через `minerva analyze` / `minerva plan`
- [ ] Формат чекпоинтов с метаданными обучения (loss, шаги, токенизатор)
- [ ] Воспроизводимость: seed, датафрейм, версия формата
- [ ] Документация по обучению моделей 1B+ на нескольких машинах
