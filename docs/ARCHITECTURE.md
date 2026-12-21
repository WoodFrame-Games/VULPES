# Архитектура VULPES

## Поток данных

```
текст ──► vulpes-tokenizer (BPE) ──► [id токенов] ──► vulpes-data (окна ctx+1)
                                                          │
                                                          ▼
   vulpes-nn: Llama::forward(ctx, tokens) ──► logits [T, V] (узел в Ctx)
                                                          │
              ┌───────────────────────────────────────────┴──────────────┐
              ▼                                                          ▼
   cross_entropy(logits, targets)                        kl_div(logits, teacher_logits, T)
              └──────────────────► loss = (1-α)·CE + α·KL ◄─────────────┘
                                      │
                                      ▼
                         Ctx::backward(loss)  (лента, обратный порядок)
                                      │
                                      ▼
                         AdamW::step(ctx, params, lr)
```

## vulpes-core

- `Tensor` — плотный row-major f32, только контигуозные тензоры.
- `Ctx` — арена узлов: `Node { data, grad, op, requires_grad }` + `tape: Vec<usize>`.
  Параметры создаются первыми, поэтому `Ctx::truncate(n_params)` освобождает активации шага, не трогая веса.
- `Op` (17 операций): Matmul, Linear, Add, AddBcast, Mul, MulScalar, RmsNorm, Silu, Softmax,
  CausalSoftmax, Embedding, Rope, ViewHeads, MergeHeads, RepeatKv, TransposeHd, CrossEntropy, KlDiv.
- `Linear` — `x @ w^T` для весов `[out, in]`. `Matmul` — обычное `a @ b` (нужно для `Q @ K^T`, `P @ V`).
- `simd`: `gemm_nn` / `gemm_nt` / `gemm_tn`, AVX2+FMA intrinsics; за фичей `native-kernels` — C/ASM.

### Производные (кратко)

- Matmul: `dA = dC·Bᵀ`, `dB = Aᵀ·dC` (batched по головам).
- Linear: `dX = dC·W`, `dW = dCᵀ·X`.
- RMSNorm: `dx = dy·w·r − x·r³·(Σ dy·w·x)/D`, `dw += dy·x·r`, `r = (mean(x²)+ε)^(−1/2)`.
- CausalSoftmax: `dx = y ⊙ (dy − Σ dy·y)`; маска учтена нулями в `y`.
- RoPE: обратный поворот на −θ.
- CrossEntropy: `dlogits = g·(softmax − onehot)/T`, где `g` — входящий градиент скаляра.
- KlDiv: `dstudent = g·T·(q − p)/T_tokens`, `q = softmax(z/T)`, `p = softmax(z_teacher/T)`.

## vulpes-nn

`LlamaConfig { vocab_size, dim, n_layers, n_heads, n_kv_heads, ffn_dim, ctx_len, rope_base, rms_eps, tie_embeddings }`.

Слой: `x = x + Wo·Attn(RMSNorm(x))`, затем `x = x + Wd·(SiLU(Wg·RMSNorm(x)) ⊙ Wu·RMSNorm(x))`.
Внимание: `q = view_heads(rope(Wq·xn))`, `k/v` с `n_kv_heads`, `repeat_kv`, `scores = q·kᵀ/√D` `[H,T,T]`, causal softmax, `o = merge_heads(p·v)`.

Чекпоинт `.vpm`: `VULPESM1`, конфиг, именованные тензоры в f32. Имена совпадают с GGUF.

## vulpes-gguf

- Writer: GGUF v3, выравнивание 32, тензоры F16 (нормы F32) или все F32 (`--f32`).
- Метаданные: `general.architecture=llama`, `llama.*` (context_length, embedding_length, block_count,
  feed_forward_length, attention.head_count, attention.head_count_kv, attention.layer_norm_rms_epsilon,
  rope.dimension_count, rope.freq_base), `tokenizer.ggml.model=gpt2`, `pre=gpt-2`, tokens/token_type/merges,
  bos/eos/padding, chat_template.
- Reader: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0; K-кванты не поддержаны (явная ошибка).

## Дистилляция

Учитель загружается из GGUF в отдельный `Ctx`, считается forward на том же батче токенов,
логиты копируются в константный узел ученика, лента учителя сбрасывается `truncate(n_params)`.
Ученик использует тот же токенизатор, что и учитель (проверяется по vocab).

## Инференс с KV-кэшем

`Llama::forward_cached(&self, params: &Ctx, cache: &mut KvCache, tokens: &[u32], pos0)`
считает forward без ленты автограда:

- `KvCache` хранит для каждого слоя `K` и `V` в layout `[kv_heads, max_len, head_dim]`;
- новые токены дописываются в позиции `pos0..pos0+T`, координата `pos0` равна `cache.len`;
- RoPE использует абсолютные позиции `pos0 + ti`, поэтому префилл и пошаговый декод дают те же логиты,
  что и полный forward (проверяется `crates/vulpes-nn/tests/kv_cache.rs`);
- внимание считается по всем `total = pos0 + T` ключам с маской `causal_softmax_offset(scores, total - T)`.

CLI `generate` и `chat` используют этот путь: префилл промпта одним вызовом, далее один токен за шаг.
При заполнении `ctx_len` генерация останавливается; чат сбрасывает кэш и историю, когда следующий ход не помещается.

## Потоки

`vulpes-core::pool` — постоянный пул рабочих потоков на `Mutex`/`Condvar` (без внешних крейтов).
GEMM делятся по строкам результата; вызывающий поток выполняет chunk 0, воркеры — остальные.
Число потоков: `VULPES_THREADS`, иначе `available_parallelism` (до 32). Мелкие произведения
(`m*n*k < 2^19`) идут в один поток; на каждый дополнительный поток нужно не меньше `2^20` умножений-сложений.
Результат детерминирован: разбиение по строкам не меняет порядок суммирования внутри элемента.

## K-кванты в GGUF reader

Поддержаны блоки `QK_K = 256`: Q2_K (84 Б), Q3_K (110 Б), Q4_K (144 Б), Q5_K (176 Б), Q6_K (210 Б),
а также legacy Q4_0/Q4_1/Q5_0/Q5_1/Q8_0, F16, BF16, F32. Раскладка блоков взята из `ggml-quants.c`
(hmask в Q3_K идёт ПЕРЕД qs; в Q6_K значения внутри 128-блока идут четырьмя чанками по 32, а не
интерливингом; масштабы f16 могут быть субнормальными). Корректность проверяется
Сверка де-кванта всех типов с эталонным Python-пакетом `gguf` — расхождение 0.000000 на всех типах (разовая проверка; в репозитории её закрывают roundtrip-тесты и эталонные блоки `cargo test -p vulpes-gguf`).

K-квантованный учитель читается целиком в f32 при загрузке (`read_gguf` де-квантизует тензоры),
поэтому память под учителя — как у F32-модели; для больших учителей в будущем нужен ленивый де-квант по слоям.

## Скользящее окно

`KvCache::shift(drop, rope_base)` отбрасывает `drop` самых старых позиций и перебазирует оставшиеся в `0..len-drop`:

- `K`/`V` копируются `copy_within` внутри каждого kv-заголовка;
- каждый сохранённый `K` дополнительно поворачивается на `-drop` (углы RoPE складываются:
  `R(-drop)·R(p) = R(p-drop)`), поэтому относительные позиции внутри окна сохраняются;
- `history` в CLI сдвигается на те же `drop` элементов (для repetition penalty).

Точность: ключи первого слоя после сдвига совпадают со свежим префиллом окна (unit-тест в `vulpes-nn`).
На слоях > 0 скрытые состояния хранимых токенов были посчитаны с уже выброшенным контекстом —
это стандартное приближение KV-cache shift. Тест `kv_cache.rs::shift_rebases_window` проверяет
однослойную модель, где сдвиг точен.

## SFT-маска

`Dataset` хранит `masks: Vec<Vec<u8>>` параллельно токенам. В диалогах `U:/A:` токены промпта
(`<|user|>`, текст пользователя, `<|assistant|>`) получают маску 0, ответ и `<|eos|>` — 1.
Тренер вызывает `Ctx::cross_entropy_masked(logits, targets, mask)`:
`loss = Σ m_t·(−log p_t) / max(Σ m_t, 1)`, `dlogits = g·m_t·(softmax − onehot)/Σ m_t`.
KL-дистилляция по-прежнему считается по всем позициям. Отключается `--mask-prompt 0`.

## Квантизация при экспорте

`export-gguf --quant f16|f32|q8_0|q4_0`. Нормы (`keep_f32`) и тензоры с длиной строки не кратной 32
остаются F32/F16.

- Q8_0: блок 32 значения, f16 `d = amax/127`, 32 × i8 (`34` байта).
- Q4_0: блок 32 значения, f16 `d = amax/7`, нибблы `q = round(x/d)+8`, младшие — элементы 0..16
  (`18` байт). Де-квант: `(q − 8)·d`.

Оба формата совпадают с эталонным `gguf` побитово и принимаются llama.cpp.

## HTTP-сервер

`vulpes serve --model ... --tokenizer ... --port 8080` — `std::net::TcpListener`.
Свой минимальный JSON-парсер (объекты, массивы, строки с `\uXXXX` и суррогатными парами, числа).
Маршруты: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`.

- **Параллельность**: модель (`Runner`) и токенизатор в `Arc`, каждое соединение обслуживается своим
  потоком; генерация только читает `Runner` (KV-кэш, история и RNG создаются на запрос).
- **SSE** (`"stream": true`): заголовки `text/event-stream`, затем `data: {...}` чанки
  `chat.completion.chunk` (первый с `delta.role`, далее `delta.content` — только целые UTF-8 символы
  через `PieceStream`), финальный чанк с `finish_reason` и `usage`, затем `data: [DONE]`.
- Пул GEMM не реентрантен: `Pool::run` берёт `dispatch.try_lock()`; если воркеры уже заняты другим
  потоком, вызывающий выполняет все чанки сам (корректно, без внутреннего параллелизма).
- `complete()` принимает колбэк `on_token`, общий для non-stream и SSE путей; при одинаковом seed
  текст стрима совпадает с обычным ответом (проверяет `vulpes test-server`).
- Параметры запроса: `temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `seed`, `max_tokens`,
  `mirostat` (2 — v2), `tau`, `eta`, `grammar` (`"json"` / `"json-object"`; неизвестная — 400).
  Сэмплер и грамматика создаются на запрос; маскирование логits и остановка на `accepting()` — те же,
  что в CLI (`crate::mask_for_grammar`).

## Грамматика JSON (constrained decoding)

`vulpes-cli::grammar::JsonGrammar` — инкрементальный валидатор одного JSON-значения по RFC 8259
(стек контейнеров `{`/`[`, режимы ожидания значения/ключа/двоеточия/запятой, строки с escape и
`\uXXXX`, числа с состояниями Minus/Zero/Int/Dot/Frac/Exp/ExpSign/ExpDigits, литералы true/false/null).
Число завершается при появлении структурного байта (байт переобрабатывается в новом режиме) или в
конце корня (`accepting()`). `JsonGrammar::object()` требует, чтобы корень был объектом.

В `generate_cached` перед каждым шагом:
1. если `grammar.accepting()` — генерация останавливается (значение достроено);
2. для каждого id словаря клон грамматики скармливает байты токена; невалидные и все специальные
   токены получают `-inf` (одиночные байтовые токены есть в словаре всегда, поэтому продолжение
   существует);
3. после выбора токена его байты применяются к грамматике.

Проверка: `generate --grammar json-object` на `tiny-ru` с разными seed выдаёт строки, которые
`json.loads` принимает (`{}` и вложенные варианты), плюс 5 юнит-тестов на валидные/невалидные строки.

## Сэмплирование: Mirostat v2

`Sampler { opts, mirostat: Option<Mirostat> }` в `vulpes-nn`; `Mirostat::new(tau, eta)` стартует с `mu = 2·tau`.
`sample_mirostat`: штраф повторов → температура → сортировка вероятностей → префикс, пока накопленная
вероятность < `exp(mu)` → выборка внутри префикса → `surprise = −ln(p)`, `mu = clamp(mu − eta·(surprise − tau), −20, 20)`.
`temp ≤ 0` — жадная выборка без обновления `mu`. CLI: `--mirostat 2 --tau 5 --eta 0.1`; сервер пока использует
top-k/top-p/min-p. Тесты `tests/sampler.rs`.

## Плоский датасет и `vulpes eval`

`Dataset` хранит поток токенов один раз (`TokenStore::Owned(Vec<u32>)` или на Windows
`TokenStore::Mapped(Mapping)`): `window(i)` возвращает срезы `вход/цель/маска` без копий
(`masks` пуст → все позиции обучаются). `load_ids` на Windows открывает файл через
`CreateFileMappingW(PAGE_READONLY)` + `MapViewOfFile(FILE_MAP_READ)` и трактует байты как `u32 LE`
(платформа little-endian), на других ОС читает в `Vec<u32>`; файл должен быть кратен 4 байтам.
`vulpes eval` считает `eval_loss`
(средний CE/masked CE по окнам, без градиентов) и печатает loss, ppl, sequences, tok/s для `.vpm` и `.gguf`.

## Экспорт K-квантов (Q4_K, Q6_K)

`export-gguf --quant q4_k|q6_k`. Пишутся только тензоры с `row % 256 == 0` (row = последняя размерность,
т.е. вход линейного слоя); нормы и остальные — F32/F16.

- **Q4_K** (блок 256 = 8×32, 144 байта): для каждой 32-подгруппы `mn=min(x,0)`, `s=(max−mn)/15`,
  затем на весь суперблок `d = f16(max(s)/63)`, `dmin = f16(max(−mn)/63)`; 6-битные `sc_j`, `m_j`
  округляются и упаковываются в 12 байт в раскладке `get_scale_min_k4` (низкие 6 бит и старшие 2 бита
  в разных байтах); `q = round((x + dmin·m_j)/(d·sc_j))` в 0..15, нибблы — младшие для чётной подгруппы,
  старшие для нечётной. `d`/`dmin` округляются через f16 до расчёта `q`, чтобы кванты соответствовали
  сохранённым масштабам.
- **Q6_K** (блок 256 = 16×16, 210 байт): `rel_j = amax/31`, `d = f16(max(rel)/127)`,
  `sc_j = round(rel_j/d)` (i8), `q = round(x/(d·sc_j))` в −32..31; хранится `u = q + 32` (6 бит):
  младшие 4 бита в `ql` (два потока: значения 0..31 и 32..63 подгрупп), старшие 2 бита в `qh`
  (по 2 бита на каждый из четырёх чанков), затем 16 байт scales и f16 `d`.
- Проверка: де-квант на собственных экспортах сверялся с эталонным декодером `gguf` (0.000000); в репо — `cargo test -p vulpes-gguf`;
  `llama-cli` загружает и генерирует; unit-тест round-trip: относительный RMSE Q4_K < 0.12, Q6_K < 0.04
  (на qtest-весах фактические 0.077 и 0.019).
- Качество на крошечной 1-слойной модели: Q6_K воспроизводит ответ F16, Q4_K деградирует так же,
  как Q4_K_M от llama-quantize (модель слишком мала для 4 бит).

## Потоковое чтение GGUF

`read_gguf` открывает файл и читает его курсором: заголовок и метаданные разбираются последовательно,
затем для каждого тензора выполняется `seek(data_start + offset)`, чтение только его упакованных байт
(`packed_size`) и де-квант в f32. Целый файл в память не загружается. `Gguf::into_tensor_map` +
`Llama::from_tensor_map_owned` перемещают тензоры в `Ctx` без клона, поэтому пик RAM при загрузке
учителя ≈ размер f32-весов (а не файл + f32 + клон).

## Chunked prefill attention

`forward_cached` не материализует матрицу `[H, T, total]`: `chunked_attention` режет запросы на блоки
по `ATTN_CHUNK = 256` и для каждого блока считает `scores [H, bl, total] → causal_softmax_offset(q0 + b) → p·V`.
Математика та же, что у полного внимания (тест `chunked_prefill_matches_full_forward`: T=300 против
автоградового forward). Память: O(H·chunk·total) вместо O(H·T·total); при ctx 4096 и H=8 это ~33 МБ
против ~1 ГБ на матрицу. При T=638 на 6.88M модели префилл стоит ~285 мс против ~265 мс у полного
варианта (небольшая плата за память). В обучении (`forward`) пока используется полная матрица.

## GEMM-микрокернели (`simd_avx2.rs`)

AVX2 даёт 16 ymm-регистров, поэтому блоки подобраны без спиллов:

- `gemm_nn`, `gemm_tn`: 4 строки результата × 16 столбцов — 8 аккумуляторов + 2 вектора B + 1 broadcast A;
  B читается один раз на 4 строки (было: перезагрузка C и B на каждый `p`);
- `gemm_nt`: 4 строки A × 2 строки B — 8 аккумуляторов + 4 вектора A + 2 вектора B; горизонтальные
  суммы один раз на блок;
- хвосты (строки/столбцы не кратны блоку) — 8-широкие AVX2 или скалярные циклы.
- Важно: `#[target_feature(enable = "avx2,fma")]` обязателен на самих функциях-ядрах, иначе интринсики
  не инлайнятся и каждая FMA превращается в вызов (замер: падение с 3544 до 1064 tok/s).
- Первая версия с 4×32 (16 аккумуляторов + 5 регистров) спиллила и была в 3.3× медленнее.

Замеры (10 шагов, ctx 256): 1.84M 3544 → 4800, 3.41M 1926 → 2596, 10.13M 909 → 1264 tok/s.
Feature `native-kernels` по-прежнему использует C/ASM-ядра. Единый контракт всех ядер (Rust, C, ASM):
**C перезаписывается** (`C = A·B`, не `+=`). ASM-ядро `vulpes_gemm_nn_asm` обнуляет строку `c` перед
накоплением, C `vulpes_gemm_nt` пишет `=`, C `vulpes_gemm_tn` обнуляет блок. Тест `tests/simd.rs`
передаёт заведомо «грязный» буфер `c`, чтобы контракт проверялся на обеих ветках (раньше flash-attention
с переиспользуемыми буферами ломался именно на native-ветке из-за старого `+=`).

## Параллелизм по батчу (`--workers`)

`train` при `workers > 1` (0 = авто: `min(размер пула, batch)`) на каждом шаге:

1. обнуляет градиенты и обрезает главный `Ctx` до параметров;
2. в `std::thread::scope` запускает воркеров; каждый клонирует параметры в свой `Ctx`
   (ids совпадают с главным), включает `pool::disable_nested(true)` (внутренние GEMM однопоточные,
   пул не реентрантен) и считает forward+backward по своим сэмплам (`skip(w).step_by(workers)`),
   возвращая сумму (m, v)-градиентов;
3. главный поток складывает градиенты через `Ctx::add_grad_data`, делает grad clip и шаг AdamW.

Дистилляция (`teacher.is_some()`) всегда идёт последовательным путём: учитель — общее изменяемое состояние.
Цена: копия параметров на воркер (`workers × params × 4 Б`) и копирование градиентов; для 10M модели
и 4 воркеров это ~160 МБ на шаг. Тест `parallel_batch.rs`: 3 воркера против 1 — loss и веса совпадают.
Замеры: 1.84M 4764 → 8505, 3.41M 2610 → 4617, 10.13M 1275 → 1821 tok/s; tiny 400 шагов 45 с → 9.3 с.

## Инкрементальный тренер BPE

`Tokenizer::train` держит `pair_counts`, `where_: pair → set(word_idx)` и ленивую max-кучу
`(count, Reverse(pair))`; при merge обновляются только слова, содержащие пару, с учётом кратности
внутри слова. Куча разбирает устаревшие записи (перекладывает с актуальным count). Порядок merge
совпадает с наивным пересчётом (ничьи — меньшая пара), что проверяет `tests/bpe_equiv.rs`
байт-в-байт на `data/ru_chat.txt`. Бенчмарк: 5 МБ, 40K уникальных слов, 3835 merge — 7.6 с → 3.5 с.

## Валидация, лог и resume

- `eval_loss` считает средний masked CE по `--val-data` без градиентов (лог `val loss/ppl` и колонка `val_loss`).
- `--log train.csv` пишет `step,loss,lr,val_loss` по каждому шагу.
- `AdamW::save/load` — бинарник `VULPESO1`: счётчик шагов и (m, v) по параметрам в порядке `param_list()`.
  `train` сохраняет состояние в `<out>.opt`; `--resume model.vpm` грузит веса и, если рядом есть
  `model.vpm.opt`, продолжает с тем же состоянием оптимизатора (`--no-opt-state` отключает запись).
- Важно: `train` вызывает `ctx.zero_grads()` в начале каждого шага (градиенты копятся только по сэмплам батча).

## Кэш RoPE-таблиц (`rope_table.rs`)

`RopeTable` хранит `freqs[i] = base^(-2i/d)` и таблицы `cos/sin [pos*half + i]`; `RopeCache`
индексирует их по `(base.to_bits(), head_dim)`. Таблица растёт геометрически (`next_power_of_two`,
минимум 64 позиции) по мере использования. Таблицу используют:

- `ops::rope` (инференс и forward обучения) и backward `Op::Rope` (обратный поворот);
- `KvCache::shift` — поворот на `−drop` берёт строку `drop` и отрицает sin (одна блокировка на весь сдвиг).

`Mutex` один на процесс; в batch-воркерах блокировка берётся на вызов rope (не на элемент).
Тест `tests/rope.rs`: таблица против прямой формулы (включая `base=500000`, `pos=4095`);
поворот на `−drop` эквивалентен RoPE на `p−drop`. Скорость обучения +2–4%.

## BPE-энкодер и pre-tokenized корпус

- `Tokenizer::bpe_word`: жадный merge по минимальному rank из `ranks: HashMap<pair, rank>`,
  новый id = `256 + rank` (раньше был линейный поиск по `merges` на каждый merge).
- `encode_plain`: локальный кэш `слово → id` на вызов — повторяющиеся слова корпуса кодируются один раз.
- `vulpes tokenizer encode-file --input corpus.txt --output corpus.ids` пишет поток `u32 LE`
  (5 МБ: 0.8–1.0 с → 0.28 с, 18 МБ/с; id бит-в-бит те же).
- `Dataset::load_ids` читает такой файл в `Vec<u32>` и режет окна; `vulpes train --tokens corpus.ids`.
  Ограничение: только обычный LM-лосс (маска all-ones, без SFT-маски и специальных токенов).

## Flash-attention в обучении

`Ctx::attention(q, k, v, scale)` (op `FlashAttention`) заменяет цепочку `transpose_hd → matmul → scale →
causal_softmax → matmul` в `Llama::forward`:

- forward (`ops::flash_attention_forward`): для каждого heads и блока запросов `FLASH_CHUNK = 64`
  считается `scores [bq, bq_end] = Q_blk·Kᵀ` (gemm_nt), причинная softmax построчно, `O_blk = P·V` (gemm_nn),
  сохраняются `O [H,T,D]` и `lse [H,T]` (log-sum-exp). Буфер `[64, T]` на голову, никаких `[H,T,T]`.
- backward (`ops::flash_attention_backward`): `delta = Σ_d dO·O`; для каждого блока вероятности
  пересчитываются `p = exp(scores·scale − lse)` (маска), затем
  `dV += Pᵀ·dO_blk`, `dP = dO_blk·Vᵀ`, `dS = p·(dP − delta)·scale`, `dQ_blk = dS·K_blk`, `dK += dSᵀ·Q_blk`.
  Всё через `gemm_nn/nt/tn` (tiled AVX2 или C/ASM).
- `lse` хранится в варианте `Op`, поэтому `Op` клонируется на шаг (раньше был мелкий enum).
- Проверки: `tests/flash.rs` (forward против эталона, backward численно, chunk 5 == 64), сквозной
  `gradcheck` (max rel err 0.0083), `kv_cache.rs` (инференс chunked-путь совпадает с обучением).
- Скорость: 1.84M 8505 → 10076, 3.41M 4617 → 5376, 10.13M 1821 → 1997 tok/s; потери те же до 4 знаков.

## Память при загрузке GGUF

`Gguf::into_tensor_map` перемещает тензоры вместо клонирования: при загрузке учителя или GGUF-модели
для инференса пик RAM уменьшается почти вдвое (раньше `tensor_map()` копировал все f32-данные).

## Прерывание и точное продолжение обучения

- `VULPESO2` (`<out>.opt`): magic, `t` AdamW (u32), `sched_step` (u64), RNG `[u64;4]`, затем m/v.
  `load_state` читает и `VULPESO1` (без позиции расписания/RNG → `Ok(None)`).
- `cfg.steps` — абсолютная цель: при resume цикл идёт `sched_step..steps`, `lr_at(step)` и
  `Rng::from_state` восстанавливают расписание и поток батчей; `workers=1` даёт побитово тот же
  результат, что непрерывный прогон (тест `crates/vulpes-train/tests/resume.rs`).
- `--save-every N` вызывает колбэк `CheckpointFn(step, Option<f32> latest_val, &Llama, &Ctx, &AdamW, &Rng)`; CLI в нём пишет
  `.vpm` (атомарно: temp + rename) и `.opt`.
- Ctrl+C: `SetConsoleCtrlHandler` в CLI; первый сигнал → `vulpes_core::stop::request_stop()`, цикл
  достраивает шаг, сохраняет состояние и выходит с `TrainReport::interrupted = true`; второй сигнал —
  стандартное завершение процесса.
- `distill` использует те же opt-файлы (`--student m.vpm` + `m.vpm.opt`).

## Чекпоинт v2 и `vulpes bench`

`.vpm` v2: `VULPESM1`, версия 2, конфиг, `n_meta`, пары строк `key/value`, затем тензоры как в v1.
`Llama::save_with_meta` / `load_with_meta`; `load` читает обе версии и возвращает только модель.
CLI пишет: mode, steps, final_loss, seconds, seed, lr, batch, ctx, workers, tokenizer, vocab, data,
mask_prompt, val_loss/val_step, resumed_from (и teacher/alpha/temp_distill для дистилляции).
`vulpes inspect` печатает этот блок.

`vulpes eval --probe data/eval_probes.txt`: файл проб — пары строк `Q: вопрос` / `K: ключ1, ключ2`;
для каждой пробы ответ генерируется тем же `generate_cached` (emit=false, свежий KV-кэш, chat-шаблон,
`--tokens`, `--temp`, `--seed`) и засчитывается, если хотя бы один ключ входит в ответ без учёта
регистра. Печатается `[hit]/[miss]` по пробе и итог `hits/total`. Это грубая эвристика, но она ловит
регрессии генерации, которые val loss не видит. `Dataset::fingerprint()` — FNV-1a 64 по токенам
(LE-байты), маске и длине; CLI пишет `data_fingerprint` и `tokenizer_hash` в метаданные `.vpm` v2.

`vulpes bench --model ... --tokenizer ... [--tokens N]`: префилл фиксированных длин 16..1024
(минимум из 3–5 прогонов, `KvCache::new` + `forward_cached`) и декод N жадных шагов с KV-кэшем
(без ранней остановки по EOS) — числа tok/s для префилла и по-токенного декода.

## Ограничения

- Скользящее окно приближённо на слоях > 0 (см. выше).
- Нет маскирования KL-части дистилляции по промпту (маска применяется только к CE).
- `gemm_tn` в native-режиме вызывается только целиком (однопоточно).
- Сервер однопоточный, без SSE-стриминга и системного токена.
- `--tokens corpus.ids` не поддерживает SFT-маску и специальные токены (это plain-LM корпус); `--data` с `U:/A:` нужен для диалогов.
- Таблица RoPE растёт до максимально использованной позиции и не вытесняется; для многих разных `(base, head_dim)` память суммируется.
