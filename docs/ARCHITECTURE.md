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
`scripts/check_dequant.py` против Python-пакета `gguf` — расхождение 0.000000 на всех типах.

K-квантованный учитель читается целиком в f32 при загрузке (`read_gguf` де-квантизует тензоры),
поэтому память под учителя — как у F32-модели; для больших учителей в будущем нужен ленивый де-квант по слоям.

## Ограничения

- Нет flash-attention: внимание материализует `[H, T, T]`.
- Нет скользящего окна: при переполнении контекста генерация останавливается, чат сбрасывает историю.
- Нет маскирования промпта в loss (модель учится и на токенах пользователя).
- `gemm_tn` в native-режиме вызывается только целиком (однопоточно).
