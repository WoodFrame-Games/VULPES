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

## Ограничения

- Нет KV-кэша: генерация — полный forward окна на каждый токен.
- Нет маскирования промпта в loss (модель учится и на токенах пользователя).
- Внимание материализует `[H, T, T]`, при ctx > 2K понадобится flash-вариант.
