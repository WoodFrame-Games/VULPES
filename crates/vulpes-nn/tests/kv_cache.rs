//! KV-cache incremental decoding must reproduce the full (uncached) forward pass.

use vulpes_core::{Ctx, Rng};
use vulpes_nn::{KvCache, Llama, LlamaConfig};

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn cached_matches_full_forward() {
    let cfg = LlamaConfig {
        vocab_size: 64,
        dim: 32,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        ffn_dim: 64,
        ctx_len: 32,
        rope_base: 10_000.0,
        rms_eps: 1e-5,
        tie_embeddings: false,
    };
    let mut ctx = Ctx::new();
    let mut rng = Rng::new(21);
    let model = Llama::init(&mut ctx, cfg.clone(), &mut rng);

    let t = 12usize;
    let tokens: Vec<u32> = (0..t).map(|_| rng.usize_below(cfg.vocab_size) as u32).collect();
    let v = cfg.vocab_size;

    // Reference: full forward through the autograd path (positions 0..t).
    let logits = model.forward(&mut ctx, &tokens);
    let full = ctx.data(logits).data.clone();

    // 1) One-shot prefill must match everywhere.
    let mut cache = KvCache::new(&cfg);
    let one = model.forward_cached(&ctx, &mut cache, &tokens, 0);
    assert_eq!(cache.len, t);
    let d = max_diff(&one.data, &full);
    assert!(d < 2e-4, "prefill mismatch {}", d);

    // 2) Prefill 5 tokens, then decode one token at a time.
    let mut cache = KvCache::new(&cfg);
    let mut cat: Vec<f32> = Vec::new();
    let out = model.forward_cached(&ctx, &mut cache, &tokens[..5], 0);
    cat.extend_from_slice(&out.data);
    for i in 5..t {
        let out = model.forward_cached(&ctx, &mut cache, &tokens[i..i + 1], i);
        assert_eq!(out.shape, vec![1, v]);
        cat.extend_from_slice(&out.data);
        // Last-row logits after step i must equal the full forward at position i.
        let row_full = &full[i * v..(i + 1) * v];
        let d = max_diff(&out.data, row_full);
        assert!(d < 2e-4, "step {} mismatch {}", i, d);
    }
    let d = max_diff(&cat, &full);
    assert!(d < 2e-4, "chunked prefill mismatch {}", d);

    // 3) Uneven chunks: 5 + 4 + 3.
    let mut cache = KvCache::new(&cfg);
    let mut cat: Vec<f32> = Vec::new();
    let mut pos = 0usize;
    for len in [5usize, 4, 3] {
        let out = model.forward_cached(&ctx, &mut cache, &tokens[pos..pos + len], pos);
        assert_eq!(out.shape, vec![len, v]);
        cat.extend_from_slice(&out.data);
        pos += len;
    }
    let d = max_diff(&cat, &full);
    assert!(d < 2e-4, "uneven chunk mismatch {}", d);

    // 4) Reset must make the cache reusable from position 0.
    cache.reset();
    let again = model.forward_cached(&ctx, &mut cache, &tokens, 0);
    let d = max_diff(&again.data, &full);
    assert!(d < 2e-4, "reset mismatch {}", d);
}

#[test]
fn chunked_prefill_matches_full_forward() {
    // T > ATTN_CHUNK (256) exercises several attention blocks with different masks.
    let cfg = LlamaConfig {
        vocab_size: 64,
        dim: 32,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        ffn_dim: 64,
        ctx_len: 320,
        rope_base: 10_000.0,
        rms_eps: 1e-5,
        tie_embeddings: false,
    };
    let mut ctx = Ctx::new();
    let mut rng = Rng::new(41);
    let model = Llama::init(&mut ctx, cfg.clone(), &mut rng);
    let t = 300usize;
    let tokens: Vec<u32> = (0..t).map(|_| rng.usize_below(cfg.vocab_size) as u32).collect();
    let v = cfg.vocab_size;
    let logits = model.forward(&mut ctx, &tokens);
    let full = ctx.data(logits).data.clone();

    let mut cache = KvCache::new(&cfg);
    let out = model.forward_cached(&ctx, &mut cache, &tokens, 0);
    let d = max_diff(&out.data, &full);
    assert!(d < 5e-4, "chunked prefill mismatch {}", d);

    // Incremental tail after the chunked prompt must also match.
    let extra: Vec<u32> = (0..5).map(|_| rng.usize_below(cfg.vocab_size) as u32).collect();
    let mut all = tokens.clone();
    all.extend_from_slice(&extra);
    let logits2 = model.forward(&mut ctx, &all);
    let full2 = ctx.data(logits2).data.clone();
    let mut last_row_ok = Vec::new();
    for (i, &tok) in extra.iter().enumerate() {
        let pos = tokens.len() + i;
        let out = model.forward_cached(&ctx, &mut cache, &[tok], pos);
        last_row_ok.push(max_diff(&out.data, &full2[(pos * v)..(pos + 1) * v]));
    }
    let worst = last_row_ok.iter().cloned().fold(0.0f32, f32::max);
    assert!(worst < 5e-4, "tail after chunked prefill mismatch {}", worst);
}

#[test]
fn shift_rebases_window() {
    // One layer makes the shifted cache exactly equal to a fresh forward over the window.
    // With more layers, deeper layers keep hidden states computed with the dropped context.
    let cfg = LlamaConfig {
        vocab_size: 64,
        dim: 32,
        n_layers: 1,
        n_heads: 4,
        n_kv_heads: 2,
        ffn_dim: 64,
        ctx_len: 32,
        rope_base: 10_000.0,
        rms_eps: 1e-5,
        tie_embeddings: false,
    };
    let mut ctx = Ctx::new();
    let mut rng = Rng::new(33);
    let model = Llama::init(&mut ctx, cfg.clone(), &mut rng);
    let t = 12usize;
    let tokens: Vec<u32> = (0..t).map(|_| rng.usize_below(cfg.vocab_size) as u32).collect();

    for drop in [1usize, 4, 7] {
        // Reference: plain forward over the window tokens[drop..drop+5] with positions 0..5.
        let window = &tokens[drop..drop + 5];
        let logits = model.forward(&mut ctx, window);
        let full = ctx.data(logits).data.clone();
        let v = cfg.vocab_size;

        // Cached: prefill tokens[..drop+4], shift by `drop`, then feed tokens[drop+4..drop+5].
        let mut cache = KvCache::new(&cfg);
        model.forward_cached(&ctx, &mut cache, &tokens[..drop + 4], 0);
        cache.shift(drop, cfg.rope_base);
        assert_eq!(cache.len, 4);
        let out = model.forward_cached(&ctx, &mut cache, &tokens[drop + 4..drop + 5], 4);
        let row_last = &full[4 * v..5 * v];
        let d = max_diff(&out.data, row_last);
        assert!(d < 2e-4, "shift({}) mismatch {}", drop, d);
    }
}
