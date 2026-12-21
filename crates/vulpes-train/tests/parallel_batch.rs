//! Data-parallel batch training (worker threads) must match the sequential path.

use vulpes_core::{Ctx, Rng};
use vulpes_data::Dataset;
use vulpes_nn::{Llama, LlamaConfig};
use vulpes_train::{train, TrainConfig};

fn run(workers: usize) -> (Vec<f32>, Vec<f32>) {
    let cfg = LlamaConfig {
        vocab_size: 48,
        dim: 32,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        ffn_dim: 64,
        ctx_len: 16,
        rope_base: 10_000.0,
        rms_eps: 1e-5,
        tie_embeddings: false,
    };
    let mut ctx = Ctx::new();
    let mut rng = Rng::new(5);
    let model = Llama::init(&mut ctx, cfg.clone(), &mut rng);
    let tokens: Vec<u32> = (0..400).map(|_| rng.usize_below(cfg.vocab_size) as u32).collect();
    let data = Dataset::from_tokens(&tokens, cfg.ctx_len);
    let tcfg = TrainConfig {
        steps: 4,
        batch: 4,
        ctx: cfg.ctx_len,
        lr: 1e-2,
        min_lr_ratio: 0.1,
        warmup: 2,
        weight_decay: 0.0,
        grad_clip: 1.0,
        log_every: 0,
        eval_every: 0,
        save_every: 0,
        workers,
        seed: 9,
        distill_alpha: 0.0,
        distill_temp: 2.0,
    };
    let rep = train(&model, &mut ctx, &data, &tcfg, None, None, None, None, None);
    let mut flat = Vec::new();
    for (_, id) in model.param_list() {
        flat.extend_from_slice(&ctx.data(id).data);
    }
    (rep.losses, flat)
}

#[test]
fn batch_workers_match_sequential() {
    let (l1, w1) = run(1);
    let (l2, w2) = run(3);
    assert_eq!(l1.len(), l2.len());
    for i in 0..l1.len() {
        assert!((l1[i] - l2[i]).abs() < 2e-3, "step {} loss {} vs {}", i, l1[i], l2[i]);
    }
    let d = w1.iter().zip(w2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(d < 1e-3, "weights differ by {}", d);
}
