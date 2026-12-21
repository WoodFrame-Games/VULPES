//! Interrupted-and-resumed training must match an uninterrupted run exactly:
//! weights, optimizer state/t, LR-schedule position and RNG stream are restored.

use std::path::PathBuf;

use vulpes_core::{stop, Ctx, Rng};
use vulpes_data::Dataset;
use vulpes_nn::{Llama, LlamaConfig};
use vulpes_train::{train, AdamW, TrainConfig};

fn model_cfg() -> LlamaConfig {
    LlamaConfig {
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
    }
}

fn tcfg(steps: usize, save_every: usize) -> TrainConfig {
    TrainConfig {
        steps,
        batch: 4,
        ctx: 16,
        lr: 1e-2,
        min_lr_ratio: 0.1,
        warmup: 4,
        weight_decay: 0.01,
        grad_clip: 1.0,
        log_every: 0,
        eval_every: 0,
        save_every,
        workers: 1,
        seed: 9,
        distill_alpha: 0.0,
        distill_temp: 2.0,
    }
}

fn dataset() -> Dataset {
    let mut rng = Rng::new(5);
    let tokens: Vec<u32> = (0..400).map(|_| rng.usize_below(48) as u32).collect();
    Dataset::from_tokens(&tokens, 16)
}

fn flat_params(model: &Llama, ctx: &Ctx) -> Vec<f32> {
    let mut v = Vec::new();
    for (_, id) in model.param_list() {
        v.extend_from_slice(&ctx.data(id).data);
    }
    v
}

#[test]
fn interrupted_then_resumed_matches_uninterrupted() {
    let dir: PathBuf = std::env::temp_dir().join("vulpes_resume_test");
    std::fs::create_dir_all(&dir).unwrap();
    let model_path = dir.join("m.vpm");
    let opt_path = dir.join("m.vpm.opt");

    // Reference: 6 uninterrupted steps.
    let ref_losses;
    let ref_weights;
    {
        let mut ctx = Ctx::new();
        let mut rng = Rng::new(11);
        let model = Llama::init(&mut ctx, model_cfg(), &mut rng);
        let data = dataset();
        let rep = train(&model, &mut ctx, &data, &tcfg(6, 0), None, None, None, None, None);
        assert_eq!(rep.losses.len(), 6);
        assert!(!rep.interrupted);
        ref_losses = rep.losses.clone();
        ref_weights = flat_params(&model, &ctx);
    }

    // Run 1: same config (steps=6), interrupted after step 3 via the stop flag.
    let mut split_losses: Vec<f32> = Vec::new();
    let split_weights;
    {
        let mut ctx = Ctx::new();
        let mut rng = Rng::new(11);
        let model = Llama::init(&mut ctx, model_cfg(), &mut rng);
        let data = dataset();
        let mut ckpt = |step: usize, _val: Option<f32>, _m: &Llama, _c: &Ctx, _o: &AdamW, _r: &Rng| {
            if step == 3 {
                stop::request_stop();
            }
        };
        let rep = train(&model, &mut ctx, &data, &tcfg(6, 1), None, None, None, Some(&opt_path), Some(&mut ckpt));
        assert!(rep.interrupted, "expected graceful stop");
        assert_eq!(rep.start_step, 0);
        assert_eq!(rep.end_step, 3);
        assert_eq!(rep.losses.len(), 3);
        // CLI saves weights after train returns; optimizer state was saved by train itself.
        model.save_with_meta(&ctx, &model_path, &[]).unwrap();
        split_losses.extend_from_slice(&rep.losses);
    }

    // Run 2: resume from the saved checkpoint with the same config.
    {
        let mut ctx = Ctx::new();
        let model = Llama::load(&mut ctx, &model_path).unwrap();
        let data = dataset();
        let rep = train(&model, &mut ctx, &data, &tcfg(6, 1), None, None, Some(&opt_path), None, None);
        assert!(!rep.interrupted);
        assert_eq!(rep.start_step, 3, "schedule must continue from step 3");
        assert_eq!(rep.end_step, 6);
        assert_eq!(rep.losses.len(), 3);
        split_losses.extend_from_slice(&rep.losses);
        split_weights = flat_params(&model, &ctx);
    }

    assert_eq!(split_losses.len(), ref_losses.len());
    for (i, (a, b)) in split_losses.iter().zip(ref_losses.iter()).enumerate() {
        assert!((a - b).abs() < 1e-6, "step {} loss differs: split {} vs ref {}", i + 1, a, b);
    }
    let md = split_weights
        .iter()
        .zip(ref_weights.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(md < 1e-6, "weights differ after resume: max abs diff {}", md);

    let _ = std::fs::remove_file(&model_path);
    let _ = std::fs::remove_file(&opt_path);
}
