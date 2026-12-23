//! Evaluate a VULPES checkpoint on a fixed token batch (for PyTorch parity).
//! Usage: eval_parity <model.vpm> <batch.bin> [micro_batch]
//! batch.bin: u32 LE inputs [batch*ctx] followed by u32 LE targets [batch*ctx].

use std::fs;
use vulpes_core::Ctx;
use vulpes_gpu::{GpuLlama, GpuModelConfig};
use vulpes_nn::Llama;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model_path = &args[1];
    let batch_path = &args[2];
    let micro: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);
    let mut ctx = Ctx::new();
    let model = Llama::load(&mut ctx, std::path::Path::new(model_path)).expect("load model");
    let params: Vec<(String, Vec<f32>)> = model
        .param_list()
        .into_iter()
        .map(|(n, id)| (n, ctx.data(id).data.clone()))
        .collect();
    let raw = fs::read(batch_path).expect("read batch");
    let u32s: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let t = model.cfg.ctx_len;
    let total = u32s.len() / 2;
    let batch = total / t;
    assert_eq!(u32s.len(), 2 * batch * t);
    let mut inputs = Vec::new();
    let mut targets = Vec::new();
    for b in 0..batch {
        inputs.push(u32s[b * t..(b + 1) * t].to_vec());
        targets.push(u32s[total + b * t..total + (b + 1) * t].to_vec());
    }
    let gcfg = GpuModelConfig {
        vocab_size: model.cfg.vocab_size,
        dim: model.cfg.dim,
        n_layers: model.cfg.n_layers,
        n_heads: model.cfg.n_heads,
        n_kv_heads: model.cfg.n_kv_heads,
        ffn_dim: model.cfg.ffn_dim,
        ctx_len: model.cfg.ctx_len,
        rope_base: model.cfg.rope_base,
        rms_eps: model.cfg.rms_eps,
        tie_embeddings: model.cfg.tie_embeddings,
        micro_batch: micro,
    };
    let mut gpu = GpuLlama::new(gcfg, &params, batch).expect("gpu init");
    let loss = gpu.eval_batch(&inputs, &targets).expect("eval");
    println!("vulpes_eval_loss {:.8}", loss);
    // also report loss per sequence for the first few
    for b in 0..batch.min(3) {
        let l = gpu.eval_batch(&inputs[b..b + 1], &targets[b..b + 1]).expect("eval1");
        println!("seq{} {:.8}", b, l);
    }
}
