//! Numerical gradient check for the full llama forward/backward path:
//! cross-entropy + distillation KL through every op in the model.

use vulpes_core::{Ctx, Rng, Tensor};
use vulpes_nn::{Llama, LlamaConfig};

#[test]
fn gradcheck_ce_and_kl() {
    let cfg = LlamaConfig {
        vocab_size: 48,
        dim: 16,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        ffn_dim: 32,
        ctx_len: 16,
        rope_base: 10_000.0,
        rms_eps: 1e-5,
        tie_embeddings: false,
    };
    let mut ctx = Ctx::new();
    let mut rng = Rng::new(7);
    let model = Llama::init(&mut ctx, cfg.clone(), &mut rng);
    let params = model.param_ids();
    let n = ctx.len();
    let t = 6usize;
    let tokens: Vec<u32> = (0..t).map(|_| rng.usize_below(cfg.vocab_size) as u32).collect();
    let targets: Vec<u32> = (0..t).map(|_| rng.usize_below(cfg.vocab_size) as u32).collect();
    let tlog: Vec<f32> = (0..t * cfg.vocab_size).map(|_| rng.normal()).collect();

    let forward_loss = |ctx: &mut Ctx| -> usize {
        ctx.truncate(n);
        let logits = model.forward(ctx, &tokens);
        let ce = ctx.cross_entropy(logits, &targets);
        let tnode = ctx.constant(Tensor::from_vec(&[t, cfg.vocab_size], tlog.clone()));
        let kl = ctx.kl_div(logits, tnode, 2.0);
        let a = ctx.mul_scalar(ce, 0.4);
        let b = ctx.mul_scalar(kl, 0.6);
        ctx.add(a, b)
    };

    let loss = forward_loss(&mut ctx);
    ctx.backward(loss);
    let analytic: Vec<Vec<f32>> = params
        .iter()
        .map(|&p| ctx.grad(p).map(|g| g.data.clone()).unwrap_or_default())
        .collect();

    // Sample coordinates in every parameter, plus every embedding row used by the batch.
    let mut coords: Vec<(usize, usize)> = Vec::new();
    for (pi, &p) in params.iter().enumerate() {
        let numel = ctx.data(p).numel();
        let step = (numel / 3).max(1);
        for i in (0..numel).step_by(step) {
            coords.push((pi, i));
        }
    }
    for &tk in &tokens {
        for k in 0..3 {
            coords.push((0, tk as usize * cfg.dim + k));
        }
    }

    let eps = 5e-3f32;
    let mut max_rel = 0.0f32;
    for &(pi, i) in &coords {
        let p = params[pi];
        let orig = ctx.data(p).data[i];
        ctx.truncate(n);
        ctx.nodes[p].data.data[i] = orig + eps;
        let node = forward_loss(&mut ctx);
        let lp = ctx.data(node).data[0];
        ctx.truncate(n);
        ctx.nodes[p].data.data[i] = orig - eps;
        let node = forward_loss(&mut ctx);
        let lm = ctx.data(node).data[0];
        ctx.truncate(n);
        ctx.nodes[p].data.data[i] = orig;
        let num = (lp - lm) / (2.0 * eps);
        let an = analytic[pi][i];
        let rel = (num - an).abs() / num.abs().max(an.abs()).max(5e-3);
        if rel > max_rel {
            max_rel = rel;
        }
        assert!(
            rel < 3e-2,
            "param {} (id {}) idx {}: numeric {} analytic {} rel {}",
            pi,
            p,
            i,
            num,
            an,
            rel
        );
    }
    eprintln!("gradcheck ok: {} coordinates, max rel err {:.4}", coords.len(), max_rel);
}
