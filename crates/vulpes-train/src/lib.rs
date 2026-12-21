//! AdamW + training/distillation loop. Manual backprop through vulpes-core.

use std::time::Instant;

use vulpes_core::{Ctx, Rng, Tensor};
use vulpes_data::Dataset;
use vulpes_nn::Llama;

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub steps: usize,
    pub batch: usize,
    pub ctx: usize,
    pub lr: f32,
    pub min_lr_ratio: f32,
    pub warmup: usize,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub log_every: usize,
    pub seed: u64,
    pub distill_alpha: f32,
    pub distill_temp: f32,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            steps: 400,
            batch: 8,
            ctx: 256,
            lr: 3e-3,
            min_lr_ratio: 0.1,
            warmup: 40,
            weight_decay: 0.1,
            grad_clip: 1.0,
            log_every: 20,
            seed: 1337,
            distill_alpha: 0.0,
            distill_temp: 2.0,
        }
    }
}

pub struct AdamW {
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    t: u32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    wd: f32,
}

impl AdamW {
    pub fn new(ctx: &Ctx, params: &[usize], wd: f32) -> Self {
        let m = params.iter().map(|&p| vec![0.0f32; ctx.data(p).numel()]).collect();
        let v = params.iter().map(|&p| vec![0.0f32; ctx.data(p).numel()]).collect();
        Self { m, v, t: 0, beta1: 0.9, beta2: 0.95, eps: 1e-8, wd }
    }

    pub fn step(&mut self, ctx: &mut Ctx, params: &[usize], lr: f32) {
        self.t += 1;
        let b1 = self.beta1;
        let b2 = self.beta2;
        let bc1 = 1.0 - b1.powi(self.t as i32);
        let bc2 = 1.0 - b2.powi(self.t as i32);
        for (k, &p) in params.iter().enumerate() {
            let wd = self.wd;
            let node = &mut ctx.nodes[p];
            let g = match node.grad.as_mut() {
                Some(g) => g,
                None => continue,
            };
            let m = &mut self.m[k];
            let v = &mut self.v[k];
            for i in 0..g.data.len() {
                let grad = g.data[i];
                m[i] = b1 * m[i] + (1.0 - b1) * grad;
                v[i] = b2 * v[i] + (1.0 - b2) * grad * grad;
                let mh = m[i] / bc1;
                let vh = v[i] / bc2;
                node.data.data[i] -= lr * (mh / (vh.sqrt() + self.eps) + wd * node.data.data[i]);
            }
        }
    }
}

pub struct Teacher<'a> {
    pub model: &'a Llama,
    pub ctx: &'a mut Ctx,
    pub n_params: usize,
}

impl<'a> Teacher<'a> {
    /// Full teacher logits [T, V] as a flat vector; tape is dropped afterwards.
    pub fn logits(&mut self, tokens: &[u32]) -> Vec<f32> {
        let id = self.model.forward(self.ctx, tokens);
        let d = self.ctx.data(id).data.clone();
        self.ctx.truncate(self.n_params);
        d
    }
}

fn lr_at(step: usize, cfg: &TrainConfig) -> f32 {
    if cfg.warmup > 0 && step < cfg.warmup {
        return cfg.lr * (step + 1) as f32 / cfg.warmup as f32;
    }
    let lo = cfg.lr * cfg.min_lr_ratio;
    let denom = (cfg.steps.saturating_sub(cfg.warmup)).max(1) as f32;
    let p = ((step - cfg.warmup) as f32 / denom).clamp(0.0, 1.0);
    lo + 0.5 * (cfg.lr - lo) * (1.0 + (std::f32::consts::PI * p).cos())
}

/// Trains in place. Returns per-step losses (before the optimizer step).
pub fn train(
    model: &Llama,
    ctx: &mut Ctx,
    data: &Dataset,
    cfg: &TrainConfig,
    mut teacher: Option<&mut Teacher>,
) -> Vec<f32> {
    let params = model.param_ids();
    let n_params = ctx.len();
    let mut opt = AdamW::new(ctx, &params, cfg.weight_decay);
    let mut rng = Rng::new(cfg.seed);
    let mut losses = Vec::with_capacity(cfg.steps);
    let start = Instant::now();
    let v = model.cfg.vocab_size;

    for step in 0..cfg.steps {
        let lr = lr_at(step, cfg);
        let batch = data.sample(&mut rng, cfg.batch);
        let mut step_loss = 0.0f32;
        let mut tok_count = 0usize;

        for (input, target, mask) in &batch {
            ctx.truncate(n_params);
            let logits = model.forward(ctx, input);
            // Prompt positions (user turn) are ignored when the dataset carries a mask.
            let ce = if mask.iter().any(|&m| m == 0) {
                ctx.cross_entropy_masked(logits, target, mask)
            } else {
                ctx.cross_entropy(logits, target)
            };
            let loss = if let Some(t) = teacher.as_deref_mut() {
                if cfg.distill_alpha > 0.0 {
                    let tlog = t.logits(input);
                    let tnode = ctx.constant(Tensor::from_vec(&[input.len(), v], tlog));
                    let kl = ctx.kl_div(logits, tnode, cfg.distill_temp);
                    let a = ctx.mul_scalar(kl, cfg.distill_alpha);
                    let b = ctx.mul_scalar(ce, 1.0 - cfg.distill_alpha);
                    ctx.add(a, b)
                } else {
                    ce
                }
            } else {
                ce
            };
            let scaled = ctx.mul_scalar(loss, 1.0 / cfg.batch as f32);
            ctx.backward(scaled);
            step_loss += ctx.data(loss).data[0];
            tok_count += target.len();
        }

        if cfg.grad_clip > 0.0 {
            let norm = ctx.grad_norm(&params);
            if norm > cfg.grad_clip {
                ctx.scale_grads(&params, cfg.grad_clip / norm);
            }
        }
        opt.step(ctx, &params, lr);
        losses.push(step_loss / cfg.batch as f32);

        if cfg.log_every > 0 && (step + 1) % cfg.log_every == 0 {
            let recent = &losses[losses.len().saturating_sub(cfg.log_every)..];
            let avg: f32 = recent.iter().sum::<f32>() / recent.len() as f32;
            let elapsed = start.elapsed().as_secs_f32();
            let tps = (step + 1) as f32 * tok_count as f32 / elapsed.max(1e-6);
            eprintln!(
                "step {:>5}/{}  loss {:.4}  ppl {:.1}  lr {:.2e}  {:.0} tok/s  {:.1}s",
                step + 1,
                cfg.steps,
                avg,
                avg.exp(),
                lr,
                tps,
                elapsed
            );
        }
    }
    losses
}
