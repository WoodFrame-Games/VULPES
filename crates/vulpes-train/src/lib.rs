//! AdamW + training/distillation loop. Manual backprop through vulpes-core.

use std::fs;
use std::io;
use std::path::Path;
use std::time::Instant;

use vulpes_core::{ops, Ctx, Rng, Tensor};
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
    pub eval_every: usize,
    /// Batch worker threads: 0 = auto (available pool threads, capped by batch), 1 = sequential.
    pub workers: usize,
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
            eval_every: 50,
            workers: 0,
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

    /// Binary optimizer state: "VULPESO1", step counter, then (m, v) per parameter.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut b: Vec<u8> = Vec::with_capacity(16 + self.m.iter().map(|x| x.len() * 8 + 4).sum::<usize>());
        b.extend_from_slice(b"VULPESO1");
        b.extend_from_slice(&self.t.to_le_bytes());
        b.extend_from_slice(&(self.m.len() as u32).to_le_bytes());
        for (mi, vi) in self.m.iter().zip(self.v.iter()) {
            b.extend_from_slice(&(mi.len() as u32).to_le_bytes());
            for x in mi {
                b.extend_from_slice(&x.to_le_bytes());
            }
            for x in vi {
                b.extend_from_slice(&x.to_le_bytes());
            }
        }
        if let Some(dir) = path.parent() {
            if !dir.as_os_str().is_empty() {
                fs::create_dir_all(dir)?;
            }
        }
        fs::write(path, b)
    }

    pub fn load(&mut self, path: &Path) -> io::Result<()> {
        let b = fs::read(path)?;
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        if b.len() < 16 || &b[..8] != b"VULPESO1" {
            return Err(bad("not a VULPESO1 optimizer state"));
        }
        let t = u32::from_le_bytes([b[8], b[9], b[10], b[11]]);
        let n = u32::from_le_bytes([b[12], b[13], b[14], b[15]]) as usize;
        if n != self.m.len() {
            return Err(bad("optimizer state parameter count mismatch"));
        }
        let mut p = 16usize;
        for k in 0..n {
            if p + 4 > b.len() {
                return Err(bad("truncated optimizer state"));
            }
            let len = u32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]) as usize;
            p += 4;
            if len != self.m[k].len() || p + len * 8 > b.len() {
                return Err(bad("optimizer state shape mismatch"));
            }
            for i in 0..len {
                self.m[k][i] = f32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]);
                p += 4;
            }
            for i in 0..len {
                self.v[k][i] = f32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]);
                p += 4;
            }
        }
        self.t = t;
        Ok(())
    }
}

/// What a training run produced, for logging.
pub struct TrainReport {
    pub losses: Vec<f32>,
    pub lrs: Vec<f32>,
    /// (step, mean loss) at evaluation points.
    pub val: Vec<(usize, f32)>,
    pub seconds: f32,
}

/// Mean loss over the whole dataset without gradients (validation/perplexity).
pub fn eval_loss(model: &Llama, ctx: &mut Ctx, data: &Dataset) -> f32 {
    let n_params = model.param_ids().len();
    let mut total = 0.0f32;
    let mut count = 0usize;
    for i in 0..data.len() {
        let seq = &data.seqs[i];
        let mask = &data.masks[i];
        ctx.truncate(n_params);
        let input = &seq[..data.ctx];
        let target = &seq[1..=data.ctx];
        let m = &mask[1..=data.ctx];
        let logits = model.forward(ctx, input);
        let ld = ctx.data(logits);
        let loss = if m.iter().any(|&x| x == 0) {
            ops::cross_entropy_masked(ld, target, m).0.data[0]
        } else {
            ops::cross_entropy(ld, target).0.data[0]
        };
        total += loss;
        count += 1;
    }
    ctx.truncate(n_params);
    if count == 0 {
        f32::NAN
    } else {
        total / count as f32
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

/// Trains in place. Returns per-step losses (before the optimizer step), learning
/// rates, validation losses and elapsed time. Optional AdamW state is loaded from
/// `opt_in` and saved to `opt_out` so a run can be resumed exactly.
pub fn train(
    model: &Llama,
    ctx: &mut Ctx,
    data: &Dataset,
    cfg: &TrainConfig,
    mut teacher: Option<&mut Teacher>,
    val: Option<&Dataset>,
    opt_in: Option<&Path>,
    opt_out: Option<&Path>,
) -> TrainReport {
    let params = model.param_ids();
    let n_params = params.len();
    let mut opt = AdamW::new(ctx, &params, cfg.weight_decay);
    if let Some(p) = opt_in {
        match opt.load(p) {
            Ok(()) => eprintln!("optimizer state loaded from {} (step {})", p.display(), opt.t),
            Err(e) => eprintln!("warning: optimizer state {}: {}", p.display(), e),
        }
    }
    let mut rng = Rng::new(cfg.seed);
    let mut losses = Vec::with_capacity(cfg.steps);
    let mut lrs = Vec::with_capacity(cfg.steps);
    let mut val_losses: Vec<(usize, f32)> = Vec::new();
    let start = Instant::now();
    let v = model.cfg.vocab_size;
    let auto_workers = vulpes_core::pool::pool().size().min(cfg.batch.max(1));
    let workers = if cfg.workers == 0 { auto_workers } else { cfg.workers }.clamp(1, cfg.batch.max(1));

    for step in 0..cfg.steps {
        let lr = lr_at(step, cfg);
        lrs.push(lr);
        let batch = data.sample(&mut rng, cfg.batch);
        let mut step_loss = 0.0f32;
        let mut tok_count = 0usize;
        // Gradients are accumulated over the samples of this step only.
        ctx.zero_grads();

        if workers > 1 && teacher.is_none() {
            // Data-parallel batch: every worker owns a copy of the parameters, runs
            // forward+backward on its samples with single-threaded GEMMs, and returns
            // the summed gradients; the main context gathers them and does the step.
            ctx.truncate(n_params);
            let batch_ref = &batch;
            let results = std::thread::scope(|s| {
                let mut handles = Vec::new();
                for w in 0..workers {
                    let samples: Vec<&(Vec<u32>, Vec<u32>, Vec<u8>)> =
                        batch_ref.iter().skip(w).step_by(workers).collect();
                    let master: &Ctx = ctx;
                    handles.push(s.spawn(move || -> (f32, usize, Vec<Vec<f32>>) {
                        vulpes_core::pool::disable_nested(true);
                        let mut wctx = Ctx::new();
                        for id in 0..n_params {
                            wctx.param(master.nodes[id].data.clone());
                        }
                        let mut lsum = 0.0f32;
                        let mut toks = 0usize;
                        for (input, target, mask) in samples {
                            let logits = model.forward(&mut wctx, input);
                            let ce = if mask.iter().any(|&m| m == 0) {
                                wctx.cross_entropy_masked(logits, target, mask)
                            } else {
                                wctx.cross_entropy(logits, target)
                            };
                            let scaled = wctx.mul_scalar(ce, 1.0 / cfg.batch as f32);
                            wctx.backward(scaled);
                            lsum += wctx.data(ce).data[0];
                            toks += target.len();
                            wctx.truncate(n_params);
                        }
                        let grads: Vec<Vec<f32>> = (0..n_params)
                            .map(|id| wctx.grad(id).map(|g| g.data.clone()).unwrap_or_default())
                            .collect();
                        (lsum, toks, grads)
                    }));
                }
                handles.into_iter().map(|h| h.join().expect("batch worker panicked")).collect::<Vec<_>>()
            });
            for (lsum, toks, grads) in results {
                step_loss += lsum;
                tok_count += toks;
                for (id, g) in grads.into_iter().enumerate() {
                    if !g.is_empty() {
                        ctx.add_grad_data(id, &g);
                    }
                }
            }
        } else {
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
        if let Some(vd) = val {
            if cfg.eval_every > 0 && (step + 1) % cfg.eval_every == 0 {
                let vloss = eval_loss(model, ctx, vd);
                val_losses.push((step + 1, vloss));
                eprintln!("           val   {:>5}  loss {:.4}  ppl {:.1}", step + 1, vloss, vloss.exp());
            }
        }
    }
    if let Some(p) = opt_out {
        if let Err(e) = opt.save(p) {
            eprintln!("warning: save optimizer state {}: {}", p.display(), e);
        }
    }
    TrainReport { losses, lrs, val: val_losses, seconds: start.elapsed().as_secs_f32() }
}
