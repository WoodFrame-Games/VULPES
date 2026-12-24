//! GPU training loop (Vulkan compute backend) for `vulpes train --gpu`.
//! Mirrors the CPU loop in `vulpes-train::train`: same data sampling, LR
//! schedule, logging, eval and checkpoint callbacks; only the step runs on GPU.

use super::*;
use std::time::Instant;
use vulpes_gpu::{GpuLlama, GpuModelConfig};

fn sync_params(ctx: &mut Ctx, model: &Llama, slices: &[vulpes_gpu::ParamSlice], flat: &[f32]) {
    for (name, id) in model.param_list() {
        let s = slices.iter().find(|p| p.name == name).expect("param slice");
        let dst = &mut ctx.nodes[id].data.data;
        dst.copy_from_slice(&flat[s.offset..s.offset + s.len]);
    }
}

fn flatten_opt(opt: &AdamW) -> (Vec<f32>, Vec<f32>) {
    let (m, v) = opt.m_v();
    let mut mf = Vec::new();
    let mut vf = Vec::new();
    for x in m {
        mf.extend_from_slice(x);
    }
    for x in v {
        vf.extend_from_slice(x);
    }
    (mf, vf)
}

fn fill_opt(opt: &mut AdamW, mflat: &[f32], vflat: &[f32], t: u32) {
    let (m, v) = opt.m_v_mut();
    let mut off = 0usize;
    for x in m.iter_mut() {
        let l = x.len();
        x.copy_from_slice(&mflat[off..off + l]);
        off += l;
    }
    let mut off = 0usize;
    for x in v.iter_mut() {
        let l = x.len();
        x.copy_from_slice(&vflat[off..off + l]);
        off += l;
    }
    opt.set_t(t);
}

fn check_batch_masks(batch: &[(Vec<u32>, Vec<u32>, Vec<u8>)]) -> Result<(), String> {
    for (_, _, mask) in batch {
        if mask.iter().any(|&x| x == 0) {
            return Err("masked batches (SFT prompt masking) are not supported by the GPU trainer yet".into());
        }
    }
    Ok(())
}

pub fn run_gpu_train(
    a: &Args,
    model: &Llama,
    ctx: &mut Ctx,
    ds: &Dataset,
    val: Option<&Dataset>,
    tcfg: &TrainConfig,
    opt_in: Option<&Path>,
    opt_out: Option<&Path>,
    ckpt: &mut dyn FnMut(usize, Option<f32>, &Llama, &Ctx, &AdamW, &Rng),
) -> TrainReport {
    let names_vals: Vec<(String, Vec<f32>)> = model
        .param_list()
        .into_iter()
        .map(|(n, id)| (n, ctx.data(id).data.clone()))
        .collect();
    let micro = a.u("gpu-micro-batch", 8).max(1);
    let yield_ms = a.u("gpu-yield-ms", 0);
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
    let mut gpu = GpuLlama::new(gcfg, &names_vals, tcfg.batch.max(1))
        .unwrap_or_else(|e| die(format!("gpu init: {}", e)));
    gpu.yield_ms = yield_ms as u64;
    drop(names_vals);
    eprintln!(
        "gpu: {} | {:.2}M params, micro-batch {} ({} tokens), {} layers, yield {} ms/microbatch",
        gpu.gpu.name(),
        gpu.total_params() as f64 / 1e6,
        micro,
        micro * model.cfg.ctx_len,
        model.cfg.n_layers,
        yield_ms
    );

    let params_ids = model.param_ids();
    let mut cpu_opt = AdamW::new(ctx, &params_ids, tcfg.weight_decay);
    let mut start_step = 0usize;
    let mut rng = Rng::new(tcfg.seed);
    if let Some(p) = opt_in {
        match cpu_opt.load_state(p) {
            Ok(Some(st)) => {
                start_step = st.sched_step.min(tcfg.steps);
                rng = Rng::from_state(st.rng, tcfg.seed);
                eprintln!(
                    "resume: optimizer {} step {}, schedule step {}, rng restored",
                    p.display(),
                    cpu_opt.t(),
                    start_step
                );
            }
            Ok(None) => {
                start_step = (cpu_opt.t() as usize).min(tcfg.steps);
                eprintln!(
                    "resume: legacy optimizer state {} (step {}), LR schedule and RNG restart",
                    p.display(),
                    cpu_opt.t()
                );
            }
            Err(e) => eprintln!("warning: optimizer state {}: {}", p.display(), e),
        }
        if cpu_opt.t() > 0 {
            let (mf, vf) = flatten_opt(&cpu_opt);
            gpu.set_opt(&mf, &vf, cpu_opt.t())
                .unwrap_or_else(|e| die(format!("gpu opt upload: {}", e)));
        }
    }
    if start_step >= tcfg.steps {
        eprintln!("note: already at step {}/{} — nothing to train", start_step, tcfg.steps);
    }

    let mut losses: Vec<f32> = Vec::new();
    let mut lrs: Vec<f32> = Vec::new();
    let mut val_losses: Vec<(usize, f32)> = Vec::new();
    let mut interrupted = false;
    let mut total_tokens = 0usize;
    let mut last_val: Option<f32> = None;
    let start = Instant::now();
    let ctx_len = model.cfg.ctx_len;
    let val_sets: Option<(Vec<Vec<u32>>, Vec<Vec<u32>>)> = val.map(|vd| {
        let mut ins = Vec::new();
        let mut tgs = Vec::new();
        for i in 0..vd.len() {
            let (inp, tgt, m) = vd.window(i);
            if let Some(m) = m {
                if m.iter().any(|&x| x == 0) {
                    // eval ignores masked prompt positions; the GPU kernel has no mask yet
                    eprintln!("warning: val masks ignored on GPU");
                }
            }
            ins.push(inp.to_vec());
            tgs.push(tgt.to_vec());
        }
        (ins, tgs)
    });

    for step in start_step..tcfg.steps {
        let lr = vulpes_train::lr_at(step, tcfg);
        lrs.push(lr);
        let batch = ds.sample(&mut rng, tcfg.batch);
        if let Err(e) = check_batch_masks(&batch) {
            die(e);
        }
        let inputs: Vec<Vec<u32>> = batch.iter().map(|x| x.0.clone()).collect();
        let targets: Vec<Vec<u32>> = batch.iter().map(|x| x.1.clone()).collect();
        let loss = gpu
            .step(&inputs, &targets, lr, tcfg.grad_clip, tcfg.weight_decay)
            .unwrap_or_else(|e| die(format!("gpu step {}: {}", step + 1, e)));
        losses.push(loss);
        total_tokens += tcfg.batch * ctx_len;

        if tcfg.log_every > 0 && (step + 1) % tcfg.log_every == 0 {
            let recent = &losses[losses.len().saturating_sub(tcfg.log_every)..];
            let avg: f32 = recent.iter().sum::<f32>() / recent.len() as f32;
            let elapsed = start.elapsed().as_secs_f32();
            let tps = total_tokens as f32 / elapsed.max(1e-6);
            eprintln!(
                "step {:>5}/{}  loss {:.4}  ppl {:.1}  lr {:.2e}  {:.0} tok/s  {:.1}s",
                step + 1,
                tcfg.steps,
                avg,
                avg.exp(),
                lr,
                tps,
                elapsed
            );
        }
        if let Some((vins, vtgs)) = &val_sets {
            if tcfg.eval_every > 0 && (step + 1) % tcfg.eval_every == 0 {
                let vloss = gpu
                    .eval_batch(vins, vtgs)
                    .unwrap_or_else(|e| die(format!("gpu eval: {}", e)));
                val_losses.push((step + 1, vloss));
                last_val = Some(vloss);
                eprintln!("           val   {:>5}  loss {:.4}  ppl {:.1}", step + 1, vloss, vloss.exp());
            }
        }
        if tcfg.save_every > 0 && (step + 1) % tcfg.save_every == 0 && step + 1 < tcfg.steps {
            let wflat = gpu.weights_all().unwrap_or_else(|e| die(format!("gpu weights: {}", e)));
            sync_params(ctx, model, &gpu.params, &wflat);
            let (mf, vf) = gpu.opt_all().unwrap_or_else(|e| die(format!("gpu opt: {}", e)));
            fill_opt(&mut cpu_opt, &mf, &vf, gpu.opt_t());
            ckpt(step + 1, last_val, model, ctx, &cpu_opt, &rng);
        }
        if vulpes_core::stop::stop_requested() {
            interrupted = true;
            eprintln!(
                "stop requested after step {} - saving state (resume with the same --steps {})",
                step + 1,
                tcfg.steps
            );
            break;
        }
    }
    let end_step = start_step + losses.len();
    // Sync final weights / optimizer state back into the CPU objects so the
    // shared tail of `train_cmd` saves them in the usual format.
    let wflat = gpu.weights_all().unwrap_or_else(|e| die(format!("gpu weights: {}", e)));
    sync_params(ctx, model, &gpu.params, &wflat);
    let (mf, vf) = gpu.opt_all().unwrap_or_else(|e| die(format!("gpu opt: {}", e)));
    fill_opt(&mut cpu_opt, &mf, &vf, gpu.opt_t());
    if let Some(p) = opt_out {
        let st = RunState { sched_step: end_step, rng: rng.state() };
        if let Err(e) = cpu_opt.save_state(p, &st) {
            eprintln!("warning: save optimizer state {}: {}", p.display(), e);
        }
    }
    eprintln!("gpu dispatches: {}", gpu.gpu.dispatches_total);
    TrainReport {
        losses,
        lrs,
        val: val_losses,
        seconds: start.elapsed().as_secs_f32(),
        start_step,
        end_step,
        interrupted,
    }
}
