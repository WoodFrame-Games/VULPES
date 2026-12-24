//! GPU LLaMA training step: forward, manual backward and AdamW on Vulkan compute.
//! Weights, gradients and optimizer state live in four flat device buffers
//! (concatenated in the same order as the CPU model's `param_list()`), so a
//! step is one big AdamW dispatch and checkpoints map 1:1 to CPU tensors.

use crate::ops::{self, Gemm, GemmMode, Kernels};
use std::time::Instant;
use crate::vk::{Buffer, Gpu};

#[derive(Clone, Debug)]
pub struct GpuModelConfig {
    pub vocab_size: usize,
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub ffn_dim: usize,
    pub ctx_len: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
    pub tie_embeddings: bool,
    pub micro_batch: usize,
}

#[derive(Clone, Debug)]
pub struct ParamSlice {
    pub name: String,
    pub offset: usize,
    pub len: usize,
}

struct LayerW {
    attn_norm: usize,
    wq: usize,
    wk: usize,
    wv: usize,
    wo: usize,
    ffn_norm: usize,
    wg: usize,
    wu: usize,
    wd: usize,
}

struct LayerAct {
    xn_attn: Buffer,
    rstd_attn: Buffer,
    qh: Buffer, // [S,H,T,HD] rope-scaled queries
    kh: Buffer, // [S,H,T,HD] repeated K
    vh: Buffer, // [S,H,T,HD] repeated V
    p: Buffer,  // [S,H,T,T] attention probabilities (causal)
    o: Buffer,  // [S,H,T,HD]
    o_flat: Buffer,
    x_mid: Buffer,
    xn_ff: Buffer,
    rstd_ff: Buffer,
    g_pre: Buffer,
    u_pre: Buffer,
    msw: Buffer,
}

struct Scratch {
    q_flat: Buffer,
    k_flat: Buffer,
    v_flat: Buffer,
    q_tmp: Buffer,
    kh_raw: Buffer,
    kh_rope: Buffer,
    vh_raw: Buffer,
    dout_md: Buffer,
    g: Buffer,
    xn_final: Buffer,
    rstd_final: Buffer,
    dxn: Buffer,
    dxn2: Buffer,
    do_flat: Buffer,
    d_o: Buffer,
    delta: Buffer,
    dp: Buffer,
    dq_h: Buffer,
    dk_h: Buffer,
    dv_h: Buffer,
    dq: Buffer,
    dk: Buffer,
    dv: Buffer,
    dm: Buffer,
    dg: Buffer,
    du: Buffer,
    logits: Buffer,
    probs: Buffer,
    ids: Buffer,
    targets: Buffer,
}

pub struct GpuLlama {
    pub gpu: Gpu,
    pub kernels: Kernels,
    pub cfg: GpuModelConfig,
    pub params: Vec<ParamSlice>,
    weights: Buffer,
    grads: Buffer,
    opt_m: Buffer,
    opt_v: Buffer,
    opt_t: u32,
    tok_emb: usize,
    out_w: usize,
    final_norm: usize,
    lw: Vec<LayerW>,
    xs: Vec<Buffer>,
    acts: Vec<LayerAct>,
    scr: Scratch,
    cos: Buffer,
    sin: Buffer,
    sq_partial: Buffer,
    opt_scale: Buffer,
    loss_rows: Buffer,
    /// Optional sleep after each microbatch to leave GPU/CPU headroom for other apps.
    pub yield_ms: u64,
}

fn lin_nt(
    gpu: &mut Gpu,
    k: &Kernels,
    x: &Buffer,
    w: &Buffer,
    w_off: usize,
    y: &Buffer,
    m: usize,
    n_out: usize,
    k_in: usize,
) -> Result<(), String> {
    let mut g = Gemm::new(m as u32, n_out as u32, k_in as u32, k_in as u32, k_in as u32, n_out as u32);
    g.b_off = w_off as u32;
    ops::gemm(gpu, k, GemmMode::Nt, &g, x, w, y)
}

/// dX = dY [m, out] @ W [out, in]; `beta` accumulates into dX.
#[allow(clippy::too_many_arguments)]
fn lin_dx(
    gpu: &mut Gpu,
    k: &Kernels,
    dy: &Buffer,
    dy_off: usize,
    w: &Buffer,
    w_off: usize,
    dx: &Buffer,
    dx_off: usize,
    m: usize,
    in_dim: usize,
    out_dim: usize,
    beta: f32,
) -> Result<(), String> {
    let mut g = Gemm::new(
        m as u32,
        in_dim as u32,
        out_dim as u32,
        out_dim as u32,
        in_dim as u32,
        in_dim as u32,
    );
    g.a_off = dy_off as u32;
    g.b_off = w_off as u32;
    g.c_off = dx_off as u32;
    g.beta = beta;
    ops::gemm(gpu, k, GemmMode::Nn, &g, dy, w, dx)
}

/// dW [out, in] += dY^T [out, m] @ X [m, in] (always accumulates, beta = 1).
#[allow(clippy::too_many_arguments)]
fn lin_dw(
    gpu: &mut Gpu,
    k: &Kernels,
    dy: &Buffer,
    dy_off: usize,
    x: &Buffer,
    x_off: usize,
    dw: &Buffer,
    dw_off: usize,
    m: usize,
    out_dim: usize,
    in_dim: usize,
) -> Result<(), String> {
    let mut g = Gemm::new(
        out_dim as u32,
        in_dim as u32,
        m as u32,
        out_dim as u32,
        in_dim as u32,
        in_dim as u32,
    );
    g.a_off = dy_off as u32;
    g.b_off = x_off as u32;
    g.c_off = dw_off as u32;
    g.beta = 1.0;
    ops::gemm(gpu, k, GemmMode::Tn, &g, dy, x, dw)
}

impl GpuLlama {
    pub fn new(
        cfg: GpuModelConfig,
        params: &[(String, Vec<f32>)],
        max_batch: usize,
    ) -> Result<Self, String> {
        if cfg.dim % cfg.n_heads != 0 || cfg.n_heads % cfg.n_kv_heads != 0 {
            return Err("bad head dims".into());
        }
        let hd = cfg.dim / cfg.n_heads;
        if hd % 2 != 0 {
            return Err("head_dim must be even".into());
        }
        if cfg.micro_batch == 0 {
            return Err("micro_batch must be >= 1".into());
        }
        let gpu = Gpu::new()?;
        let kernels = Kernels::new(&gpu)?;

        // Pack params into one weight buffer, preserving order.
        let mut slices = Vec::with_capacity(params.len());
        let mut total = 0usize;
        for (name, data) in params {
            slices.push(ParamSlice { name: name.clone(), offset: total, len: data.len() });
            total += data.len();
        }
        let find = |name: &str| -> Result<usize, String> {
            slices
                .iter()
                .find(|p| p.name == name)
                .map(|p| p.offset)
                .ok_or_else(|| format!("missing parameter {}", name))
        };
        let tok_emb = find("token_embd.weight")?;
        let final_norm = find("output_norm.weight")?;
        let out_w = if cfg.tie_embeddings { tok_emb } else { find("output.weight")? };
        let mut lw = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            lw.push(LayerW {
                attn_norm: find(&format!("blk.{}.attn_norm.weight", l))?,
                wq: find(&format!("blk.{}.attn_q.weight", l))?,
                wk: find(&format!("blk.{}.attn_k.weight", l))?,
                wv: find(&format!("blk.{}.attn_v.weight", l))?,
                wo: find(&format!("blk.{}.attn_output.weight", l))?,
                ffn_norm: find(&format!("blk.{}.ffn_norm.weight", l))?,
                wg: find(&format!("blk.{}.ffn_gate.weight", l))?,
                wu: find(&format!("blk.{}.ffn_up.weight", l))?,
                wd: find(&format!("blk.{}.ffn_down.weight", l))?,
            });
        }

        let mut flat = vec![0.0f32; total];
        for (name, data) in params {
            let off = slices.iter().find(|p| &p.name == name).unwrap().offset;
            flat[off..off + data.len()].copy_from_slice(data);
        }
        let weights = gpu.alloc_f32(total)?;
        let grads = gpu.alloc_f32(total)?;
        let opt_m = gpu.alloc_f32(total)?;
        let opt_v = gpu.alloc_f32(total)?;
        let mut gpu = gpu;
        gpu.write_f32(&weights, &flat)?;
        gpu.fill(&grads, 0)?;
        gpu.fill(&opt_m, 0)?;
        gpu.fill(&opt_v, 0)?;
        gpu.submit()?;
        drop(flat);

        let t = cfg.ctx_len;
        let d = cfg.dim;
        let h = cfg.n_heads;
        let kvh = cfg.n_kv_heads;
        let f = cfg.ffn_dim;
        let v = cfg.vocab_size;
        let kvd = kvh * hd;
        let s = cfg.micro_batch;
        let m = s * t;
        let bh = s * h;

        let mut xs = Vec::with_capacity(cfg.n_layers + 1);
        for _ in 0..=cfg.n_layers {
            xs.push(gpu.alloc_f32(m * d)?);
        }
        let mut acts = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            acts.push(LayerAct {
                xn_attn: gpu.alloc_f32(m * d)?,
                rstd_attn: gpu.alloc_f32(m)?,
                qh: gpu.alloc_f32(m * d)?,
                kh: gpu.alloc_f32(m * d)?,
                vh: gpu.alloc_f32(m * d)?,
                p: gpu.alloc_f32(s * h * t * t)?,
                o: gpu.alloc_f32(m * d)?,
                o_flat: gpu.alloc_f32(m * d)?,
                x_mid: gpu.alloc_f32(m * d)?,
                xn_ff: gpu.alloc_f32(m * d)?,
                rstd_ff: gpu.alloc_f32(m)?,
                g_pre: gpu.alloc_f32(m * f)?,
                u_pre: gpu.alloc_f32(m * f)?,
                msw: gpu.alloc_f32(m * f)?,
            });
        }
        let scr = Scratch {
            q_flat: gpu.alloc_f32(m * d)?,
            k_flat: gpu.alloc_f32(m * kvd)?,
            v_flat: gpu.alloc_f32(m * kvd)?,
            q_tmp: gpu.alloc_f32(m * d)?,
            kh_raw: gpu.alloc_f32(m * kvd)?,
            kh_rope: gpu.alloc_f32(m * kvd)?,
            vh_raw: gpu.alloc_f32(m * kvd)?,
            dout_md: gpu.alloc_f32(m * d)?,
            g: gpu.alloc_f32(m * d)?,
            xn_final: gpu.alloc_f32(m * d)?,
            rstd_final: gpu.alloc_f32(m)?,
            dxn: gpu.alloc_f32(m * d)?,
            dxn2: gpu.alloc_f32(m * d)?,
            do_flat: gpu.alloc_f32(m * d)?,
            d_o: gpu.alloc_f32(m * d)?,
            delta: gpu.alloc_f32(bh * t)?,
            dp: gpu.alloc_f32(s * h * t * t)?,
            dq_h: gpu.alloc_f32(m * d)?,
            dk_h: gpu.alloc_f32(m * d)?,
            dv_h: gpu.alloc_f32(m * d)?,
            dq: gpu.alloc_f32(m * d)?,
            dk: gpu.alloc_f32(m * kvd)?,
            dv: gpu.alloc_f32(m * kvd)?,
            dm: gpu.alloc_f32(m * f)?,
            dg: gpu.alloc_f32(m * f)?,
            du: gpu.alloc_f32(m * f)?,
            logits: gpu.alloc_f32(m * v)?,
            probs: gpu.alloc_f32(m * v)?,
            ids: gpu.alloc((m * 4).max(4))?,
            targets: gpu.alloc((m * 4).max(4))?,
        };

        // RoPE tables: cos/sin [T, hd/2].
        let half = hd / 2;
        let mut cosv = vec![0.0f32; t * half];
        let mut sinv = vec![0.0f32; t * half];
        let freqs: Vec<f32> = (0..half)
            .map(|i| cfg.rope_base.powf(-2.0 * i as f32 / hd as f32))
            .collect();
        for pos in 0..t {
            for i in 0..half {
                let (sn, cs) = (freqs[i] * pos as f32).sin_cos();
                cosv[pos * half + i] = cs;
                sinv[pos * half + i] = sn;
            }
        }
        let cos = gpu.alloc_f32(t * half)?;
        let sin = gpu.alloc_f32(t * half)?;
        gpu.write_f32(&cos, &cosv)?;
        gpu.write_f32(&sin, &sinv)?;

        let sq_partial = gpu.alloc_f32(ops::SUMSQ_GRID)?;
        let opt_scale = gpu.alloc_f32(1)?;
        let loss_rows = gpu.alloc_f32(s * t)?;
        let _ = max_batch;

        Ok(GpuLlama {
            gpu,
            kernels,
            cfg,
            params: slices,
            weights,
            grads,
            opt_m,
            opt_v,
            opt_t: 0,
            tok_emb,
            out_w,
            final_norm,
            lw,
            xs,
            acts,
            scr,
            cos,
            sin,
            sq_partial,
            opt_scale,
            loss_rows,
            yield_ms: 0,
        })
    }

    pub fn total_params(&self) -> usize {
        self.params.iter().map(|p| p.len).sum()
    }

    pub fn opt_t(&self) -> u32 {
        self.opt_t
    }

    /// Full weight buffer as a flat vector (same layout as `params()`).
    pub fn weights_all(&mut self) -> Result<Vec<f32>, String> {
        let n = self.total_params();
        let mut out = vec![0.0f32; n];
        self.gpu.read_f32(&self.weights, &mut out)?;
        Ok(out)
    }

    pub fn opt_all(&mut self) -> Result<(Vec<f32>, Vec<f32>), String> {
        let n = self.total_params();
        let mut m = vec![0.0f32; n];
        let mut v = vec![0.0f32; n];
        self.gpu.read_f32(&self.opt_m, &mut m)?;
        self.gpu.read_f32(&self.opt_v, &mut v)?;
        Ok((m, v))
    }

    pub fn set_opt(&mut self, m: &[f32], v: &[f32], t: u32) -> Result<(), String> {
        let n = self.total_params();
        if m.len() != n || v.len() != n {
            return Err(format!("opt state len {} / {} != {}", m.len(), v.len(), n));
        }
        self.gpu.write_f32(&self.opt_m, m)?;
        self.gpu.write_f32(&self.opt_v, v)?;
        self.opt_t = t;
        Ok(())
    }

    fn read_loss_rows(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; n];
        self.gpu.read_f32(&self.loss_rows, &mut out)?;
        Ok(out)
    }

    fn upload_tokens(&mut self, inputs: &[Vec<u32>], targets: &[Vec<u32>]) -> Result<(), String> {
        let mut ids = Vec::new();
        let mut tgs = Vec::new();
        for x in inputs {
            for &v in x {
                ids.extend_from_slice(&v.to_le_bytes());
            }
        }
        for x in targets {
            for &v in x {
                tgs.extend_from_slice(&v.to_le_bytes());
            }
        }
        self.gpu.write_bytes(&self.scr.ids, &ids)?;
        self.gpu.write_bytes(&self.scr.targets, &tgs)?;
        Ok(())
    }

    fn record_forward(&mut self, s: usize) -> Result<(), String> {
        let t = self.cfg.ctx_len;
        let d = self.cfg.dim;
        let h = self.cfg.n_heads;
        let kvh = self.cfg.n_kv_heads;
        let hd = d / h;
        let kvd = kvh * hd;
        let f = self.cfg.ffn_dim;
        let v = self.cfg.vocab_size;
        let eps = self.cfg.rms_eps;
        let n_layers = self.cfg.n_layers;
        let m = s * t;
        let bh = s * h;
        let half = hd / 2;
        let scale = 1.0 / (hd as f32).sqrt();

        ops::embed_fwd(&mut self.gpu, &self.kernels, &self.weights, &self.scr.ids, &self.xs[0], m * d, d, self.tok_emb)?;

        for l in 0..n_layers {
            let lw = &self.lw[l];
            let a = &self.acts[l];
            ops::rmsnorm_fwd(&mut self.gpu, &self.kernels, &self.xs[l], &self.weights, &a.xn_attn, &a.rstd_attn, m, d, eps, lw.attn_norm)?;
            lin_nt(&mut self.gpu, &self.kernels, &a.xn_attn, &self.weights, lw.wq, &self.scr.q_flat, m, d, d)?;
            lin_nt(&mut self.gpu, &self.kernels, &a.xn_attn, &self.weights, lw.wk, &self.scr.k_flat, m, kvd, d)?;
            lin_nt(&mut self.gpu, &self.kernels, &a.xn_attn, &self.weights, lw.wv, &self.scr.v_flat, m, kvd, d)?;
            ops::split_heads(&mut self.gpu, &self.kernels, &self.scr.q_flat, &self.scr.q_tmp, m * d, s, t, h, hd)?;
            ops::rope_fwd(&mut self.gpu, &self.kernels, &self.scr.q_tmp, &self.cos, &self.sin, &a.qh, bh * t * half, t, hd)?;
            ops::scale_inplace(&mut self.gpu, &self.kernels, &a.qh, m * d, scale)?;
            ops::split_heads(&mut self.gpu, &self.kernels, &self.scr.k_flat, &self.scr.kh_raw, m * kvd, s, t, kvh, hd)?;
            ops::rope_fwd(&mut self.gpu, &self.kernels, &self.scr.kh_raw, &self.cos, &self.sin, &self.scr.kh_rope, s * kvh * t * half, t, hd)?;
            ops::repeat_kv(&mut self.gpu, &self.kernels, &self.scr.kh_rope, &a.kh, m * d, s, t, h, kvh, hd)?;
            ops::split_heads(&mut self.gpu, &self.kernels, &self.scr.v_flat, &self.scr.vh_raw, m * kvd, s, t, kvh, hd)?;
            ops::repeat_kv(&mut self.gpu, &self.kernels, &self.scr.vh_raw, &a.vh, m * d, s, t, h, kvh, hd)?;
            // scores = Q' K^T per (s, h)
            let mut g = Gemm::new(t as u32, t as u32, hd as u32, hd as u32, hd as u32, t as u32);
            g.batch = bh as u32;
            g.a_stride = (t * hd) as u32;
            g.b_stride = (t * hd) as u32;
            g.c_stride = (t * t) as u32;
            ops::gemm(&mut self.gpu, &self.kernels, GemmMode::Nt, &g, &a.qh, &a.kh, &a.p)?;
            ops::attn_softmax_causal(&mut self.gpu, &self.kernels, &a.p, bh * t, t)?;
            // O = P V
            let mut g = Gemm::new(t as u32, hd as u32, t as u32, t as u32, hd as u32, hd as u32);
            g.batch = bh as u32;
            g.a_stride = (t * t) as u32;
            g.b_stride = (t * hd) as u32;
            g.c_stride = (t * hd) as u32;
            ops::gemm(&mut self.gpu, &self.kernels, GemmMode::Nn, &g, &a.p, &a.vh, &a.o)?;
            ops::merge_heads(&mut self.gpu, &self.kernels, &a.o, &a.o_flat, m * d, s, t, h, hd)?;
            lin_nt(&mut self.gpu, &self.kernels, &a.o_flat, &self.weights, lw.wo, &self.scr.dout_md, m, d, d)?;
            ops::add2(&mut self.gpu, &self.kernels, &self.xs[l], &self.scr.dout_md, &a.x_mid, m * d)?;
            ops::rmsnorm_fwd(&mut self.gpu, &self.kernels, &a.x_mid, &self.weights, &a.xn_ff, &a.rstd_ff, m, d, eps, lw.ffn_norm)?;
            lin_nt(&mut self.gpu, &self.kernels, &a.xn_ff, &self.weights, lw.wg, &a.g_pre, m, f, d)?;
            lin_nt(&mut self.gpu, &self.kernels, &a.xn_ff, &self.weights, lw.wu, &a.u_pre, m, f, d)?;
            ops::swiglu(&mut self.gpu, &self.kernels, &a.g_pre, &a.u_pre, &a.msw, m * f)?;
            lin_nt(&mut self.gpu, &self.kernels, &a.msw, &self.weights, lw.wd, &self.scr.dout_md, m, d, f)?;
            ops::add2(&mut self.gpu, &self.kernels, &a.x_mid, &self.scr.dout_md, &self.xs[l + 1], m * d)?;
        }
        ops::rmsnorm_fwd(&mut self.gpu, &self.kernels, &self.xs[n_layers], &self.weights, &self.scr.xn_final, &self.scr.rstd_final, m, d, eps, self.final_norm)?;
        lin_nt(&mut self.gpu, &self.kernels, &self.scr.xn_final, &self.weights, self.out_w, &self.scr.logits, m, v, d)?;
        ops::ce_fwd(&mut self.gpu, &self.kernels, &self.scr.logits, &self.scr.targets, &self.scr.probs, &self.loss_rows, m, v, 0)?;
        Ok(())
    }

    fn record_backward(&mut self, s: usize, coeff: f32) -> Result<(), String> {
        let t = self.cfg.ctx_len;
        let d = self.cfg.dim;
        let h = self.cfg.n_heads;
        let kvh = self.cfg.n_kv_heads;
        let hd = d / h;
        let kvd = kvh * hd;
        let f = self.cfg.ffn_dim;
        let v = self.cfg.vocab_size;
        let n_layers = self.cfg.n_layers;
        let m = s * t;
        let bh = s * h;
        let half = hd / 2;
        let scale = 1.0 / (hd as f32).sqrt();

        // Cross-entropy: probs buffer becomes dlogits.
        ops::ce_bwd(&mut self.gpu, &self.kernels, &self.scr.probs, &self.scr.targets, m * v, v, coeff)?;
        // LM head: dxn_final = dlogits @ tok_emb; dW_emb += dlogits^T @ xn_final
        lin_dx(&mut self.gpu, &self.kernels, &self.scr.probs, 0, &self.weights, self.out_w, &self.scr.dxn, 0, m, d, v, 0.0)?;
        lin_dw(&mut self.gpu, &self.kernels, &self.scr.probs, 0, &self.scr.xn_final, 0, &self.grads, self.tok_emb, m, v, d)?;
        // final rmsnorm backward -> g
        self.gpu.fill(&self.scr.g, 0)?;
        ops::rmsnorm_bwd(
            &mut self.gpu,
            &self.kernels,
            &self.xs[n_layers],
            &self.weights,
            &self.scr.rstd_final,
            &self.scr.dxn,
            &self.scr.g,
            &self.grads,
            m,
            d,
            self.final_norm,
            self.final_norm,
        )?;

        for l in (0..n_layers).rev() {
            let lw = &self.lw[l];
            let a = &self.acts[l];
            // ---- FFN ----
            lin_dx(&mut self.gpu, &self.kernels, &self.scr.g, 0, &self.weights, lw.wd, &self.scr.dm, 0, m, f, d, 0.0)?;
            lin_dw(&mut self.gpu, &self.kernels, &self.scr.g, 0, &a.msw, 0, &self.grads, lw.wd, m, d, f)?;
            ops::swiglu_bwd(&mut self.gpu, &self.kernels, &a.g_pre, &a.u_pre, &self.scr.dm, &self.scr.dg, &self.scr.du, m * f)?;
            lin_dx(&mut self.gpu, &self.kernels, &self.scr.dg, 0, &self.weights, lw.wg, &self.scr.dxn, 0, m, d, f, 0.0)?;
            lin_dx(&mut self.gpu, &self.kernels, &self.scr.du, 0, &self.weights, lw.wu, &self.scr.dxn, 0, m, d, f, 1.0)?;
            lin_dw(&mut self.gpu, &self.kernels, &self.scr.dg, 0, &a.xn_ff, 0, &self.grads, lw.wg, m, f, d)?;
            lin_dw(&mut self.gpu, &self.kernels, &self.scr.du, 0, &a.xn_ff, 0, &self.grads, lw.wu, m, f, d)?;
            ops::rmsnorm_bwd(
                &mut self.gpu,
                &self.kernels,
                &a.x_mid,
                &self.weights,
                &a.rstd_ff,
                &self.scr.dxn,
                &self.scr.g,
                &self.grads,
                m,
                d,
                lw.ffn_norm,
                lw.ffn_norm,
            )?;

            // ---- attention ----
            lin_dw(&mut self.gpu, &self.kernels, &self.scr.g, 0, &a.o_flat, 0, &self.grads, lw.wo, m, d, d)?;
            lin_dx(&mut self.gpu, &self.kernels, &self.scr.g, 0, &self.weights, lw.wo, &self.scr.do_flat, 0, m, d, d, 0.0)?;
            ops::split_heads(&mut self.gpu, &self.kernels, &self.scr.do_flat, &self.scr.d_o, m * d, s, t, h, hd)?;
            ops::attn_delta(&mut self.gpu, &self.kernels, &self.scr.d_o, &a.o, &self.scr.delta, bh * t, hd)?;
            // dP = dO V^T (batched over S*H)
            let mut g = Gemm::new(t as u32, t as u32, hd as u32, hd as u32, hd as u32, t as u32);
            g.batch = bh as u32;
            g.a_stride = (t * hd) as u32;
            g.b_stride = (t * hd) as u32;
            g.c_stride = (t * t) as u32;
            ops::gemm(&mut self.gpu, &self.kernels, GemmMode::Nt, &g, &self.scr.d_o, &a.vh, &self.scr.dp)?;
            // dS = P * (dP - delta) in place in dp
            ops::attn_ds(&mut self.gpu, &self.kernels, &a.p, &self.scr.delta, &self.scr.dp, bh * t * t, t)?;
            // dV = P^T dO
            let mut g = Gemm::new(t as u32, hd as u32, t as u32, t as u32, hd as u32, hd as u32);
            g.batch = bh as u32;
            g.a_stride = (t * t) as u32;
            g.b_stride = (t * hd) as u32;
            g.c_stride = (t * hd) as u32;
            ops::gemm(&mut self.gpu, &self.kernels, GemmMode::Tn, &g, &a.p, &self.scr.d_o, &self.scr.dv_h)?;
            // dQ = dS K
            ops::gemm(&mut self.gpu, &self.kernels, GemmMode::Nn, &g, &self.scr.dp, &a.kh, &self.scr.dq_h)?;
            // dK = dS^T Q'
            ops::gemm(&mut self.gpu, &self.kernels, GemmMode::Tn, &g, &self.scr.dp, &a.qh, &self.scr.dk_h)?;
            // undo the query pre-scale on dQ, then rope bwd
            ops::scale_inplace(&mut self.gpu, &self.kernels, &self.scr.dq_h, m * d, scale)?;
            ops::rope_bwd(&mut self.gpu, &self.kernels, &self.scr.dq_h, &self.cos, &self.sin, &self.scr.q_tmp, bh * t * half, t, hd)?;
            ops::merge_heads(&mut self.gpu, &self.kernels, &self.scr.q_tmp, &self.scr.dq, m * d, s, t, h, hd)?;
            ops::repeat_kv_bwd(&mut self.gpu, &self.kernels, &self.scr.dk_h, &self.scr.kh_rope, m * kvd, s, t, h, kvh, hd)?;
            ops::rope_bwd(&mut self.gpu, &self.kernels, &self.scr.kh_rope, &self.cos, &self.sin, &self.scr.kh_raw, s * kvh * t * half, t, hd)?;
            ops::merge_heads(&mut self.gpu, &self.kernels, &self.scr.kh_raw, &self.scr.dk, m * kvd, s, t, kvh, hd)?;
            ops::repeat_kv_bwd(&mut self.gpu, &self.kernels, &self.scr.dv_h, &self.scr.vh_raw, m * kvd, s, t, h, kvh, hd)?;
            ops::merge_heads(&mut self.gpu, &self.kernels, &self.scr.vh_raw, &self.scr.dv, m * kvd, s, t, kvh, hd)?;
            // q/k/v projections backward
            lin_dx(&mut self.gpu, &self.kernels, &self.scr.dq, 0, &self.weights, lw.wq, &self.scr.dxn, 0, m, d, d, 0.0)?;
            lin_dx(&mut self.gpu, &self.kernels, &self.scr.dk, 0, &self.weights, lw.wk, &self.scr.dxn, 0, m, d, kvd, 1.0)?;
            lin_dx(&mut self.gpu, &self.kernels, &self.scr.dv, 0, &self.weights, lw.wv, &self.scr.dxn, 0, m, d, kvd, 1.0)?;
            lin_dw(&mut self.gpu, &self.kernels, &self.scr.dq, 0, &a.xn_attn, 0, &self.grads, lw.wq, m, d, d)?;
            lin_dw(&mut self.gpu, &self.kernels, &self.scr.dk, 0, &a.xn_attn, 0, &self.grads, lw.wk, m, kvd, d)?;
            lin_dw(&mut self.gpu, &self.kernels, &self.scr.dv, 0, &a.xn_attn, 0, &self.grads, lw.wv, m, kvd, d)?;
            ops::rmsnorm_bwd(
                &mut self.gpu,
                &self.kernels,
                &self.xs[l],
                &self.weights,
                &a.rstd_attn,
                &self.scr.dxn,
                &self.scr.g,
                &self.grads,
                m,
                d,
                lw.attn_norm,
                lw.attn_norm,
            )?;
        }
        // embedding backward (adds into token_embd grad; tied LM head already added there)
        ops::embed_bwd(&mut self.gpu, &self.kernels, &self.scr.ids, &self.scr.g, &self.grads, m * d, d, self.tok_emb)?;
        Ok(())
    }

    /// Gradients of the last `forward_backward_batch` call (diagnostics).
    pub fn grads_all(&mut self) -> Result<Vec<f32>, String> {
        let n = self.total_params();
        let mut out = vec![0.0f32; n];
        self.gpu.read_f32(&self.grads, &mut out)?;
        Ok(out)
    }

    /// Forward + backward over the batch, accumulating (unclipped) gradients
    /// into the grad buffer. Returns the mean per-token cross-entropy.
    pub fn forward_backward_batch(
        &mut self,
        inputs: &[Vec<u32>],
        targets: &[Vec<u32>],
    ) -> Result<f32, String> {
        let batch = inputs.len();
        if batch == 0 {
            return Err("empty batch".into());
        }
        let t = self.cfg.ctx_len;
        let s_max = self.cfg.micro_batch;
        let total_tokens = batch * t;
        let coeff = 1.0 / total_tokens as f32;

        // zero gradients across the whole batch
        self.gpu.fill(&self.grads, 0)?;
        self.gpu.submit()?;

        let mut loss_sum = 0.0f64;
        let mut start = 0usize;
        while start < batch {
            let s = s_max.min(batch - start);
            let m = s * t;
            for (inp, tgt) in inputs[start..start + s].iter().zip(targets[start..start + s].iter()) {
                if inp.len() != t || tgt.len() != t {
                    return Err("sequence length != ctx_len".into());
                }
            }
            let prof = std::env::var("VULPES_GPU_PROF").is_ok();
            let t0 = Instant::now();
            self.gpu.begin()?;
            self.upload_tokens(&inputs[start..start + s], &targets[start..start + s])?;
            let t_up = t0.elapsed().as_secs_f64();
            self.record_forward(s)?;
            let t_fwd = t0.elapsed().as_secs_f64();
            self.record_backward(s, coeff)?;
            let t_bwd = t0.elapsed().as_secs_f64();
            self.gpu.submit()?;
            let t_sub = t0.elapsed().as_secs_f64();
            let losses = self.read_loss_rows(m)?;
            if prof {
                let t_rd = t0.elapsed().as_secs_f64();
                eprintln!(
                    "[gpu-mb] s={} upload {:.3} fwd {:.3} bwd {:.3} submit {:.3} read {:.3} total {:.3}",
                    s, t_up, t_fwd - t_up, t_bwd - t_fwd, t_sub - t_bwd, t_rd - t_sub, t_rd
                );
            }
            loss_sum += losses.iter().map(|&x| x as f64).sum::<f64>();
            if self.yield_ms > 0 {
                std::thread::sleep(std::time::Duration::from_millis(self.yield_ms));
            }
            start += s;
        }
        Ok((loss_sum / total_tokens as f64) as f32)
    }

    /// AdamW step with global grad-norm clipping, all on device.
    pub fn optimizer_step(&mut self, lr: f32, clip: f32, wd: f32) -> Result<(), String> {
        let n = self.total_params();
        let t_step = self.opt_t + 1;
        let b1 = 0.9f32;
        let b2 = 0.95f32;
        let bc1 = 1.0 - b1.powi(t_step as i32);
        let bc2 = 1.0 - b2.powi(t_step as i32);
        self.gpu.begin()?;
        ops::sumsq_partial(&mut self.gpu, &self.kernels, &self.grads, &self.sq_partial, n)?;
        ops::norm_scale(&mut self.gpu, &self.kernels, &self.sq_partial, &self.opt_scale, ops::SUMSQ_GRID, clip)?;
        ops::adamw(
            &mut self.gpu,
            &self.kernels,
            &self.weights,
            &self.grads,
            &self.opt_m,
            &self.opt_v,
            &self.opt_scale,
            n,
            lr,
            b1,
            b2,
            1e-8,
            wd,
            1.0 / bc1,
            1.0 / bc2,
        )?;
        self.gpu.submit()?;
        self.opt_t = t_step as u32;
        Ok(())
    }

    /// One optimizer step over `inputs`/`targets` (sequences of ctx_len tokens).
    /// Returns the mean per-token cross-entropy over the batch.
    pub fn step(
        &mut self,
        inputs: &[Vec<u32>],
        targets: &[Vec<u32>],
        lr: f32,
        clip: f32,
        wd: f32,
    ) -> Result<f32, String> {
        let loss = self.forward_backward_batch(inputs, targets)?;
        self.optimizer_step(lr, clip, wd)?;
        Ok(loss)
    }

    /// Forward-only mean cross-entropy over a batch (chunked by micro_batch).
    pub fn eval_batch(&mut self, inputs: &[Vec<u32>], targets: &[Vec<u32>]) -> Result<f32, String> {
        let batch = inputs.len();
        if batch == 0 {
            return Err("empty eval batch".into());
        }
        let t = self.cfg.ctx_len;
        let s_max = self.cfg.micro_batch;
        let mut loss_sum = 0.0f64;
        let mut tokens = 0usize;
        let mut start = 0usize;
        while start < batch {
            let s = s_max.min(batch - start);
            let m = s * t;
            self.gpu.begin()?;
            self.upload_tokens(&inputs[start..start + s], &targets[start..start + s])?;
            self.record_forward(s)?;
            self.gpu.submit()?;
            let losses = self.read_loss_rows(m)?;
            loss_sum += losses.iter().map(|&x| x as f64).sum::<f64>();
            tokens += m;
            start += s;
        }
        Ok((loss_sum / tokens as f64) as f32)
    }
}
