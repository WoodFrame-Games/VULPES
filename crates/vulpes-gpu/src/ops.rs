//! Compute kernels for the GPU backend. Each function records one dispatch into
//! the current command batch (call `gpu.begin()` / `gpu.submit()` around them).

use crate::vk::{Buffer, Gpu, Pipeline};

fn u32b(v: u32) -> [u8; 4] {
    v.to_le_bytes()
}
fn f32b(v: f32) -> [u8; 4] {
    v.to_le_bytes()
}

fn grid(n: usize, local: usize) -> [u32; 3] {
    [((n + local - 1) / local).max(1) as u32, 1, 1]
}

fn grid2(rows: usize, cols: usize) -> [u32; 3] {
    [((cols + 63) / 64).max(1) as u32, ((rows + 63) / 64).max(1) as u32, 1]
}

pub struct Kernels {
    pub gemm_nn: Pipeline,
    pub gemm_nt: Pipeline,
    pub gemm_tn: Pipeline,
    pub add2: Pipeline,
    pub add_inplace: Pipeline,
    pub scale_inplace: Pipeline,
    pub rmsnorm_fwd: Pipeline,
    pub rmsnorm_bwd: Pipeline,
    pub swiglu: Pipeline,
    pub swiglu_bwd: Pipeline,
    pub ce_fwd: Pipeline,
    pub ce_bwd: Pipeline,
    pub embed_fwd: Pipeline,
    pub embed_bwd: Pipeline,
    pub split_heads: Pipeline,
    pub merge_heads: Pipeline,
    pub repeat_kv: Pipeline,
    pub repeat_kv_bwd: Pipeline,
    pub rope_fwd: Pipeline,
    pub rope_bwd: Pipeline,
    pub attn_softmax_causal: Pipeline,
    pub attn_delta: Pipeline,
    pub attn_ds: Pipeline,
    pub sumsq_partial: Pipeline,
    pub norm_scale: Pipeline,
    pub adamw: Pipeline,
}

macro_rules! pipe {
    ($gpu:expr, $name:literal, $push:expr) => {
        $gpu.pipeline(include_bytes!(concat!("../shaders/", $name, ".spv")), $push)?
    };
}

impl Kernels {
    pub fn new(gpu: &Gpu) -> Result<Kernels, String> {
        Ok(Kernels {
            gemm_nn: pipe!(gpu, "gemm_nn", 56),
            gemm_nt: pipe!(gpu, "gemm_nt", 56),
            gemm_tn: pipe!(gpu, "gemm_tn", 56),
            add2: pipe!(gpu, "add2", 4),
            add_inplace: pipe!(gpu, "add_inplace", 4),
            scale_inplace: pipe!(gpu, "scale_inplace", 8),
            rmsnorm_fwd: pipe!(gpu, "rmsnorm_fwd", 16),
            rmsnorm_bwd: pipe!(gpu, "rmsnorm_bwd", 16),
            swiglu: pipe!(gpu, "swiglu", 4),
            swiglu_bwd: pipe!(gpu, "swiglu_bwd", 4),
            ce_fwd: pipe!(gpu, "ce_fwd", 12),
            ce_bwd: pipe!(gpu, "ce_bwd", 12),
            embed_fwd: pipe!(gpu, "embed_fwd", 12),
            embed_bwd: pipe!(gpu, "embed_bwd", 12),
            split_heads: pipe!(gpu, "split_heads", 20),
            merge_heads: pipe!(gpu, "merge_heads", 20),
            repeat_kv: pipe!(gpu, "repeat_kv", 24),
            repeat_kv_bwd: pipe!(gpu, "repeat_kv_bwd", 24),
            rope_fwd: pipe!(gpu, "rope_fwd", 16),
            rope_bwd: pipe!(gpu, "rope_bwd", 16),
            attn_softmax_causal: pipe!(gpu, "attn_softmax_causal", 8),
            attn_delta: pipe!(gpu, "attn_delta", 8),
            attn_ds: pipe!(gpu, "attn_ds", 8),
            sumsq_partial: pipe!(gpu, "sumsq_partial", 8),
            norm_scale: pipe!(gpu, "norm_scale", 8),
            adamw: pipe!(gpu, "adamw", 32),
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub enum GemmMode {
    Nn,
    Nt,
    Tn,
}

#[derive(Clone, Copy, Debug)]
pub struct Gemm {
    pub a_off: u32,
    pub b_off: u32,
    pub c_off: u32,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub lda: u32,
    pub ldb: u32,
    pub ldc: u32,
    pub batch: u32,
    pub a_stride: u32,
    pub b_stride: u32,
    pub c_stride: u32,
    pub alpha: f32,
    pub beta: f32,
}

impl Gemm {
    /// Single non-batched GEMM over slices of the three buffers.
    pub fn new(m: u32, n: u32, k: u32, lda: u32, ldb: u32, ldc: u32) -> Self {
        Gemm {
            a_off: 0,
            b_off: 0,
            c_off: 0,
            m,
            n,
            k,
            lda,
            ldb,
            ldc,
            batch: 1,
            a_stride: 0,
            b_stride: 0,
            c_stride: 0,
            alpha: 1.0,
            beta: 0.0,
        }
    }
}

pub fn gemm(
    gpu: &mut Gpu,
    k: &Kernels,
    mode: GemmMode,
    arg: &Gemm,
    a: &Buffer,
    b: &Buffer,
    c: &Buffer,
) -> Result<(), String> {
    let mut p = Vec::with_capacity(56);
    for v in [
        arg.a_off, arg.b_off, arg.c_off, arg.m, arg.n, arg.k, arg.lda, arg.ldb, arg.ldc,
        arg.a_stride, arg.b_stride, arg.c_stride,
    ] {
        p.extend_from_slice(&u32b(v));
    }
    p.extend_from_slice(&f32b(arg.alpha));
    p.extend_from_slice(&f32b(arg.beta));
    let pipe = match mode {
        GemmMode::Nn => &k.gemm_nn,
        GemmMode::Nt => &k.gemm_nt,
        GemmMode::Tn => &k.gemm_tn,
    };
    let g = grid2(arg.m as usize, arg.n as usize);
    gpu.dispatch(pipe, &[a, b, c], &p, [g[0], g[1], arg.batch.max(1)])
}

pub fn add2(gpu: &mut Gpu, k: &Kernels, a: &Buffer, b: &Buffer, c: &Buffer, n: usize) -> Result<(), String> {
    gpu.dispatch(&k.add2, &[a, b, c], &u32b(n as u32), grid(n, 256))
}

pub fn add_inplace(gpu: &mut Gpu, k: &Kernels, a: &Buffer, b: &Buffer, n: usize) -> Result<(), String> {
    gpu.dispatch(&k.add_inplace, &[a, b], &u32b(n as u32), grid(n, 256))
}

pub fn scale_inplace(gpu: &mut Gpu, k: &Kernels, a: &Buffer, n: usize, s: f32) -> Result<(), String> {
    let mut p = Vec::new();
    p.extend_from_slice(&u32b(n as u32));
    p.extend_from_slice(&f32b(s));
    gpu.dispatch(&k.scale_inplace, &[a], &p, grid(n, 256))
}

#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_fwd(
    gpu: &mut Gpu,
    k: &Kernels,
    x: &Buffer,
    w: &Buffer,
    y: &Buffer,
    rstd: &Buffer,
    m: usize,
    d: usize,
    eps: f32,
    w_off: usize,
) -> Result<(), String> {
    let mut p = Vec::new();
    p.extend_from_slice(&u32b(m as u32));
    p.extend_from_slice(&u32b(d as u32));
    p.extend_from_slice(&f32b(eps));
    p.extend_from_slice(&u32b(w_off as u32));
    gpu.dispatch(&k.rmsnorm_fwd, &[x, w, y, rstd], &p, [(m.max(1)) as u32, 1, 1])
}

#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_bwd(
    gpu: &mut Gpu,
    k: &Kernels,
    x: &Buffer,
    w: &Buffer,
    rstd: &Buffer,
    dout: &Buffer,
    g_acc: &Buffer,
    dw_acc: &Buffer,
    m: usize,
    d: usize,
    w_off: usize,
    dw_off: usize,
) -> Result<(), String> {
    let mut p = Vec::new();
    p.extend_from_slice(&u32b(m as u32));
    p.extend_from_slice(&u32b(d as u32));
    p.extend_from_slice(&u32b(w_off as u32));
    p.extend_from_slice(&u32b(dw_off as u32));
    gpu.dispatch(
        &k.rmsnorm_bwd,
        &[x, w, rstd, dout, g_acc, dw_acc],
        &p,
        [(m.max(1)) as u32, 1, 1],
    )
}

pub fn swiglu(gpu: &mut Gpu, k: &Kernels, g: &Buffer, u: &Buffer, y: &Buffer, n: usize) -> Result<(), String> {
    gpu.dispatch(&k.swiglu, &[g, u, y], &u32b(n as u32), grid(n, 256))
}

pub fn swiglu_bwd(
    gpu: &mut Gpu,
    k: &Kernels,
    g: &Buffer,
    u: &Buffer,
    dout: &Buffer,
    dg: &Buffer,
    du: &Buffer,
    n: usize,
) -> Result<(), String> {
    gpu.dispatch(&k.swiglu_bwd, &[g, u, dout, dg, du], &u32b(n as u32), grid(n, 256))
}

#[allow(clippy::too_many_arguments)]
pub fn ce_fwd(
    gpu: &mut Gpu,
    k: &Kernels,
    logits: &Buffer,
    targets: &Buffer,
    probs: &Buffer,
    loss_rows: &Buffer,
    m: usize,
    v: usize,
    loss_off: usize,
) -> Result<(), String> {
    let mut p = Vec::new();
    p.extend_from_slice(&u32b(m as u32));
    p.extend_from_slice(&u32b(v as u32));
    p.extend_from_slice(&u32b(loss_off as u32));
    gpu.dispatch(&k.ce_fwd, &[logits, targets, probs, loss_rows], &p, [m.max(1) as u32, 1, 1])
}

pub fn ce_bwd(
    gpu: &mut Gpu,
    k: &Kernels,
    probs: &Buffer,
    targets: &Buffer,
    n: usize,
    v: usize,
    coeff: f32,
) -> Result<(), String> {
    let mut p = Vec::new();
    p.extend_from_slice(&u32b(n as u32));
    p.extend_from_slice(&u32b(v as u32));
    p.extend_from_slice(&f32b(coeff));
    gpu.dispatch(&k.ce_bwd, &[probs, targets], &p, grid(n, 256))
}

pub fn embed_fwd(
    gpu: &mut Gpu,
    k: &Kernels,
    w: &Buffer,
    ids: &Buffer,
    out: &Buffer,
    n: usize,
    d: usize,
    w_off: usize,
) -> Result<(), String> {
    let mut p = Vec::new();
    p.extend_from_slice(&u32b(n as u32));
    p.extend_from_slice(&u32b(d as u32));
    p.extend_from_slice(&u32b(w_off as u32));
    gpu.dispatch(&k.embed_fwd, &[w, ids, out], &p, grid(n, 256))
}

pub fn embed_bwd(
    gpu: &mut Gpu,
    k: &Kernels,
    ids: &Buffer,
    dx: &Buffer,
    dw: &Buffer,
    n: usize,
    d: usize,
    dw_off: usize,
) -> Result<(), String> {
    let mut p = Vec::new();
    p.extend_from_slice(&u32b(n as u32));
    p.extend_from_slice(&u32b(d as u32));
    p.extend_from_slice(&u32b(dw_off as u32));
    gpu.dispatch(&k.embed_bwd, &[ids, dx, dw], &p, grid(n, 256))
}

pub fn split_heads(
    gpu: &mut Gpu,
    k: &Kernels,
    src: &Buffer,
    dst: &Buffer,
    n: usize,
    s: usize,
    t: usize,
    h: usize,
    d: usize,
) -> Result<(), String> {
    let mut p = Vec::new();
    for v in [n as u32, s as u32, t as u32, h as u32, d as u32] {
        p.extend_from_slice(&u32b(v));
    }
    gpu.dispatch(&k.split_heads, &[src, dst], &p, grid(n, 256))
}

pub fn merge_heads(
    gpu: &mut Gpu,
    k: &Kernels,
    src: &Buffer,
    dst: &Buffer,
    n: usize,
    s: usize,
    t: usize,
    h: usize,
    d: usize,
) -> Result<(), String> {
    let mut p = Vec::new();
    for v in [n as u32, s as u32, t as u32, h as u32, d as u32] {
        p.extend_from_slice(&u32b(v));
    }
    gpu.dispatch(&k.merge_heads, &[src, dst], &p, grid(n, 256))
}

#[allow(clippy::too_many_arguments)]
pub fn repeat_kv(
    gpu: &mut Gpu,
    k: &Kernels,
    src: &Buffer,
    dst: &Buffer,
    n: usize,
    s: usize,
    t: usize,
    h: usize,
    kvh: usize,
    d: usize,
) -> Result<(), String> {
    let mut p = Vec::new();
    for v in [n as u32, s as u32, t as u32, h as u32, kvh as u32, d as u32] {
        p.extend_from_slice(&u32b(v));
    }
    gpu.dispatch(&k.repeat_kv, &[src, dst], &p, grid(n, 256))
}

#[allow(clippy::too_many_arguments)]
pub fn repeat_kv_bwd(
    gpu: &mut Gpu,
    k: &Kernels,
    src: &Buffer,
    dst: &Buffer,
    n: usize,
    s: usize,
    t: usize,
    h: usize,
    kvh: usize,
    d: usize,
) -> Result<(), String> {
    let mut p = Vec::new();
    for v in [n as u32, s as u32, t as u32, h as u32, kvh as u32, d as u32] {
        p.extend_from_slice(&u32b(v));
    }
    gpu.dispatch(&k.repeat_kv_bwd, &[src, dst], &p, grid(n, 256))
}

pub fn rope_fwd(
    gpu: &mut Gpu,
    k: &Kernels,
    x: &Buffer,
    cos: &Buffer,
    sin: &Buffer,
    y: &Buffer,
    n: usize,
    t: usize,
    d: usize,
) -> Result<(), String> {
    let mut p = Vec::new();
    for v in [n as u32, t as u32, d as u32, 0u32] {
        p.extend_from_slice(&u32b(v));
    }
    gpu.dispatch(&k.rope_fwd, &[x, cos, sin, y], &p, grid(n, 256))
}

pub fn rope_bwd(
    gpu: &mut Gpu,
    k: &Kernels,
    g: &Buffer,
    cos: &Buffer,
    sin: &Buffer,
    dx: &Buffer,
    n: usize,
    t: usize,
    d: usize,
) -> Result<(), String> {
    let mut p = Vec::new();
    for v in [n as u32, t as u32, d as u32, 0u32] {
        p.extend_from_slice(&u32b(v));
    }
    gpu.dispatch(&k.rope_bwd, &[g, cos, sin, dx], &p, grid(n, 256))
}

pub fn attn_softmax_causal(gpu: &mut Gpu, k: &Kernels, p_buf: &Buffer, rows: usize, t: usize) -> Result<(), String> {
    let mut p = Vec::new();
    p.extend_from_slice(&u32b(rows as u32));
    p.extend_from_slice(&u32b(t as u32));
    gpu.dispatch(&k.attn_softmax_causal, &[p_buf], &p, [rows.max(1) as u32, 1, 1])
}

pub fn attn_delta(
    gpu: &mut Gpu,
    k: &Kernels,
    dout: &Buffer,
    o: &Buffer,
    delta: &Buffer,
    rows: usize,
    d: usize,
) -> Result<(), String> {
    let mut p = Vec::new();
    p.extend_from_slice(&u32b(rows as u32));
    p.extend_from_slice(&u32b(d as u32));
    gpu.dispatch(&k.attn_delta, &[dout, o, delta], &p, grid(rows, 64))
}

pub fn attn_ds(
    gpu: &mut Gpu,
    k: &Kernels,
    p_buf: &Buffer,
    delta: &Buffer,
    ds: &Buffer,
    n: usize,
    t: usize,
) -> Result<(), String> {
    let mut p = Vec::new();
    p.extend_from_slice(&u32b(n as u32));
    p.extend_from_slice(&u32b(t as u32));
    gpu.dispatch(&k.attn_ds, &[p_buf, delta, ds], &p, grid(n, 256))
}

pub const SUMSQ_GRID: usize = 2048;

pub fn sumsq_partial(gpu: &mut Gpu, k: &Kernels, g: &Buffer, partial: &Buffer, n: usize) -> Result<(), String> {
    let mut p = Vec::new();
    p.extend_from_slice(&u32b(n as u32));
    p.extend_from_slice(&u32b((SUMSQ_GRID * 256) as u32));
    gpu.dispatch(&k.sumsq_partial, &[g, partial], &p, [SUMSQ_GRID as u32, 1, 1])
}

pub fn norm_scale(gpu: &mut Gpu, k: &Kernels, partial: &Buffer, scale: &Buffer, n: usize, clip: f32) -> Result<(), String> {
    let mut p = Vec::new();
    p.extend_from_slice(&u32b(n as u32));
    p.extend_from_slice(&f32b(clip));
    gpu.dispatch(&k.norm_scale, &[partial, scale], &p, [1, 1, 1])
}

#[allow(clippy::too_many_arguments)]
pub fn adamw(
    gpu: &mut Gpu,
    k: &Kernels,
    w: &Buffer,
    g: &Buffer,
    m: &Buffer,
    v: &Buffer,
    scale: &Buffer,
    n: usize,
    lr: f32,
    b1: f32,
    b2: f32,
    eps: f32,
    wd: f32,
    bc1_inv: f32,
    bc2_inv: f32,
) -> Result<(), String> {
    let mut p = Vec::new();
    p.extend_from_slice(&u32b(n as u32));
    for x in [lr, b1, b2, eps, wd, bc1_inv, bc2_inv] {
        p.extend_from_slice(&f32b(x));
    }
    gpu.dispatch(&k.adamw, &[w, g, m, v, scale], &p, grid(n, 256))
}
