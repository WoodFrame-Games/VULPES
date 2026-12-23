//! Per-kernel timing at the 32M model's microbatch sizes (S=8, T=384, D=384, F=1024, V=4096).
//! Run: cargo run --release -p vulpes-gpu --example kbench

use std::time::Instant;
use vulpes_gpu::ops::{self, Gemm, GemmMode, Kernels};
use vulpes_gpu::{Buffer, Gpu};

fn main() {
    let mut gpu = Gpu::new().unwrap();
    let k = Kernels::new(&gpu).unwrap();
    let (s, t, d, f, v, h, kvh, hd) = (8usize, 384usize, 384usize, 1024usize, 4096usize, 8usize, 4usize, 48usize);
    let kvd = kvh * hd;
    let m = s * t;
    let bh = s * h;
    let half = hd / 2;

    let alloc = |g: &Gpu, n: usize| g.alloc_f32(n.max(1)).unwrap();
    let md = alloc(&gpu, m * d);
    let md2 = alloc(&gpu, m * d);
    let md3 = alloc(&gpu, m * d);
    let mf = alloc(&gpu, m * f);
    let mf2 = alloc(&gpu, m * f);
    let mf3 = alloc(&gpu, m * f);
    let mk = alloc(&gpu, m * kvd);
    let mk2 = alloc(&gpu, m * kvd);
    let pbuf = alloc(&gpu, s * h * t * t);
    let dpbuf = alloc(&gpu, s * h * t * t);
    let logits = alloc(&gpu, m * v);
    let probs = alloc(&gpu, m * v);
    let rstd = alloc(&gpu, m);
    let delta = alloc(&gpu, bh * t);
    let lossrows = alloc(&gpu, m);
    let ids = {
        let mut b = Vec::new();
        for i in 0..m {
            b.extend_from_slice(&((i * 37 % v) as u32).to_le_bytes());
        }
        let buf = gpu.alloc(m * 4).unwrap();
        gpu.write_bytes(&buf, &b).unwrap();
        buf
    };
    let ids2 = {
        let mut b = Vec::new();
        for i in 0..m {
            b.extend_from_slice(&((i * 17 % v) as u32).to_le_bytes());
        }
        let buf = gpu.alloc(m * 4).unwrap();
        gpu.write_bytes(&buf, &b).unwrap();
        buf
    };
    let cos = alloc(&gpu, t * half);
    let sin = alloc(&gpu, t * half);
    let big = alloc(&gpu, 32_410_000);
    let big2 = alloc(&gpu, 32_410_000);
    let big3 = alloc(&gpu, 32_410_000);
    let big4 = alloc(&gpu, 32_410_000);
    let part = alloc(&gpu, ops::SUMSQ_GRID);
    let scale = alloc(&gpu, 1);
    gpu.fill(&big, 0x3c000000).unwrap();
    gpu.fill(&big2, 0x3c000000).unwrap();
    gpu.submit().unwrap();
    drop(ids2);

    let mut run = |name: &str, iters: usize, gpu: &mut Gpu, f: &mut dyn FnMut(&mut Gpu, &Kernels)| {
        gpu.begin().unwrap();
        f(gpu, &k);
        gpu.submit().unwrap();
        let t0 = Instant::now();
        gpu.begin().unwrap();
        for _ in 0..iters {
            f(gpu, &k);
        }
        // time only recording+GPU by submitting inside loop? measure total wall with one submit per iter
        gpu.submit().unwrap();
        let dt = t0.elapsed().as_secs_f64();
        println!("{:<22} {:>8.3} ms", name, dt * 1000.0 / iters as f64);
    };

    run("add2 md", 20, &mut gpu, &mut |g, k| { ops::add2(g, k, &md, &md2, &md3, m * d).unwrap(); });
    run("swiglu mf", 20, &mut gpu, &mut |g, k| { ops::swiglu(g, k, &mf, &mf2, &mf3, m * f).unwrap(); });
    run("swiglu_bwd mf", 20, &mut gpu, &mut |g, k| { ops::swiglu_bwd(g, k, &mf, &mf2, &mf3, &mf3, &mf2, m * f).unwrap(); });
    run("rmsnorm_fwd", 20, &mut gpu, &mut |g, k| { ops::rmsnorm_fwd(g, k, &md, &big, &md2, &rstd, m, d, 1e-5, 0).unwrap(); });
    run("rmsnorm_bwd", 20, &mut gpu, &mut |g, k| { ops::rmsnorm_bwd(g, k, &md, &big, &rstd, &md2, &md3, &big2, m, d, 0, 0).unwrap(); });
    run("embed_fwd", 20, &mut gpu, &mut |g, k| { ops::embed_fwd(g, k, &big, &ids, &md, m * d, d, 0).unwrap(); });
    run("embed_bwd", 20, &mut gpu, &mut |g, k| { ops::embed_bwd(g, k, &ids, &md, &big2, m * d, d, 0).unwrap(); });
    run("split_heads", 20, &mut gpu, &mut |g, k| { ops::split_heads(g, k, &md, &md2, m * d, s, t, h, hd).unwrap(); });
    run("merge_heads", 20, &mut gpu, &mut |g, k| { ops::merge_heads(g, k, &md, &md2, m * d, s, t, h, hd).unwrap(); });
    run("repeat_kv", 20, &mut gpu, &mut |g, k| { ops::repeat_kv(g, k, &mk, &md, m * d, s, t, h, kvh, hd).unwrap(); });
    run("repeat_kv_bwd", 20, &mut gpu, &mut |g, k| { ops::repeat_kv_bwd(g, k, &md, &mk, m * kvd, s, t, h, kvh, hd).unwrap(); });
    run("rope_fwd", 20, &mut gpu, &mut |g, k| { ops::rope_fwd(g, k, &md, &cos, &sin, &md2, bh * t * half, t, hd).unwrap(); });
    run("rope_bwd", 20, &mut gpu, &mut |g, k| { ops::rope_bwd(g, k, &md, &cos, &sin, &md2, bh * t * half, t, hd).unwrap(); });
    run("softmax_causal", 10, &mut gpu, &mut |g, k| { ops::attn_softmax_causal(g, k, &pbuf, bh * t, t).unwrap(); });
    run("attn_delta", 20, &mut gpu, &mut |g, k| { ops::attn_delta(g, k, &md, &md2, &delta, bh * t, hd).unwrap(); });
    run("attn_ds", 10, &mut gpu, &mut |g, k| { ops::attn_ds(g, k, &pbuf, &delta, &dpbuf, bh * t * t, t).unwrap(); });
    run("ce_fwd", 10, &mut gpu, &mut |g, k| { ops::ce_fwd(g, k, &logits, &ids, &probs, &lossrows, m, v, 0).unwrap(); });
    run("ce_bwd", 10, &mut gpu, &mut |g, k| { ops::ce_bwd(g, k, &probs, &ids, m * v, v, 1.0 / (m * 8) as f32).unwrap(); });
    run("sumsq", 20, &mut gpu, &mut |g, k| { ops::sumsq_partial(g, k, &big2, &part, 32_410_000).unwrap(); });
    run("norm_scale", 20, &mut gpu, &mut |g, k| { ops::norm_scale(g, k, &part, &scale, ops::SUMSQ_GRID, 1.0).unwrap(); });
    run("adamw", 20, &mut gpu, &mut |g, k| { ops::adamw(g, k, &big, &big2, &big3, &big4, &scale, 32_410_000, 1e-4, 0.9, 0.95, 1e-8, 0.1, 1.1, 1.05).unwrap(); });

    // attention gemms
    let mut g1 = Gemm::new(t as u32, t as u32, hd as u32, hd as u32, hd as u32, t as u32);
    g1.batch = bh as u32; g1.a_stride = (t * hd) as u32; g1.b_stride = (t * hd) as u32; g1.c_stride = (t * t) as u32;
    run("attn gemm nt (scores)", 20, &mut gpu, &mut |g, k| { ops::gemm(g, k, GemmMode::Nt, &g1, &md, &md2, &pbuf).unwrap(); });
    let mut g2 = Gemm::new(t as u32, hd as u32, t as u32, t as u32, hd as u32, hd as u32);
    g2.batch = bh as u32; g2.a_stride = (t * t) as u32; g2.b_stride = (t * hd) as u32; g2.c_stride = (t * hd) as u32;
    run("attn gemm nn (PV)", 20, &mut gpu, &mut |g, k| { ops::gemm(g, k, GemmMode::Nn, &g2, &pbuf, &md, &md2).unwrap(); });
    run("attn gemm tn (dV)", 20, &mut gpu, &mut |g, k| { ops::gemm(g, k, GemmMode::Tn, &g2, &pbuf, &md, &md2).unwrap(); });
    // linear gemms
    let mut g3 = Gemm::new(m as u32, f as u32, d as u32, d as u32, d as u32, f as u32);
    g3.b_off = 1_600_000;
    run("lin_nt 3072x1024x384", 20, &mut gpu, &mut |g, k| { ops::gemm(g, k, GemmMode::Nt, &g3, &md, &big, &mf).unwrap(); });
    let mut g4 = Gemm::new(f as u32, d as u32, m as u32, f as u32, d as u32, d as u32);
    g4.beta = 1.0;
    g4.c_off = 1_600_000;
    run("lin_dw 1024x384x3072", 20, &mut gpu, &mut |g, k| { ops::gemm(g, k, GemmMode::Tn, &g4, &mf, &md, &big2).unwrap(); });
    let mut g5 = Gemm::new(m as u32, v as u32, d as u32, d as u32, d as u32, v as u32);
    run("lm_head 3072x4096x384", 10, &mut gpu, &mut |g, k| { ops::gemm(g, k, GemmMode::Nt, &g5, &md, &big, &logits).unwrap(); });
    let _ = &mk2;
    let _ = &dpbuf;
    let _: Option<Buffer> = None;
}
