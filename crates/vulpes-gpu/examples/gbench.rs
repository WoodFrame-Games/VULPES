//! GPU GEMM throughput probe: `cargo run --release -p vulpes-gpu --example gbench`.

use std::time::Instant;
use vulpes_gpu::ops::{self, Gemm, GemmMode, Kernels};
use vulpes_gpu::Gpu;

fn main() {
    let mut gpu = Gpu::new().unwrap();
    let k = Kernels::new(&gpu).unwrap();
    println!("device: {}", gpu.name());
    let shapes: &[(GemmMode, u32, u32, u32, u32)] = &[
        (GemmMode::Nt, 3072, 1152, 384, 20), // qkv proj shadow (one tensor)
        (GemmMode::Nt, 3072, 1024, 384, 20),
        (GemmMode::Nt, 3072, 4096, 384, 10), // lm head
        (GemmMode::Tn, 1024, 384, 3072, 10), // weight grad
        (GemmMode::Nn, 3072, 384, 1024, 20),
    ];
    for &(mode, m, n, kk, iters) in shapes {
        let (a_len, b_len, mut g) = match mode {
            GemmMode::Nn => (m * kk, kk * n, Gemm::new(m, n, kk, kk, n, n)),
            GemmMode::Nt => (m * kk, n * kk, Gemm::new(m, n, kk, kk, kk, n)),
            GemmMode::Tn => (kk * m, kk * n, Gemm::new(m, n, kk, m, n, n)),
        };
        let a = gpu.alloc_f32(a_len as usize).unwrap();
        let b = gpu.alloc_f32(b_len as usize).unwrap();
        let c = gpu.alloc_f32((m * n) as usize).unwrap();
        gpu.fill(&a, 0x3c000000).unwrap();
        gpu.fill(&b, 0x3c000000).unwrap();
        gpu.submit().unwrap();
        let _ = &mut g;
        // warmup
        gpu.begin().unwrap();
        ops::gemm(&mut gpu, &k, mode, &g, &a, &b, &c).unwrap();
        gpu.submit().unwrap();
        let t0 = Instant::now();
        gpu.begin().unwrap();
        for _ in 0..iters {
            ops::gemm(&mut gpu, &k, mode, &g, &a, &b, &c).unwrap();
        }
        gpu.submit().unwrap();
        let dt = t0.elapsed().as_secs_f64();
        let flops = 2.0 * m as f64 * n as f64 * kk as f64 * iters as f64;
        println!(
            "{:?} {}x{}x{} x{}: {:.2} ms/gemm  {:.0} GFLOPS",
            mode,
            m,
            n,
            kk,
            iters,
            dt * 1000.0 / iters as f64,
            flops / dt / 1e9
        );
    }
}
