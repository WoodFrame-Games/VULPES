//! GEMM microbenchmark for vulpes-core kernels.
//! Run single-threaded: `VULPES_THREADS=1 cargo run --release -p vulpes-core --example gemm_bench`

use std::time::Instant;
use vulpes_core::rng::Rng;
use vulpes_core::simd::{gemm_nn, gemm_nt, gemm_tn};

fn run(kind: &str, m: usize, n: usize, k: usize, iters: usize) -> f64 {
    let mut rng = Rng::new(42);
    let mut fill = |len: usize| -> Vec<f32> {
        (0..len).map(|_| rng.next_f32() - 0.5).collect()
    };
    let a = fill(m * k);
    let b = fill(k * n);
    let mut c = vec![0.0f32; m * n];
    // warmup
    match kind {
        "nn" => gemm_nn(m, n, k, &a, &b, &mut c),
        "nt" => gemm_nt(m, n, k, &a, &b, &mut c),
        _ => gemm_tn(m, n, k, &a, &b, &mut c),
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        match kind {
            "nn" => gemm_nn(m, n, k, &a, &b, &mut c),
            "nt" => gemm_nt(m, n, k, &a, &b, &mut c),
            _ => gemm_tn(m, n, k, &a, &b, &mut c),
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64) * (iters as f64);
    let gflops = flops / dt / 1e9;
    println!(
        "rust {:<3} m={:<4} n={:<4} k={:<4} iters={:<4} {:.2} ms/it  {:.1} GFLOPS",
        kind,
        m,
        n,
        k,
        iters,
        dt * 1000.0 / iters as f64,
        gflops
    );
    gflops
}

fn main() {
    let shapes: &[(&str, usize, usize, usize, usize)] = &[
        // LLaMA 32M projections, seq len 384 (one sample per worker)
        ("nn", 384, 1152, 384, 20),
        ("nn", 384, 1024, 384, 20),
        ("nn", 384, 384, 1024, 20),
        ("nn", 384, 4096, 384, 10),
        ("nn", 384, 384, 384, 30),
        ("nt", 384, 384, 384, 30),
        ("nt", 384, 1152, 384, 20),
        ("tn", 384, 1152, 384, 20),
        ("tn", 384, 4096, 384, 10),
        ("tn", 1024, 384, 384, 20),
    ];
    let mut total = 0.0;
    for (kind, m, n, k, iters) in shapes {
        total += run(kind, *m, *n, *k, *iters);
    }
    println!("avg GFLOPS: {:.1}", total / shapes.len() as f64);
}
