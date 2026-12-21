use vulpes_core::rng::Rng;
use vulpes_core::simd;

fn naive_nn(m: usize, n: usize, k: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            for p in 0..k {
                c[i * n + j] += a[i * k + p] * b[p * n + j];
            }
        }
    }
    c
}

fn naive_nt(m: usize, n: usize, k: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            for p in 0..k {
                c[i * n + j] += a[i * k + p] * b[j * k + p];
            }
        }
    }
    c
}

fn naive_tn(m: usize, n: usize, k: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            for p in 0..k {
                c[i * n + j] += a[p * m + i] * b[p * n + j];
            }
        }
    }
    c
}

fn close(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| (x - y).abs() <= 1e-3 * x.abs().max(y.abs()).max(1.0))
}

#[test]
fn gemm_paths_match_naive() {
    let mut rng = Rng::new(99);
    let shapes = [(1usize, 1usize, 1usize), (7, 9, 5), (16, 24, 13), (33, 17, 40), (64, 128, 32), (128, 96, 160)];
    for &(m, n, k) in &shapes {
        let a: Vec<f32> = (0..m * k).map(|_| rng.normal()).collect();
        let b_nn: Vec<f32> = (0..k * n).map(|_| rng.normal()).collect();
        let b_nt: Vec<f32> = (0..n * k).map(|_| rng.normal()).collect();
        let a_tn: Vec<f32> = (0..k * m).map(|_| rng.normal()).collect();

        let mut c = vec![123.0f32; m * n]; // dirty buffer: kernels must overwrite
        simd::gemm_nn(m, n, k, &a, &b_nn, &mut c);
        assert!(close(&c, &naive_nn(m, n, k, &a, &b_nn)), "gemm_nn {}x{}x{}", m, n, k);

        let mut c = vec![123.0f32; m * n]; // dirty buffer: kernels must overwrite
        simd::gemm_nt(m, n, k, &a, &b_nt, &mut c);
        assert!(close(&c, &naive_nt(m, n, k, &a, &b_nt)), "gemm_nt {}x{}x{}", m, n, k);

        let mut c = vec![123.0f32; m * n]; // dirty buffer: kernels must overwrite
        simd::gemm_tn(m, n, k, &a_tn, &b_nn, &mut c);
        assert!(close(&c, &naive_tn(m, n, k, &a_tn, &b_nn)), "gemm_tn {}x{}x{}", m, n, k);
    }
}
