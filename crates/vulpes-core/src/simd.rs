//! CPU kernels. AVX2+FMA path on x86_64, scalar fallback everywhere else.
//! External C/asm variants live in `csrc/` and `asm/` and are wired behind the
//! `native-kernels` feature by `scripts/build-native.ps1`.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::sync::OnceLock;

#[cfg(all(target_arch = "x86_64", feature = "native-kernels"))]
extern "C" {
    fn vulpes_gemm_nn(m: usize, n: usize, k: usize, a: *const f32, b: *const f32, c: *mut f32);
    fn vulpes_gemm_nt(m: usize, n: usize, k: usize, a: *const f32, b: *const f32, c: *mut f32);
    fn vulpes_gemm_tn(m: usize, n: usize, k: usize, a: *const f32, b: *const f32, c: *mut f32);
}

fn avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static CACHE: OnceLock<bool> = OnceLock::new();
        *CACHE.get_or_init(|| {
            is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// C[m,n] = A[m,k] * B[k,n], row-major, C is overwritten (not accumulated).
pub fn gemm_nn(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    assert!(a.len() >= m * k && b.len() >= k * n && c.len() >= m * n);
    #[cfg(all(target_arch = "x86_64", feature = "native-kernels"))]
    {
        if avx2() {
            unsafe { vulpes_gemm_nn(m, n, k, a.as_ptr(), b.as_ptr(), c.as_mut_ptr()) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx2() {
            unsafe { gemm_nn_avx2(m, n, k, a, b, c) };
            return;
        }
    }
    gemm_nn_scalar(m, n, k, a, b, c);
}

pub fn gemm_nn_scalar(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    for i in 0..m {
        let crow = &mut c[i * n..(i + 1) * n];
        crow.fill(0.0);
        for p in 0..k {
            let av = a[i * k + p];
            if av == 0.0 {
                continue;
            }
            let brow = &b[p * n..(p + 1) * n];
            for j in 0..n {
                crow[j] += av * brow[j];
            }
        }
    }
}

/// C[m,n] = A[m,k] * B[n,k]^T  (B is row-major [n,k]).
pub fn gemm_nt(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    assert!(a.len() >= m * k && b.len() >= n * k && c.len() >= m * n);
    #[cfg(all(target_arch = "x86_64", feature = "native-kernels"))]
    {
        if avx2() {
            unsafe { vulpes_gemm_nt(m, n, k, a.as_ptr(), b.as_ptr(), c.as_mut_ptr()) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx2() {
            unsafe { gemm_nt_avx2(m, n, k, a, b, c) };
            return;
        }
    }
    for i in 0..m {
        let arow = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let brow = &b[j * k..(j + 1) * k];
            let mut s = 0.0f32;
            for p in 0..k {
                s += arow[p] * brow[p];
            }
            c[i * n + j] = s;
        }
    }
}

/// C[m,n] = A[k,m]^T * B[k,n]  (A is row-major [k,m]).
pub fn gemm_tn(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    assert!(a.len() >= k * m && b.len() >= k * n && c.len() >= m * n);
    #[cfg(all(target_arch = "x86_64", feature = "native-kernels"))]
    {
        if avx2() {
            unsafe { vulpes_gemm_tn(m, n, k, a.as_ptr(), b.as_ptr(), c.as_mut_ptr()) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx2() {
            unsafe { gemm_tn_avx2(m, n, k, a, b, c) };
            return;
        }
    }
    c[..m * n].fill(0.0);
    for p in 0..k {
        let arow = &a[p * m..(p + 1) * m];
        let brow = &b[p * n..(p + 1) * n];
        for i in 0..m {
            let av = arow[i];
            if av == 0.0 {
                continue;
            }
            let crow = &mut c[i * n..(i + 1) * n];
            for j in 0..n {
                crow[j] += av * brow[j];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_nn_avx2(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    let cp = c.as_mut_ptr();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    for i in 0..m {
        let crow = cp.add(i * n);
        let mut j = 0;
        while j + 8 <= n {
            _mm256_storeu_ps(crow.add(j), _mm256_setzero_ps());
            j += 8;
        }
        while j < n {
            *crow.add(j) = 0.0;
            j += 1;
        }
        for p in 0..k {
            let av = _mm256_set1_ps(*ap.add(i * k + p));
            let brow = bp.add(p * n);
            let mut j = 0;
            while j + 8 <= n {
                let cv = _mm256_loadu_ps(crow.add(j));
                let bv = _mm256_loadu_ps(brow.add(j));
                _mm256_storeu_ps(crow.add(j), _mm256_fmadd_ps(av, bv, cv));
                j += 8;
            }
            let scalar = *ap.add(i * k + p);
            while j < n {
                *crow.add(j) += scalar * *brow.add(j);
                j += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_nt_avx2(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    for i in 0..m {
        let arow = ap.add(i * k);
        for j in 0..n {
            let brow = bp.add(j * k);
            let mut acc = _mm256_setzero_ps();
            let mut p = 0;
            while p + 8 <= k {
                let av = _mm256_loadu_ps(arow.add(p));
                let bv = _mm256_loadu_ps(brow.add(p));
                acc = _mm256_fmadd_ps(av, bv, acc);
                p += 8;
            }
            let mut tmp = [0.0f32; 8];
            _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
            let mut s: f32 = tmp.iter().sum();
            while p < k {
                s += *arow.add(p) * *brow.add(p);
                p += 1;
            }
            *c.get_unchecked_mut(i * n + j) = s;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_tn_avx2(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    let cp = c.as_mut_ptr();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    for i in 0..m * n {
        *cp.add(i) = 0.0;
    }
    for p in 0..k {
        let arow = ap.add(p * m);
        let brow = bp.add(p * n);
        for i in 0..m {
            let av = _mm256_set1_ps(*arow.add(i));
            let crow = cp.add(i * n);
            let mut j = 0;
            while j + 8 <= n {
                let cv = _mm256_loadu_ps(crow.add(j));
                let bv = _mm256_loadu_ps(brow.add(j));
                _mm256_storeu_ps(crow.add(j), _mm256_fmadd_ps(av, bv, cv));
                j += 8;
            }
            let scalar = *arow.add(i);
            while j < n {
                *crow.add(j) += scalar * *brow.add(j);
                j += 1;
            }
        }
    }
}
