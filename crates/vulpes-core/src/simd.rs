//! CPU kernels. AVX2+FMA path on x86_64, scalar fallback everywhere else,
//! row-parallel across threads for large products (VULPES_THREADS overrides).
//! With the `native-kernels` feature, C (csrc/) and x86-64 asm (asm/) kernels
//! are used instead of the Rust intrinsics; both paths are covered by tests.

use std::sync::OnceLock;

#[cfg(target_arch = "x86_64")]
#[path = "simd_avx2.rs"]
mod avx2;

#[cfg(all(target_arch = "x86_64", feature = "native-kernels"))]
extern "C" {
    fn vulpes_gemm_nn(m: usize, n: usize, k: usize, a: *const f32, b: *const f32, c: *mut f32);
    fn vulpes_gemm_nt(m: usize, n: usize, k: usize, a: *const f32, b: *const f32, c: *mut f32);
    fn vulpes_gemm_tn(m: usize, n: usize, k: usize, a: *const f32, b: *const f32, c: *mut f32);
}

/// Below this many multiply-adds a GEMM stays on one thread (dispatch cost not worth it).
const PAR_MIN_WORK: usize = 1 << 19;
/// Minimum multiply-adds per extra thread: small products use fewer threads.
const PAR_PER_THREAD: usize = 1 << 20;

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

fn num_threads() -> usize {
    crate::pool::pool().size()
}

fn threads_for(m: usize, n: usize, k: usize) -> usize {
    if crate::pool::nested_disabled() {
        return 1;
    }
    let nt = num_threads();
    if nt <= 1 || m < 2 {
        return 1;
    }
    let work = m.saturating_mul(n).saturating_mul(k);
    if work < PAR_MIN_WORK {
        return 1;
    }
    let by_work = (work / PAR_PER_THREAD).max(1);
    nt.min(by_work).min(m).max(1)
}

/// C[m,n] = A[m,k] * B[k,n], row-major, C is overwritten (not accumulated).
pub fn gemm_nn(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    assert!(a.len() >= m * k && b.len() >= k * n && c.len() >= m * n);
    let nt = threads_for(m, n, k);
    if nt > 1 {
        let rows_per = (m + nt - 1) / nt;
        let aptr = a.as_ptr() as usize;
        let cptr = c.as_mut_ptr() as usize;
        crate::pool::pool().run(nt, &|tid| {
            let r0 = tid * rows_per;
            if r0 >= m {
                return;
            }
            let rows = rows_per.min(m - r0);
            // Safety: each tid owns a disjoint row range of a and c.
            let ac = unsafe { std::slice::from_raw_parts((aptr as *const f32).add(r0 * k), rows * k) };
            let cc = unsafe { std::slice::from_raw_parts_mut((cptr as *mut f32).add(r0 * n), rows * n) };
            gemm_nn_block(rows, n, k, ac, b, cc);
        });
        return;
    }
    gemm_nn_block(m, n, k, a, b, c);
}

fn gemm_nn_block(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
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
            unsafe { avx2::gemm_nn_avx2(m, n, k, a, b, c) };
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
    let nt = threads_for(m, n, k);
    if nt > 1 {
        let rows_per = (m + nt - 1) / nt;
        let aptr = a.as_ptr() as usize;
        let cptr = c.as_mut_ptr() as usize;
        crate::pool::pool().run(nt, &|tid| {
            let r0 = tid * rows_per;
            if r0 >= m {
                return;
            }
            let rows = rows_per.min(m - r0);
            // Safety: each tid owns a disjoint row range of a and c.
            let ac = unsafe { std::slice::from_raw_parts((aptr as *const f32).add(r0 * k), rows * k) };
            let cc = unsafe { std::slice::from_raw_parts_mut((cptr as *mut f32).add(r0 * n), rows * n) };
            gemm_nt_block(rows, n, k, ac, b, cc);
        });
        return;
    }
    gemm_nt_block(m, n, k, a, b, c);
}

fn gemm_nt_block(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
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
            unsafe { avx2::gemm_nt_avx2(m, n, k, a, b, c) };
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
    let nt = threads_for(m, n, k);
    if nt > 1 {
        let rows_per = (m + nt - 1) / nt;
        let cptr = c.as_mut_ptr() as usize;
        crate::pool::pool().run(nt, &|tid| {
            let i0 = tid * rows_per;
            if i0 >= m {
                return;
            }
            let rows = rows_per.min(m - i0);
            // Safety: each tid owns a disjoint row range of c.
            let cc = unsafe { std::slice::from_raw_parts_mut((cptr as *mut f32).add(i0 * n), rows * n) };
            gemm_tn_rows_block(i0, rows, m, n, k, a, b, cc);
        });
        return;
    }
    gemm_tn_rows_block(0, m, m, n, k, a, b, c);
}

/// Computes rows i0..i0+rows of C[m,n] = A[k,m]^T * B[k,n].
fn gemm_tn_rows_block(i0: usize, rows: usize, m_full: usize, n: usize, k: usize, a: &[f32], b: &[f32], c_chunk: &mut [f32]) {
    #[cfg(all(target_arch = "x86_64", feature = "native-kernels"))]
    {
        if avx2() && i0 == 0 && rows == m_full {
            unsafe { vulpes_gemm_tn(rows, n, k, a.as_ptr(), b.as_ptr(), c_chunk.as_mut_ptr()) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx2() {
            unsafe { avx2::gemm_tn_rows_avx2(i0, rows, m_full, n, k, a, b, c_chunk) };
            return;
        }
    }
    c_chunk[..rows * n].fill(0.0);
    for p in 0..k {
        let arow = &a[p * m_full + i0..p * m_full + i0 + rows];
        let brow = &b[p * n..(p + 1) * n];
        for i in 0..rows {
            let av = arow[i];
            if av == 0.0 {
                continue;
            }
            let crow = &mut c_chunk[i * n..(i + 1) * n];
            for j in 0..n {
                crow[j] += av * brow[j];
            }
        }
    }
}
