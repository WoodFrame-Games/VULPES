//! CPU kernels. AVX2+FMA path on x86_64, scalar fallback everywhere else,
//! row-parallel across threads for large products (VULPES_THREADS overrides).
//! With the `native-kernels` feature, C (csrc/) and x86-64 asm (asm/) kernels
//! are used instead of the Rust intrinsics; both paths are covered by tests.

use std::sync::OnceLock;
use std::time::Instant;

#[cfg(target_arch = "x86_64")]
#[path = "simd_avx2.rs"]
mod avx2;

#[cfg(all(target_arch = "x86_64", feature = "native-kernels"))]
extern "C" {
    fn vulpes_gemm_nn(m: usize, n: usize, k: usize, a: *const f32, b: *const f32, c: *mut f32);
    fn vulpes_gemm_nt(m: usize, n: usize, k: usize, a: *const f32, b: *const f32, c: *mut f32);
    fn vulpes_gemm_tn(m: usize, n: usize, k: usize, a: *const f32, b: *const f32, c: *mut f32);
}

#[cfg(feature = "openblas")]
extern "C" {
    fn cblas_sgemm(
        order: i32,
        transa: i32,
        transb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
    fn openblas_set_num_threads(n: i32);
}

#[cfg(feature = "openblas")]
const CBLAS_ROW_MAJOR: i32 = 101;
#[cfg(feature = "openblas")]
const CBLAS_NO_TRANS: i32 = 111;
#[cfg(feature = "openblas")]
const CBLAS_TRANS: i32 = 112;

/// Sets the OpenBLAS thread count (no-op without the `openblas` feature).
/// Batch workers should call `set_gemm_threads(1)` so cores are not oversubscribed.
pub fn set_gemm_threads(n: usize) {
    #[cfg(feature = "openblas")]
    unsafe {
        openblas_set_num_threads(n.max(1) as i32);
    }
    #[cfg(not(feature = "openblas"))]
    let _ = n;
}

/// Profiling categories for `prof_scope` (diagnostics only).
pub const PROF_CATS: usize = 8;

thread_local! {
    /// Per-thread time/call counters by category (diagnostics; negligible cost per call).
    static PROF_NS: std::cell::Cell<[u64; PROF_CATS]> = const { std::cell::Cell::new([0; PROF_CATS]) };
    static PROF_CALLS: std::cell::Cell<[u64; PROF_CATS]> = const { std::cell::Cell::new([0; PROF_CATS]) };
    static PROF_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Times a scope into profiling category `cat` (outermost scope only; nested
/// scopes such as GEMMs inside attention are attributed to the outer scope).
pub struct ProfGuard {
    start: Instant,
    cat: usize,
    counted: bool,
}

impl ProfGuard {
    pub fn new(cat: usize) -> Self {
        let depth = PROF_DEPTH.with(|d| {
            let v = d.get();
            d.set(v + 1);
            v
        });
        ProfGuard { start: Instant::now(), cat, counted: depth == 0 && cat < PROF_CATS }
    }
}

impl Drop for ProfGuard {
    fn drop(&mut self) {
        PROF_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        if self.counted {
            let ns = self.start.elapsed().as_nanos() as u64;
            PROF_NS.with(|c| {
                let mut a = c.get();
                a[self.cat] = a[self.cat].wrapping_add(ns);
                c.set(a);
            });
            PROF_CALLS.with(|c| {
                let mut a = c.get();
                a[self.cat] += 1;
                c.set(a);
            });
        }
    }
}

/// Resets this thread's profiler counters and returns elapsed seconds per
/// category plus total scope calls.
pub fn prof_take() -> ([f64; PROF_CATS], u64) {
    let ns = PROF_NS.with(|c| c.replace([0; PROF_CATS]));
    let calls = PROF_CALLS.with(|c| c.replace([0; PROF_CATS]));
    let mut secs = [0.0f64; PROF_CATS];
    for i in 0..PROF_CATS {
        secs[i] = ns[i] as f64 / 1e9;
    }
    (secs, calls.iter().sum())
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
    let _prof = ProfGuard::new(0);
    assert!(a.len() >= m * k && b.len() >= k * n && c.len() >= m * n);
    #[cfg(feature = "openblas")]
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS,
            m as i32, n as i32, k as i32, 1.0,
            a.as_ptr(), k as i32, b.as_ptr(), n as i32,
            0.0, c.as_mut_ptr(), n as i32,
        );
    }
    #[cfg(not(feature = "openblas"))]
    {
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
    let _prof = ProfGuard::new(0);
    assert!(a.len() >= m * k && b.len() >= n * k && c.len() >= m * n);
    #[cfg(feature = "openblas")]
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_TRANS,
            m as i32, n as i32, k as i32, 1.0,
            a.as_ptr(), k as i32, b.as_ptr(), k as i32,
            0.0, c.as_mut_ptr(), n as i32,
        );
        return;
    }
    #[cfg(not(feature = "openblas"))]
    {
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
    let _prof = ProfGuard::new(0);
    assert!(a.len() >= k * m && b.len() >= k * n && c.len() >= m * n);
    #[cfg(feature = "openblas")]
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR, CBLAS_TRANS, CBLAS_NO_TRANS,
            m as i32, n as i32, k as i32, 1.0,
            a.as_ptr(), m as i32, b.as_ptr(), n as i32,
            0.0, c.as_mut_ptr(), n as i32,
        );
        return;
    }
    #[cfg(not(feature = "openblas"))]
    {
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
