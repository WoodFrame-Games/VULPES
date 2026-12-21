//! Tiled AVX2+FMA GEMM microkernels (x86_64), included from simd.rs.
//!
//! AVX2 has 16 ymm registers, so blocks are sized to avoid spills:
//!   nn / tn : 4 result rows x 16 columns = 8 accumulators + 2 B vectors + 1 A broadcast
//!   nt      : 4 rows of A x 2 rows of B = 8 accumulators + 4 A vectors + 2 B vectors
//! All three overwrite C (same contract as simd::gemm_*).
//! Rows/columns that do not fill a block fall back to narrower AVX2 or scalar loops.

use std::arch::x86_64::*;

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: *const f32, b: *const f32, k: usize) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mut p = 0usize;
    while p + 8 <= k {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(p)), _mm256_loadu_ps(b.add(p)), acc);
        p += 8;
    }
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    let mut s: f32 = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    while p < k {
        s += *a.add(p) * *b.add(p);
        p += 1;
    }
    s
}

#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256(v: __m256) -> f32 {
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), v);
    tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7]
}

/// C[m,n] = A[m,k] * B[k,n]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn gemm_nn_avx2(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let cp = c.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= m {
        let a0p = ap.add(i * k);
        let a1p = ap.add((i + 1) * k);
        let a2p = ap.add((i + 2) * k);
        let a3p = ap.add((i + 3) * k);
        let mut j = 0usize;
        while j + 16 <= n {
            let mut c00 = _mm256_setzero_ps();
            let mut c01 = _mm256_setzero_ps();
            let mut c10 = _mm256_setzero_ps();
            let mut c11 = _mm256_setzero_ps();
            let mut c20 = _mm256_setzero_ps();
            let mut c21 = _mm256_setzero_ps();
            let mut c30 = _mm256_setzero_ps();
            let mut c31 = _mm256_setzero_ps();
            let mut p = 0usize;
            while p < k {
                let brow = bp.add(p * n + j);
                let b0 = _mm256_loadu_ps(brow);
                let b1 = _mm256_loadu_ps(brow.add(8));
                let a0 = _mm256_set1_ps(*a0p.add(p));
                c00 = _mm256_fmadd_ps(a0, b0, c00);
                c01 = _mm256_fmadd_ps(a0, b1, c01);
                let a1 = _mm256_set1_ps(*a1p.add(p));
                c10 = _mm256_fmadd_ps(a1, b0, c10);
                c11 = _mm256_fmadd_ps(a1, b1, c11);
                let a2 = _mm256_set1_ps(*a2p.add(p));
                c20 = _mm256_fmadd_ps(a2, b0, c20);
                c21 = _mm256_fmadd_ps(a2, b1, c21);
                let a3 = _mm256_set1_ps(*a3p.add(p));
                c30 = _mm256_fmadd_ps(a3, b0, c30);
                c31 = _mm256_fmadd_ps(a3, b1, c31);
                p += 1;
            }
            let r0 = cp.add(i * n + j);
            _mm256_storeu_ps(r0, c00);
            _mm256_storeu_ps(r0.add(8), c01);
            let r1 = cp.add((i + 1) * n + j);
            _mm256_storeu_ps(r1, c10);
            _mm256_storeu_ps(r1.add(8), c11);
            let r2 = cp.add((i + 2) * n + j);
            _mm256_storeu_ps(r2, c20);
            _mm256_storeu_ps(r2.add(8), c21);
            let r3 = cp.add((i + 3) * n + j);
            _mm256_storeu_ps(r3, c30);
            _mm256_storeu_ps(r3.add(8), c31);
            j += 16;
        }
        // 4 rows x 8 columns
        while j + 8 <= n {
            let mut c0 = _mm256_setzero_ps();
            let mut c1 = _mm256_setzero_ps();
            let mut c2 = _mm256_setzero_ps();
            let mut c3 = _mm256_setzero_ps();
            let mut p = 0usize;
            while p < k {
                let b0 = _mm256_loadu_ps(bp.add(p * n + j));
                c0 = _mm256_fmadd_ps(_mm256_set1_ps(*a0p.add(p)), b0, c0);
                c1 = _mm256_fmadd_ps(_mm256_set1_ps(*a1p.add(p)), b0, c1);
                c2 = _mm256_fmadd_ps(_mm256_set1_ps(*a2p.add(p)), b0, c2);
                c3 = _mm256_fmadd_ps(_mm256_set1_ps(*a3p.add(p)), b0, c3);
                p += 1;
            }
            _mm256_storeu_ps(cp.add(i * n + j), c0);
            _mm256_storeu_ps(cp.add((i + 1) * n + j), c1);
            _mm256_storeu_ps(cp.add((i + 2) * n + j), c2);
            _mm256_storeu_ps(cp.add((i + 3) * n + j), c3);
            j += 8;
        }
        // scalar tail columns for these 4 rows
        while j < n {
            for r in 0..4 {
                let arow = ap.add((i + r) * k);
                let mut s = 0.0f32;
                let mut p = 0usize;
                while p < k {
                    s += *arow.add(p) * *bp.add(p * n + j);
                    p += 1;
                }
                *cp.add((i + r) * n + j) = s;
            }
            j += 1;
        }
        i += 4;
    }
    // remaining rows, one at a time
    while i < m {
        let arow = ap.add(i * k);
        let crow = cp.add(i * n);
        let mut j = 0usize;
        while j + 8 <= n {
            let mut acc = _mm256_setzero_ps();
            let mut p = 0usize;
            while p < k {
                acc = _mm256_fmadd_ps(
                    _mm256_set1_ps(*arow.add(p)),
                    _mm256_loadu_ps(bp.add(p * n + j)),
                    acc,
                );
                p += 1;
            }
            _mm256_storeu_ps(crow.add(j), acc);
            j += 8;
        }
        while j < n {
            let mut s = 0.0f32;
            let mut p = 0usize;
            while p < k {
                s += *arow.add(p) * *bp.add(p * n + j);
                p += 1;
            }
            *crow.add(j) = s;
            j += 1;
        }
        i += 1;
    }
}

/// C[m,n] = A[m,k] * B[n,k]^T
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn gemm_nt_avx2(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let cp = c.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= m {
        let a0 = ap.add(i * k);
        let a1 = ap.add((i + 1) * k);
        let a2 = ap.add((i + 2) * k);
        let a3 = ap.add((i + 3) * k);
        let mut j = 0usize;
        // 4 rows of A x 2 rows of B
        while j + 2 <= n {
            let b0 = bp.add(j * k);
            let b1 = bp.add((j + 1) * k);
            let mut s00 = _mm256_setzero_ps();
            let mut s01 = _mm256_setzero_ps();
            let mut s10 = _mm256_setzero_ps();
            let mut s11 = _mm256_setzero_ps();
            let mut s20 = _mm256_setzero_ps();
            let mut s21 = _mm256_setzero_ps();
            let mut s30 = _mm256_setzero_ps();
            let mut s31 = _mm256_setzero_ps();
            let mut p = 0usize;
            while p + 8 <= k {
                let va0 = _mm256_loadu_ps(a0.add(p));
                let va1 = _mm256_loadu_ps(a1.add(p));
                let va2 = _mm256_loadu_ps(a2.add(p));
                let va3 = _mm256_loadu_ps(a3.add(p));
                let vb0 = _mm256_loadu_ps(b0.add(p));
                let vb1 = _mm256_loadu_ps(b1.add(p));
                s00 = _mm256_fmadd_ps(va0, vb0, s00);
                s01 = _mm256_fmadd_ps(va0, vb1, s01);
                s10 = _mm256_fmadd_ps(va1, vb0, s10);
                s11 = _mm256_fmadd_ps(va1, vb1, s11);
                s20 = _mm256_fmadd_ps(va2, vb0, s20);
                s21 = _mm256_fmadd_ps(va2, vb1, s21);
                s30 = _mm256_fmadd_ps(va3, vb0, s30);
                s31 = _mm256_fmadd_ps(va3, vb1, s31);
                p += 8;
            }
            let mut r00 = hsum256(s00);
            let mut r01 = hsum256(s01);
            let mut r10 = hsum256(s10);
            let mut r11 = hsum256(s11);
            let mut r20 = hsum256(s20);
            let mut r21 = hsum256(s21);
            let mut r30 = hsum256(s30);
            let mut r31 = hsum256(s31);
            while p < k {
                let x0 = *a0.add(p);
                let x1 = *a1.add(p);
                let x2 = *a2.add(p);
                let x3 = *a3.add(p);
                let y0 = *b0.add(p);
                let y1 = *b1.add(p);
                r00 += x0 * y0;
                r01 += x0 * y1;
                r10 += x1 * y0;
                r11 += x1 * y1;
                r20 += x2 * y0;
                r21 += x2 * y1;
                r30 += x3 * y0;
                r31 += x3 * y1;
                p += 1;
            }
            *cp.add(i * n + j) = r00;
            *cp.add(i * n + j + 1) = r01;
            *cp.add((i + 1) * n + j) = r10;
            *cp.add((i + 1) * n + j + 1) = r11;
            *cp.add((i + 2) * n + j) = r20;
            *cp.add((i + 2) * n + j + 1) = r21;
            *cp.add((i + 3) * n + j) = r30;
            *cp.add((i + 3) * n + j + 1) = r31;
            j += 2;
        }
        // odd tail column
        while j < n {
            let bj = bp.add(j * k);
            *cp.add(i * n + j) = dot_avx2(a0, bj, k);
            *cp.add((i + 1) * n + j) = dot_avx2(a1, bj, k);
            *cp.add((i + 2) * n + j) = dot_avx2(a2, bj, k);
            *cp.add((i + 3) * n + j) = dot_avx2(a3, bj, k);
            j += 1;
        }
        i += 4;
    }
    while i < m {
        let ai = ap.add(i * k);
        let mut j = 0usize;
        while j < n {
            *cp.add(i * n + j) = dot_avx2(ai, bp.add(j * k), k);
            j += 1;
        }
        i += 1;
    }
}

/// Rows i0..i0+rows of C[m,n] = A[k,m]^T * B[k,n], written to c_chunk [rows, n].
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn gemm_tn_rows_avx2(
    i0: usize,
    rows: usize,
    m_full: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    c_chunk: &mut [f32],
) {
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let cp = c_chunk.as_mut_ptr();
    let mut r = 0usize;
    while r + 4 <= rows {
        let mut j = 0usize;
        while j + 16 <= n {
            let mut c00 = _mm256_setzero_ps();
            let mut c01 = _mm256_setzero_ps();
            let mut c10 = _mm256_setzero_ps();
            let mut c11 = _mm256_setzero_ps();
            let mut c20 = _mm256_setzero_ps();
            let mut c21 = _mm256_setzero_ps();
            let mut c30 = _mm256_setzero_ps();
            let mut c31 = _mm256_setzero_ps();
            let mut p = 0usize;
            while p < k {
                let brow = bp.add(p * n + j);
                let b0 = _mm256_loadu_ps(brow);
                let b1 = _mm256_loadu_ps(brow.add(8));
                let arow = ap.add(p * m_full + i0 + r);
                let a0 = _mm256_set1_ps(*arow);
                c00 = _mm256_fmadd_ps(a0, b0, c00);
                c01 = _mm256_fmadd_ps(a0, b1, c01);
                let a1 = _mm256_set1_ps(*arow.add(1));
                c10 = _mm256_fmadd_ps(a1, b0, c10);
                c11 = _mm256_fmadd_ps(a1, b1, c11);
                let a2 = _mm256_set1_ps(*arow.add(2));
                c20 = _mm256_fmadd_ps(a2, b0, c20);
                c21 = _mm256_fmadd_ps(a2, b1, c21);
                let a3 = _mm256_set1_ps(*arow.add(3));
                c30 = _mm256_fmadd_ps(a3, b0, c30);
                c31 = _mm256_fmadd_ps(a3, b1, c31);
                p += 1;
            }
            let dst0 = cp.add(r * n + j);
            _mm256_storeu_ps(dst0, c00);
            _mm256_storeu_ps(dst0.add(8), c01);
            let dst1 = cp.add((r + 1) * n + j);
            _mm256_storeu_ps(dst1, c10);
            _mm256_storeu_ps(dst1.add(8), c11);
            let dst2 = cp.add((r + 2) * n + j);
            _mm256_storeu_ps(dst2, c20);
            _mm256_storeu_ps(dst2.add(8), c21);
            let dst3 = cp.add((r + 3) * n + j);
            _mm256_storeu_ps(dst3, c30);
            _mm256_storeu_ps(dst3.add(8), c31);
            j += 16;
        }
        while j + 8 <= n {
            let mut c0 = _mm256_setzero_ps();
            let mut c1 = _mm256_setzero_ps();
            let mut c2 = _mm256_setzero_ps();
            let mut c3 = _mm256_setzero_ps();
            let mut p = 0usize;
            while p < k {
                let b0 = _mm256_loadu_ps(bp.add(p * n + j));
                let arow = ap.add(p * m_full + i0 + r);
                c0 = _mm256_fmadd_ps(_mm256_set1_ps(*arow), b0, c0);
                c1 = _mm256_fmadd_ps(_mm256_set1_ps(*arow.add(1)), b0, c1);
                c2 = _mm256_fmadd_ps(_mm256_set1_ps(*arow.add(2)), b0, c2);
                c3 = _mm256_fmadd_ps(_mm256_set1_ps(*arow.add(3)), b0, c3);
                p += 1;
            }
            _mm256_storeu_ps(cp.add(r * n + j), c0);
            _mm256_storeu_ps(cp.add((r + 1) * n + j), c1);
            _mm256_storeu_ps(cp.add((r + 2) * n + j), c2);
            _mm256_storeu_ps(cp.add((r + 3) * n + j), c3);
            j += 8;
        }
        while j < n {
            for rr in 0..4 {
                let mut s = 0.0f32;
                let mut p = 0usize;
                while p < k {
                    s += *ap.add(p * m_full + i0 + r + rr) * *bp.add(p * n + j);
                    p += 1;
                }
                *cp.add((r + rr) * n + j) = s;
            }
            j += 1;
        }
        r += 4;
    }
    while r < rows {
        let mut j = 0usize;
        while j + 8 <= n {
            let mut acc = _mm256_setzero_ps();
            let mut p = 0usize;
            while p < k {
                acc = _mm256_fmadd_ps(
                    _mm256_set1_ps(*ap.add(p * m_full + i0 + r)),
                    _mm256_loadu_ps(bp.add(p * n + j)),
                    acc,
                );
                p += 1;
            }
            _mm256_storeu_ps(cp.add(r * n + j), acc);
            j += 8;
        }
        while j < n {
            let mut s = 0.0f32;
            let mut p = 0usize;
            while p < k {
                s += *ap.add(p * m_full + i0 + r) * *bp.add(p * n + j);
                p += 1;
            }
            *cp.add(r * n + j) = s;
            j += 1;
        }
        r += 1;
    }
}
