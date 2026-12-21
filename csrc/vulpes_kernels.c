/* VULPES native kernels (C11). Compiled by crates/vulpes-core/build.rs when
 * the `native-kernels` feature is enabled.
 *
 * Contract (same as Rust fallbacks):
 *   a, b, c are row-major float32; c is OVERWRITTEN (C = A*B, not C += A*B).
 *   gemm_nn: c[m,n] = a[m,k] * b[k,n]
 *   gemm_nt: c[m,n] += a[m,k] * b[n,k]^T
 *   gemm_tn: c[m,n] += a[k,m]^T * b[k,n]
 * Callers must check AVX2+FMA before entering (vulpes-core does).
 */
#include <stddef.h>
#include <immintrin.h>

#ifdef __cplusplus
extern "C" {
#endif

/* asm/matmul_avx2.S */
extern void vulpes_gemm_nn_asm(size_t m, size_t n, size_t k,
                               const float *a, const float *b, float *c);

void vulpes_gemm_nn(size_t m, size_t n, size_t k,
                    const float *a, const float *b, float *c) {
    vulpes_gemm_nn_asm(m, n, k, a, b, c);
}

#if defined(__clang__) || defined(__GNUC__)
__attribute__((target("avx2,fma")))
#endif
static float vulpes_dot_avx2(const float *a, const float *b, size_t k) {
    __m256 acc = _mm256_setzero_ps();
    size_t p = 0;
    for (; p + 8 <= k; p += 8) {
        __m256 av = _mm256_loadu_ps(a + p);
        __m256 bv = _mm256_loadu_ps(b + p);
        acc = _mm256_fmadd_ps(av, bv, acc);
    }
    float tmp[8];
    _mm256_storeu_ps(tmp, acc);
    float s = 0.0f;
    for (int i = 0; i < 8; i++) s += tmp[i];
    for (; p < k; p++) s += a[p] * b[p];
    return s;
}

#if defined(__clang__) || defined(__GNUC__)
__attribute__((target("avx2,fma")))
#endif
void vulpes_gemm_nt(size_t m, size_t n, size_t k,
                    const float *a, const float *b, float *c) {
    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < n; j++) {
            c[i * n + j] = vulpes_dot_avx2(a + i * k, b + j * k, k);
        }
    }
}

#if defined(__clang__) || defined(__GNUC__)
__attribute__((target("avx2,fma")))
#endif
void vulpes_gemm_tn(size_t m, size_t n, size_t k,
                    const float *a, const float *b, float *c) {
    for (size_t i = 0; i < m * n; i++) c[i] = 0.0f;
    for (size_t p = 0; p < k; p++) {
        const float *arow = a + p * m;
        const float *brow = b + p * n;
        for (size_t i = 0; i < m; i++) {
            __m256 av = _mm256_set1_ps(arow[i]);
            float *crow = c + i * n;
            size_t j = 0;
            for (; j + 8 <= n; j += 8) {
                __m256 cv = _mm256_loadu_ps(crow + j);
                __m256 bv = _mm256_loadu_ps(brow + j);
                _mm256_storeu_ps(crow + j, _mm256_fmadd_ps(av, bv, cv));
            }
            float s = arow[i];
            for (; j < n; j++) crow[j] += s * brow[j];
        }
    }
}

#ifdef __cplusplus
}
#endif
