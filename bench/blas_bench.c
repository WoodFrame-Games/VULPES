// OpenBLAS sgemm microbenchmark for the same shapes as vulpes-core gemm kernels.
// Build: gcc -O3 -o blas_bench.exe blas_bench.c -L/ucrt64/lib -lopenblas
// Run with C:\msys64\ucrt64\bin on PATH (libopenblas.dll).
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>

#define CblasRowMajor 101
#define CblasNoTrans 111
#define CblasTrans 112

void cblas_sgemm(int Order, int TransA, int TransB, int M, int N, int K,
                 float alpha, const float *A, int lda, const float *B, int ldb,
                 float beta, float *C, int ldc);
void openblas_set_num_threads(int nthreads);
int openblas_get_num_threads(void);

static double now_s(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint32_t rng = 12345;
static float frand(void) {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return (float)(rng >> 8) / 16777216.0f - 0.5f;
}

static float *alloc_fill(size_t n) {
    float *p = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) p[i] = frand();
    return p;
}

int main(int argc, char **argv) {
    int threads = argc > 1 ? atoi(argv[1]) : 1;
    openblas_set_num_threads(threads);
    printf("openblas threads=%d (get=%d)\n", threads, openblas_get_num_threads());
    struct { const char *kind; int m, n, k, iters; } shapes[] = {
        {"nn", 384, 1152, 384, 20},
        {"nn", 384, 1024, 384, 20},
        {"nn", 384, 384, 1024, 20},
        {"nn", 384, 4096, 384, 10},
        {"nn", 384, 384, 384, 30},
        {"nt", 384, 384, 384, 30},
        {"nt", 384, 1152, 384, 20},
        {"tn", 384, 1152, 384, 20},
        {"tn", 384, 4096, 384, 10},
        {"tn", 1024, 384, 384, 20},
    };
    int ns = (int)(sizeof(shapes) / sizeof(shapes[0]));
    double total = 0.0;
    for (int s = 0; s < ns; s++) {
        int m = shapes[s].m, n = shapes[s].n, k = shapes[s].k, it = shapes[s].iters;
        float *a, *b, *c;
        int ta, tb, lda, ldb;
        if (shapes[s].kind[0] == 'n' && shapes[s].kind[1] == 'n') {
            a = alloc_fill((size_t)m * k); b = alloc_fill((size_t)k * n);
            ta = CblasNoTrans; tb = CblasNoTrans; lda = k; ldb = n;
        } else if (shapes[s].kind[1] == 't') {
            // nt: A[m,k] * B[n,k]^T
            a = alloc_fill((size_t)m * k); b = alloc_fill((size_t)n * k);
            ta = CblasNoTrans; tb = CblasTrans; lda = k; ldb = k;
        } else {
            // tn: A[k,m]^T * B[k,n]
            a = alloc_fill((size_t)k * m); b = alloc_fill((size_t)k * n);
            ta = CblasTrans; tb = CblasNoTrans; lda = m; ldb = n;
        }
        c = (float *)calloc((size_t)m * n, sizeof(float));
        cblas_sgemm(CblasRowMajor, ta, tb, m, n, k, 1.0f, a, lda, b, ldb, 0.0f, c, n);
        double t0 = now_s();
        for (int itt = 0; itt < it; itt++)
            cblas_sgemm(CblasRowMajor, ta, tb, m, n, k, 1.0f, a, lda, b, ldb, 0.0f, c, n);
        double dt = now_s() - t0;
        double gflops = 2.0 * m * n * k * it / dt / 1e9;
        total += gflops;
        printf("blas %-2s m=%-4d n=%-4d k=%-4d iters=%-4d %7.2f ms/it  %6.1f GFLOPS\n",
               shapes[s].kind, m, n, k, it, dt * 1000.0 / it, gflops);
        free(a); free(b); free(c);
    }
    printf("avg GFLOPS: %.1f\n", total / ns);
    return 0;
}
