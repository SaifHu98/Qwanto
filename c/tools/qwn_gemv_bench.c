/* qwn_gemv_bench.c — standalone GEMV throughput probe for the QWN kernels.
 *
 * Measures one-token (M=1) matrix-vector throughput for a synthetic weight
 * matrix in a chosen QWN dtype, so kernel efficiency can be judged without a
 * model file or NVMe traffic. It builds a QwnModel over an anonymous buffer
 * with exactly the descriptor layout the loader produces and calls the same
 * dispatch entry point (qwn_matmul_f32) the decoder uses.
 *
 * Reported per configuration: best/median/mean wall time over the measured
 * iterations, effective weight-stream bandwidth, GFLOP/s, reference-cycles
 * per 32-weight block (TSC-based, constant-rate clock, not core cycles), and
 * the numerical distance to a double-precision reference that reproduces the
 * engine's activation quantization.
 *
 * This is a developer diagnostic, not evidence for any product claim.
 */
#include "qwanto_kernels.h"
#include "qwanto_native.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define QWN_BENCH_HAS_TSC 1
#include <intrin.h>
#endif

static double wall_seconds(void) {
#if defined(_OPENMP)
    return omp_get_wtime();
#else
    return (double)clock() / (double)CLOCKS_PER_SEC;
#endif
}

static uint64_t ref_ticks(void) {
#if defined(QWN_BENCH_HAS_TSC)
    return __rdtsc();
#else
    return (uint64_t)(wall_seconds() * 1e9);
#endif
}

/* Constant-rate reference clock expressed in GHz (TSC, not core clock). */
static double ref_clock_ghz(void) {
    uint64_t t0 = ref_ticks();
    double w0 = wall_seconds();
    while (wall_seconds() - w0 < 0.020) { }
    uint64_t t1 = ref_ticks();
    double dt = wall_seconds() - w0;
    if (dt <= 0.0) return 0.0;
    return (double)(t1 - t0) / dt / 1e9;
}

static uint32_t g_rng = 0x12345678u;
static uint32_t next_rand(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}

static void fill_q4_0(uint8_t *dst, int rows, int cols) {
    size_t blocks = (size_t)((cols + 31) / 32);
    for (int r = 0; r < rows; r++) {
        for (size_t b = 0; b < blocks; b++) {
            uint8_t *blk = dst + ((size_t)r * blocks + b) * 18;
            uint16_t scale_bits = (uint16_t)0x2480; /* ~0.0352 */
            memcpy(blk, &scale_bits, 2);
            for (int i = 0; i < 16; i++) blk[2 + i] = (uint8_t)(next_rand() & 0xff);
        }
    }
}

static void fill_q8_0(uint8_t *dst, int rows, int cols) {
    size_t blocks = (size_t)((cols + 31) / 32);
    for (int r = 0; r < rows; r++) {
        for (size_t b = 0; b < blocks; b++) {
            uint8_t *blk = dst + ((size_t)r * blocks + b) * 34;
            uint16_t scale_bits = (uint16_t)0x2c00; /* ~0.0625 */
            memcpy(blk, &scale_bits, 2);
            for (int i = 0; i < 32; i++) {
                /* Clamped to +/-127 like the converter's Q8_0 writer. */
                blk[2 + i] = (uint8_t)((int)(next_rand() % 255) - 127);
            }
        }
    }
}

static void fill_hyper_vsq2(uint8_t *dst, int rows, int cols) {
    size_t blocks = (size_t)((cols + 255) / 256);
    for (int r = 0; r < rows; r++) {
        for (size_t b = 0; b < blocks; b++) {
            uint8_t *blk = dst + ((size_t)r * blocks + b) * 74;
            uint16_t d = (uint16_t)0x2c00, m = (uint16_t)0x0000;
            memcpy(blk, &d, 2);
            memcpy(blk + 2, &m, 2);
            for (int i = 4; i < 10; i++) blk[i] = (uint8_t)(next_rand() & 0x77);
            for (int i = 10; i < 74; i++) blk[i] = (uint8_t)(next_rand() & 0xff);
        }
    }
}

static float half_to_f32_ref(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) & 1;
    uint32_t exp = (uint32_t)(h >> 10) & 0x1f;
    uint32_t mant = (uint32_t)h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign << 31;
        else {
            int e = -14;
            while ((mant & 0x400) == 0) { mant <<= 1; e--; }
            mant &= 0x3ff;
            bits = (sign << 31) | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = (sign << 31) | 0x7f800000u;
    } else {
        bits = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

/* Double-precision reference for a single output row.
 *
 * Q4_0 kernels consume Q8-quantized activations, so the reference uses those
 * levels. The Q8_0 kernel keeps fp32 activations, so its reference uses the
 * raw floats and only the per-block fp16 weight scale. */
static double reference_row(const uint8_t *row, const int8_t *q8, double xscale,
                            const float *x, int K, uint32_t dtype) {
    size_t block_bytes = (dtype == QWN_DT_Q8_0) ? 34u : 18u;
    double acc = 0.0;
    for (int k = 0; k < K; k++) {
        const uint8_t *blk = row + (size_t)(k / 32) * block_bytes;
        double d = (double)half_to_f32_ref(*(const uint16_t *)blk);
        double w;
        if (dtype == QWN_DT_Q8_0) {
            w = (double)((const int8_t *)(blk + 2))[k % 32] * d;
        } else {
            uint8_t packed = blk[2 + (k % 32) / 2];
            int q = ((k & 1) ? (packed >> 4) : (packed & 15)) - 8;
            w = (double)q * d;
        }
        if (dtype == QWN_DT_Q8_0) acc += (double)x[k] * w;
        else acc += (double)q8[k] * xscale * w;
    }
    return acc;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

int main(int argc, char **argv) {
    const char *dtype_name = argc > 1 ? argv[1] : "q4_0";
    int K = argc > 2 ? atoi(argv[2]) : 1536;
    int N = argc > 3 ? atoi(argv[3]) : 8960;
    int iters = argc > 4 ? atoi(argv[4]) : 40;
    if (K < 32 || N < 1 || iters < 1) {
        fprintf(stderr, "usage: qwn_gemv_bench <q4_0|q8_0|hyper_vsq2> [K] [N] [iters]\n");
        return 2;
    }

    uint32_t dtype;
    size_t block_elems, block_bytes;
    if (strcmp(dtype_name, "q8_0") == 0) {
        dtype = QWN_DT_Q8_0; block_elems = 32; block_bytes = 34;
    } else if (strcmp(dtype_name, "hyper_vsq2") == 0) {
        dtype = QWN_DT_HYPER_VSQ2; block_elems = 256; block_bytes = 74;
    } else {
        dtype = QWN_DT_Q4_0; block_elems = 32; block_bytes = 18;
    }
    size_t blocks = ((size_t)K + block_elems - 1) / block_elems;
    size_t row_bytes = blocks * block_bytes;
    size_t weight_bytes = row_bytes * (size_t)N;

    uint8_t *weights = (uint8_t *)malloc(weight_bytes);
    float *x = (float *)malloc((size_t)K * sizeof(float));
    float *y = (float *)malloc((size_t)N * sizeof(float));
    int8_t *q8 = (int8_t *)malloc((size_t)K);
    double *samples = (double *)malloc((size_t)iters * sizeof(double));
    if (!weights || !x || !y || !q8 || !samples) {
        fprintf(stderr, "allocation failed\n");
        return 1;
    }

    if (dtype == QWN_DT_Q8_0) fill_q8_0(weights, N, K);
    else if (dtype == QWN_DT_HYPER_VSQ2) fill_hyper_vsq2(weights, N, K);
    else fill_q4_0(weights, N, K);
    for (int i = 0; i < K; i++) x[i] = (float)((int)(next_rand() % 2001) - 1000) / 1000.0f;

    QwnModel model;
    memset(&model, 0, sizeof(model));
    model.base = weights;
    model.file_size = weight_bytes;

    QwnTensorDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.dtype = dtype;
    desc.n_dims = 2;
    desc.shape[0] = (uint64_t)K;
    desc.shape[1] = (uint64_t)N;
    desc.numel = (uint64_t)K * (uint64_t)N;
    desc.byte_offset = 0;
    desc.byte_size = weight_bytes;
    desc.block_q = (uint32_t)block_elems;

    QwnScratch scratch;
    if (qwn_scratch_init(&scratch, 1, K > N ? K : N) != 0) {
        fprintf(stderr, "scratch init failed\n");
        return 1;
    }

    for (int i = 0; i < 3; i++)
        if (qwn_matmul_f32(&model, &desc, x, 1, K, N, &scratch, y) != 0) {
            fprintf(stderr, "dispatch rejected the synthetic descriptor\n");
            return 1;
        }

    /* Numerical distance to the double reference, using the same activation
     * quantisation levels the engine feeds the kernel. */
    float amax = 0.0f;
    for (int k = 0; k < K; k++) {
        float a = fabsf(x[k]);
        if (a > amax) amax = a;
    }
    float xscale = amax > 0.0f ? amax / 127.0f : 1.0f;
    float inv = 1.0f / xscale;
    for (int k = 0; k < K; k++) {
        float v = x[k] * inv;
        if (v > 127.0f) v = 127.0f;
        if (v < -127.0f) v = -127.0f;
        q8[k] = (int8_t)lrintf(v);
    }
    double worst_abs = 0.0, worst_rel = 0.0;
    if (dtype == QWN_DT_Q4_0 || dtype == QWN_DT_Q8_0) {
        for (int r = 0; r < N; r++) {
            double ref = reference_row(weights + (size_t)r * row_bytes, q8,
                                       (double)xscale, x, K, dtype);
            double got = (double)y[r];
            double abs_err = fabs(got - ref);
            double rel_err = abs_err / (fabs(ref) + 1e-30);
            if (abs_err > worst_abs) worst_abs = abs_err;
            if (rel_err > worst_rel) worst_rel = rel_err;
        }
    }

    for (int i = 0; i < iters; i++) {
        uint64_t t0 = ref_ticks();
        double w0 = wall_seconds();
        if (qwn_matmul_f32(&model, &desc, x, 1, K, N, &scratch, y) != 0) return 1;
        double dt = wall_seconds() - w0;
        (void)t0;
        samples[i] = dt;
    }
    qsort(samples, (size_t)iters, sizeof(double), cmp_double);
    double best = samples[0];
    double worst = samples[iters - 1];
    double median = samples[iters / 2];
    double mean = 0.0;
    for (int i = 0; i < iters; i++) mean += samples[i];
    mean /= (double)iters;

    double ghz = ref_clock_ghz();
    const char *kernel = qwn_cpu_kernel_name();
    int threads = 1;
#if defined(_OPENMP)
    threads = omp_get_max_threads();
#endif
    double cycles_per_block = ghz > 0.0 ? median * 1e9 * ghz / (double)blocks : 0.0;

    printf("gemv dtype=%s kernel=%s threads=%d K=%d N=%d bytes=%.2f MiB\n",
           qwn_dtype_name(dtype), kernel ? kernel : "unknown", threads, K, N,
           (double)weight_bytes / (1024.0 * 1024.0));
    printf("gemv ms best=%.3f median=%.3f mean=%.3f worst=%.3f\n",
           best * 1000.0, median * 1000.0, mean * 1000.0, worst * 1000.0);
    printf("gemv gbs best=%.2f median=%.2f mean=%.2f\n",
           (double)weight_bytes / best / 1e9,
           (double)weight_bytes / median / 1e9,
           (double)weight_bytes / mean / 1e9);
    printf("gemv gflops median=%.2f ref_ghz=%.3f ref_cycles_per_32w=%.1f\n",
           2.0 * (double)K * (double)N / median / 1e9, ghz, cycles_per_block);
    printf("gemv numerical max_abs=%.3e max_rel=%.3e\n", worst_abs, worst_rel);

    qwn_scratch_destroy(&scratch);
    free(weights);
    free(x);
    free(y);
    free(q8);
    free(samples);
    return 0;
}
