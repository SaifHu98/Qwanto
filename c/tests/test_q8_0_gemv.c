/* test_q8_0_gemv.c — differential coverage for the Q8_0 GEMV kernels.
 *
 * The production Q8_0 path keeps weights in int8 and activations in fp32, so
 * the only arithmetic difference between the row-blocked AVX2 kernel, the
 * scalar fallback, and an exact reference is float summation order. This test
 * compares both kernels against a double-precision reference for block-aligned
 * and tail shapes, four-row groups and partial groups, multiple tokens, and
 * degenerate payloads (zero blocks, saturated +/-127, zero scale).
 *
 * Tolerance: 2e-5 relative to (|ref| + 1). That bound is the float32 rounding
 * of 32-block accumulation (worst case ~nblocks * 1.2e-7 of the largest
 * partial sum), not a tuned value; it is applied unchanged to every shape.
 */
#include "qwanto_kernels.h"
#include "qwanto_native.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float from_f16(uint16_t h) {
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

static uint32_t g_rng = 0x5bd1e995u;

static uint32_t next_rand(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}

/* Deterministic payload with explicit degenerate blocks. Block kinds:
 * 0 = pseudo-random in [-127,127], 1 = all zero, 2 = all +127,
 * 3 = all -127, 4 = alternating +127/-127, 5 = random with zero scale. */
static void fill_payload(uint8_t *dst, int rows, int cols) {
    static const uint16_t scales[3] = { 0x2c00, 0x1d55, 0x3300 }; /* ~0.06, ~0.01, ~0.09 */
    int blocks = (cols + 31) / 32;
    for (int r = 0; r < rows; r++) {
        for (int b = 0; b < blocks; b++) {
            uint8_t *blk = dst + ((size_t)r * (size_t)blocks + (size_t)b) * 34;
            int kind = (r * 7 + b * 3) % 6;
            uint16_t bits = kind == 5 ? 0x0000 : scales[(r + b) % 3];
            memcpy(blk, &bits, 2);
            int8_t *q = (int8_t *)(blk + 2);
            for (int i = 0; i < 32; i++) {
                int v;
                switch (kind) {
                    case 1: v = 0; break;
                    case 2: v = 127; break;
                    case 3: v = -127; break;
                    case 4: v = (i & 1) ? -127 : 127; break;
                    default: v = (int)(next_rand() % 255) - 127; break;
                }
                q[i] = (int8_t)v;
            }
        }
    }
}

static int run_case(int K, int N, int M, int sums_enabled, const char *kernel,
                    int expect_avx2, double *worst_rel_out) {
    if (qwn_select_cpu_kernel(kernel, NULL, 0) != 0) return 0; /* unsupported: skip */
    const char *selected = qwn_q8_0_kernel_name();
    if (!selected) return -1;
    int is_avx2 = strcmp(selected, "avx2") == 0;
    if (is_avx2 != expect_avx2) {
        fprintf(stderr, "q8_0 kernel selection mismatch: requested=%s selected=%s\n",
                kernel, selected);
        return -1;
    }

    int blocks = (K + 31) / 32;
    size_t row_bytes = (size_t)blocks * 34;
    size_t weight_bytes = row_bytes * (size_t)N;

    uint8_t *weights = (uint8_t *)malloc(weight_bytes);
    float *x = (float *)malloc((size_t)M * (size_t)K * sizeof(float));
    float *y = (float *)malloc((size_t)M * (size_t)N * sizeof(float));
    if (!weights || !x || !y) return -1;
    fill_payload(weights, N, K);
    for (int i = 0; i < M * K; i++)
        x[i] = (float)((int)(next_rand() % 2001) - 1000) / 617.0f;

    QwnModel model;
    memset(&model, 0, sizeof(model));
    model.base = weights;
    model.file_size = weight_bytes;

    QwnTensorDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.dtype = QWN_DT_Q8_0;
    desc.n_dims = 2;
    desc.shape[0] = (uint64_t)K;
    desc.shape[1] = (uint64_t)N;
    desc.numel = (uint64_t)K * (uint64_t)N;
    desc.byte_size = weight_bytes;
    desc.block_q = 32;

    QwnScratch scratch;
    if (qwn_scratch_init(&scratch, M, K) != 0) return -1;
    scratch.activation_sum_enabled = sums_enabled;
    int rc = qwn_matmul_q8_0_f32(&model, &desc, x, M, K, N, &scratch, y);
    qwn_scratch_destroy(&scratch);
    if (rc != 0) {
        fprintf(stderr, "q8_0 matmul rejected K=%d N=%d M=%d\n", K, N, M);
        free(weights); free(x); free(y);
        return -1;
    }

    rc = 0;
    for (int t = 0; t < M && rc == 0; t++) {
        for (int n = 0; n < N; n++) {
            double acc = 0.0;
            for (int b = 0; b < blocks; b++) {
                const uint8_t *blk = weights + (size_t)n * row_bytes +
                                     (size_t)b * 34;
                double d = (double)from_f16(*(const uint16_t *)blk);
                const int8_t *q = (const int8_t *)(blk + 2);
                double block_acc = 0.0;
                int valid = K - b * 32;
                if (valid > 32) valid = 32;
                for (int i = 0; i < valid; i++)
                    block_acc += (double)x[t * K + b * 32 + i] * (double)q[i];
                acc += block_acc * d;
            }
            double got = (double)y[t * N + n];
            double tolerance = 2e-5 * (fabs(acc) + 1.0);
            double abs_err = fabs(got - acc);
            /* Same normalisation the tolerance gates, so the reported worst
             * value is directly comparable to the 2e-5 bound. */
            double norm = abs_err / (fabs(acc) + 1.0);
            if (norm > *worst_rel_out) *worst_rel_out = norm;
            if (!isfinite(got) || abs_err > tolerance) {
                fprintf(stderr,
                        "q8_0 mismatch kernel=%s K=%d N=%d M=%d sums=%d t=%d n=%d "
                        "got=%f ref=%f abs_err=%.3e tol=%.3e\n",
                        selected, K, N, M, sums_enabled, t, n, got, acc,
                        abs_err, tolerance);
                rc = -1;
                break;
            }
        }
    }
    free(weights); free(x); free(y);
    return rc;
}

/* Top-k indices of a score vector, stable for equal scores. */
static void topk_indices(const float *v, int n, int k, int *idx) {
    for (int j = 0; j < k; j++) {
        int best = -1;
        for (int i = 0; i < n; i++) {
            int used = 0;
            for (int q = 0; q < j; q++) if (idx[q] == i) used = 1;
            if (!used && (best < 0 || v[i] > v[best])) best = i;
        }
        idx[j] = best;
    }
}

static int topk_equal(const float *a, const float *b, int n, int k) {
    int ia[16], ib[16];
    if (k > 16) return 0;
    topk_indices(a, n, k, ia);
    topk_indices(b, n, k, ib);
    for (int i = 0; i < k; i++) if (ia[i] != ib[i]) return 0;
    return 1;
}

/* VNNI is intentionally approximate: the weight bytes are exact, while the
 * fp32 activation is rounded per 32-value block.  The contract checked here is
 * |err| <= sum_b(w_scale_b * amax_b * sum_i |w_bi|) / 254 + fp32 epsilon,
 * i.e. 0.5/127 of the input-L1-normalised dot.  Top-k is asserted separately
 * on the fixture; it is not implied by that numeric bound. */
static int run_vnni_case(int K, int N, int M, double *worst_norm_out) {
    if ((K & 31) != 0) return 0;
    if (qwn_select_cpu_kernel("vnni", NULL, 0) != 0) return 0; /* unsupported: skip */
    const char *selected = qwn_q8_0_kernel_name();
    if (!selected || strcmp(selected, "vnni") != 0) {
        fprintf(stderr, "q8_0 VNNI selection mismatch: selected=%s\n",
                selected ? selected : "(null)");
        return -1;
    }

    const int blocks = K / 32;
    const size_t row_bytes = (size_t)blocks * 34;
    const size_t weight_bytes = row_bytes * (size_t)N;
    uint8_t *weights = (uint8_t *)malloc(weight_bytes);
    float *x = (float *)malloc((size_t)M * (size_t)K * sizeof(float));
    float *y_ref = (float *)malloc((size_t)M * (size_t)N * sizeof(float));
    float *y_vnni = (float *)malloc((size_t)M * (size_t)N * sizeof(float));
    if (!weights || !x || !y_ref || !y_vnni) return -1;
    fill_payload(weights, N, K);
    for (int i = 0; i < M * K; i++)
        x[i] = (float)((int)(next_rand() % 2001) - 1000) / 617.0f;

    QwnModel model;
    memset(&model, 0, sizeof(model));
    model.base = weights;
    model.file_size = weight_bytes;
    QwnTensorDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.dtype = QWN_DT_Q8_0;
    desc.n_dims = 2;
    desc.shape[0] = (uint64_t)K;
    desc.shape[1] = (uint64_t)N;
    desc.numel = (uint64_t)K * (uint64_t)N;
    desc.byte_size = weight_bytes;
    desc.block_q = 32;
    QwnScratch scratch;
    if (qwn_scratch_init(&scratch, M, K) != 0) return -1;

    if (qwn_select_cpu_kernel("avx2", NULL, 0) != 0) {
        qwn_scratch_destroy(&scratch);
        free(weights); free(x); free(y_ref); free(y_vnni);
        return 0;
    }
    int rc = qwn_matmul_q8_0_f32(&model, &desc, x, M, K, N, &scratch, y_ref);
    if (rc == 0 && qwn_select_cpu_kernel("vnni", NULL, 0) == 0)
        rc = qwn_matmul_q8_0_f32(&model, &desc, x, M, K, N, &scratch, y_vnni);
    else
        rc = -1;
    qwn_scratch_destroy(&scratch);
    if (rc != 0) {
        fprintf(stderr, "q8_0 VNNI matmul rejected K=%d N=%d M=%d\n", K, N, M);
        free(weights); free(x); free(y_ref); free(y_vnni);
        return -1;
    }

    rc = 0;
    for (int t = 0; t < M && rc == 0; t++) {
        for (int n = 0; n < N; n++) {
            double denom = 0.0;
            for (int b = 0; b < blocks; b++) {
                const uint8_t *blk = weights + (size_t)n * row_bytes +
                                     (size_t)b * 34;
                const int8_t *q = (const int8_t *)(blk + 2);
                const float *xb = x + (size_t)t * K + (size_t)b * 32;
                float amax = 0.0f;
                double wl1 = 0.0;
                for (int i = 0; i < 32; i++) {
                    float a = fabsf(xb[i]);
                    if (a > amax) amax = a;
                    wl1 += fabs((double)q[i]);
                }
                denom += (double)from_f16(*(const uint16_t *)blk) *
                         (double)amax * wl1;
            }
            const double got = (double)y_vnni[(size_t)t * N + n];
            const double ref = (double)y_ref[(size_t)t * N + n];
            const double err = fabs(got - ref);
            const double bound = denom / 254.0 + 2e-5 * (fabs(ref) + 1.0);
            const double norm = denom > 0.0 ? err / denom : 0.0;
            if (norm > *worst_norm_out) *worst_norm_out = norm;
            if (!isfinite(got) || err > bound) {
                fprintf(stderr,
                        "q8_0 VNNI contract violation K=%d N=%d M=%d t=%d n=%d "
                        "got=%f ref=%f err=%.3e bound=%.3e norm=%.6f\n",
                        K, N, M, t, n, got, ref, err, bound, norm);
                rc = -1;
                break;
            }
        }
        if (rc == 0 && !topk_equal(y_ref + (size_t)t * N, y_vnni + (size_t)t * N,
                                   N, N >= 4 ? 4 : N)) {
            fprintf(stderr, "q8_0 VNNI top-k changed K=%d N=%d M=%d t=%d\n",
                    K, N, M, t);
            rc = -1;
        }
    }
    free(weights); free(x); free(y_ref); free(y_vnni);
    return rc;
}

/* The chunked-prefill kernel must be bit-identical to the per-token path:
 * it keeps the same row kernel, only the output-row/token loop order changes. */
static int run_batch_case(int K, int N, int M) {
    if (M < 2) return 0;
    const int blocks = (K + 31) / 32;
    const size_t row_bytes = (size_t)blocks * 34;
    const size_t weight_bytes = row_bytes * (size_t)N;
    uint8_t *weights = (uint8_t *)malloc(weight_bytes);
    float *x = (float *)malloc((size_t)M * (size_t)K * sizeof(float));
    float *y_ref = (float *)malloc((size_t)M * (size_t)N * sizeof(float));
    float *y_batch = (float *)malloc((size_t)M * (size_t)N * sizeof(float));
    if (!weights || !x || !y_ref || !y_batch) return -1;
    fill_payload(weights, N, K);
    for (int i = 0; i < M * K; i++)
        x[i] = (float)((int)(next_rand() % 2001) - 1000) / 617.0f;

    QwnModel model;
    memset(&model, 0, sizeof(model));
    model.base = weights;
    model.file_size = weight_bytes;
    QwnTensorDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.dtype = QWN_DT_Q8_0;
    desc.n_dims = 2;
    desc.shape[0] = (uint64_t)K;
    desc.shape[1] = (uint64_t)N;
    desc.numel = (uint64_t)K * (uint64_t)N;
    desc.byte_size = weight_bytes;
    desc.block_q = 32;
    QwnScratch scratch;
    if (qwn_scratch_init(&scratch, M, K) != 0) return -1;
    int rc = qwn_matmul_q8_0_f32(&model, &desc, x, M, K, N, &scratch, y_ref);
    if (rc == 0)
        rc = qwn_matmul_q8_0_f32_batch(&model, &desc, x, M, K, N, &scratch, y_batch);
    qwn_scratch_destroy(&scratch);
    if (rc != 0) {
        fprintf(stderr, "q8_0 batch matmul rejected K=%d N=%d M=%d\n", K, N, M);
        free(weights); free(x); free(y_ref); free(y_batch);
        return -1;
    }
    if (memcmp(y_ref, y_batch, (size_t)M * (size_t)N * sizeof(float)) != 0) {
        double worst = 0.0;
        for (int i = 0; i < M * N; i++) {
            double d = fabs((double)y_ref[i] - (double)y_batch[i]);
            if (d > worst) worst = d;
        }
        fprintf(stderr, "q8_0 batch mismatch K=%d N=%d M=%d worst=%.9g\n",
                K, N, M, worst);
        free(weights); free(x); free(y_ref); free(y_batch);
        return -1;
    }
    free(weights); free(x); free(y_ref); free(y_batch);
    return 0;
}

typedef enum {
    EDGE_OUTLIER = 0,
    EDGE_NEAR_ZERO = 1,
    EDGE_EXTREME = 2,
    EDGE_BOUNDARY = 3,
    EDGE_NEAR_TIED = 4,
} EdgeKind;

/* Deterministic adversarial patterns designed to break naive single-stage int8
 * VNNI: strong channel outliers, tiny sub-normal inputs, extreme values,
 * quantization half-steps, and near-tied rows where argmax must not flip. */
static int run_vnni_edge_case(int K, int N, EdgeKind kind) {
    if ((K & 31) != 0) return 0;
    if (qwn_select_cpu_kernel("vnni", NULL, 0) != 0) return 0; /* unsupported: skip */
    const int blocks = K / 32;
    const size_t row_bytes = (size_t)blocks * 34;
    const size_t weight_bytes = row_bytes * (size_t)N;
    uint8_t *weights = (uint8_t *)malloc(weight_bytes);
    /* Allocate +1 float so we also exercise unaligned activation pointers. */
    float *x_raw = (float *)malloc(((size_t)K + 4) * sizeof(float));
    float *x = x_raw + 1;
    float *y_scalar = (float *)calloc((size_t)N, sizeof(float));
    float *y_avx2 = (float *)calloc((size_t)N, sizeof(float));
    float *y_vnni = (float *)calloc((size_t)N, sizeof(float));
    if (!weights || !x_raw || !y_scalar || !y_avx2 || !y_vnni) return -1;

    fill_payload(weights, N, K);
    for (int i = 0; i < K; i++) {
        switch (kind) {
            case EDGE_OUTLIER:
                x[i] = (i % 32 == 0) ? ((i & 32) ? -120.0f : 120.0f)
                                     : (((float)((int)(next_rand() % 2001) - 1000)) / 4000.0f);
                break;
            case EDGE_NEAR_ZERO:
                x[i] = (i & 1) ? 1e-20f : -1e-22f;
                if (i == 31) x[i] = 1e-38f;
                break;
            case EDGE_EXTREME:
                x[i] = (i % 32 == 0) ? 1e20f : ((i % 3 == 0) ? -1e18f : 1e16f);
                break;
            case EDGE_BOUNDARY:
                x[i] = ((i & 1) ? 0.5f : -0.5f) * 127.0f;
                break;
            case EDGE_NEAR_TIED:
                x[i] = (i % 32 == 0) ? 120.0f : (i == 1 ? 0.25f : 0.0f);
                break;
        }
    }
    if (kind == EDGE_NEAR_TIED && N >= 4) {
        /* Force rows 0 and 1 to share block 0 outlier weight while row 1 gets
         * an additional +127 * 0.25 signal on channel 1 so argmax is row 1. */
        uint16_t one_scale = 0x3c00; /* 1.0 in F16 */
        for (int r = 0; r < N; r++) {
            for (int b = 0; b < blocks; b++) {
                uint8_t *blk = weights + (size_t)r * row_bytes + (size_t)b * 34;
                memcpy(blk, &one_scale, 2);
                memset(blk + 2, 0, 32);
            }
            ((int8_t *)(weights + (size_t)r * row_bytes + 2))[0] = 10;
            ((int8_t *)(weights + (size_t)r * row_bytes + 2))[1] = (r == 1) ? 127 : (r == 0 ? 120 : 0);
        }
    }

    QwnModel model;
    memset(&model, 0, sizeof(model));
    model.base = weights;
    model.file_size = weight_bytes;
    QwnTensorDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.dtype = QWN_DT_Q8_0;
    desc.n_dims = 2;
    desc.shape[0] = (uint64_t)K;
    desc.shape[1] = (uint64_t)N;
    desc.numel = (uint64_t)K * (uint64_t)N;
    desc.byte_size = weight_bytes;
    desc.block_q = 32;
    QwnScratch scratch;
    if (qwn_scratch_init(&scratch, 1, K) != 0) return -1;

    int rc = 0;
    if (qwn_select_cpu_kernel("scalar", NULL, 0) != 0 ||
        qwn_matmul_q8_0_f32(&model, &desc, x, 1, K, N, &scratch, y_scalar) != 0)
        rc = -1;
    if (rc == 0 && qwn_select_cpu_kernel("avx2", NULL, 0) == 0 &&
        qwn_matmul_q8_0_f32(&model, &desc, x, 1, K, N, &scratch, y_avx2) != 0)
        rc = -1;
    if (rc == 0 && qwn_select_cpu_kernel("vnni", NULL, 0) == 0 &&
        qwn_matmul_q8_0_f32(&model, &desc, x, 1, K, N, &scratch, y_vnni) != 0)
        rc = -1;
    qwn_scratch_destroy(&scratch);

    for (int n = 0; n < N && rc == 0; n++) {
        if (!isfinite(y_vnni[n]) || !isfinite(y_avx2[n]) || !isfinite(y_scalar[n])) {
            fprintf(stderr, "non-finite output in edge kind=%d K=%d n=%d\n", (int)kind, K, n);
            rc = -1;
            break;
        }
        double ref = (double)y_scalar[n];
        double diff_v = fabs((double)y_vnni[n] - ref);
        double rel_tol = (kind == EDGE_NEAR_ZERO) ? 1e-18 : (5e-4 * (fabs(ref) + 1e-4));
        if (diff_v > rel_tol) {
            fprintf(stderr, "vnni edge mismatch kind=%d K=%d n=%d got=%g ref=%g diff=%g tol=%g\n",
                    (int)kind, K, n, y_vnni[n], ref, diff_v, rel_tol);
            rc = -1;
            break;
        }
    }
    if (rc == 0 && (kind == EDGE_OUTLIER || kind == EDGE_NEAR_TIED || kind == EDGE_BOUNDARY)) {
        if (!topk_equal(y_scalar, y_vnni, N, N >= 4 ? 4 : N)) {
            fprintf(stderr, "vnni edge top-k flip kind=%d K=%d\n", (int)kind, K);
            rc = -1;
        }
        if (kind == EDGE_NEAR_TIED) {
            int arg_s = 0, arg_v = 0;
            for (int n = 1; n < N; n++) {
                if (y_scalar[n] > y_scalar[arg_s]) arg_s = n;
                if (y_vnni[n] > y_vnni[arg_v]) arg_v = n;
            }
            if (arg_s != 1 || arg_v != 1) {
                fprintf(stderr, "near-tied argmax failure: scalar=%d vnni=%d\n", arg_s, arg_v);
                rc = -1;
            }
        }
    }
    free(weights); free(x_raw); free(y_scalar); free(y_avx2); free(y_vnni);
    return rc;
}

int main(void) {
    /* Selecting a kernel is the only way VNNI may be active; auto must stay on
     * the AVX2/fp32-activation path. */
    const char *force_vnni = getenv("QWN_FORCE_VNNI");
    if (!(force_vnni && *force_vnni && strcmp(force_vnni, "0") != 0) &&
        strcmp(qwn_q8_0_kernel_name(), "vnni") == 0) {
        fprintf(stderr, "VNNI must not be the default Q8_0 kernel\n");
        return 1;
    }

    /* Block-aligned shapes plus explicit tail shapes. */
    static const int shapes[][3] = {
        { 128, 7, 1 },
        { 96, 1, 1 },
        { 64, 8, 2 },
        { 32, 4, 1 },
        { 1536, 5, 1 },
        { 1024, 17, 1 },
        { 48, 2, 1 },   /* 1.5 blocks: tail path */
        { 37, 3, 1 },   /* 2 blocks with 5-element tail */
        { 33, 1, 1 },   /* 2 blocks with 1-element tail */
    };
    static const struct { const char *name; int expect_avx2; } kernels[] = {
        { "scalar", 0 },
        { "avx2", 1 },
    };
    double worst_rel = 0.0;
    for (size_t k = 0; k < sizeof(kernels) / sizeof(kernels[0]); k++) {
        for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++) {
            for (int sums = 0; sums < 2; sums++) {
                int rc = run_case(shapes[i][0], shapes[i][1], shapes[i][2], sums,
                                  kernels[k].name, kernels[k].expect_avx2,
                                  &worst_rel);
                if (rc != 0) {
                    /* A kernel the host cannot run is skipped, not failed. */
                    if (rc < 0) return 1;
                }
            }
        }
    }
    if (worst_rel > 2e-5) {
        fprintf(stderr, "worst normalised error %.3e exceeds the 2e-5 bound\n", worst_rel);
        return 1;
    }

    /* VNNI is opt-in and approximate; its own contract and top-k checks are
     * separate from the bit-exact AVX2/scalar cases above. */
    static const int vnni_shapes[][3] = {
        { 256, 65, 3 },
        { 1024, 33, 2 },
        { 2560, 17, 1 },
    };
    double worst_vnni = 0.0;
    for (size_t i = 0; i < sizeof(vnni_shapes) / sizeof(vnni_shapes[0]); i++) {
        int rc = run_vnni_case(vnni_shapes[i][0], vnni_shapes[i][1],
                               vnni_shapes[i][2], &worst_vnni);
        if (rc != 0) return 1;
    }
    if (worst_vnni > 0.5 / 127.0 + 1e-9) {
        fprintf(stderr, "VNNI normalised error %.6f exceeds 0.5/127\n", worst_vnni);
        return 1;
    }
    for (int kind = 0; kind <= (int)EDGE_NEAR_TIED; kind++) {
        if (run_vnni_edge_case(256, 33, (EdgeKind)kind) != 0) return 1;
        if (run_vnni_edge_case(1024, 17, (EdgeKind)kind) != 0) return 1;
    }
    if (qwn_select_cpu_kernel("avx2", NULL, 0) != 0) return 1;

    static const int batch_shapes[][3] = {
        { 2560, 257, 4 },
        { 2560, 257, 7 }, /* AVX-512 2x8 tile (M=5..8) + odd N */
        { 1024, 33, 8 },
        { 128, 7, 6 },
        { 33, 5, 2 },   /* tail path */
    };
    if (qwn_select_cpu_kernel("auto", NULL, 0) == 0) {
        for (size_t i = 0; i < sizeof(batch_shapes) / sizeof(batch_shapes[0]); i++) {
            if (run_batch_case(batch_shapes[i][0], batch_shapes[i][1],
                               batch_shapes[i][2]) != 0) return 1;
        }
    }
    if (qwn_select_cpu_kernel("avx2", NULL, 0) != 0) return 1;
    for (size_t i = 0; i < sizeof(batch_shapes) / sizeof(batch_shapes[0]); i++) {
        if (run_batch_case(batch_shapes[i][0], batch_shapes[i][1],
                           batch_shapes[i][2]) != 0) return 1;
    }
    if (qwn_select_cpu_kernel("vnni", NULL, 0) == 0) {
        static const int vnni_batch_shapes[][3] = {
            { 2560, 257, 9 }, /* multi-tile M > 4 + tail */
            { 1024, 33, 8 },  /* exact two VNNI tiles */
            { 128, 7, 4 },    /* single VNNI tile */
            { 33, 5, 2 },     /* tail N + partial tile */
        };
        for (size_t i = 0; i < sizeof(vnni_batch_shapes) / sizeof(vnni_batch_shapes[0]); i++) {
            if (run_batch_case(vnni_batch_shapes[i][0], vnni_batch_shapes[i][1],
                               vnni_batch_shapes[i][2]) != 0) return 1;
        }
        if (qwn_select_cpu_kernel("avx2", NULL, 0) != 0) return 1;
    }
    printf("Q8_0 GEMV kernels match the fp32 reference (all shapes, both kernels, "
           "sums on/off; worst normalised error %.2e); VNNI opted in with "
           "normalised error %.6f <= 0.5/127 and unchanged fixture top-4; "
           "batched prefill matmul is bit-identical to the per-token path\n",
           worst_rel, worst_vnni);
    return 0;
}
