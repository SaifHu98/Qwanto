/* test_q4_0_gemv.c — differential coverage for the block-aligned Q4_0 GEMV.
 *
 * The production fast path in qwn_matmul_q4_0_f32 handles whole 32-element
 * blocks with four output rows sharing one quantized activation block. This
 * test compares it against an independent double-precision scalar reference
 * for shapes that exercise the four-row group, the partial row group, and
 * multiple tokens, with and without precomputed activation sums.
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

static uint32_t g_rng = 0x9e3779b9u;

static uint32_t next_rand(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}

/* Deterministic Q4_0 payload: fp16 scale per block plus random nibbles. The
 * scale bytes are chosen from a fixed table so the reference reads exactly
 * the same fp16 value the kernel does. */
static void fill_payload(uint8_t *dst, int rows, int cols) {
    static const uint16_t scale_bits[4] = { 0x2117, 0x2480, 0x2c00, 0x1d55 };
    int blocks = (cols + 31) / 32;
    for (int r = 0; r < rows; r++) {
        for (int b = 0; b < blocks; b++) {
            uint8_t *blk = dst + ((size_t)r * (size_t)blocks + (size_t)b) * 18;
            uint16_t bits = scale_bits[(r + b) & 3];
            memcpy(blk, &bits, 2);
            for (int i = 0; i < 16; i++) blk[2 + i] = (uint8_t)(next_rand() & 0xff);
        }
    }
}

static int run_case(int K, int N, int M, int disable_activation_sums) {
    int blocks = (K + 31) / 32;
    size_t row_bytes = (size_t)blocks * 18;
    size_t weight_bytes = row_bytes * (size_t)N;

    uint8_t *weights = (uint8_t *)malloc(weight_bytes);
    float *x = (float *)malloc((size_t)M * (size_t)K * sizeof(float));
    float *y = (float *)malloc((size_t)M * (size_t)N * sizeof(float));
    float *ref = (float *)malloc((size_t)M * (size_t)N * sizeof(float));
    if (!weights || !x || !y || !ref) return -1;
    fill_payload(weights, N, K);
    for (int i = 0; i < M * K; i++)
        x[i] = (float)((int)(next_rand() % 2001) - 1000) / 977.0f;

    QwnModel model;
    memset(&model, 0, sizeof(model));
    model.base = weights;
    model.file_size = weight_bytes;

    QwnTensorDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.dtype = QWN_DT_Q4_0;
    desc.n_dims = 2;
    desc.shape[0] = (uint64_t)K;
    desc.shape[1] = (uint64_t)N;
    desc.numel = (uint64_t)K * (uint64_t)N;
    desc.byte_size = weight_bytes;
    desc.block_q = 32;

    QwnScratch scratch;
    if (qwn_scratch_init(&scratch, M, K) != 0) return -1;
    if (disable_activation_sums) scratch.activation_sum_enabled = 0;
    if (qwn_matmul_q4_0_f32(&model, &desc, x, M, K, N, &scratch, y) != 0) {
        fprintf(stderr, "matmul rejected K=%d N=%d M=%d\n", K, N, M);
        qwn_scratch_destroy(&scratch);
        return -1;
    }
    qwn_scratch_destroy(&scratch);

    /* Mirror the engine's per-token Q8 activation quantization exactly, so the
     * comparison measures the kernel and not 8-bit activation rounding. */
    int8_t *q8 = (int8_t *)malloc((size_t)K);
    if (!q8) return -1;
    for (int t = 0; t < M; t++) {
        const float *row = x + (size_t)t * K;
        float amax = 0.0f;
        for (int k = 0; k < K; k++) {
            float a = fabsf(row[k]);
            if (a > amax) amax = a;
        }
        /* Float arithmetic identical to quantize_tokens(), so activation
         * rounding levels cannot differ between kernel and reference. */
        float xscale = amax > 0.0f ? amax / 127.0f : 1.0f;
        float inv = 1.0f / xscale;
        for (int k = 0; k < K; k++) {
            float v = row[k] * inv;
            if (v > 127.0f) v = 127.0f;
            if (v < -127.0f) v = -127.0f;
            q8[k] = (int8_t)lrintf(v);
        }
        for (int n = 0; n < N; n++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++) {
                const uint8_t *block = weights + (size_t)n * row_bytes +
                                       (size_t)(k / 32) * 18;
                double scale = (double)from_f16(*(const uint16_t *)block);
                uint8_t packed = block[2 + (k % 32) / 2];
                int q = ((k & 1) ? (packed >> 4) : (packed & 15)) - 8;
                acc += (double)q8[k] * (double)xscale * (double)q * scale;
            }
            ref[t * N + n] = (float)acc;
        }
    }
    free(q8);

    int rc = 0;
    for (int t = 0; t < M; t++) {
        for (int n = 0; n < N; n++) {
            float got = y[t * N + n];
            float want = ref[t * N + n];
            float tolerance = 2e-5f * (fabsf(want) + 1.0f);
            if (!isfinite(got) || fabsf(got - want) > tolerance) {
                fprintf(stderr,
                        "q4_0 gemv mismatch K=%d N=%d M=%d sums=%d t=%d n=%d got=%f ref=%f\n",
                        K, N, M, disable_activation_sums ? 0 : 1, t, n, got, want);
                rc = -1;
                goto done;
            }
        }
    }
done:
    free(weights);
    free(x);
    free(y);
    free(ref);
    return rc;
}

int main(void) {
    /* Whole-quarter row groups, partial groups, single row, several tokens. */
    static const int shapes[][3] = {
        { 128, 7, 1 },
        { 96, 1, 1 },
        { 64, 8, 2 },
        { 128, 7, 7 },
        { 256, 35, 8 },
        { 160, 17, 6 },
        { 1536, 5, 1 },
        { 1024, 17, 1 },
    };
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++) {
        for (int sums = 0; sums < 2; sums++) {
            if (run_case(shapes[i][0], shapes[i][1], shapes[i][2], sums) != 0)
                return 1;
        }
    }
    puts("Q4_0 block-aligned GEMV matches the scalar reference (all shapes, sums on/off)");
    return 0;
}
