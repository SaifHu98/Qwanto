#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "qwanto_kernels.h"
#include "ggml_iq_grids.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <cpuid.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

/* AVX-VNNI Q8_0 is opt-in.  Keep the target attribute local so a default
 * AVX2 build cannot auto-vectorize other code with VNNI instructions. */
#if defined(__AVX2__) && (defined(__clang__) || defined(__GNUC__))
#define QWN_Q8_0_VNNI_COMPILED 1
#else
#define QWN_Q8_0_VNNI_COMPILED 0
#endif
#define QWN_Q8_0_VNNI_MAX_BLOCKS 512

static size_t round_up(size_t n, size_t a) { return (n + a - 1) & ~(a - 1); }

static double qwn_kernel_wall_seconds(void) {
#if defined(_OPENMP)
    return omp_get_wtime();
#else
    return (double)clock() / (double)CLOCKS_PER_SEC;
#endif
}

static void *aligned_malloc64(size_t bytes) {
    bytes = round_up(bytes, 64);
#ifdef _WIN32
    return _aligned_malloc(bytes, 64);
#else
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes) != 0) return NULL;
    return p;
#endif
}

static void aligned_free64(void *p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

static QwnCpuFeatures g_cpu_features;
static int g_cpu_features_initialized = 0;

int qwn_cpu_avx2_kernel_compiled(void) {
#if defined(__AVX2__)
    return 1;
#else
    return 0;
#endif
}

int qwn_cpu_vnni_kernel_compiled(void) {
#if QWN_Q8_0_VNNI_COMPILED
    return 1;
#else
    return 0;
#endif
}

static uint64_t qwn_xgetbv0(void) {
#if defined(_MSC_VER)
    return (uint64_t)_xgetbv(0);
#elif defined(__x86_64__) || defined(__i386__)
    uint32_t eax, edx;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
#else
    return 0;
#endif
}

static void qwn_init_cpu_features(void) {
    if (g_cpu_features_initialized) return;
    memset(&g_cpu_features, 0, sizeof(g_cpu_features));

#if defined(_MSC_VER)
    int info[4];
    __cpuid(info, 0);
    int max_ids = info[0];
    int os_avx = 0;
    int os_avx512 = 0;
    if (max_ids >= 1) {
        __cpuid(info, 1);
        os_avx = (info[2] & (1 << 27)) != 0 && (info[2] & (1 << 28)) != 0;
        os_avx = os_avx && ((qwn_xgetbv0() & 0x6) == 0x6);
        g_cpu_features.has_f16c = os_avx && (info[2] & (1 << 29)) != 0;
        g_cpu_features.has_fma  = os_avx && (info[2] & (1 << 12)) != 0;
    }
    if (max_ids >= 7) {
        __cpuidex(info, 7, 0);
        unsigned int max_subleaf = (unsigned int)info[0];
        g_cpu_features.has_avx2    = os_avx && (info[1] & (1 << 5)) != 0;
        os_avx512 = os_avx && ((qwn_xgetbv0() & 0xE0) == 0xE0);
        g_cpu_features.has_avx512f  = os_avx512 && (info[1] & (1 << 16)) != 0;
        g_cpu_features.has_avx512bw = g_cpu_features.has_avx512f && (info[1] & (1 << 30)) != 0;
        g_cpu_features.has_avx512vl = g_cpu_features.has_avx512f && (info[1] & (1U << 31)) != 0;
        g_cpu_features.has_avx512_vnni = g_cpu_features.has_avx512bw && (info[2] & (1 << 11)) != 0;
        if (max_subleaf >= 1) {
            __cpuidex(info, 7, 1);
            if (g_cpu_features.has_avx2 && (info[0] & (1 << 4)))
                g_cpu_features.has_vnni = 1;  /* VEX AVX_VNNI */
        }
    }
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    int os_avx = 0;
    int os_avx512 = 0;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        os_avx = (ecx & (1 << 27)) != 0 && (ecx & (1 << 28)) != 0;
        os_avx = os_avx && ((qwn_xgetbv0() & 0x6) == 0x6);
        g_cpu_features.has_f16c = os_avx && (ecx & (1 << 29)) != 0;
        g_cpu_features.has_fma  = os_avx && (ecx & (1 << 12)) != 0;
    }
    unsigned int max_subleaf = 0;
    if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
        max_subleaf = eax;
        g_cpu_features.has_avx2    = os_avx && (ebx & (1 << 5)) != 0;
        os_avx512 = os_avx && ((qwn_xgetbv0() & 0xE0) == 0xE0);
        g_cpu_features.has_avx512f  = os_avx512 && (ebx & (1 << 16)) != 0;
        g_cpu_features.has_avx512bw = g_cpu_features.has_avx512f && (ebx & (1 << 30)) != 0;
        g_cpu_features.has_avx512vl = g_cpu_features.has_avx512f && (ebx & (1U << 31)) != 0;
        g_cpu_features.has_avx512_vnni = g_cpu_features.has_avx512bw && (ecx & (1 << 11)) != 0;
    }
    if (max_subleaf >= 1 && __get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx)) {
        if (g_cpu_features.has_avx2 && (eax & (1 << 4)))
            g_cpu_features.has_vnni = 1;  /* VEX AVX_VNNI */
    }
#endif

    const char *force_scalar = getenv("QWN_FORCE_SCALAR");
    const char *force_avx2   = getenv("QWN_FORCE_AVX2");
    const char *force_vnni   = getenv("QWN_FORCE_VNNI");

    if (force_scalar && *force_scalar && strcmp(force_scalar, "0") != 0) {
        g_cpu_features.forced_mode = 1;
    } else if (force_vnni && *force_vnni && strcmp(force_vnni, "0") != 0) {
        if (g_cpu_features.has_vnni) {
            g_cpu_features.forced_mode = 3;
        } else {
            fprintf(stderr, "[WARN] QWN_FORCE_VNNI set but CPU lacks AVX-VNNI support; falling back.\n");
            g_cpu_features.forced_mode = g_cpu_features.has_avx2 ? 2 : 1;
        }
    } else if (force_avx2 && *force_avx2 && strcmp(force_avx2, "0") != 0) {
        if (g_cpu_features.has_avx2) {
            g_cpu_features.forced_mode = 2;
        } else {
            fprintf(stderr, "[WARN] QWN_FORCE_AVX2 set but CPU lacks AVX2 support; falling back to scalar.\n");
            g_cpu_features.forced_mode = 1;
        }
    }

    g_cpu_features_initialized = 1;
}

const QwnCpuFeatures *qwn_get_cpu_features(void) {
    if (!g_cpu_features_initialized) qwn_init_cpu_features();
    return &g_cpu_features;
}

const char *qwn_cpu_kernel_name(void) {
    const QwnCpuFeatures *cpu = qwn_get_cpu_features();
    if (cpu->forced_mode == 1) return "scalar-forced";
    if (cpu->forced_mode == 2 && cpu->has_avx2 && qwn_cpu_avx2_kernel_compiled())
        return "avx2-fma-f16c-forced";
    if (cpu->forced_mode == 3 && cpu->has_vnni && qwn_cpu_vnni_kernel_compiled())
        return "vnni-forced";
    if (cpu->has_vnni && qwn_cpu_vnni_kernel_compiled()) return "vnni";
    if (cpu->has_avx2 && qwn_cpu_avx2_kernel_compiled() && cpu->has_fma && cpu->has_f16c)
        return "avx2-fma-f16c";
    if (cpu->has_avx2 && qwn_cpu_avx2_kernel_compiled()) return "avx2";
    return "scalar";
}

int qwn_select_cpu_kernel(const char *kernel, char *error, size_t error_size) {
    const QwnCpuFeatures *cpu = qwn_get_cpu_features();
    if (!kernel || strcmp(kernel, "auto") == 0) return 0;
    if (strcmp(kernel, "scalar") == 0) {
        g_cpu_features.forced_mode = 1;
        return 0;
    }
    if (strcmp(kernel, "avx2") == 0) {
        if (!cpu->has_avx2 || !qwn_cpu_avx2_kernel_compiled()) {
            if (error && error_size) snprintf(error, error_size,
                "AVX2 kernel requested but CPU support or compiled AVX2 code is unavailable");
            return -1;
        }
        g_cpu_features.forced_mode = 2;
        return 0;
    }
    if (strcmp(kernel, "vnni") == 0) {
        if (!cpu->has_vnni || !qwn_cpu_vnni_kernel_compiled()) {
            if (error && error_size) snprintf(error, error_size,
                "VNNI kernel requested but CPU support or compiled AVX2/VNNI code is unavailable");
            return -1;
        }
        g_cpu_features.forced_mode = 3;
        return 0;
    }
    if (error && error_size) snprintf(error, error_size, "unsupported CPU kernel selection: %s", kernel);
    return -1;
}

int qwn_scratch_init(QwnScratch *s, int max_tokens, int max_k) {
    if (!s || max_tokens < 1 || max_k < 1) return -1;
    memset(s, 0, sizeof(*s));
    int padded_k = (max_k + 255) & ~255;
    size_t q8_bytes = round_up((size_t)max_tokens * (size_t)padded_k, 64);
    size_t scale_bytes = round_up((size_t)max_tokens * sizeof(float), 64);
    size_t row_bytes = round_up((size_t)padded_k * sizeof(float), 64);
    int activation_sum_blocks = (padded_k + 31) / 32;
    size_t activation_sum_bytes = round_up(
        (size_t)max_tokens * (size_t)activation_sum_blocks * sizeof(int32_t), 64);
    size_t total = q8_bytes + scale_bytes + row_bytes + activation_sum_bytes;
    uint8_t *p = (uint8_t *)aligned_malloc64(total);
    if (!p) return -1;
    memset(p, 0, total);
    s->allocation = p;
    s->q8 = (int8_t *)p;
    s->token_scales = (float *)(p + q8_bytes);
    s->row_f32 = (float *)(p + q8_bytes + scale_bytes);
    s->activation_sums = (int32_t *)(p + q8_bytes + scale_bytes + row_bytes);
    s->activation_sum_blocks = activation_sum_blocks;
    const char *disable_activation_sums = getenv("QWN_DISABLE_ACTIVATION_SUMS");
    s->activation_sum_enabled = !(disable_activation_sums &&
                                  *disable_activation_sums &&
                                  strcmp(disable_activation_sums, "0") != 0);
    /* Delayed reduction is the validated VNNI default.  The opt-out exists
     * only for reproducible baseline/ablation runs; normal users never need
     * an environment variable to receive the production path. */
    const char *disable_delayed = getenv("QWN_HYPERVSQ2_DISABLE_DELAYED_REDUCTION");
    s->hypervsq2_delayed_reduction_enabled = !(disable_delayed &&
        (strcmp(disable_delayed, "1") == 0 || strcmp(disable_delayed, "true") == 0));
    const char *row_block = getenv("QWN_HYPERVSQ2_ROW_BLOCK");
    s->hypervsq2_row_block = row_block ? atoi(row_block) : 1;
    if (s->hypervsq2_row_block != 2 && s->hypervsq2_row_block != 4 &&
        s->hypervsq2_row_block != 8)
        s->hypervsq2_row_block = 1;
    s->bytes = total;
    s->max_tokens = max_tokens;
    s->padded_k = padded_k;
    return 0;
}

void qwn_scratch_record_tensor_access(QwnScratch *scratch, int category,
                                      uint64_t bytes, int repeated) {
    if (!scratch) return;
    scratch->logical_tensor_visits++;
    if (repeated) scratch->logical_repeated_tensor_accesses++;
    switch (category) {
    case QWN_LOGICAL_EMBEDDING: scratch->logical_embedding_bytes += bytes; break;
    case QWN_LOGICAL_ATTENTION: scratch->logical_attention_bytes += bytes; break;
    case QWN_LOGICAL_FFN: scratch->logical_ffn_bytes += bytes; break;
    case QWN_LOGICAL_LM_HEAD: scratch->logical_lm_head_bytes += bytes; break;
    default: scratch->logical_other_weight_bytes += bytes; break;
    }
}

void qwn_scratch_destroy(QwnScratch *s) {
    if (!s) return;
    aligned_free64(s->allocation);
    memset(s, 0, sizeof(*s));
}

static float half_to_float(uint16_t h) {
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
        bits = (sign << 31) | 0x7f800000u | (mant << 13);
    } else {
        bits = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static float bf16_to_float(uint16_t h) {
    uint32_t bits = (uint32_t)h << 16;
    float out; memcpy(&out, &bits, sizeof(out)); return out;
}

/* Exact GGML K-quant block readers kept as a separate QWN dtype family.
 * These are scalar reference decoders first; they preserve the source block
 * ABI and therefore avoid silently converting IQ/K weights to another format. */
static float qwn_k_value(const uint8_t *p, uint32_t dtype, int index) {
    if (dtype == QWN_DT_Q8_K) {
        uint32_t bits; memcpy(&bits, p, 4);
        float d; memcpy(&d, &bits, 4);
        return d * (float)((const int8_t *)(p + 4))[index];
    }
    uint16_t hd; memcpy(&hd, p + (dtype == QWN_DT_Q2_K ? 80 : 108), 2);
    float d = half_to_float(hd);
    if (dtype == QWN_DT_Q2_K) {
        uint16_t hm; memcpy(&hm, p + 82, 2);
        float dmin = half_to_float(hm);
        int group = index / 16;
        int local = index % 16;
        int segment = group / 8;
        int shift = ((group % 8) / 2) * 2;
        int byte = segment * 32 + (group & 1) * 16 + local;
        /* The packed layout is four 2-bit planes over each 32-byte half. */
        int q = (p[16 + byte] >> (shift & 6)) & 3;
        int scale = p[group] & 0x0f;
        int minimum = p[group] >> 4;
        return d * (float)scale * (float)q - dmin * (float)minimum;
    }
    /* Q3_K: low 2-bit planes plus one high/sign bit per value. */
    int group = index / 16;
    int local = index % 16;
        int plane = group / 8;
        int shift = ((group % 8) / 2) * 2;
        int byte = plane * 32 + (group & 1) * 16 + local;
    int ql = (p[32 + byte] >> (shift & 6)) & 3;
    int qh = ((p[index % 32] >> (index / 32)) & 1) ^ 1;
    int low_byte = group < 8 ? group : group - 8;
    int low_shift = group < 8 ? 0 : 4;
    int low = (p[96 + low_byte] >> low_shift) & 0x0f;
    int high = (p[104 + (group & 3)] >> ((group / 4) * 2)) & 3;
    int scale = (low | (high << 4)) - 32;
    return d * (float)scale * (float)(ql - (qh << 2));
}

static float qwn_packed_value(const uint8_t *raw, uint32_t dtype,
                              size_t row_bytes, int row, int index) {
    int block_elems = dtype == QWN_DT_VSQ ? 64 :
                      dtype == QWN_DT_VSQ_ULTRA ? 128 : 256;
    int block_bytes = dtype == QWN_DT_VSQ ? 36 :
                      dtype == QWN_DT_VSQ_ULTRA ? 70 :
                      dtype == QWN_DT_HYPER_VSQ ? 138 : 74;
    int block = index / block_elems;
    int local = index % block_elems;
    const uint8_t *p = raw + (size_t)row * row_bytes + (size_t)block * block_bytes;
    uint16_t hs, hm;
    memcpy(&hs, p, 2);
    float base = half_to_float(hs);
    if (dtype == QWN_DT_VSQ) {
        int sub = local / 32;
        int q = ((p[4 + sub * 16 + (local % 32) / 2] >> ((local & 1) * 4)) & 0x0F) - 8;
        return q * base * ((float)p[2 + sub] / 128.0f);
    }
    memcpy(&hm, p + 2, 2);
    float offset = half_to_float(hm);
    int sub = local / 32;
    int sub_byte = p[4 + (sub >> 1)];
    int sub_scale = (sub & 1) ? (sub_byte >> 4) : (sub_byte & 0x0F);
    if (dtype == QWN_DT_HYPER_VSQ2) {
        const uint8_t *q = p + 10 + sub * 8 + (local % 32) / 4;
        int value = ((*q >> ((local & 3) * 2)) & 3) - 1;
        return (float)value * base * ((float)sub_scale / 8.0f) + offset;
    }
    const uint8_t *q = p + (dtype == QWN_DT_VSQ_ULTRA ? 6 : 10) +
                       sub * 16 +
                       (local % 32) / 2;
    int value = ((local & 1) ? (*q >> 4) : (*q & 0x0F)) - 8;
    return (float)value * base * ((float)sub_scale / 8.0f) + offset;
}

static int qwn_matmul_packed_f32(const QwnModel *m, const QwnTensorDesc *w,
                                 const float *x, int M, int K, int N,
                                 float *y) {
    const uint8_t *raw = (const uint8_t *)qwn_data(m, w);
    if (!raw) return -1;
    int block_elems = w->dtype == QWN_DT_VSQ ? 64 :
                      w->dtype == QWN_DT_VSQ_ULTRA ? 128 : 256;
    int block_bytes = w->dtype == QWN_DT_VSQ ? 36 :
                      w->dtype == QWN_DT_VSQ_ULTRA ? 70 :
                      w->dtype == QWN_DT_HYPER_VSQ ? 138 : 74;
    size_t row_bytes = (size_t)((K + block_elems - 1) / block_elems) * block_bytes;
    if (row_bytes * (size_t)N > w->byte_size) return -1;
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(N > 16)
#endif
    for (int n = 0; n < N; n++) {
        for (int token = 0; token < M; token++) {
            const float *xr = x + (size_t)token * K;
            float sum = 0.0f;
            for (int k = 0; k < K; k++)
                sum += xr[k] * qwn_packed_value(raw, w->dtype, row_bytes, n, k);
            y[(size_t)token * N + n] = sum;
        }
    }
    return 0;
}

static void quantize_tokens(const float *x, int M, int K, QwnScratch *s) {
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(M > 4)
#endif
    for (int t = 0; t < M; t++) {
        const float *row = x + (size_t)t * K;
        int8_t *q = s->q8 + (size_t)t * s->padded_k;
        float amax = 0.0f;
#if defined(__AVX2__)
        {
            __m256 vmax = _mm256_setzero_ps();
            __m256 sign_mask = _mm256_set1_ps(-0.0f);
            int k = 0;
            for (; k <= K - 8; k += 8) {
                __m256 v = _mm256_loadu_ps(&row[k]);
                __m256 av = _mm256_andnot_ps(sign_mask, v);
                vmax = _mm256_max_ps(vmax, av);
            }
            float tmp[8]; _mm256_storeu_ps(tmp, vmax);
            for (int i = 0; i < 8; i++) if (tmp[i] > amax) amax = tmp[i];
            for (; k < K; k++) {
                float a = fabsf(row[k]);
                if (a > amax) amax = a;
            }
        }
#else
        for (int k = 0; k < K; k++) {
            float a = fabsf(row[k]);
            if (a > amax) amax = a;
        }
#endif
        float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
        float inv = 1.0f / scale;
        s->token_scales[t] = scale;
#if defined(__AVX2__)
        {
            __m256 vinv = _mm256_set1_ps(inv);
            __m256 vhi = _mm256_set1_ps(127.0f);
            __m256 vlo = _mm256_set1_ps(-127.0f);
            int k = 0;
            for (; k <= K - 8; k += 8) {
                __m256 v = _mm256_mul_ps(_mm256_loadu_ps(&row[k]), vinv);
                v = _mm256_min_ps(_mm256_max_ps(v, vlo), vhi);
                __m256i vi = _mm256_cvtps_epi32(v);
                /* Pack 8 int32 -> 8 int8 */
                __m128i lo = _mm256_castsi256_si128(vi);
                __m128i hi = _mm256_extracti128_si256(vi, 1);
                __m128i packed16 = _mm_packs_epi32(lo, hi);
                __m128i packed8  = _mm_packs_epi16(packed16, packed16);
                *(int64_t *)(q + k) = _mm_cvtsi128_si64(packed8);
            }
            for (; k < K; k++) {
                float v = row[k] * inv;
                if (v > 127.0f) v = 127.0f;
                if (v < -127.0f) v = -127.0f;
                q[k] = (int8_t)lrintf(v);
            }
        }
#else
        for (int k = 0; k < K; k++) {
            float v = row[k] * inv;
            if (v > 127.0f) v = 127.0f;
            if (v < -127.0f) v = -127.0f;
            q[k] = (int8_t)lrintf(v);
        }
#endif
        memset(q + K, 0, (size_t)(s->padded_k - K));
        if (s->activation_sum_enabled) {
            for (int block = 0; block < s->activation_sum_blocks; block++) {
                int start = block * 32;
                int cap = K - start;
                if (cap > 32) cap = 32;
                int32_t sum = 0;
                for (int i = 0; i < cap; i++) sum += (int32_t)q[start + i];
                s->activation_sums[(size_t)t * s->activation_sum_blocks + block] = sum;
            }
        }
    }
    if (s->activation_sum_enabled) s->activation_sum_precompute_calls += (uint64_t)M;
}

int qwn_prepare_cuda_activation(const float *x, int K, QwnScratch *scratch,
                                const int8_t **q8, float *x_scale) {
    if (!x || !scratch || !q8 || !x_scale || K < 1 || K > scratch->padded_k ||
        scratch->max_tokens < 1) {
        return -1;
    }
    quantize_tokens(x, 1, K, scratch);
    *q8 = scratch->q8;
    *x_scale = scratch->token_scales[0];
    return 0;
}

#if defined(__AVX2__)
static inline int32_t hsum_epi32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum128 = _mm_add_epi32(lo, hi);
    __m128i tmp = _mm_shuffle_epi32(sum128, _MM_SHUFFLE(1, 0, 3, 2));
    sum128 = _mm_add_epi32(sum128, tmp);
    tmp = _mm_shuffle_epi32(sum128, _MM_SHUFFLE(2, 3, 0, 1));
    sum128 = _mm_add_epi32(sum128, tmp);
    return _mm_cvtsi128_si32(sum128);
}

/* Unpack 8 packed 2-bit bytes (32 quaternary codes) in-register into
 * a __m256i containing 32 unsigned uint8 values in [0..3].
 * Layout: byte 0 has weights 0..3, byte 1 has weights 4..7, ..., byte 7 has weights 28..31.
 */
static inline __m256i unpack_32x2bit_avx2(const uint8_t *qs) {
    int64_t raw8;
    memcpy(&raw8, qs, 8);
    int32_t lo4 = (int32_t)raw8;
    int32_t hi4 = (int32_t)(raw8 >> 32);
    __m256i v = _mm256_set_epi32(hi4, hi4, hi4, hi4, lo4, lo4, lo4, lo4);
    __m256i shuf_mask = _mm256_setr_epi8(
        0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3,
        0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3
    );
    __m256i rep = _mm256_shuffle_epi8(v, shuf_mask);
    __m256i w0 = _mm256_and_si256(rep, _mm256_set1_epi32(0x00000003));
    __m256i w1 = _mm256_and_si256(_mm256_srli_epi32(rep, 2), _mm256_set1_epi32(0x00000300));
    __m256i w2 = _mm256_and_si256(_mm256_srli_epi32(rep, 4), _mm256_set1_epi32(0x00030000));
    __m256i w3 = _mm256_and_si256(_mm256_srli_epi32(rep, 6), _mm256_set1_epi32(0x03000000));
    return _mm256_or_si256(_mm256_or_si256(w0, w1), _mm256_or_si256(w2, w3));
}

void qwn_hypervsq2_unpack_shift_mask(const uint8_t *packed, uint8_t unpacked[32]) {
    __m256i values = unpack_32x2bit_avx2(packed);
    _mm256_storeu_si256((__m256i *)unpacked, values);
}
#else
void qwn_hypervsq2_unpack_shift_mask(const uint8_t *packed, uint8_t unpacked[32]) {
    for (int byte = 0; byte < 8; byte++) {
        uint8_t value = packed[byte];
        unpacked[byte * 4 + 0] = (uint8_t)(value & 0x03U);
        unpacked[byte * 4 + 1] = (uint8_t)((value >> 2) & 0x03U);
        unpacked[byte * 4 + 2] = (uint8_t)((value >> 4) & 0x03U);
        unpacked[byte * 4 + 3] = (uint8_t)((value >> 6) & 0x03U);
    }
}
#endif

void qwn_hypervsq2_unpack_lut(const uint8_t *packed, uint8_t unpacked[32]) {
    static const uint8_t nibble_codes[16][2] = {
        {0,0},{1,0},{2,0},{3,0},{0,1},{1,1},{2,1},{3,1},
        {0,2},{1,2},{2,2},{3,2},{0,3},{1,3},{2,3},{3,3},
    };
    for (int byte = 0; byte < 8; byte++) {
        uint8_t value = packed[byte];
        const uint8_t *low = nibble_codes[value & 0x0F];
        const uint8_t *high = nibble_codes[value >> 4];
        unpacked[byte * 4 + 0] = low[0];
        unpacked[byte * 4 + 1] = low[1];
        unpacked[byte * 4 + 2] = high[0];
        unpacked[byte * 4 + 3] = high[1];
    }
}

static float dot_q4_q8_block(const uint8_t *blk, const int8_t *q8,
                              int valid) {
    uint16_t hs; memcpy(&hs, blk, 2);
    float scale = half_to_float(hs);
    const uint8_t *packed = blk + 2;
#if defined(__AVX2__)
    if (valid == 32) {
        const __m128i p = _mm_loadu_si128((const __m128i *)packed);
        const __m128i mask = _mm_set1_epi8(0x0f);
        const __m128i lo = _mm_and_si128(p, mask);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(p, 4), mask);
        __m256i q4 = _mm256_castsi128_si256(_mm_unpacklo_epi8(lo, hi));
        q4 = _mm256_inserti128_si256(q4, _mm_unpackhi_epi8(lo, hi), 1);
        const __m256i q8v = _mm256_loadu_si256((const __m256i *)q8);
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256i ones8 = _mm256_set1_epi8(1);
        const __m256i pair_dot = _mm256_maddubs_epi16(q4, q8v);
        const __m256i dot32 = _mm256_madd_epi16(pair_dot, ones16);
        const __m256i pair_sum = _mm256_maddubs_epi16(ones8, q8v);
        const __m256i sum32 = _mm256_madd_epi16(pair_sum, ones16);
        int32_t raw_sum = hsum_epi32_avx2(dot32) - 8 * hsum_epi32_avx2(sum32);
        return (float)raw_sum * scale;
    }
#endif
    int32_t sum = 0;
    for (int i = 0; i < valid; i++) {
        uint8_t byte = packed[i >> 1];
        int32_t w = ((i & 1) ? (byte >> 4) : (byte & 0x0f)) - 8;
        sum += w * (int32_t)q8[i];
    }
    return (float)sum * scale;
}

/* fp16 -> fp32 for the per-block Q4_0 scale. The build targets F16C, so the
 * conversion is a single instruction; other targets use the portable path. */
static inline float qwn_block_scale_f32(uint16_t half) {
#if defined(__F16C__) && defined(__AVX2__)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)half)));
#else
    return half_to_float(half);
#endif
}

#if defined(__AVX2__)
static inline float hsum_ps_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
    return _mm_cvtss_f32(sum);
}

/* Unpack one Q4_0 block payload (16 bytes, low nibble = even element, high
 * nibble = odd element) into 32 unsigned bytes in natural element order. */
static inline __m256i unpack_q4_0_natural_avx2(const uint8_t *packed) {
    const __m128i mask = _mm_set1_epi8(0x0f);
    const __m128i qs = _mm_loadu_si128((const __m128i *)packed);
    const __m128i lo = _mm_and_si128(qs, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(qs, 4), mask);
    __m256i out = _mm256_castsi128_si256(_mm_unpacklo_epi8(lo, hi));
    return _mm256_inserti128_si256(out, _mm_unpackhi_epi8(lo, hi), 1);
}
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && defined(__F16C__) && (defined(__clang__) || defined(__GNUC__))
#define QWN_AVX512_RUNTIME_COMPILED 1
#else
#define QWN_AVX512_RUNTIME_COMPILED 0
#endif

#if QWN_AVX512_RUNTIME_COMPILED
__attribute__((target("avx512f,avx512bw,f16c,fma")))
static inline float hsum_ps_avx512(__m512 v) {
    __m256 lo = _mm512_castps512_ps256(v);
    __m256 hi = _mm256_castsi256_ps(
        _mm512_extracti64x4_epi64(_mm512_castps_si512(v), 1));
    return hsum_ps_avx2(_mm256_add_ps(lo, hi));
}

__attribute__((target("avx512f,avx512bw,f16c,fma")))
static inline __m512 qwn_set_2x256_ps(float a, float b) {
    __m256i va = _mm256_castps_si256(_mm256_set1_ps(a));
    __m256i vb = _mm256_castps_si256(_mm256_set1_ps(b));
    return _mm512_castsi512_ps(_mm512_inserti64x4(_mm512_castsi256_si512(va), vb, 1));
}

/* Pack two consecutive Q4_0 payloads (p0+2 and p1+2) into 64 unsigned nibble
 * bytes in natural element order [block0(0..31), block1(0..31)]. */
__attribute__((target("avx512f,avx512bw,f16c,fma")))
static inline __m512i unpack_q4_0_pair_avx512(const uint8_t *p0, const uint8_t *p1) {
    __m256i v0 = unpack_q4_0_natural_avx2(p0);
    __m256i v1 = unpack_q4_0_natural_avx2(p1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(v0), v1, 1);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void qwn_gemv_q4_0_rows_avx512_vnni(const uint8_t *raw, const int8_t *q8,
                                           const int32_t *activation_sums,
                                           float x_scale, int blocks, int N,
                                           size_t row_bytes, float *out) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i ones8 = _mm256_set1_epi8(1);
    int n = 0;
    for (; n + 4 <= N; n += 4) {
        const uint8_t *rows[4];
        __m512 acc[4];
        float bias[4];
        for (int r = 0; r < 4; r++) {
            rows[r] = raw + (size_t)(n + r) * row_bytes;
            acc[r] = _mm512_setzero_ps();
            bias[r] = 0.0f;
        }
        int b = 0;
        for (; b + 1 < blocks; b += 2) {
            const __m512i act64 = _mm512_loadu_si512((const void *)(q8 + (size_t)b * 32));
            int32_t asum0, asum1;
            if (activation_sums) {
                asum0 = activation_sums[b];
                asum1 = activation_sums[b + 1];
            } else {
                const __m256i a0 = _mm512_castsi512_si256(act64);
                const __m256i a1 = _mm512_extracti64x4_epi64(act64, 1);
                asum0 = hsum_epi32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, a0), ones16));
                asum1 = hsum_epi32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, a1), ones16));
            }
            const __m512i zero512 = _mm512_setzero_si512();
            if (b + 9 < blocks) {
                const size_t pf_off = (size_t)(b + 8) * 18;
                for (int r = 0; r < 4; r++)
                    _mm_prefetch((const char *)(rows[r] + pf_off), _MM_HINT_T0);
            }
            const size_t boff0 = (size_t)b * 18;
            for (int r = 0; r < 4; r++) {
                const uint8_t *p0 = rows[r] + boff0;
                const uint8_t *p1 = p0 + 18;
                uint16_t hs0, hs1;
                memcpy(&hs0, p0, 2);
                memcpy(&hs1, p1, 2);
                const float w0 = qwn_block_scale_f32(hs0);
                const float w1 = qwn_block_scale_f32(hs1);
                const __m512i q4_64 = unpack_q4_0_pair_avx512(p0 + 2, p1 + 2);
                const __m512i dot64 = _mm512_dpbusd_epi32(zero512, q4_64, act64);
                const __m512 w_vec = qwn_set_2x256_ps(w0, w1);
                acc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot64), w_vec, acc[r]);
                bias[r] += 8.0f * (w0 * (float)asum0 + w1 * (float)asum1);
            }
        }
        if (b < blocks) {
            const __m256i act = _mm256_loadu_si256((const __m256i *)(q8 + (size_t)b * 32));
            int32_t act_sum = activation_sums
                ? activation_sums[b]
                : hsum_epi32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, act), ones16));
            const size_t boff = (size_t)b * 18;
            for (int r = 0; r < 4; r++) {
                const uint8_t *p = rows[r] + boff;
                uint16_t hs;
                memcpy(&hs, p, 2);
                const float w = qwn_block_scale_f32(hs);
                const __m256i q4 = unpack_q4_0_natural_avx2(p + 2);
                const __m256i dot32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q4, act);
                __m256 lo = _mm256_mul_ps(_mm256_cvtepi32_ps(dot32), _mm256_set1_ps(w));
                acc[r] = _mm512_add_ps(acc[r], _mm512_zextps256_ps512(lo));
                bias[r] += 8.0f * w * (float)act_sum;
            }
        }
        for (int r = 0; r < 4; r++)
            out[n + r] = (hsum_ps_avx512(acc[r]) - bias[r]) * x_scale;
    }
    for (; n < N; n++) {
        const uint8_t *row = raw + (size_t)n * row_bytes;
        __m512 acc = _mm512_setzero_ps();
        float bias = 0.0f;
        int b = 0;
        for (; b + 1 < blocks; b += 2) {
            const uint8_t *p0 = row + (size_t)b * 18;
            const uint8_t *p1 = p0 + 18;
            const __m512i act64 = _mm512_loadu_si512((const void *)(q8 + (size_t)b * 32));
            int32_t asum0, asum1;
            if (activation_sums) {
                asum0 = activation_sums[b];
                asum1 = activation_sums[b + 1];
            } else {
                const __m256i a0 = _mm512_castsi512_si256(act64);
                const __m256i a1 = _mm512_extracti64x4_epi64(act64, 1);
                asum0 = hsum_epi32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, a0), ones16));
                asum1 = hsum_epi32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, a1), ones16));
            }
            uint16_t hs0, hs1;
            memcpy(&hs0, p0, 2);
            memcpy(&hs1, p1, 2);
            const float w0 = qwn_block_scale_f32(hs0);
            const float w1 = qwn_block_scale_f32(hs1);
            const __m512i q4_64 = unpack_q4_0_pair_avx512(p0 + 2, p1 + 2);
            const __m512i dot64 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q4_64, act64);
            const __m512 w_vec = qwn_set_2x256_ps(w0, w1);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot64), w_vec, acc);
            bias += 8.0f * (w0 * (float)asum0 + w1 * (float)asum1);
        }
        if (b < blocks) {
            const uint8_t *p = row + (size_t)b * 18;
            const __m256i act = _mm256_loadu_si256((const __m256i *)(q8 + (size_t)b * 32));
            int32_t act_sum = activation_sums
                ? activation_sums[b]
                : hsum_epi32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, act), ones16));
            uint16_t hs;
            memcpy(&hs, p, 2);
            const float w = qwn_block_scale_f32(hs);
            const __m256i q4 = unpack_q4_0_natural_avx2(p + 2);
            const __m256i dot32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q4, act);
            __m256 lo = _mm256_mul_ps(_mm256_cvtepi32_ps(dot32), _mm256_set1_ps(w));
            acc = _mm512_add_ps(acc, _mm512_zextps256_ps512(lo));
            bias += 8.0f * w * (float)act_sum;
        }
        out[n] = (hsum_ps_avx512(acc) - bias) * x_scale;
    }
}

/* Batched Q4_0 microkernel: up to 8 tokens share every unpacked weight row.
 * For tm > 4 we tile 2 rows x tm tokens (16 ZMM accs + 8 act64 ZMMs < 32),
 * so M=5..8 reads every weight block once from DRAM instead of twice. */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")))
static void qwn_gemm_q4_0_chunk_avx512_vnni(const uint8_t *raw,
                                            const int8_t *const *q8_ptrs,
                                            const int32_t *const *asum_ptrs,
                                            const float *x_scales,
                                            int tm, int blocks, int N,
                                            size_t row_bytes,
                                            float *const *outs) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i ones8 = _mm256_set1_epi8(1);
    int n = 0;
    if (tm > 4) {
        for (; n + 2 <= N; n += 2) {
            const uint8_t *rows[2] = { raw + (size_t)n * row_bytes, raw + (size_t)(n + 1) * row_bytes };
            __m512 acc[2][8];
            float bias[2][8];
            for (int r = 0; r < 2; r++) {
                for (int t = 0; t < tm; t++) {
                    acc[r][t] = _mm512_setzero_ps();
                    bias[r][t] = 0.0f;
                }
            }
            int b = 0;
            for (; b + 1 < blocks; b += 2) {
                __m512i act64[8];
                int32_t asum0[8], asum1[8];
                for (int t = 0; t < tm; t++) {
                    act64[t] = _mm512_loadu_si512((const void *)(q8_ptrs[t] + (size_t)b * 32));
                    if (asum_ptrs[t]) {
                        asum0[t] = asum_ptrs[t][b];
                        asum1[t] = asum_ptrs[t][b + 1];
                    } else {
                        const __m256i a0 = _mm512_castsi512_si256(act64[t]);
                        const __m256i a1 = _mm512_extracti64x4_epi64(act64[t], 1);
                        asum0[t] = hsum_epi32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, a0), ones16));
                        asum1[t] = hsum_epi32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, a1), ones16));
                    }
                }
                if (b + 9 < blocks) {
                    const size_t pf_off = (size_t)(b + 8) * 18;
                    _mm_prefetch((const char *)(rows[0] + pf_off), _MM_HINT_T0);
                    _mm_prefetch((const char *)(rows[1] + pf_off), _MM_HINT_T0);
                }
                const __m512i zero512 = _mm512_setzero_si512();
                const size_t boff0 = (size_t)b * 18;
                for (int r = 0; r < 2; r++) {
                    const uint8_t *p0 = rows[r] + boff0;
                    const uint8_t *p1 = p0 + 18;
                    uint16_t hs0, hs1;
                    memcpy(&hs0, p0, 2);
                    memcpy(&hs1, p1, 2);
                    const float w0 = qwn_block_scale_f32(hs0);
                    const float w1 = qwn_block_scale_f32(hs1);
                    const __m512 w_vec = qwn_set_2x256_ps(w0, w1);
                    const __m512i q4_64 = unpack_q4_0_pair_avx512(p0 + 2, p1 + 2);
                    for (int t = 0; t < tm; t++) {
                        const __m512i dot64 = _mm512_dpbusd_epi32(zero512, q4_64, act64[t]);
                        acc[r][t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot64), w_vec, acc[r][t]);
                        bias[r][t] += 8.0f * (w0 * (float)asum0[t] + w1 * (float)asum1[t]);
                    }
                }
            }
            if (b < blocks) {
                __m256i act[8];
                int32_t asum[8];
                for (int t = 0; t < tm; t++) {
                    act[t] = _mm256_loadu_si256((const __m256i *)(q8_ptrs[t] + (size_t)b * 32));
                    asum[t] = asum_ptrs[t]
                        ? asum_ptrs[t][b]
                        : hsum_epi32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, act[t]), ones16));
                }
                const size_t boff = (size_t)b * 18;
                for (int r = 0; r < 2; r++) {
                    const uint8_t *p = rows[r] + boff;
                    uint16_t hs;
                    memcpy(&hs, p, 2);
                    const float w = qwn_block_scale_f32(hs);
                    const __m256 wv = _mm256_set1_ps(w);
                    const __m256i q4 = unpack_q4_0_natural_avx2(p + 2);
                    for (int t = 0; t < tm; t++) {
                        const __m256i dot32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q4, act[t]);
                        __m256 lo = _mm256_mul_ps(_mm256_cvtepi32_ps(dot32), wv);
                        acc[r][t] = _mm512_add_ps(acc[r][t], _mm512_zextps256_ps512(lo));
                        bias[r][t] += 8.0f * w * (float)asum[t];
                    }
                }
            }
            for (int r = 0; r < 2; r++)
                for (int t = 0; t < tm; t++)
                    outs[t][n + r] = (hsum_ps_avx512(acc[r][t]) - bias[r][t]) * x_scales[t];
        }
    } else {
    for (; n + 4 <= N; n += 4) {
        const uint8_t *rows[4];
        __m512 acc[4][4];
        float bias[4][4];
        for (int r = 0; r < 4; r++) {
            rows[r] = raw + (size_t)(n + r) * row_bytes;
            for (int t = 0; t < tm; t++) {
                acc[r][t] = _mm512_setzero_ps();
                bias[r][t] = 0.0f;
            }
        }
        int b = 0;
        for (; b + 1 < blocks; b += 2) {
            __m512i act64[4];
            int32_t asum0[4], asum1[4];
            for (int t = 0; t < tm; t++) {
                act64[t] = _mm512_loadu_si512((const void *)(q8_ptrs[t] + (size_t)b * 32));
                if (asum_ptrs[t]) {
                    asum0[t] = asum_ptrs[t][b];
                    asum1[t] = asum_ptrs[t][b + 1];
                } else {
                    const __m256i a0 = _mm512_castsi512_si256(act64[t]);
                    const __m256i a1 = _mm512_extracti64x4_epi64(act64[t], 1);
                    asum0[t] = hsum_epi32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, a0), ones16));
                    asum1[t] = hsum_epi32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, a1), ones16));
                }
            }
            if (b + 9 < blocks) {
                const size_t pf_off = (size_t)(b + 8) * 18;
                for (int r = 0; r < 4; r++)
                    _mm_prefetch((const char *)(rows[r] + pf_off), _MM_HINT_T0);
            }
            const __m512i zero512 = _mm512_setzero_si512();
            const size_t boff0 = (size_t)b * 18;
            for (int r = 0; r < 4; r++) {
                const uint8_t *p0 = rows[r] + boff0;
                const uint8_t *p1 = p0 + 18;
                uint16_t hs0, hs1;
                memcpy(&hs0, p0, 2);
                memcpy(&hs1, p1, 2);
                const float w0 = qwn_block_scale_f32(hs0);
                const float w1 = qwn_block_scale_f32(hs1);
                const __m512 w_vec = qwn_set_2x256_ps(w0, w1);
                const __m512i q4_64 = unpack_q4_0_pair_avx512(p0 + 2, p1 + 2);
                for (int t = 0; t < tm; t++) {
                    const __m512i dot64 = _mm512_dpbusd_epi32(zero512, q4_64, act64[t]);
                    acc[r][t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot64), w_vec, acc[r][t]);
                    bias[r][t] += 8.0f * (w0 * (float)asum0[t] + w1 * (float)asum1[t]);
                }
            }
        }
        if (b < blocks) {
            __m256i act[4];
            int32_t asum[4];
            for (int t = 0; t < tm; t++) {
                act[t] = _mm256_loadu_si256((const __m256i *)(q8_ptrs[t] + (size_t)b * 32));
                asum[t] = asum_ptrs[t]
                    ? asum_ptrs[t][b]
                    : hsum_epi32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, act[t]), ones16));
            }
            const size_t boff = (size_t)b * 18;
            for (int r = 0; r < 4; r++) {
                const uint8_t *p = rows[r] + boff;
                uint16_t hs;
                memcpy(&hs, p, 2);
                const float w = qwn_block_scale_f32(hs);
                const __m256 wv = _mm256_set1_ps(w);
                const __m256i q4 = unpack_q4_0_natural_avx2(p + 2);
                for (int t = 0; t < tm; t++) {
                    const __m256i dot32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q4, act[t]);
                    __m256 lo = _mm256_mul_ps(_mm256_cvtepi32_ps(dot32), wv);
                    acc[r][t] = _mm512_add_ps(acc[r][t], _mm512_zextps256_ps512(lo));
                    bias[r][t] += 8.0f * w * (float)asum[t];
                }
            }
        }
        for (int r = 0; r < 4; r++)
            for (int t = 0; t < tm; t++)
                outs[t][n + r] = (hsum_ps_avx512(acc[r][t]) - bias[r][t]) * x_scales[t];
    }
    }
    for (; n < N; n++) {
        const uint8_t *row = raw + (size_t)n * row_bytes;
        __m512 acc[8];
        float bias[8];
        for (int t = 0; t < tm; t++) {
            acc[t] = _mm512_setzero_ps();
            bias[t] = 0.0f;
        }
        int b = 0;
        for (; b + 1 < blocks; b += 2) {
            const uint8_t *p0 = row + (size_t)b * 18;
            const uint8_t *p1 = p0 + 18;
            uint16_t hs0, hs1;
            memcpy(&hs0, p0, 2);
            memcpy(&hs1, p1, 2);
            const float w0 = qwn_block_scale_f32(hs0);
            const float w1 = qwn_block_scale_f32(hs1);
            const __m512 w_vec = qwn_set_2x256_ps(w0, w1);
            const __m512i q4_64 = unpack_q4_0_pair_avx512(p0 + 2, p1 + 2);
            for (int t = 0; t < tm; t++) {
                const __m512i act64 = _mm512_loadu_si512((const void *)(q8_ptrs[t] + (size_t)b * 32));
                int32_t asum0, asum1;
                if (asum_ptrs[t]) {
                    asum0 = asum_ptrs[t][b];
                    asum1 = asum_ptrs[t][b + 1];
                } else {
                    const __m256i a0 = _mm512_castsi512_si256(act64);
                    const __m256i a1 = _mm512_extracti64x4_epi64(act64, 1);
                    asum0 = hsum_epi32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, a0), ones16));
                    asum1 = hsum_epi32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, a1), ones16));
                }
                const __m512i dot64 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q4_64, act64);
                acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot64), w_vec, acc[t]);
                bias[t] += 8.0f * (w0 * (float)asum0 + w1 * (float)asum1);
            }
        }
        if (b < blocks) {
            const uint8_t *p = row + (size_t)b * 18;
            uint16_t hs;
            memcpy(&hs, p, 2);
            const float w = qwn_block_scale_f32(hs);
            const __m256 wv = _mm256_set1_ps(w);
            const __m256i q4 = unpack_q4_0_natural_avx2(p + 2);
            for (int t = 0; t < tm; t++) {
                const __m256i act = _mm256_loadu_si256((const __m256i *)(q8_ptrs[t] + (size_t)b * 32));
                int32_t asum = asum_ptrs[t]
                    ? asum_ptrs[t][b]
                    : hsum_epi32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, act), ones16));
                const __m256i dot32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q4, act);
                __m256 lo = _mm256_mul_ps(_mm256_cvtepi32_ps(dot32), wv);
                acc[t] = _mm512_add_ps(acc[t], _mm512_zextps256_ps512(lo));
                bias[t] += 8.0f * w * (float)asum;
            }
        }
        for (int t = 0; t < tm; t++)
            outs[t][n] = (hsum_ps_avx512(acc[t]) - bias[t]) * x_scales[t];
    }
}
#endif /* QWN_AVX512_RUNTIME_COMPILED */

#if defined(__AVX2__)
static void qwn_gemm_q4_0_chunk_avx2(const uint8_t *raw,
                                     const int8_t *const *q8_ptrs,
                                     const int32_t *const *asum_ptrs,
                                     const float *x_scales,
                                     int tm, int blocks, int N,
                                     size_t row_bytes,
                                     float *const *outs) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i ones8 = _mm256_set1_epi8(1);
    int n = 0;
    for (; n + 4 <= N; n += 4) {
        const uint8_t *rows[4];
        __m256 acc[4][4];
        float bias[4][4];
        for (int r = 0; r < 4; r++) {
            rows[r] = raw + (size_t)(n + r) * row_bytes;
            for (int t = 0; t < tm; t++) {
                acc[r][t] = _mm256_setzero_ps();
                bias[r][t] = 0.0f;
            }
        }
        for (int b = 0; b < blocks; b++) {
            __m256i act[4];
            int32_t asum[4];
            for (int t = 0; t < tm; t++) {
                act[t] = _mm256_loadu_si256((const __m256i *)(q8_ptrs[t] + (size_t)b * 32));
                asum[t] = asum_ptrs[t]
                    ? asum_ptrs[t][b]
                    : hsum_epi32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, act[t]), ones16));
            }
            if (b + 4 < blocks) {
                const size_t pf_off = (size_t)(b + 4) * 18;
                for (int r = 0; r < 4; r++)
                    _mm_prefetch((const char *)(rows[r] + pf_off), _MM_HINT_T0);
            }
            const size_t boff = (size_t)b * 18;
            for (int r = 0; r < 4; r++) {
                const uint8_t *p = rows[r] + boff;
                uint16_t hs;
                memcpy(&hs, p, 2);
                const float w = qwn_block_scale_f32(hs);
                const __m256i q4 = unpack_q4_0_natural_avx2(p + 2);
                for (int t = 0; t < tm; t++) {
                    const float sd = w * x_scales[t];
                    const __m256i dot32 = _mm256_madd_epi16(_mm256_maddubs_epi16(q4, act[t]), ones16);
                    acc[r][t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot32), _mm256_set1_ps(sd), acc[r][t]);
                    bias[r][t] += 8.0f * sd * (float)asum[t];
                }
            }
        }
        for (int r = 0; r < 4; r++)
            for (int t = 0; t < tm; t++)
                outs[t][n + r] = hsum_ps_avx2(acc[r][t]) - bias[r][t];
    }
    for (; n < N; n++) {
        const uint8_t *row = raw + (size_t)n * row_bytes;
        __m256 acc[4];
        float bias[4];
        for (int t = 0; t < tm; t++) {
            acc[t] = _mm256_setzero_ps();
            bias[t] = 0.0f;
        }
        for (int b = 0; b < blocks; b++) {
            const uint8_t *p = row + (size_t)b * 18;
            uint16_t hs;
            memcpy(&hs, p, 2);
            const float w = qwn_block_scale_f32(hs);
            const __m256i q4 = unpack_q4_0_natural_avx2(p + 2);
            for (int t = 0; t < tm; t++) {
                const __m256i act = _mm256_loadu_si256((const __m256i *)(q8_ptrs[t] + (size_t)b * 32));
                int32_t asum = asum_ptrs[t]
                    ? asum_ptrs[t][b]
                    : hsum_epi32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, act), ones16));
                const float sd = w * x_scales[t];
                const __m256i dot32 = _mm256_madd_epi16(_mm256_maddubs_epi16(q4, act), ones16);
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot32), _mm256_set1_ps(sd), acc[t]);
                bias[t] += 8.0f * sd * (float)asum;
            }
        }
        for (int t = 0; t < tm; t++)
            outs[t][n] = hsum_ps_avx2(acc[t]) - bias[t];
    }
}
#endif

/* Q4_0 dequantizing GEMV for M=1: four output rows consume each quantized
 * activation block. Every block accumulates directly into per-row float
 * vector lanes, so the only horizontal reduction happens once per finished
 * row instead of twice per block, and the 8*sum(q8) bias term comes from the
 * per-token activation sums instead of a second per-row reduction. */
#define QWN_Q4_0_ROW_BLOCK 4

static void qwn_gemv_q4_0_rows(const uint8_t *raw, const int8_t *q8,
                               const int32_t *activation_sums,
                               float x_scale, int blocks, int N,
                               size_t row_bytes, float *out) {
#if QWN_AVX512_RUNTIME_COMPILED
    const QwnCpuFeatures *cpu = qwn_get_cpu_features();
    if (cpu && cpu->forced_mode != 1 && cpu->forced_mode != 2 &&
        cpu->has_avx512f && cpu->has_avx512bw && cpu->has_avx512vl &&
        cpu->has_avx512_vnni) {
        qwn_gemv_q4_0_rows_avx512_vnni(raw, q8, activation_sums, x_scale,
                                       blocks, N, row_bytes, out);
        return;
    }
#endif
#if defined(__AVX2__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i ones8 = _mm256_set1_epi8(1);
    int n = 0;
    for (; n + QWN_Q4_0_ROW_BLOCK <= N; n += QWN_Q4_0_ROW_BLOCK) {
        const uint8_t *rows[QWN_Q4_0_ROW_BLOCK];
        __m256 acc[QWN_Q4_0_ROW_BLOCK];
        float bias[QWN_Q4_0_ROW_BLOCK];
        for (int r = 0; r < QWN_Q4_0_ROW_BLOCK; r++) {
            rows[r] = raw + (size_t)(n + r) * row_bytes;
            acc[r] = _mm256_setzero_ps();
            bias[r] = 0.0f;
        }
        for (int b = 0; b < blocks; b++) {
            const __m256i act = _mm256_loadu_si256((const __m256i *)(q8 + (size_t)b * 32));
            int32_t act_sum;
            if (activation_sums) {
                act_sum = activation_sums[b];
            } else {
                __m256i sa16 = _mm256_maddubs_epi16(ones8, act);
                act_sum = hsum_epi32_avx2(_mm256_madd_epi16(sa16, ones16));
            }
            if (b + 4 < blocks) {
                const size_t pf_off = (size_t)(b + 4) * 18;
                for (int r = 0; r < QWN_Q4_0_ROW_BLOCK; r++)
                    _mm_prefetch((const char *)(rows[r] + pf_off), _MM_HINT_T0);
            }
            for (int r = 0; r < QWN_Q4_0_ROW_BLOCK; r++) {
                const uint8_t *p = rows[r] + (size_t)b * 18;
                uint16_t hs;
                memcpy(&hs, p, 2);
                const float sd = qwn_block_scale_f32(hs) * x_scale;
                const __m256i q4 = unpack_q4_0_natural_avx2(p + 2);
                const __m256i dot32 =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(q4, act), ones16);
                acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot32),
                                         _mm256_set1_ps(sd), acc[r]);
                bias[r] += 8.0f * sd * (float)act_sum;
            }
        }
        for (int r = 0; r < QWN_Q4_0_ROW_BLOCK; r++)
            out[n + r] = hsum_ps_avx2(acc[r]) - bias[r];
    }
    for (; n < N; n++) {
        const uint8_t *row = raw + (size_t)n * row_bytes;
        __m256 acc = _mm256_setzero_ps();
        float bias = 0.0f;
        for (int b = 0; b < blocks; b++) {
            const uint8_t *p = row + (size_t)b * 18;
            const __m256i act = _mm256_loadu_si256((const __m256i *)(q8 + (size_t)b * 32));
            int32_t act_sum;
            if (activation_sums) {
                act_sum = activation_sums[b];
            } else {
                __m256i sa16 = _mm256_maddubs_epi16(ones8, act);
                act_sum = hsum_epi32_avx2(_mm256_madd_epi16(sa16, ones16));
            }
            uint16_t hs;
            memcpy(&hs, p, 2);
            const float sd = qwn_block_scale_f32(hs) * x_scale;
            const __m256i q4 = unpack_q4_0_natural_avx2(p + 2);
            const __m256i dot32 =
                _mm256_madd_epi16(_mm256_maddubs_epi16(q4, act), ones16);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot32), _mm256_set1_ps(sd), acc);
            bias += 8.0f * sd * (float)act_sum;
        }
        out[n] = hsum_ps_avx2(acc) - bias;
    }
#else
    for (int n = 0; n < N; n++) {
        const uint8_t *row = raw + (size_t)n * row_bytes;
        float sum = 0.0f;
        for (int b = 0; b < blocks; b++) {
            sum += dot_q4_q8_block(row + (size_t)b * 18, q8 + (size_t)b * 32, 32) * x_scale;
        }
        out[n] = sum;
    }
#endif
}

/* Q8_0 dequantizing GEMV for M=1.
 *
 * Q8_0 blocks are 32 signed int8 weights behind one fp16 scale. This kernel
 * keeps the activation vector in fp32 and the weight in int8: it does not
 * quantize activations, so it preserves the existing Q8_0 numerics (per-block
 * scale applied to that block's own products) and only changes the summation
 * order. Four output rows share one scaled activation block, each row's 32
 * products accumulate into two 8-lane float vectors, and the only horizontal
 * reduction is one per finished row.
 */
#define QWN_Q8_0_ROW_BLOCK 4

static void qwn_gemv_q8_0_rows_scalar(const uint8_t *raw, const float *x,
                                      int blocks, int N, size_t row_bytes,
                                      float *out) {
    for (int n = 0; n < N; n++) {
        const uint8_t *row = raw + (size_t)n * row_bytes;
        double acc = 0.0;
        for (int b = 0; b < blocks; b++) {
            const uint8_t *p = row + (size_t)b * 34;
            uint16_t hs;
            memcpy(&hs, p, 2);
            const double d = (double)half_to_float(hs);
            const int8_t *q = (const int8_t *)(p + 2);
            double block_acc = 0.0;
            for (int i = 0; i < 32; i++)
                block_acc += (double)x[b * 32 + i] * (double)q[i];
            acc += block_acc * d;
        }
        out[n] = (float)acc;
    }
}

static inline int qwn_omp_chunk_size(int N, int blocks) {
    if ((size_t)N * (size_t)blocks < 2048ULL || N <= 32) return N;
    if (N >= 1024) return 64;
    if (N >= 256) return 32;
    return 16;
}

#if QWN_AVX512_RUNTIME_COMPILED
/* Q8_0 dequantizing GEMV on AVX-512F + AVX-512BW: 16 int8->fp32 lanes per
 * instruction, 8 output rows in ZMM registers with software L1 prefetching.
 * Keeps activations in exact fp32 so numeric output stays within <=2e-5 of
 * the scalar/AVX2 reference. */
__attribute__((target("avx512f,avx512bw,f16c,fma")))
static void qwn_gemv_q8_0_rows_avx512(const uint8_t *raw, const float *x,
                                      int blocks, int N, size_t row_bytes,
                                      float *out) {
    int n = 0;
    for (; n + 8 <= N; n += 8) {
        const uint8_t *rows[8];
        __m512 acc[8];
        for (int r = 0; r < 8; r++) {
            rows[r] = raw + (size_t)(n + r) * row_bytes;
            acc[r] = _mm512_setzero_ps();
        }
        for (int b = 0; b < blocks; b++) {
            const float *xb = x + (size_t)b * 32;
            const __m512 xb0 = _mm512_loadu_ps(xb);
            const __m512 xb1 = _mm512_loadu_ps(xb + 16);
            if (b + 4 < blocks) {
                const size_t pf_off = (size_t)(b + 4) * 34;
                for (int r = 0; r < 8; r++)
                    _mm_prefetch((const char *)(rows[r] + pf_off), _MM_HINT_T0);
            }
            const size_t boff = (size_t)b * 34;
            for (int r = 0; r < 8; r++) {
                const uint8_t *p = rows[r] + boff;
                uint16_t hs;
                memcpy(&hs, p, 2);
                const __m512 d = _mm512_set1_ps(qwn_block_scale_f32(hs));
                const __m512 w0 = _mm512_cvtepi32_ps(
                    _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(p + 2))));
                const __m512 w1 = _mm512_cvtepi32_ps(
                    _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(p + 18))));
                __m512 prod = _mm512_mul_ps(w0, xb0);
                prod = _mm512_fmadd_ps(w1, xb1, prod);
                acc[r] = _mm512_fmadd_ps(prod, d, acc[r]);
            }
        }
        for (int r = 0; r < 8; r++)
            out[n + r] = hsum_ps_avx512(acc[r]);
    }
    for (; n < N; n++) {
        const uint8_t *row = raw + (size_t)n * row_bytes;
        __m512 acc = _mm512_setzero_ps();
        for (int b = 0; b < blocks; b++) {
            const float *xb = x + (size_t)b * 32;
            const uint8_t *p = row + (size_t)b * 34;
            uint16_t hs;
            memcpy(&hs, p, 2);
            const __m512 d = _mm512_set1_ps(qwn_block_scale_f32(hs));
            const __m512 w0 = _mm512_cvtepi32_ps(
                _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(p + 2))));
            const __m512 w1 = _mm512_cvtepi32_ps(
                _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(p + 18))));
            __m512 prod = _mm512_mul_ps(w0, _mm512_loadu_ps(xb));
            prod = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xb + 16), prod);
            acc = _mm512_fmadd_ps(prod, d, acc);
        }
        out[n] = hsum_ps_avx512(acc);
    }
}

/* Batched Q8_0 microkernel: unpacks each weight block once across tm<=4 tokens. */
__attribute__((target("avx512f,avx512bw,f16c,fma")))
static void qwn_gemm_q8_0_chunk_avx512(const uint8_t *raw,
                                       const float *const *xs, int tm,
                                       int blocks, int N, size_t row_bytes,
                                       float *const *outs) {
    int n = 0;
    if (tm > 4) {
        for (; n + 2 <= N; n += 2) {
            const uint8_t *rows[2] = { raw + (size_t)n * row_bytes, raw + (size_t)(n + 1) * row_bytes };
            __m512 acc[2][8];
            for (int r = 0; r < 2; r++)
                for (int t = 0; t < tm; t++) acc[r][t] = _mm512_setzero_ps();
            for (int b = 0; b < blocks; b++) {
                __m512 xlo[8], xhi[8];
                for (int t = 0; t < tm; t++) {
                    const float *xb = xs[t] + (size_t)b * 32;
                    xlo[t] = _mm512_loadu_ps(xb);
                    xhi[t] = _mm512_loadu_ps(xb + 16);
                }
                if (b + 4 < blocks) {
                    const size_t pf_off = (size_t)(b + 4) * 34;
                    _mm_prefetch((const char *)(rows[0] + pf_off), _MM_HINT_T0);
                    _mm_prefetch((const char *)(rows[1] + pf_off), _MM_HINT_T0);
                }
                const size_t boff = (size_t)b * 34;
                for (int r = 0; r < 2; r++) {
                    const uint8_t *p = rows[r] + boff;
                    uint16_t hs;
                    memcpy(&hs, p, 2);
                    const __m512 d = _mm512_set1_ps(qwn_block_scale_f32(hs));
                    const __m512 w0 = _mm512_cvtepi32_ps(
                        _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(p + 2))));
                    const __m512 w1 = _mm512_cvtepi32_ps(
                        _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(p + 18))));
                    for (int t = 0; t < tm; t++) {
                        __m512 prod = _mm512_mul_ps(w0, xlo[t]);
                        prod = _mm512_fmadd_ps(w1, xhi[t], prod);
                        acc[r][t] = _mm512_fmadd_ps(prod, d, acc[r][t]);
                    }
                }
            }
            for (int r = 0; r < 2; r++)
                for (int t = 0; t < tm; t++)
                    outs[t][n + r] = hsum_ps_avx512(acc[r][t]);
        }
    } else {
    for (; n + 4 <= N; n += 4) {
        const uint8_t *rows[4];
        __m512 acc[4][4];
        for (int r = 0; r < 4; r++) {
            rows[r] = raw + (size_t)(n + r) * row_bytes;
            for (int t = 0; t < tm; t++) acc[r][t] = _mm512_setzero_ps();
        }
        for (int b = 0; b < blocks; b++) {
            __m512 xlo[4], xhi[4];
            for (int t = 0; t < tm; t++) {
                const float *xb = xs[t] + (size_t)b * 32;
                xlo[t] = _mm512_loadu_ps(xb);
                xhi[t] = _mm512_loadu_ps(xb + 16);
            }
            if (b + 4 < blocks) {
                const size_t pf_off = (size_t)(b + 4) * 34;
                for (int r = 0; r < 4; r++)
                    _mm_prefetch((const char *)(rows[r] + pf_off), _MM_HINT_T0);
            }
            const size_t boff = (size_t)b * 34;
            for (int r = 0; r < 4; r++) {
                const uint8_t *p = rows[r] + boff;
                uint16_t hs;
                memcpy(&hs, p, 2);
                const __m512 d = _mm512_set1_ps(qwn_block_scale_f32(hs));
                const __m512 w0 = _mm512_cvtepi32_ps(
                    _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(p + 2))));
                const __m512 w1 = _mm512_cvtepi32_ps(
                    _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(p + 18))));
                for (int t = 0; t < tm; t++) {
                    __m512 prod = _mm512_mul_ps(w0, xlo[t]);
                    prod = _mm512_fmadd_ps(w1, xhi[t], prod);
                    acc[r][t] = _mm512_fmadd_ps(prod, d, acc[r][t]);
                }
            }
        }
        for (int r = 0; r < 4; r++)
            for (int t = 0; t < tm; t++)
                outs[t][n + r] = hsum_ps_avx512(acc[r][t]);
    }
    }
    for (; n < N; n++) {
        const uint8_t *row = raw + (size_t)n * row_bytes;
        __m512 acc[8];
        for (int t = 0; t < tm; t++) acc[t] = _mm512_setzero_ps();
        for (int b = 0; b < blocks; b++) {
            const uint8_t *p = row + (size_t)b * 34;
            uint16_t hs;
            memcpy(&hs, p, 2);
            const __m512 d = _mm512_set1_ps(qwn_block_scale_f32(hs));
            const __m512 w0 = _mm512_cvtepi32_ps(
                _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(p + 2))));
            const __m512 w1 = _mm512_cvtepi32_ps(
                _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(p + 18))));
            for (int t = 0; t < tm; t++) {
                const float *xb = xs[t] + (size_t)b * 32;
                __m512 prod = _mm512_mul_ps(w0, _mm512_loadu_ps(xb));
                prod = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xb + 16), prod);
                acc[t] = _mm512_fmadd_ps(prod, d, acc[t]);
            }
        }
        for (int t = 0; t < tm; t++)
            outs[t][n] = hsum_ps_avx512(acc[t]);
    }
}
#endif

static void qwn_gemv_q8_0_rows(const uint8_t *raw, const float *x,
                               int blocks, int N, size_t row_bytes,
                               float *out) {
#if QWN_AVX512_RUNTIME_COMPILED
    const QwnCpuFeatures *cpu = qwn_get_cpu_features();
    if (cpu && cpu->forced_mode != 1 && cpu->forced_mode != 2 &&
        cpu->has_avx512f && cpu->has_avx512bw) {
        qwn_gemv_q8_0_rows_avx512(raw, x, blocks, N, row_bytes, out);
        return;
    }
#endif
#if defined(__AVX2__) && defined(__F16C__)
    int n = 0;
    for (; n + QWN_Q8_0_ROW_BLOCK <= N; n += QWN_Q8_0_ROW_BLOCK) {
        const uint8_t *rows[QWN_Q8_0_ROW_BLOCK];
        __m256 acc0[QWN_Q8_0_ROW_BLOCK];
        __m256 acc1[QWN_Q8_0_ROW_BLOCK];
        for (int r = 0; r < QWN_Q8_0_ROW_BLOCK; r++) {
            rows[r] = raw + (size_t)(n + r) * row_bytes;
            acc0[r] = _mm256_setzero_ps();
            acc1[r] = _mm256_setzero_ps();
        }
        for (int b = 0; b < blocks; b++) {
            const float *xb = x + (size_t)b * 32;
            const __m256 xb0 = _mm256_loadu_ps(xb);
            const __m256 xb1 = _mm256_loadu_ps(xb + 8);
            const __m256 xb2 = _mm256_loadu_ps(xb + 16);
            const __m256 xb3 = _mm256_loadu_ps(xb + 24);
            for (int r = 0; r < QWN_Q8_0_ROW_BLOCK; r++) {
                const uint8_t *p = rows[r] + (size_t)b * 34;
                uint16_t hs;
                memcpy(&hs, p, 2);
                const __m256 d = _mm256_set1_ps(
                    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)hs))));
                const __m256i w0 = _mm256_cvtepi8_epi32(
                    _mm_loadl_epi64((const __m128i *)(p + 2)));
                const __m256i w1 = _mm256_cvtepi8_epi32(
                    _mm_loadl_epi64((const __m128i *)(p + 10)));
                const __m256i w2 = _mm256_cvtepi8_epi32(
                    _mm_loadl_epi64((const __m128i *)(p + 18)));
                const __m256i w3 = _mm256_cvtepi8_epi32(
                    _mm_loadl_epi64((const __m128i *)(p + 26)));
                __m256 p0 = _mm256_mul_ps(_mm256_cvtepi32_ps(w0), xb0);
                __m256 p1 = _mm256_mul_ps(_mm256_cvtepi32_ps(w1), xb1);
                p0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(w2), xb2, p0);
                p1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(w3), xb3, p1);
                acc0[r] = _mm256_fmadd_ps(_mm256_add_ps(p0, p1), d, acc0[r]);
            }
        }
        for (int r = 0; r < QWN_Q8_0_ROW_BLOCK; r++)
            out[n + r] = hsum_ps_avx2(_mm256_add_ps(acc0[r], acc1[r]));
    }
    for (; n < N; n++) {
        const uint8_t *row = raw + (size_t)n * row_bytes;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (int b = 0; b < blocks; b++) {
            const float *xb = x + (size_t)b * 32;
            const uint8_t *p = row + (size_t)b * 34;
            uint16_t hs;
            memcpy(&hs, p, 2);
            const __m256 d = _mm256_set1_ps(
                _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)hs))));
            const __m256i w0 = _mm256_cvtepi8_epi32(
                _mm_loadl_epi64((const __m128i *)(p + 2)));
            const __m256i w1 = _mm256_cvtepi8_epi32(
                _mm_loadl_epi64((const __m128i *)(p + 10)));
            const __m256i w2 = _mm256_cvtepi8_epi32(
                _mm_loadl_epi64((const __m128i *)(p + 18)));
            const __m256i w3 = _mm256_cvtepi8_epi32(
                _mm_loadl_epi64((const __m128i *)(p + 26)));
            __m256 p0 = _mm256_mul_ps(_mm256_cvtepi32_ps(w0), _mm256_loadu_ps(xb));
            __m256 p1 = _mm256_mul_ps(_mm256_cvtepi32_ps(w1), _mm256_loadu_ps(xb + 8));
            p0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(w2), _mm256_loadu_ps(xb + 16), p0);
            p1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(w3), _mm256_loadu_ps(xb + 24), p1);
            acc0 = _mm256_fmadd_ps(_mm256_add_ps(p0, p1), d, acc0);
        }
        out[n] = hsum_ps_avx2(_mm256_add_ps(acc0, acc1));
    }
#else
    qwn_gemv_q8_0_rows_scalar(raw, x, blocks, N, row_bytes, out);
#endif
}

/* Opt-in VNNI activation quantizer.  Q8_0 weights are exact int8; only the
 * fp32 activation row is rounded, one symmetric int8 scale per 32 values.
 * For a block s = max|x|/127, hence |x_i - s*q_i| <= s/2. */
#if QWN_Q8_0_VNNI_COMPILED
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,avxvnni,f16c,fma")))
#endif
/* Two-stage residual int8 quantization for AVX-VNNI Q8_0 activation blocks:
 *   x ~= s1 * q1 + s2 * q2
 * Eliminates outlier-channel quantization collapse while reading weight blocks
 * only once inside qwn_gemv_q8_0_rows_vnni (~15-bit effective dynamic range). */
static void qwn_quantize_q8_0_vnni(const float *x, int K, int blocks,
                                   int8_t *q1, float *s1_out, int32_t *sum1_out,
                                   int8_t *q2, float *s2_out, int32_t *sum2_out) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 vhi = _mm256_set1_ps(127.0f);
    const __m256 vlo = _mm256_set1_ps(-127.0f);
    const __m256i ones8 = _mm256_set1_epi8(1);
    for (int b = 0; b < blocks; b++) {
        const int start = b * 32;
        int valid = K - start;
        if (valid > 32) valid = 32;
        if (valid == 32) {
            const float *xp = x + start;
            const __m256 x0 = _mm256_loadu_ps(xp);
            const __m256 x1 = _mm256_loadu_ps(xp + 8);
            const __m256 x2 = _mm256_loadu_ps(xp + 16);
            const __m256 x3 = _mm256_loadu_ps(xp + 24);
            __m256 vmax = _mm256_max_ps(
                _mm256_max_ps(_mm256_andnot_ps(sign_mask, x0), _mm256_andnot_ps(sign_mask, x1)),
                _mm256_max_ps(_mm256_andnot_ps(sign_mask, x2), _mm256_andnot_ps(sign_mask, x3)));
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
            const float amax = _mm_cvtss_f32(m128);
            const float scale1 = amax > 1e-30f ? amax * (1.0f / 127.0f) : 0.0f;
            const __m256 vinv1 = _mm256_set1_ps(amax > 1e-30f ? (127.0f / amax) : 0.0f);
            const __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x0, vinv1), vlo), vhi));
            const __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x1, vinv1), vlo), vhi));
            const __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x2, vinv1), vlo), vhi));
            const __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x3, vinv1), vlo), vhi));
            const __m256i p01 = _mm256_packs_epi32(i0, i1);
            const __m256i p23 = _mm256_packs_epi32(i2, i3);
            const __m256i p0123 = _mm256_packs_epi16(p01, p23);
            const __m256i qvec1 = _mm256_permutevar8x32_epi32(
                p0123, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            _mm256_storeu_si256((__m256i *)(q1 + start), qvec1);
            const __m256i sum32_1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ones8, qvec1);
            s1_out[b] = scale1;
            sum1_out[b] = hsum_epi32_avx2(sum32_1);

            /* Stage 2: quantize exact residual r = x - scale1 * q1 */
            const __m256 vs1 = _mm256_set1_ps(scale1);
            const __m256 r0 = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(i0), vs1, x0);
            const __m256 r1 = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(i1), vs1, x1);
            const __m256 r2 = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(i2), vs1, x2);
            const __m256 r3 = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(i3), vs1, x3);
            __m256 rmaxv = _mm256_max_ps(
                _mm256_max_ps(_mm256_andnot_ps(sign_mask, r0), _mm256_andnot_ps(sign_mask, r1)),
                _mm256_max_ps(_mm256_andnot_ps(sign_mask, r2), _mm256_andnot_ps(sign_mask, r3)));
            __m128 rm128 = _mm_max_ps(_mm256_castps256_ps128(rmaxv), _mm256_extractf128_ps(rmaxv, 1));
            rm128 = _mm_max_ps(rm128, _mm_movehl_ps(rm128, rm128));
            rm128 = _mm_max_ss(rm128, _mm_shuffle_ps(rm128, rm128, 1));
            const float rmax = _mm_cvtss_f32(rm128);
            const float scale2 = rmax > 1e-30f ? rmax * (1.0f / 127.0f) : 0.0f;
            if (scale2 > 0.0f) {
                const __m256 vinv2 = _mm256_set1_ps(127.0f / rmax);
                const __m256i j0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(r0, vinv2), vlo), vhi));
                const __m256i j1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(r1, vinv2), vlo), vhi));
                const __m256i j2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(r2, vinv2), vlo), vhi));
                const __m256i j3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(r3, vinv2), vlo), vhi));
                const __m256i rp01 = _mm256_packs_epi32(j0, j1);
                const __m256i rp23 = _mm256_packs_epi32(j2, j3);
                const __m256i rp0123 = _mm256_packs_epi16(rp01, rp23);
                const __m256i qvec2 = _mm256_permutevar8x32_epi32(
                    rp0123, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
                _mm256_storeu_si256((__m256i *)(q2 + start), qvec2);
                const __m256i sum32_2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ones8, qvec2);
                s2_out[b] = scale2;
                sum2_out[b] = hsum_epi32_avx2(sum32_2);
            } else {
                _mm256_storeu_si256((__m256i *)(q2 + start), _mm256_setzero_si256());
                s2_out[b] = 0.0f;
                sum2_out[b] = 0;
            }
            continue;
        }
        float amax = 0.0f;
        for (int i = 0; i < valid; i++) {
            float a = fabsf(x[start + i]);
            if (a > amax) amax = a;
        }
        const float scale1 = amax > 0.0f ? amax / 127.0f : 0.0f;
        const float inv1 = scale1 > 0.0f ? (1.0f / scale1) : 0.0f;
        int32_t sum1 = 0;
        int8_t *qb1 = q1 + start;
        float res[32];
        float rmax = 0.0f;
        for (int i = 0; i < valid; i++) {
            float v = x[start + i] * inv1;
            if (v > 127.0f) v = 127.0f;
            if (v < -127.0f) v = -127.0f;
            int iv = (int)lrintf(v);
            qb1[i] = (int8_t)iv;
            sum1 += iv;
            float r = x[start + i] - scale1 * (float)iv;
            res[i] = r;
            float ra = fabsf(r);
            if (ra > rmax) rmax = ra;
        }
        for (int i = valid; i < 32; i++) { qb1[i] = 0; res[i] = 0.0f; }
        s1_out[b] = scale1;
        sum1_out[b] = sum1;
        const float scale2 = rmax > 0.0f ? rmax / 127.0f : 0.0f;
        const float inv2 = scale2 > 0.0f ? (1.0f / scale2) : 0.0f;
        int32_t sum2 = 0;
        int8_t *qb2 = q2 + start;
        for (int i = 0; i < valid; i++) {
            float v = res[i] * inv2;
            if (v > 127.0f) v = 127.0f;
            if (v < -127.0f) v = -127.0f;
            int iv = (int)lrintf(v);
            qb2[i] = (int8_t)iv;
            sum2 += iv;
        }
        for (int i = valid; i < 32; i++) qb2[i] = 0;
        s2_out[b] = scale2;
        sum2_out[b] = sum2;
    }
}

/* Four output rows share two residual signed int8 activation blocks. VNNI is
 * unsigned-byte x signed-byte, so weights are biased by +128 (xor 0x80) ONCE
 * per block and multiplied against both coarse q1 and residual q2 stages.
 * Separate float accumulators prevent float absorption of small residual terms. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,avxvnni,f16c,fma")))
#endif
static void qwn_gemv_q8_0_rows_vnni(const uint8_t *raw,
                                    const int8_t *q1, const float *s1, const int32_t *sum1,
                                    const int8_t *q2, const float *s2, const int32_t *sum2,
                                    int blocks, int N, size_t row_bytes,
                                    float *out) {
    const __m256i sign = _mm256_set1_epi8((char)0x80);
    const __m256i zero = _mm256_setzero_si256();
    int n = 0;
    for (; n + QWN_Q8_0_ROW_BLOCK <= N; n += QWN_Q8_0_ROW_BLOCK) {
        const uint8_t *rows[QWN_Q8_0_ROW_BLOCK];
        __m256 acc1[QWN_Q8_0_ROW_BLOCK];
        __m256 acc2[QWN_Q8_0_ROW_BLOCK];
        for (int r = 0; r < QWN_Q8_0_ROW_BLOCK; r++) {
            rows[r] = raw + (size_t)(n + r) * row_bytes;
            acc1[r] = _mm256_setzero_ps();
            acc2[r] = _mm256_setzero_ps();
        }
        for (int b = 0; b < blocks; b++) {
            const __m256i act1 = _mm256_loadu_si256((const __m256i *)(q1 + (size_t)b * 32));
            const __m256i act2 = _mm256_loadu_si256((const __m256i *)(q2 + (size_t)b * 32));
            const __m256i bias1 = _mm256_set_epi32(0, 0, 0, 0, 0, 0, 0, 128 * sum1[b]);
            const __m256i bias2 = _mm256_set_epi32(0, 0, 0, 0, 0, 0, 0, 128 * sum2[b]);
            const float sb1 = s1[b];
            const float sb2 = s2[b];
            for (int r = 0; r < QWN_Q8_0_ROW_BLOCK; r++) {
                const uint8_t *p = rows[r] + (size_t)b * 34;
                uint16_t hs;
                memcpy(&hs, p, 2);
                const float ws = qwn_block_scale_f32(hs);
                const __m256i wu = _mm256_xor_si256(
                    _mm256_loadu_si256((const __m256i *)(p + 2)), sign);
                __m256i d1 = _mm256_sub_epi32(_mm256_dpbusd_epi32(zero, wu, act1), bias1);
                __m256i d2 = _mm256_sub_epi32(_mm256_dpbusd_epi32(zero, wu, act2), bias2);
                acc1[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1),
                                          _mm256_set1_ps(ws * sb1), acc1[r]);
                acc2[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d2),
                                          _mm256_set1_ps(ws * sb2), acc2[r]);
            }
        }
        for (int r = 0; r < QWN_Q8_0_ROW_BLOCK; r++)
            out[n + r] = hsum_ps_avx2(acc1[r]) + hsum_ps_avx2(acc2[r]);
    }
    for (; n < N; n++) {
        const uint8_t *row = raw + (size_t)n * row_bytes;
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        for (int b = 0; b < blocks; b++) {
            const __m256i act1 = _mm256_loadu_si256((const __m256i *)(q1 + (size_t)b * 32));
            const __m256i act2 = _mm256_loadu_si256((const __m256i *)(q2 + (size_t)b * 32));
            const __m256i bias1 = _mm256_set_epi32(0, 0, 0, 0, 0, 0, 0, 128 * sum1[b]);
            const __m256i bias2 = _mm256_set_epi32(0, 0, 0, 0, 0, 0, 0, 128 * sum2[b]);
            const uint8_t *p = row + (size_t)b * 34;
            uint16_t hs;
            memcpy(&hs, p, 2);
            const float ws = qwn_block_scale_f32(hs);
            const __m256i wu = _mm256_xor_si256(
                _mm256_loadu_si256((const __m256i *)(p + 2)), sign);
            __m256i d1 = _mm256_sub_epi32(_mm256_dpbusd_epi32(zero, wu, act1), bias1);
            __m256i d2 = _mm256_sub_epi32(_mm256_dpbusd_epi32(zero, wu, act2), bias2);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1),
                                   _mm256_set1_ps(ws * s1[b]), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d2),
                                   _mm256_set1_ps(ws * s2[b]), acc2);
        }
        out[n] = hsum_ps_avx2(acc1) + hsum_ps_avx2(acc2);
    }
}
#endif

const char *qwn_q8_0_kernel_name(void) {
#if defined(__AVX2__) && defined(__F16C__)
    const QwnCpuFeatures *f = qwn_get_cpu_features();
    if (f && f->forced_mode == 1) return "scalar";
#if QWN_Q8_0_VNNI_COMPILED
    /* Deliberately never selected by auto: VNNI changes activation
     * quantization, so it requires an explicit --kernel vnni. */
    if (f && f->forced_mode == 3 && f->has_vnni) return "vnni";
#endif
    if (f && !f->has_avx2) return "scalar";
    return "avx2";
#else
    return "scalar";
#endif
}

int qwn_matmul_q8_0_f32(const QwnModel *m, const QwnTensorDesc *weights,
                        const float *x, int M, int K, int N,
                        QwnScratch *scratch, float *y) {
    (void)scratch;
    if (!m || !weights || !x || !y || M < 1 || K < 1 || N < 1) return -1;
    if (weights->dtype != QWN_DT_Q8_0 || weights->n_dims != 2 ||
        weights->shape[0] != (uint64_t)K || weights->shape[1] != (uint64_t)N)
        return -1;
    const int blocks = (K + 31) / 32;
    const size_t row_bytes = (size_t)blocks * 34;
    if (weights->byte_offset > m->file_size ||
        row_bytes * (size_t)N > m->file_size - weights->byte_offset ||
        row_bytes * (size_t)N > weights->byte_size)
        return -1;
    const uint8_t *raw = m->base + weights->byte_offset;

    /* Fast path: whole 32-element blocks only. Tails keep the original
     * per-element scalar accumulation verbatim below. */
    if ((K & 31) == 0) {
        const char *kernel = qwn_q8_0_kernel_name();
#if QWN_Q8_0_VNNI_COMPILED
        if (strcmp(kernel, "vnni") == 0) {
            const int vnni_blocks = K / 32;
            if (vnni_blocks <= QWN_Q8_0_VNNI_MAX_BLOCKS) {
                int8_t q8_1[QWN_Q8_0_VNNI_MAX_BLOCKS * 32];
                int8_t q8_2[QWN_Q8_0_VNNI_MAX_BLOCKS * 32];
                float scales1[QWN_Q8_0_VNNI_MAX_BLOCKS];
                float scales2[QWN_Q8_0_VNNI_MAX_BLOCKS];
                int32_t sums1[QWN_Q8_0_VNNI_MAX_BLOCKS];
                int32_t sums2[QWN_Q8_0_VNNI_MAX_BLOCKS];
                for (int t = 0; t < M; t++) {
                    const float *xt = x + (size_t)t * K;
                    float *yt = y + (size_t)t * N;
                    qwn_quantize_q8_0_vnni(xt, K, vnni_blocks,
                                           q8_1, scales1, sums1,
                                           q8_2, scales2, sums2);
#if defined(_OPENMP)
                    #pragma omp parallel for schedule(static) if(N > 64)
#endif
                    for (int n = 0; n < N; n += 64) {
                        int chunk = N - n;
                        if (chunk > 64) chunk = 64;
                        qwn_gemv_q8_0_rows_vnni(raw + (size_t)n * row_bytes,
                                                q8_1, scales1, sums1,
                                                q8_2, scales2, sums2,
                                                vnni_blocks, chunk, row_bytes,
                                                yt + n);
                    }
                }
                return 0;
            }
        }
#endif
#if QWN_Q8_0_VNNI_COMPILED
        /* A VNNI request whose blocked workspace is exceeded keeps the AVX2
         * row kernel instead of dropping to scalar. */
        const int use_blocked = strcmp(kernel, "avx2") == 0 ||
                                strcmp(kernel, "vnni") == 0;
#else
        const int use_blocked = strcmp(kernel, "avx2") == 0;
#endif
        for (int t = 0; t < M; t++) {
            const float *xt = x + (size_t)t * K;
            float *yt = y + (size_t)t * N;
            if (!use_blocked) {
                /* Only scalar/unknown selections reach this path; an oversized
                 * VNNI request above uses the AVX2 row kernel. */
                qwn_gemv_q8_0_rows_scalar(raw, xt, blocks, N, row_bytes, yt);
                continue;
            }
            const int step = (M > 1 && N >= 256) ? 16 : qwn_omp_chunk_size(N, blocks);
            const int n_chunks = (N + step - 1) / step;
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) if(n_chunks > 1)
#endif
            for (int c = 0; c < n_chunks; c++) {
                int n = c * step;
                int chunk = N - n;
                if (chunk > step) chunk = step;
                qwn_gemv_q8_0_rows(raw + (size_t)n * row_bytes, xt, blocks,
                                   chunk, row_bytes, yt + n);
            }
        }
        return 0;
    }

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(N > 16)
#endif
    for (int n = 0; n < N; n++) {
        const uint8_t *row = raw + (size_t)n * row_bytes;
        for (int token = 0; token < M; token++) {
            const float *xr = x + (size_t)token * K;
            float sum = 0.0f;
            for (int b = 0; b < blocks; b++) {
                uint16_t hs;
                memcpy(&hs, row + (size_t)b * 34, 2);
                float scale = half_to_float(hs);
                const int8_t *q = (const int8_t *)(row + (size_t)b * 34 + 2);
                int valid = K - b * 32;
                if (valid > 32) valid = 32;
                for (int k = 0; k < valid; k++)
                    sum += xr[b * 32 + k] * (float)q[k] * scale;
            }
            y[(size_t)token * N + n] = sum;
        }
    }
    return 0;
}

#if defined(__AVX2__) && defined(__F16C__)
static void qwn_gemm_q8_0_chunk_avx2(const uint8_t *raw,
                                     const float *const *xs, int tm,
                                     int blocks, int N, size_t row_bytes,
                                     float *const *outs) {
    for (int t = 0; t < tm; t++)
        qwn_gemv_q8_0_rows(raw, xs[t], blocks, N, row_bytes, outs[t]);
}
#endif

/* Batched Q8_0 projection used by chunked prefill and batched speculative
 * verification. Processes tiles of up to 4 tokens x 4 rows per weight chunk,
 * loading/unpacking each Q8_0 block once across all tokens in the tile. */
int qwn_matmul_q8_0_f32_batch(const QwnModel *m, const QwnTensorDesc *weights,
                              const float *x, int M, int K, int N,
                              QwnScratch *scratch, float *y) {
    if (M <= 1) return qwn_matmul_q8_0_f32(m, weights, x, M, K, N, scratch, y);
    if (!m || !weights || !x || !y || K < 1 || N < 1) return -1;
    if ((K & 31) != 0) {
        /* Tail blocks keep the exact per-token scalar path. */
        return qwn_matmul_q8_0_f32(m, weights, x, M, K, N, scratch, y);
    }
    if (weights->dtype != QWN_DT_Q8_0 || weights->n_dims != 2 ||
        weights->shape[0] != (uint64_t)K || weights->shape[1] != (uint64_t)N)
        return -1;
    const char *kernel = qwn_q8_0_kernel_name();
#if QWN_Q8_0_VNNI_COMPILED
    if (strcmp(kernel, "vnni") == 0) {
        const int blocks = K / 32;
        if (blocks > QWN_Q8_0_VNNI_MAX_BLOCKS)
            return qwn_matmul_q8_0_f32(m, weights, x, M, K, N, scratch, y);
        const size_t row_bytes = (size_t)blocks * 34;
        if (weights->byte_offset > m->file_size ||
            row_bytes * (size_t)N > m->file_size - weights->byte_offset ||
            row_bytes * (size_t)N > weights->byte_size)
            return -1;
        const uint8_t *raw = m->base + weights->byte_offset;
        enum { VNNI_BATCH_MB = 4 };
        int8_t q8_1[VNNI_BATCH_MB][QWN_Q8_0_VNNI_MAX_BLOCKS * 32];
        int8_t q8_2[VNNI_BATCH_MB][QWN_Q8_0_VNNI_MAX_BLOCKS * 32];
        float scales1[VNNI_BATCH_MB][QWN_Q8_0_VNNI_MAX_BLOCKS];
        float scales2[VNNI_BATCH_MB][QWN_Q8_0_VNNI_MAX_BLOCKS];
        int32_t sums1[VNNI_BATCH_MB][QWN_Q8_0_VNNI_MAX_BLOCKS];
        int32_t sums2[VNNI_BATCH_MB][QWN_Q8_0_VNNI_MAX_BLOCKS];
        const int step = (M > 1 && N >= 256) ? 16 : qwn_omp_chunk_size(N, blocks);
        const int n_chunks = (N + step - 1) / step;
        for (int t0 = 0; t0 < M; t0 += VNNI_BATCH_MB) {
            int tm = M - t0;
            if (tm > VNNI_BATCH_MB) tm = VNNI_BATCH_MB;
            for (int t = 0; t < tm; t++) {
                qwn_quantize_q8_0_vnni(x + (size_t)(t0 + t) * K, K, blocks,
                                       q8_1[t], scales1[t], sums1[t],
                                       q8_2[t], scales2[t], sums2[t]);
            }
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) if(n_chunks > 1)
#endif
            for (int c = 0; c < n_chunks; c++) {
                int n = c * step;
                int chunk = N - n;
                if (chunk > step) chunk = step;
                const uint8_t *rows = raw + (size_t)n * row_bytes;
                for (int t = 0; t < tm; t++) {
                    qwn_gemv_q8_0_rows_vnni(rows,
                                            q8_1[t], scales1[t], sums1[t],
                                            q8_2[t], scales2[t], sums2[t],
                                            blocks, chunk, row_bytes,
                                            y + (size_t)(t0 + t) * N + n);
                }
            }
        }
        return 0;
    }
#endif
    if (strcmp(kernel, "avx2") != 0)
        return qwn_matmul_q8_0_f32(m, weights, x, M, K, N, scratch, y);
    const int blocks = K / 32;
    const size_t row_bytes = (size_t)blocks * 34;
    if (weights->byte_offset > m->file_size ||
        row_bytes * (size_t)N > m->file_size - weights->byte_offset ||
        row_bytes * (size_t)N > weights->byte_size)
        return -1;
    const uint8_t *raw = m->base + weights->byte_offset;
    const QwnCpuFeatures *cpu = qwn_get_cpu_features();
    const int use_avx512 =
#if QWN_AVX512_RUNTIME_COMPILED
        (cpu && cpu->forced_mode != 1 && cpu->forced_mode != 2 &&
         cpu->has_avx512f && cpu->has_avx512bw);
#else
        0;
    (void)cpu;
#endif
    const int step = (M > 1 && N >= 256) ? 16 : qwn_omp_chunk_size(N, blocks);
    const int n_chunks = (N + step - 1) / step;
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(n_chunks > 1)
#endif
    for (int c = 0; c < n_chunks; c++) {
        int n = c * step;
        int chunk = N - n;
        if (chunk > step) chunk = step;
        const uint8_t *rows = raw + (size_t)n * row_bytes;
        const int tm_step = use_avx512 ? 8 : 4;
        for (int t0 = 0; t0 < M; t0 += tm_step) {
            int tm = M - t0;
            if (tm > tm_step) tm = tm_step;
            const float *xs[8];
            float *outs[8];
            for (int t = 0; t < tm; t++) {
                xs[t] = x + (size_t)(t0 + t) * K;
                outs[t] = y + (size_t)(t0 + t) * N + n;
            }
#if QWN_AVX512_RUNTIME_COMPILED
            if (use_avx512) {
                qwn_gemm_q8_0_chunk_avx512(rows, xs, tm, blocks, chunk, row_bytes, outs);
            } else
#endif
            {
#if defined(__AVX2__) && defined(__F16C__)
                qwn_gemm_q8_0_chunk_avx2(rows, xs, tm, blocks, chunk, row_bytes, outs);
#else
                for (int t = 0; t < tm; t++)
                    qwn_gemv_q8_0_rows(rows, xs[t], blocks, chunk, row_bytes, outs[t]);
#endif
            }
        }
    }
    return 0;
}

static float dot_vsq_block(const uint8_t *blk, const int8_t *q8, int valid) {
    uint16_t hs; memcpy(&hs, blk, 2);
    float base = half_to_float(hs);
    float s0 = base * ((float)blk[2] * (1.0f / 128.0f));
    float s1 = base * ((float)blk[3] * (1.0f / 128.0f));
    const uint8_t *qs = blk + 4;
    float sum = 0.0f;
    int half0 = valid < 32 ? valid : 32;
    for (int i = 0; i < half0; i++) {
        uint8_t byte = qs[i >> 1];
        int32_t w = ((i & 1) ? (byte >> 4) : (byte & 0x0f)) - 8;
        sum += (float)w * s0 * (float)q8[i];
    }
    int half1 = valid - 32; if (half1 > 32) half1 = 32;
    for (int i = 0; i < half1; i++) {
        uint8_t byte = qs[16 + (i >> 1)];
        int32_t w = ((i & 1) ? (byte >> 4) : (byte & 0x0f)) - 8;
        sum += (float)w * s1 * (float)q8[32 + i];
    }
    return sum;
}

static float dot_vsq_ultra_block(const uint8_t *blk, const int8_t *q8,
                                 int valid) {
    uint16_t hs, hm;
    memcpy(&hs, blk, 2);
    memcpy(&hm, blk + 2, 2);
    float base = half_to_float(hs);
    float offset = half_to_float(hm);
    uint8_t sub_byte0 = blk[4];
    uint8_t sub_byte1 = blk[5];
    float s[4];
    s[0] = base * ((float)(sub_byte0 & 0x0F) * (1.0f / 8.0f));
    s[1] = base * ((float)(sub_byte0 >> 4)   * (1.0f / 8.0f));
    s[2] = base * ((float)(sub_byte1 & 0x0F) * (1.0f / 8.0f));
    s[3] = base * ((float)(sub_byte1 >> 4)   * (1.0f / 8.0f));
    const uint8_t *qs = blk + 6;
    float sum = 0.0f;
    for (int quad = 0; quad < 4; quad++) {
        const uint8_t *q_quad = qs + quad * 16;
        float sq = s[quad];
        int base_idx = quad * 32;
        int cap = valid - base_idx; if (cap > 32) cap = 32;
        for (int i = 0; i < cap; i++) {
            uint8_t byte = q_quad[i >> 1];
            int32_t w = ((i & 1) ? (byte >> 4) : (byte & 0x0f)) - 8;
            sum += ((float)w * sq + offset) * (float)q8[base_idx + i];
        }
    }
    return sum;
}

static float dot_hyper_vsq_block(const uint8_t *blk, const int8_t *q8,
                                 int valid) {
    uint16_t hs, hm;
    memcpy(&hs, blk, 2);
    memcpy(&hm, blk + 2, 2);
    float base = half_to_float(hs);
    float offset = half_to_float(hm);
    const uint8_t *sub_bytes = blk + 4;
    float s[8];
    for (int oct = 0; oct < 8; oct++) {
        uint8_t sb = sub_bytes[oct >> 1];
        int s_val = (oct & 1) ? (sb >> 4) : (sb & 0x0F);
        s[oct] = base * ((float)s_val * (1.0f / 8.0f));
    }
    const uint8_t *qs = blk + 10;
    float sum = 0.0f;
    for (int oct = 0; oct < 8; oct++) {
        const uint8_t *q_oct = qs + oct * 16;
        float sq = s[oct];
        int base_idx = oct * 32;
        int cap = valid - base_idx; if (cap > 32) cap = 32;
        for (int i = 0; i < cap; i++) {
            uint8_t byte = q_oct[i >> 1];
            int32_t w = ((i & 1) ? (byte >> 4) : (byte & 0x0f)) - 8;
            sum += ((float)w * sq + offset) * (float)q8[base_idx + i];
        }
    }
    return sum;
}

/* Scalar Golden Reference GEMV for HyperVSQ-2 */
void qwn_gemv_hypervsq2_scalar(const uint8_t *raw_blocks, const int8_t *q8,
                              const int32_t *activation_sums,
                              float x_scale, int K, int N,
                              size_t row_bytes, float *out) {
    int blocks = (K + 255) / 256;
    for (int n = 0; n < N; n++) {
        const uint8_t *row = raw_blocks + (size_t)n * row_bytes;
        float row_sum = 0.0f;
        for (int b = 0; b < blocks; b++) {
            const uint8_t *blk = row + (size_t)b * 74;
            int valid = K - b * 256;
            if (valid > 256) valid = 256;
            if (valid <= 0) break;

            uint16_t hs, hm;
            memcpy(&hs, blk, 2);
            memcpy(&hm, blk + 2, 2);
            float base_scale = half_to_float(hs);
            float offset     = half_to_float(hm);
            const uint8_t *sub_bytes = blk + 4;
            const uint8_t *qs = blk + 10;

            for (int oct = 0; oct < 8; oct++) {
                int base_idx = b * 256 + oct * 32;
                int cap = valid - oct * 32;
                if (cap > 32) cap = 32;
                if (cap <= 0) break;

                uint8_t sb = sub_bytes[oct >> 1];
                int s_val = (oct & 1) ? (sb >> 4) : (sb & 0x0F);
                float eff_scale = base_scale * ((float)s_val * (1.0f / 8.0f));
                const uint8_t *q_oct = qs + oct * 8;

                int32_t sum_q = 0;
                int32_t sum_a = activation_sums ? activation_sums[b * 8 + oct] : 0;
                for (int i = 0; i < cap; i++) {
                    uint8_t byte = q_oct[i >> 2];
                    int shift = (i & 3) * 2;
                    int q = (byte >> shift) & 3;
                    int8_t a = q8[base_idx + i];
                    sum_q += (q - 1) * (int32_t)a;
                    if (!activation_sums) sum_a += (int32_t)a;
                }
                row_sum += (float)sum_q * (eff_scale * x_scale) + (float)sum_a * (offset * x_scale);
            }
        }
        out[n] = row_sum;
    }
}

/* AVX2 Accelerated HyperVSQ-2 GEMV */
void qwn_gemv_hypervsq2_avx2(const uint8_t *raw_blocks, const int8_t *q8,
                            const int32_t *activation_sums,
                            float x_scale, int K, int N,
                            size_t row_bytes, float *out) {
#if defined(__AVX2__)
    int blocks = (K + 255) / 256;
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i ones8  = _mm256_set1_epi8(1);

    for (int n = 0; n < N; n++) {
        const uint8_t *row = raw_blocks + (size_t)n * row_bytes;
        float row_sum = 0.0f;
        for (int b = 0; b < blocks; b++) {
            const uint8_t *blk = row + (size_t)b * 74;
            int valid = K - b * 256;
            if (valid > 256) valid = 256;
            if (valid <= 0) break;

            uint16_t hs, hm;
            memcpy(&hs, blk, 2);
            memcpy(&hm, blk + 2, 2);
            float base_scale = half_to_float(hs);
            float offset     = half_to_float(hm);
            const uint8_t *sub_bytes = blk + 4;
            const uint8_t *qs = blk + 10;
            int cap_oct = valid / 32;
            if (cap_oct > 8) cap_oct = 8;

            for (int oct = 0; oct < cap_oct; oct++) {
                int base_idx = b * 256 + oct * 32;
                uint8_t sb = sub_bytes[oct >> 1];
                int s_val = (oct & 1) ? (sb >> 4) : (sb & 0x0F);
                float eff_scale = base_scale * ((float)s_val * (1.0f / 8.0f));

                __m256i q_unp = unpack_32x2bit_avx2(qs + oct * 8);
                __m256i a_vec = _mm256_loadu_si256((const __m256i *)(q8 + base_idx));

                __m256i p16 = _mm256_maddubs_epi16(q_unp, a_vec);
                __m256i dot32 = _mm256_madd_epi16(p16, ones16);

                __m256i sa16 = _mm256_maddubs_epi16(ones8, a_vec);
                __m256i sum_a32 = _mm256_madd_epi16(sa16, ones16);

                __m256i diff32 = _mm256_sub_epi32(dot32, sum_a32);

                int32_t dot_centered = hsum_epi32_avx2(diff32);
                int32_t sum_a = activation_sums ? activation_sums[b * 8 + oct] :
                                 hsum_epi32_avx2(sum_a32);

                row_sum += (float)dot_centered * (eff_scale * x_scale) + (float)sum_a * (offset * x_scale);
            }

            for (int oct = cap_oct; oct < 8; oct++) {
                int base_idx = b * 256 + oct * 32;
                int cap = valid - oct * 32;
                if (cap > 32) cap = 32;
                if (cap <= 0) break;

                uint8_t sb = sub_bytes[oct >> 1];
                int s_val = (oct & 1) ? (sb >> 4) : (sb & 0x0F);
                float eff_scale = base_scale * ((float)s_val * (1.0f / 8.0f));
                const uint8_t *q_oct = qs + oct * 8;

                int32_t sum_q = 0;
                int32_t sum_a = activation_sums ? activation_sums[b * 8 + oct] : 0;
                for (int i = 0; i < cap; i++) {
                    uint8_t byte = q_oct[i >> 2];
                    int shift = (i & 3) * 2;
                    int q = (byte >> shift) & 3;
                    int8_t a = q8[base_idx + i];
                    sum_q += (q - 1) * (int32_t)a;
                    if (!activation_sums) sum_a += (int32_t)a;
                }
                row_sum += (float)sum_q * (eff_scale * x_scale) + (float)sum_a * (offset * x_scale);
            }
        }
        out[n] = row_sum;
    }
#else
    qwn_gemv_hypervsq2_scalar(raw_blocks, q8, activation_sums, x_scale, K, N, row_bytes, out);
#endif
}

/* AVX-VNNI Accelerated HyperVSQ-2 GEMV */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avxvnni")))
#endif
void qwn_gemv_hypervsq2_vnni(const uint8_t *raw_blocks, const int8_t *q8,
                            const int32_t *activation_sums,
                            float x_scale, int K, int N,
                            size_t row_bytes, float *out) {
#if defined(__AVX2__)
    int blocks = (K + 255) / 256;
    const __m256i ones8 = _mm256_set1_epi8(1);

    for (int n = 0; n < N; n++) {
        const uint8_t *row = raw_blocks + (size_t)n * row_bytes;
        float row_sum = 0.0f;
        for (int b = 0; b < blocks; b++) {
            const uint8_t *blk = row + (size_t)b * 74;
            int valid = K - b * 256;
            if (valid > 256) valid = 256;
            if (valid <= 0) break;

            uint16_t hs, hm;
            memcpy(&hs, blk, 2);
            memcpy(&hm, blk + 2, 2);
            float base_scale = half_to_float(hs);
            float offset     = half_to_float(hm);
            const uint8_t *sub_bytes = blk + 4;
            const uint8_t *qs = blk + 10;
            int cap_oct = valid / 32;
            if (cap_oct > 8) cap_oct = 8;

            for (int oct = 0; oct < cap_oct; oct++) {
                int base_idx = b * 256 + oct * 32;
                uint8_t sb = sub_bytes[oct >> 1];
                int s_val = (oct & 1) ? (sb >> 4) : (sb & 0x0F);
                float eff_scale = base_scale * ((float)s_val * (1.0f / 8.0f));

                __m256i q_unp = unpack_32x2bit_avx2(qs + oct * 8);
                __m256i a_vec = _mm256_loadu_si256((const __m256i *)(q8 + base_idx));

                __m256i dot32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q_unp, a_vec);
                __m256i sum_a32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ones8, a_vec);
                __m256i diff32 = _mm256_sub_epi32(dot32, sum_a32);

                int32_t dot_centered = hsum_epi32_avx2(diff32);
                int32_t sum_a = activation_sums ? activation_sums[b * 8 + oct] :
                                 hsum_epi32_avx2(sum_a32);

                row_sum += (float)dot_centered * (eff_scale * x_scale) + (float)sum_a * (offset * x_scale);
            }

            for (int oct = cap_oct; oct < 8; oct++) {
                int base_idx = b * 256 + oct * 32;
                int cap = valid - oct * 32;
                if (cap > 32) cap = 32;
                if (cap <= 0) break;

                uint8_t sb = sub_bytes[oct >> 1];
                int s_val = (oct & 1) ? (sb >> 4) : (sb & 0x0F);
                float eff_scale = base_scale * ((float)s_val * (1.0f / 8.0f));
                const uint8_t *q_oct = qs + oct * 8;

                int32_t sum_q = 0;
                int32_t sum_a = activation_sums ? activation_sums[b * 8 + oct] : 0;
                for (int i = 0; i < cap; i++) {
                    uint8_t byte = q_oct[i >> 2];
                    int shift = (i & 3) * 2;
                    int q = (byte >> shift) & 3;
                    int8_t a = q8[base_idx + i];
                    sum_q += (q - 1) * (int32_t)a;
                    if (!activation_sums) sum_a += (int32_t)a;
                }
                row_sum += (float)sum_q * (eff_scale * x_scale) + (float)sum_a * (offset * x_scale);
            }
        }
        out[n] = row_sum;
    }
#else
    qwn_gemv_hypervsq2_scalar(raw_blocks, q8, activation_sums, x_scale, K, N, row_bytes, out);
#endif
}

/* Experimental delayed horizontal reduction. Integer lanes are never
 * combined across octants before their individual scale/offset is applied;
 * this is required because each octant has its own scale multiplier. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avxvnni")))
#endif
void qwn_gemv_hypervsq2_vnni_delayed(const uint8_t *raw_blocks, const int8_t *q8,
                                     const int32_t *activation_sums,
                                     float x_scale, int K, int N,
                                     size_t row_bytes, float *out) {
#if defined(__AVX2__)
    int blocks = (K + 255) / 256;
    const __m256i ones8 = _mm256_set1_epi8(1);

    for (int n = 0; n < N; n++) {
        const uint8_t *row = raw_blocks + (size_t)n * row_bytes;
        __m256 scaled_sum = _mm256_setzero_ps();
        float offset_sum = 0.0f;
        for (int b = 0; b < blocks; b++) {
            const uint8_t *blk = row + (size_t)b * 74;
            int valid = K - b * 256;
            if (valid > 256) valid = 256;
            if (valid <= 0) break;

            uint16_t hs, hm;
            memcpy(&hs, blk, 2);
            memcpy(&hm, blk + 2, 2);
            float base_scale = half_to_float(hs);
            float offset = half_to_float(hm);
            const uint8_t *sub_bytes = blk + 4;
            const uint8_t *qs = blk + 10;
            int cap_oct = valid / 32;
            if (cap_oct > 8) cap_oct = 8;

            for (int oct = 0; oct < cap_oct; oct++) {
                int base_idx = b * 256 + oct * 32;
                uint8_t sb = sub_bytes[oct >> 1];
                int s_val = (oct & 1) ? (sb >> 4) : (sb & 0x0F);
                float eff_scale = base_scale * ((float)s_val * (1.0f / 8.0f));
                __m256i q_unp = unpack_32x2bit_avx2(qs + oct * 8);
                __m256i a_vec = _mm256_loadu_si256((const __m256i *)(q8 + base_idx));
                __m256i dot32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q_unp, a_vec);
                __m256i sum_a32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ones8, a_vec);
                __m256i diff32 = _mm256_sub_epi32(dot32, sum_a32);
                __m256 scaled = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(diff32),
                    _mm256_set1_ps(eff_scale * x_scale));
                scaled_sum = _mm256_add_ps(scaled_sum, scaled);
                int32_t sum_a = activation_sums ? activation_sums[b * 8 + oct] :
                                 hsum_epi32_avx2(sum_a32);
                offset_sum += (float)sum_a * (offset * x_scale);
            }

            for (int oct = cap_oct; oct < 8; oct++) {
                int base_idx = b * 256 + oct * 32;
                int cap = valid - oct * 32;
                if (cap > 32) cap = 32;
                if (cap <= 0) break;
                uint8_t sb = sub_bytes[oct >> 1];
                int s_val = (oct & 1) ? (sb >> 4) : (sb & 0x0F);
                float eff_scale = base_scale * ((float)s_val * (1.0f / 8.0f));
                const uint8_t *q_oct = qs + oct * 8;
                int32_t sum_q = 0;
                int32_t sum_a = activation_sums ? activation_sums[b * 8 + oct] : 0;
                for (int i = 0; i < cap; i++) {
                    uint8_t byte = q_oct[i >> 2];
                    int q = (byte >> ((i & 3) * 2)) & 3;
                    int8_t a = q8[base_idx + i];
                    sum_q += (q - 1) * (int32_t)a;
                    if (!activation_sums) sum_a += (int32_t)a;
                }
                offset_sum += (float)sum_q * (eff_scale * x_scale) +
                              (float)sum_a * (offset * x_scale);
            }
        }
        float lanes[8];
        _mm256_storeu_ps(lanes, scaled_sum);
        out[n] = offset_sum + lanes[0] + lanes[1] + lanes[2] + lanes[3] +
                 lanes[4] + lanes[5] + lanes[6] + lanes[7];
    }
#else
    qwn_gemv_hypervsq2_scalar(raw_blocks, q8, activation_sums, x_scale, K, N, row_bytes, out);
#endif
}

/* Development candidate: process a small group of rows while reusing the
 * activation load.  The candidate is intentionally restricted to complete
 * 256-value blocks; all other shapes use the validated delayed implementation
 * so tails cannot acquire a different quantization interpretation. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avxvnni")))
#endif
void qwn_gemv_hypervsq2_vnni_delayed_rows(const uint8_t *raw_blocks, const int8_t *q8,
                                          const int32_t *activation_sums,
                                          float x_scale, int K, int N,
                                          size_t row_bytes, float *out,
                                          int row_block) {
#if defined(__AVX2__)
    if (row_block <= 1 || row_block > 8 || (row_block != 2 && row_block != 4 && row_block != 8) ||
        (K & 255) != 0) {
        qwn_gemv_hypervsq2_vnni_delayed(raw_blocks, q8, activation_sums,
                                        x_scale, K, N, row_bytes, out);
        return;
    }
    const int blocks = K / 256;
    const __m256i ones8 = _mm256_set1_epi8(1);
    for (int start = 0; start < N; start += row_block) {
        int count = N - start;
        if (count > row_block) count = row_block;
        float lane_sum[8][8] = {{0.0f}};
        float offset_sum[8] = {0.0f};
        for (int b = 0; b < blocks; b++) {
            const int32_t *sum_row = activation_sums ? activation_sums + b * 8 : NULL;
            const uint8_t *activation_block = (const uint8_t *)(q8 + b * 256);
            for (int oct = 0; oct < 8; oct++) {
                const int base_idx = b * 256 + oct * 32;
                (void)base_idx;
                const __m256i a_vec = _mm256_loadu_si256(
                    (const __m256i *)(activation_block + oct * 32));
                const __m256i sum_a32 = _mm256_dpbusd_epi32(
                    _mm256_setzero_si256(), ones8, a_vec);
                const int32_t sum_a = sum_row ? sum_row[oct] : hsum_epi32_avx2(sum_a32);
                for (int row = 0; row < count; row++) {
                    const uint8_t *block = raw_blocks +
                        (size_t)(start + row) * row_bytes + (size_t)b * 74;
                    uint16_t hs, hm;
                    memcpy(&hs, block, 2);
                    memcpy(&hm, block + 2, 2);
                    const float base_scale = half_to_float(hs);
                    const float offset = half_to_float(hm);
                    const uint8_t *sub_bytes = block + 4;
                    const int sub_value = (oct & 1) ?
                        (sub_bytes[oct >> 1] >> 4) : (sub_bytes[oct >> 1] & 0x0F);
                    const float effective_scale = base_scale *
                        ((float)sub_value * (1.0f / 8.0f));
                    const __m256i q_unpacked = unpack_32x2bit_avx2(block + 10 + oct * 8);
                    const __m256i dot32 = _mm256_dpbusd_epi32(
                        _mm256_setzero_si256(), q_unpacked, a_vec);
                    const __m256i diff32 = _mm256_sub_epi32(dot32, sum_a32);
                    const __m256 scaled = _mm256_mul_ps(
                        _mm256_cvtepi32_ps(diff32),
                        _mm256_set1_ps(effective_scale * x_scale));
                    float lanes[8];
                    _mm256_storeu_ps(lanes, scaled);
                    for (int lane = 0; lane < 8; lane++) lane_sum[row][lane] += lanes[lane];
                    offset_sum[row] += (float)sum_a * (offset * x_scale);
                }
            }
        }
        for (int row = 0; row < count; row++) {
            float sum = offset_sum[row];
            for (int lane = 0; lane < 8; lane++) sum += lane_sum[row][lane];
            out[start + row] = sum;
        }
    }
#else
    (void)row_block;
    qwn_gemv_hypervsq2_vnni_delayed(raw_blocks, q8, activation_sums,
                                    x_scale, K, N, row_bytes, out);
#endif
}

/* Full matrix multiplication for HyperVSQ-2 with runtime CPUID dispatch */
int qwn_matmul_hypervsq2_f32(const QwnModel *m,
                             const QwnTensorDesc *weights,
                             const float *x, int M, int K, int N,
                             QwnScratch *scratch,
                             float *y) {
    if (!m || !weights || !x || !scratch || !y || M < 1 || K < 1 || N < 1)
        return -1;
    if (weights->dtype != QWN_DT_HYPER_VSQ2 || weights->n_dims != 2 ||
        weights->shape[0] != (uint64_t)K || weights->shape[1] != (uint64_t)N)
        return -1;
    if ((weights->byte_offset & 63ULL) != 0 || M > scratch->max_tokens ||
        ((K + 255) & ~255) > scratch->padded_k)
        return -1;

    const int blocks = (K + 255) / 256;
    const size_t row_bytes = (size_t)blocks * 74;
    const uint64_t raw_bytes = (uint64_t)row_bytes * (uint64_t)N;
    if (weights->byte_offset > m->file_size ||
        raw_bytes > m->file_size - weights->byte_offset ||
        raw_bytes > weights->byte_size)
        return -1;

    /* Descriptor-derived work accounting.  This is logical tensor traffic,
     * not a hardware memory-read counter; the roofline report labels it as
     * such and keeps it separate from OS/hardware measurements. */
    scratch->hypervsq2_logical_weight_bytes += raw_bytes * (uint64_t)M;
    scratch->hypervsq2_logical_flops += 2ULL * (uint64_t)M *
                                        (uint64_t)K * (uint64_t)N;

    quantize_tokens(x, M, K, scratch);
    const uint8_t *raw = m->base + weights->byte_offset;

    const QwnCpuFeatures *cpu = qwn_get_cpu_features();
    static int s_logged = 0;
    if (!s_logged) {
        const char *backend = "scalar";
        if (cpu->forced_mode == 1) backend = "forced scalar";
        else if (cpu->forced_mode == 2) backend = "forced avx2";
        else if (cpu->forced_mode == 3) backend = "forced vnni";
        else if (cpu->has_vnni) backend = "avx-vnni";
        else if (cpu->has_avx2) backend = "avx2";
        fprintf(stderr, "[INFO] HyperVSQ-2 kernel selected: %s\n", backend);
        s_logged = 1;
    }

    typedef void (*gemv_fn_t)(const uint8_t *, const int8_t *, const int32_t *,
                              float, int, int, size_t, float *);
    typedef void (*rows_fn_t)(const uint8_t *, const int8_t *, const int32_t *,
                              float, int, int, size_t, float *, int);
    gemv_fn_t gemv_fn = qwn_gemv_hypervsq2_scalar;
    rows_fn_t rows_fn = qwn_gemv_hypervsq2_vnni_delayed_rows;
    if (cpu->forced_mode == 1) {
        gemv_fn = qwn_gemv_hypervsq2_scalar;
    } else if (cpu->forced_mode == 2 && cpu->has_avx2 && qwn_cpu_avx2_kernel_compiled()) {
        gemv_fn = qwn_gemv_hypervsq2_avx2;
    } else if (cpu->forced_mode == 3 && cpu->has_vnni && qwn_cpu_vnni_kernel_compiled()) {
        gemv_fn = qwn_gemv_hypervsq2_vnni;
    } else if (cpu->has_vnni && qwn_cpu_vnni_kernel_compiled()) {
        gemv_fn = qwn_gemv_hypervsq2_vnni;
    } else if (cpu->has_avx2 && qwn_cpu_avx2_kernel_compiled()) {
        gemv_fn = qwn_gemv_hypervsq2_avx2;
    }

    if (scratch->hypervsq2_delayed_reduction_enabled &&
        gemv_fn == qwn_gemv_hypervsq2_vnni)
        gemv_fn = qwn_gemv_hypervsq2_vnni_delayed;

    if (scratch->hypervsq2_matmul_calls == 0) {
        snprintf(scratch->hypervsq2_kernel, sizeof(scratch->hypervsq2_kernel),
                 "%s", gemv_fn == qwn_gemv_hypervsq2_vnni_delayed ?
                 (scratch->hypervsq2_row_block > 1 ?
                  "vnni-delayed-reduction-row-block" : "vnni-delayed-reduction") :
                 qwn_cpu_kernel_name());
        snprintf(scratch->hypervsq2_reduction_mode,
                 sizeof(scratch->hypervsq2_reduction_mode), "%s",
                 gemv_fn == qwn_gemv_hypervsq2_vnni_delayed ? "delayed" : "per-octant");
        scratch->hypervsq2_reductions_per_row =
            gemv_fn == qwn_gemv_hypervsq2_vnni_delayed ? 1 : blocks * 8;
        if (gemv_fn == qwn_gemv_hypervsq2_vnni_delayed) {
            snprintf(scratch->hypervsq2_dispatch_reason,
                     sizeof(scratch->hypervsq2_dispatch_reason),
                     "cpu_vnni=yes;binary_vnni=yes;dtype=hypervsq2-74;selected=vnni;reduction=delayed;row_block=%d;default=true;override=QWN_HYPERVSQ2_DISABLE_DELAYED_REDUCTION",
                     scratch->hypervsq2_row_block);
        } else if (gemv_fn == qwn_gemv_hypervsq2_vnni) {
            snprintf(scratch->hypervsq2_dispatch_reason,
                     sizeof(scratch->hypervsq2_dispatch_reason),
                     "cpu_vnni=yes;binary_vnni=yes;dtype=hypervsq2-74;selected=vnni");
        } else if (gemv_fn == qwn_gemv_hypervsq2_avx2) {
            snprintf(scratch->hypervsq2_dispatch_reason,
                     sizeof(scratch->hypervsq2_dispatch_reason),
                     "cpu_avx2=yes;binary_avx2=yes;dtype=hypervsq2-74;selected=avx2");
        } else if (cpu->forced_mode == 1) {
            snprintf(scratch->hypervsq2_dispatch_reason,
                     sizeof(scratch->hypervsq2_dispatch_reason),
                     "requested=scalar;selected=scalar");
        } else {
            snprintf(scratch->hypervsq2_dispatch_reason,
                     sizeof(scratch->hypervsq2_dispatch_reason),
                     "cpu_avx2=%s;binary_avx2=%s;cpu_vnni=%s;binary_vnni=%s;selected=scalar",
                     cpu->has_avx2 ? "yes" : "no",
                     qwn_cpu_avx2_kernel_compiled() ? "yes" : "no",
                     cpu->has_vnni ? "yes" : "no",
                     qwn_cpu_vnni_kernel_compiled() ? "yes" : "no");
        }
    }

    double kernel_started = qwn_kernel_wall_seconds();
    if (M > 1 && !(gemv_fn == qwn_gemv_hypervsq2_vnni_delayed &&
                   scratch->hypervsq2_row_block > 1)) {
        const size_t stride_q8 = (size_t)scratch->padded_k;
        const size_t stride_as = (size_t)scratch->activation_sum_blocks;
        const int has_asum = scratch->activation_sum_enabled;
        int participating_threads = 0;
#if defined(_OPENMP)
        #pragma omp parallel if(N > 16)
        {
            int participated = 0;
            #pragma omp for schedule(static)
            for (int n = 0; n < N; n += 64) {
                participated = 1;
                int chunk = N - n;
                if (chunk > 64) chunk = 64;
                const uint8_t *w_chunk = raw + (size_t)n * row_bytes;
                for (int t = 0; t < M; t++) {
                    const int8_t *q8 = scratch->q8 + (size_t)t * stride_q8;
                    const int32_t *asums = has_asum
                        ? scratch->activation_sums + (size_t)t * stride_as
                        : NULL;
                    gemv_fn(w_chunk, q8, asums, scratch->token_scales[t],
                            K, chunk, row_bytes, y + (size_t)t * N + n);
                }
            }
            if (participated) {
                #pragma omp atomic
                participating_threads += 1;
            }
        }
#else
        for (int n = 0; n < N; n += 64) {
            int chunk = N - n;
            if (chunk > 64) chunk = 64;
            const uint8_t *w_chunk = raw + (size_t)n * row_bytes;
            for (int t = 0; t < M; t++) {
                const int8_t *q8 = scratch->q8 + (size_t)t * stride_q8;
                const int32_t *asums = has_asum
                    ? scratch->activation_sums + (size_t)t * stride_as
                    : NULL;
                gemv_fn(w_chunk, q8, asums, scratch->token_scales[t],
                        K, chunk, row_bytes, y + (size_t)t * N + n);
            }
        }
        participating_threads = 1;
#endif
        if (gemv_fn == qwn_gemv_hypervsq2_vnni_delayed)
            scratch->hypervsq2_delayed_reduction_invocation_count +=
                (uint64_t)M * (uint64_t)((N + 63) / 64);
        scratch->hypervsq2_matmul_calls += (uint64_t)M;
        scratch->hypervsq2_worker_participations +=
            (uint64_t)M * (uint64_t)participating_threads;
        scratch->hypervsq2_last_active_threads = participating_threads;
        if (participating_threads > scratch->hypervsq2_max_active_threads)
            scratch->hypervsq2_max_active_threads = participating_threads;
        if (has_asum) scratch->activation_sum_reuse_count += (uint64_t)M * (uint64_t)N;
        else scratch->activation_sum_recompute_count += (uint64_t)M * (uint64_t)N;
    } else {
    for (int t = 0; t < M; t++) {
        const int8_t *q8 = scratch->q8 + (size_t)t * scratch->padded_k;
        const int32_t *activation_sums = scratch->activation_sum_enabled ?
            scratch->activation_sums + (size_t)t * scratch->activation_sum_blocks : NULL;
        float x_scale = scratch->token_scales[t];
        float *yt = y + (size_t)t * N;

        int active_threads = 1;
        int participating_threads = 0;
        (void)active_threads;
        (void)participating_threads;
#if defined(_OPENMP)
        #pragma omp parallel if(N > 16)
        {
            int participated = 0;
            #pragma omp single
            active_threads = omp_get_num_threads();
            #pragma omp for schedule(static)
            for (int n = 0; n < N; n += 64) {
                participated = 1;
                int chunk = N - n;
                if (chunk > 64) chunk = 64;
                if (gemv_fn == qwn_gemv_hypervsq2_vnni_delayed &&
                    scratch->hypervsq2_row_block > 1) {
                    rows_fn(raw + (size_t)n * row_bytes, q8, activation_sums,
                            x_scale, K, chunk, row_bytes, yt + n,
                            scratch->hypervsq2_row_block);
                } else {
                    gemv_fn(raw + (size_t)n * row_bytes, q8, activation_sums,
                            x_scale, K, chunk, row_bytes, yt + n);
                }
            }
            if (participated) {
                #pragma omp atomic
                participating_threads += 1;
            }
        }
#else
        for (int n = 0; n < N; n += 64) {
            int chunk = N - n;
            if (chunk > 64) chunk = 64;
            if (gemv_fn == qwn_gemv_hypervsq2_vnni_delayed &&
                scratch->hypervsq2_row_block > 1) {
                rows_fn(raw + (size_t)n * row_bytes, q8, activation_sums,
                        x_scale, K, chunk, row_bytes, yt + n,
                        scratch->hypervsq2_row_block);
            } else {
                gemv_fn(raw + (size_t)n * row_bytes, q8, activation_sums,
                        x_scale, K, chunk, row_bytes, yt + n);
            }
        }
        participating_threads = 1;
#endif
        if (gemv_fn == qwn_gemv_hypervsq2_vnni_delayed)
            scratch->hypervsq2_delayed_reduction_invocation_count +=
                (uint64_t)((N + 63) / 64);
        if (gemv_fn == qwn_gemv_hypervsq2_vnni_delayed &&
            scratch->hypervsq2_row_block > 1)
            scratch->hypervsq2_row_block_invocation_count +=
                (uint64_t)((N + 63) / 64);
        scratch->hypervsq2_matmul_calls++;
        scratch->hypervsq2_worker_participations += (uint64_t)participating_threads;
        scratch->hypervsq2_last_active_threads = participating_threads;
        if (participating_threads > scratch->hypervsq2_max_active_threads)
            scratch->hypervsq2_max_active_threads = participating_threads;
        if (activation_sums) scratch->activation_sum_reuse_count += (uint64_t)N;
        else scratch->activation_sum_recompute_count += (uint64_t)N;
    }
    }
    scratch->hypervsq2_kernel_ms +=
        (qwn_kernel_wall_seconds() - kernel_started) * 1000.0;
    return 0;
}

int qwn_matmul_q4_0_f32(const QwnModel *m,
                        const QwnTensorDesc *weights,
                        const float *x, int M, int K, int N,
                        QwnScratch *scratch,
                        float *y) {
    if (!m || !weights || !x || !scratch || !y || M < 1 || K < 1 || N < 1)
        return -1;
    if (weights->dtype == QWN_DT_BYTES && weights->n_dims == 2 &&
        weights->shape[0] == (uint64_t)K && weights->shape[1] == (uint64_t)N) {
        const uint8_t *raw = m->base + weights->byte_offset;
        size_t row_b = (size_t)weights->byte_size / (size_t)N;
        const int is_q4 = (row_b == (size_t)((K + 31) / 32) * 18);
        for (int t = 0; t < M; t++) {
            const float *xt = x + (size_t)t * K;
            float *yt = y + (size_t)t * N;
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) if(N > 128)
#endif
            for (int r = 0; r < N; r++) {
                float sum = 0.0f;
                if (is_q4) {
                    const uint8_t *p = raw + (size_t)r * row_b;
                    int blocks = (K + 31) / 32;
                    for (int b = 0; b < blocks; b++) {
                        uint16_t hs; memcpy(&hs, p + b * 18, 2);
                        float scale = half_to_float(hs);
                        const float *xb = xt + b * 32;
                        const uint8_t *qs = p + b * 18 + 2;
                        for (int i = 0; i < 32 && b * 32 + i < K; i++) {
                            uint8_t byte = qs[i >> 1];
                            int q = ((i & 1) ? byte >> 4 : byte & 15) - 8;
                            sum += (float)q * scale * xb[i];
                        }
                    }
                } else if (row_b >= (size_t)K * 4) {
                    const float *p = (const float *)(raw + (size_t)r * row_b);
                    int k = 0;
#if defined(__AVX2__)
                    __m256 vsum = _mm256_setzero_ps();
                    for (; k <= K - 8; k += 8) {
                        __m256 vx = _mm256_loadu_ps(xt + k);
                        __m256 vw = _mm256_loadu_ps(p + k);
                        vsum = _mm256_fmadd_ps(vx, vw, vsum);
                    }
                    float tmp[8]; _mm256_storeu_ps(tmp, vsum);
                    sum = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
#endif
                    for (; k < K; k++) sum += xt[k] * p[k];
                } else {
                    const uint16_t *p = (const uint16_t *)(raw + (size_t)r * row_b);
                    for (int k = 0; k < K; k++) {
                        uint32_t b = (uint32_t)p[k] << 16;
                        float f; memcpy(&f, &b, 4);
                        sum += xt[k] * f;
                    }
                }
                yt[r] = sum;
            }
        }
        return 0;
    }

    if ((weights->dtype != QWN_DT_Q4_0 && weights->dtype != QWN_DT_VSQ && weights->dtype != QWN_DT_VSQ_ULTRA && weights->dtype != QWN_DT_HYPER_VSQ) || weights->n_dims != 2 ||
        weights->shape[0] != (uint64_t)K || weights->shape[1] != (uint64_t)N)
        return -1;
    if ((weights->byte_offset & 63ULL) != 0 || M > scratch->max_tokens ||
        ((K + 31) & ~31) > scratch->padded_k)
        return -1;

    const int is_hyper = (weights->dtype == QWN_DT_HYPER_VSQ);
    const int is_vsq_ultra = (weights->dtype == QWN_DT_VSQ_ULTRA);
    const int is_vsq = (weights->dtype == QWN_DT_VSQ);
    const int block_elems = is_hyper ? 256 : (is_vsq_ultra ? 128 : (is_vsq ? 64 : 32));
    const int block_bytes = is_hyper ? 138 : (is_vsq_ultra ? 70 : (is_vsq ? 36 : 18));
    const int blocks = (K + block_elems - 1) / block_elems;
    const uint64_t row_bytes = (uint64_t)blocks * (uint64_t)block_bytes;
    const uint64_t raw_bytes = row_bytes * (uint64_t)N;
    if (weights->byte_offset > m->file_size ||
        raw_bytes > m->file_size - weights->byte_offset ||
        raw_bytes > weights->byte_size)
        return -1;

    quantize_tokens(x, M, K, scratch);
    const uint8_t *raw = m->base + weights->byte_offset;

    /* Q4_0 fast path: whole 32-element blocks only, so the generic path below
     * keeps its exact tail handling for shapes that are not block aligned. */
    if (weights->dtype == QWN_DT_Q4_0 && (K & 31) == 0) {
        const int nblocks = K / 32;
        if (M > 1) {
            const int step = (N >= 256) ? 16 : qwn_omp_chunk_size(N, nblocks);
            const int n_chunks = (N + step - 1) / step;
            const QwnCpuFeatures *cpu = qwn_get_cpu_features();
            const int use_avx512 =
#if QWN_AVX512_RUNTIME_COMPILED
                (cpu && cpu->forced_mode != 1 && cpu->forced_mode != 2 &&
                 cpu->has_avx512f && cpu->has_avx512bw &&
                 cpu->has_avx512vl && cpu->has_avx512_vnni);
#else
                0;
            (void)cpu;
#endif
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) if(n_chunks > 1)
#endif
            for (int c = 0; c < n_chunks; c++) {
                int n = c * step;
                int chunk = N - n;
                if (chunk > step) chunk = step;
                const uint8_t *rows = raw + (size_t)n * (size_t)row_bytes;
                const int tm_step = use_avx512 ? 8 : 4;
                for (int t0 = 0; t0 < M; t0 += tm_step) {
                    int tm = M - t0;
                    if (tm > tm_step) tm = tm_step;
                    const int8_t *q8p[8];
                    const int32_t *asump[8];
                    float xscales[8];
                    float *outs[8];
                    for (int t = 0; t < tm; t++) {
                        q8p[t] = scratch->q8 + (size_t)(t0 + t) * scratch->padded_k;
                        asump[t] = scratch->activation_sum_enabled
                            ? scratch->activation_sums + (size_t)(t0 + t) * scratch->activation_sum_blocks
                            : NULL;
                        xscales[t] = scratch->token_scales[t0 + t];
                        outs[t] = y + (size_t)(t0 + t) * N + n;
                    }
#if QWN_AVX512_RUNTIME_COMPILED
                    if (use_avx512) {
                        qwn_gemm_q4_0_chunk_avx512_vnni(rows, q8p, asump, xscales, tm,
                                                        nblocks, chunk, (size_t)row_bytes, outs);
                    } else
#endif
                    {
#if defined(__AVX2__)
                        qwn_gemm_q4_0_chunk_avx2(rows, q8p, asump, xscales, tm,
                                                 nblocks, chunk, (size_t)row_bytes, outs);
#else
                        for (int t = 0; t < tm; t++)
                            qwn_gemv_q4_0_rows(rows, q8p[t], asump[t], xscales[t],
                                               nblocks, chunk, (size_t)row_bytes, outs[t]);
#endif
                    }
                }
            }
            return 0;
        }
        const int step = qwn_omp_chunk_size(N, nblocks);
        const int n_chunks = (N + step - 1) / step;
        for (int t = 0; t < M; t++) {
            const int8_t *q8 = scratch->q8 + (size_t)t * scratch->padded_k;
            const float x_scale = scratch->token_scales[t];
            const int32_t *asums = scratch->activation_sum_enabled
                ? scratch->activation_sums +
                      (size_t)t * scratch->activation_sum_blocks
                : NULL;
            float *yt = y + (size_t)t * N;
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) if(n_chunks > 1)
#endif
            for (int c = 0; c < n_chunks; c++) {
                int n = c * step;
                int chunk = N - n;
                if (chunk > step) chunk = step;
                qwn_gemv_q4_0_rows(raw + (size_t)n * (size_t)row_bytes, q8, asums,
                                   x_scale, nblocks, chunk, (size_t)row_bytes,
                                   yt + n);
            }
        }
        return 0;
    }

    typedef float (*dot_fn_t)(const uint8_t *, const int8_t *, int);
    dot_fn_t dot_fn = NULL;
    if (weights->dtype == QWN_DT_Q4_0) dot_fn = dot_q4_q8_block;
    else if (weights->dtype == QWN_DT_VSQ) dot_fn = dot_vsq_block;
    else if (weights->dtype == QWN_DT_VSQ_ULTRA) dot_fn = dot_vsq_ultra_block;
    else if (weights->dtype == QWN_DT_HYPER_VSQ) dot_fn = dot_hyper_vsq_block;
    if (!dot_fn) return -1;

    for (int t = 0; t < M; t++) {
        const int8_t *q8 = scratch->q8 + (size_t)t * scratch->padded_k;
        float x_scale = scratch->token_scales[t];

        int n = 0;
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if(N > 16)
#endif
        for (n = 0; n <= N - 4; n += 4) {
            const uint8_t *r0 = raw + (uint64_t)n * row_bytes;
            const uint8_t *r1 = raw + (uint64_t)(n + 1) * row_bytes;
            const uint8_t *r2 = raw + (uint64_t)(n + 2) * row_bytes;
            const uint8_t *r3 = raw + (uint64_t)(n + 3) * row_bytes;
            float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
            for (int b = 0; b < blocks; b++) {
                int valid = K - b * block_elems;
                if (valid > block_elems) valid = block_elems;
                const uint8_t *b0 = r0 + (size_t)b * block_bytes;
                const uint8_t *b1 = r1 + (size_t)b * block_bytes;
                const uint8_t *b2 = r2 + (size_t)b * block_bytes;
                const uint8_t *b3 = r3 + (size_t)b * block_bytes;

                float dot0 = dot_fn(b0, q8 + b * block_elems, valid);
                float dot1 = dot_fn(b1, q8 + b * block_elems, valid);
                float dot2 = dot_fn(b2, q8 + b * block_elems, valid);
                float dot3 = dot_fn(b3, q8 + b * block_elems, valid);

                sum0 += dot0 * x_scale;
                sum1 += dot1 * x_scale;
                sum2 += dot2 * x_scale;
                sum3 += dot3 * x_scale;
            }
            y[(size_t)t * N + n + 0] = sum0;
            y[(size_t)t * N + n + 1] = sum1;
            y[(size_t)t * N + n + 2] = sum2;
            y[(size_t)t * N + n + 3] = sum3;
        }
        for (; n < N; n++) {
            const uint8_t *row = raw + (uint64_t)n * row_bytes;
            float sum = 0.0f;
            for (int b = 0; b < blocks; b++) {
                int valid = K - b * block_elems;
                if (valid > block_elems) valid = block_elems;
                const uint8_t *blk = row + (size_t)b * block_bytes;
                float d = dot_fn(blk, q8 + b * block_elems, valid);
                sum += d * x_scale;
            }
            y[(size_t)t * N + n] = sum;
        }
    }
    return 0;
}

static const uint8_t qwn_iq_ksigns[128] = { 0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15, 144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159, 160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175, 48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63, 192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207, 80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95, 96, 225, 226, 99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111, 240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255 };
static const int8_t qwn_iq4_values[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};

static int qwn_iq_sign(uint8_t code, int lane) {
    return ((qwn_iq_ksigns[code & 0x7f] >> lane) & 1) ? -1 : 1;
}

static int qwn_iq_row_f32(const QwnModel *m, const QwnTensorDesc *t,
                          int row, float *out, int width) {
    const uint8_t *raw = (const uint8_t *)qwn_data(m, t);
    if (!raw) return -1;
    uint64_t blocks;
    int block_elems, block_bytes;
    switch (t->dtype) {
        case QWN_DT_IQ2_XXS: block_elems = 256; block_bytes = 66; break;
        case QWN_DT_IQ2_XS: block_elems = 256; block_bytes = 74; break;
        case QWN_DT_IQ3_XXS: block_elems = 256; block_bytes = 98; break;
        case QWN_DT_IQ3_S: block_elems = 256; block_bytes = 110; break;
        case QWN_DT_IQ2_S: block_elems = 256; block_bytes = 82; break;
        case QWN_DT_IQ4_NL: block_elems = 32; block_bytes = 18; break;
        case QWN_DT_IQ4_XS: block_elems = 256; block_bytes = 136; break;
        default: return -1;
    }
    blocks = ((uint64_t)width + (uint64_t)block_elems - 1) / (uint64_t)block_elems;
    const uint8_t *p = raw + (size_t)row * (size_t)blocks * (size_t)block_bytes;
    for (uint64_t b = 0; b < blocks; b++) {
        const uint8_t *blk = p + (size_t)b * (size_t)block_bytes;
        uint16_t dh;
        memcpy(&dh, blk, sizeof(dh));
        float d = half_to_float(dh);
        int base = (int)(b * (uint64_t)block_elems);
        int valid = width - base;
        if (valid > block_elems) valid = block_elems;
        if (t->dtype == QWN_DT_IQ4_NL) {
            for (int i = 0; i < valid; i++) {
                int nibble = i < 16 ? i : i - 16;
                uint8_t q = (blk[2 + nibble] >> (i < 16 ? 0 : 4)) & 0x0f;
                out[base + i] = d * (float)qwn_iq4_values[q];
            }
        } else if (t->dtype == QWN_DT_IQ4_XS) {
            uint16_t sh;
            memcpy(&sh, blk + 2, sizeof(sh));
            int8_t scales[8];
            for (int s = 0; s < 8; s++) {
                uint8_t low = (blk[4 + (s >> 1)] >> ((s & 1) * 4)) & 0x0f;
                uint8_t high = (uint8_t)((sh >> (s * 2)) & 0x03);
                scales[s] = (int8_t)((low | (high << 4)) - 32);
            }
            for (int i = 0; i < valid; i++) {
                int s = i >> 5;
                int local = i & 31;
                int nibble = local < 16 ? local : local - 16;
                uint8_t q = (blk[8 + (s << 4) + nibble] >> (local < 16 ? 0 : 4)) & 0x0f;
                out[base + i] = d * (float)scales[s] * (float)qwn_iq4_values[q];
            }
        } else if (t->dtype == QWN_DT_IQ2_XXS) {
            for (int i = 0; i < valid; i++) {
                int group = i >> 5, sub = (i >> 3) & 3, lane = i & 7;
                uint32_t q0, q1;
                memcpy(&q0, blk + 2 + group * 8, sizeof(q0));
                memcpy(&q1, blk + 6 + group * 8, sizeof(q1));
                uint8_t index = (uint8_t)((q0 >> (sub * 8)) & 0xff);
                uint8_t sign_code = (uint8_t)((q1 >> (sub * 7)) & 0x7f);
                float scale = d * (0.5f + (float)(q1 >> 28)) * 0.25f;
                out[base + i] = scale * (float)qwn_iq_2_xxs[index * 8 + lane] * qwn_iq_sign(sign_code, lane);
            }
        } else if (t->dtype == QWN_DT_IQ2_XS) {
            for (int i = 0; i < valid; i++) {
                int pair = i >> 4, sub = (i >> 3) & 1, lane = i & 7;
                uint16_t q;
                memcpy(&q, blk + 2 + pair * 4 + sub * 2, sizeof(q));
                int scale_index = pair;
                uint8_t sb = blk[66 + (scale_index >> 1)];
                float scale = d * (0.5f + (float)((sb >> ((scale_index & 1) * 4)) & 0x0f)) * 0.25f;
                uint8_t index = (uint8_t)(q & 0x1ff);
                uint8_t sign_code = (uint8_t)((q >> 9) & 0x7f);
                out[base + i] = scale * (float)qwn_iq_2_xs[index * 8 + lane] * qwn_iq_sign(sign_code, lane);
            }
        } else if (t->dtype == QWN_DT_IQ3_XXS) {
            for (int i = 0; i < valid; i++) {
                int group = i >> 5, sub = (i >> 3) & 3;
                int col = i & 7, entry = sub * 2 + (col >> 2), lane = col & 3;
                uint32_t scales;
                memcpy(&scales, blk + 66 + group * 4, sizeof(scales));
                uint8_t index = blk[2 + group * 8 + entry];
                uint8_t sign_code = (uint8_t)((scales >> (sub * 7)) & 0x7f);
                float scale = d * (0.5f + (float)(scales >> 28)) * 0.5f;
                out[base + i] = scale * (float)qwn_iq_3_xxs[index * 4 + lane] * qwn_iq_sign(sign_code, col);
            }
        } else if (t->dtype == QWN_DT_IQ3_S) {
            for (int i = 0; i < valid; i++) {
                int group = i >> 5, row = (i >> 3) & 3, col = i & 7;
                int entry = group * 8 + row * 2 + (col >> 2), lane = col & 3;
                uint8_t qh = (blk[66 + (entry >> 3)] >> (entry & 7)) & 1;
                uint16_t index = (uint16_t)blk[2 + entry] | ((uint16_t)qh << 8);
                uint8_t sign = (blk[74 + (i >> 3)] >> (i & 7)) & 1;
                uint8_t sb = blk[106 + (group >> 1)];
                float scale = d * (1.0f + 2.0f * (float)((sb >> ((group & 1) * 4)) & 0x0f));
                out[base + i] = scale * (float)qwn_iq_3_s[index * 4 + lane] * (sign ? -1.0f : 1.0f);
            }
        } else if (t->dtype == QWN_DT_IQ2_S) {
            for (int i = 0; i < valid; i++) {
                int entry = i >> 3, lane = i & 7;
                uint8_t qh = (blk[66 + (entry >> 2)] >> ((entry & 3) * 2)) & 3;
                uint16_t index = (uint16_t)blk[2 + entry] | ((uint16_t)qh << 8);
                int scale_index = i >> 4;
                uint8_t sb = blk[74 + (scale_index >> 1)];
                float scale = d * (0.5f + (float)((sb >> ((scale_index & 1) * 4)) & 0x0f)) * 0.25f;
                uint8_t sign_code = (blk[34 + (i >> 3)] >> (i & 7)) & 1;
                out[base + i] = scale * (float)qwn_iq_2_s[index * 8 + lane] * (sign_code ? -1.0f : 1.0f);
            }
        }
    }
    return 0;
}

int qwn_row_f32(const QwnModel *m, const QwnTensorDesc *t,
                int row, float *out, int width) {
    if (!m || !t || !out || t->n_dims != 2 || row < 0 ||
        row >= (int)t->shape[1] || width != (int)t->shape[0]) return -1;
    const uint8_t *raw = (const uint8_t *)qwn_data(m, t);
    if (!raw) return -1;
    if (t->dtype >= QWN_DT_IQ2_XXS && t->dtype <= QWN_DT_IQ4_XS)
        return qwn_iq_row_f32(m, t, row, out, width);
    if (t->dtype == QWN_DT_Q2_K || t->dtype == QWN_DT_Q3_K ||
        t->dtype == QWN_DT_Q8_K) {
        int block_bytes = t->dtype == QWN_DT_Q2_K ? 84 :
                          t->dtype == QWN_DT_Q3_K ? 110 : 292;
        int blocks = (width + 255) / 256;
        const uint8_t *p = raw + (size_t)row * blocks * block_bytes;
        for (int b = 0; b < blocks; b++) {
            int valid = width - b * 256;
            if (valid > 256) valid = 256;
            for (int i = 0; i < valid; i++)
                out[b * 256 + i] = qwn_k_value(p + b * block_bytes, t->dtype, i);
        }
        return 0;
    }
    if (t->dtype == QWN_DT_Q4_0) {
        int blocks = (width + 31) / 32;
        const uint8_t *p = raw + (size_t)row * blocks * 18;
        for (int b = 0; b < blocks; b++) {
            uint16_t hs; memcpy(&hs, p + b * 18, 2);
            float scale = half_to_float(hs);
            for (int i = 0; i < 32 && b * 32 + i < width; i++) {
                uint8_t byte = p[b * 18 + 2 + (i >> 1)];
                int q = ((i & 1) ? byte >> 4 : byte & 15) - 8;
                out[b * 32 + i] = (float)q * scale;
            }
        }
        return 0;
    }
    if (t->dtype == QWN_DT_Q8_0) {
        int blocks = (width + 31) / 32;
        const uint8_t *p = raw + (size_t)row * blocks * 34;
        for (int b = 0; b < blocks; b++) {
            uint16_t hs;
            memcpy(&hs, p + (size_t)b * 34, 2);
            float scale = half_to_float(hs);
            const int8_t *q = (const int8_t *)(p + (size_t)b * 34 + 2);
            int valid = width - b * 32;
            if (valid > 32) valid = 32;
            for (int i = 0; i < valid; i++)
                out[b * 32 + i] = (float)q[i] * scale;
        }
        return 0;
    }
    if (t->dtype == QWN_DT_VSQ) {
        int blocks = (width + 63) / 64;
        const uint8_t *p = raw + (size_t)row * blocks * 36;
        for (int b = 0; b < blocks; b++) {
            const uint8_t *blk = p + b * 36;
            uint16_t hs; memcpy(&hs, blk, 2);
            float base = half_to_float(hs);
            float s0 = base * ((float)blk[2] * (1.0f / 128.0f));
            float s1 = base * ((float)blk[3] * (1.0f / 128.0f));
            const uint8_t *qs = blk + 4;
            for (int i = 0; i < 32 && b * 64 + i < width; i++) {
                uint8_t byte = qs[i >> 1];
                int q = ((i & 1) ? byte >> 4 : byte & 15) - 8;
                out[b * 64 + i] = (float)q * s0;
            }
            for (int i = 0; i < 32 && b * 64 + 32 + i < width; i++) {
                uint8_t byte = qs[16 + (i >> 1)];
                int q = ((i & 1) ? byte >> 4 : byte & 15) - 8;
                out[b * 64 + 32 + i] = (float)q * s1;
            }
        }
        return 0;
    }
    if (t->dtype == QWN_DT_VSQ_ULTRA) {
        int blocks = (width + 127) / 128;
        const uint8_t *p = raw + (size_t)row * blocks * 70;
        for (int b = 0; b < blocks; b++) {
            const uint8_t *blk = p + b * 70;
            uint16_t hs, hm;
            memcpy(&hs, blk, 2);
            memcpy(&hm, blk + 2, 2);
            float base = half_to_float(hs);
            float offset = half_to_float(hm);
            uint8_t sub_byte0 = blk[4];
            uint8_t sub_byte1 = blk[5];
            float s[4];
            s[0] = base * ((float)(sub_byte0 & 0x0F) * (1.0f / 8.0f));
            s[1] = base * ((float)(sub_byte0 >> 4)   * (1.0f / 8.0f));
            s[2] = base * ((float)(sub_byte1 & 0x0F) * (1.0f / 8.0f));
            s[3] = base * ((float)(sub_byte1 >> 4)   * (1.0f / 8.0f));
            const uint8_t *qs = blk + 6;
            for (int quad = 0; quad < 4; quad++) {
                const uint8_t *q_quad = qs + quad * 16;
                float sq = s[quad];
                int base_idx = b * 128 + quad * 32;
                for (int i = 0; i < 32 && base_idx + i < width; i++) {
                    uint8_t byte = q_quad[i >> 1];
                    int q = ((i & 1) ? byte >> 4 : byte & 15) - 8;
                    out[base_idx + i] = (float)q * sq + offset;
                }
            }
        }
        return 0;
    }
    if (t->dtype == QWN_DT_HYPER_VSQ) {
        int blocks = (width + 255) / 256;
        const uint8_t *p = raw + (size_t)row * blocks * 138;
        for (int b = 0; b < blocks; b++) {
            const uint8_t *blk = p + b * 138;
            uint16_t hs, hm;
            memcpy(&hs, blk, 2);
            memcpy(&hm, blk + 2, 2);
            float base = half_to_float(hs);
            float offset = half_to_float(hm);
            const uint8_t *sub_bytes = blk + 4;
            float s[8];
            for (int oct = 0; oct < 8; oct++) {
                uint8_t sb = sub_bytes[oct >> 1];
                int s_val = (oct & 1) ? (sb >> 4) : (sb & 0x0F);
                s[oct] = base * ((float)s_val * (1.0f / 8.0f));
            }
            const uint8_t *qs = blk + 10;
            for (int oct = 0; oct < 8; oct++) {
                const uint8_t *q_oct = qs + oct * 16;
                float sq = s[oct];
                int base_idx = b * 256 + oct * 32;
                for (int i = 0; i < 32 && base_idx + i < width; i++) {
                    uint8_t byte = q_oct[i >> 1];
                    int q = ((i & 1) ? byte >> 4 : byte & 15) - 8;
                    out[base_idx + i] = (float)q * sq + offset;
                }
            }
        }
        return 0;
    }
    if (t->dtype == QWN_DT_HYPER_VSQ2) {
        int blocks = (width + 255) / 256;
        const uint8_t *p = raw + (size_t)row * blocks * 74;
        for (int b = 0; b < blocks; b++) {
            const uint8_t *blk = p + b * 74;
            uint16_t hs, hm;
            memcpy(&hs, blk, 2);
            memcpy(&hm, blk + 2, 2);
            float base = half_to_float(hs);
            float offset = half_to_float(hm);
            const uint8_t *sub_bytes = blk + 4;
            float s[8];
            for (int oct = 0; oct < 8; oct++) {
                uint8_t sb = sub_bytes[oct >> 1];
                int s_val = (oct & 1) ? (sb >> 4) : (sb & 0x0F);
                s[oct] = base * ((float)s_val * (1.0f / 8.0f));
            }
            const uint8_t *qs = blk + 10;
            for (int oct = 0; oct < 8; oct++) {
                const uint8_t *q_oct = qs + oct * 8;
                float sq = s[oct];
                int base_idx = b * 256 + oct * 32;
                for (int i = 0; i < 32 && base_idx + i < width; i++) {
                    uint8_t byte = q_oct[i >> 2];
                    int shift = (i & 3) * 2;
                    int q = ((byte >> shift) & 3) - 1;
                    out[base_idx + i] = (float)q * sq + offset;
                }
            }
        }
        return 0;
    }
    if (t->dtype == QWN_DT_BYTES) {
        size_t total_b = (size_t)t->byte_size;
        size_t rows = t->shape[1] ? (size_t)t->shape[1] : 1;
        size_t row_b = total_b / rows;
        if (row_b >= (size_t)((width + 31) / 32) * 18) {
            int blocks = (width + 31) / 32;
            const uint8_t *p = raw + (size_t)row * row_b;
            for (int b = 0; b < blocks; b++) {
                uint16_t hs; memcpy(&hs, p + b * 18, 2);
                float scale = half_to_float(hs);
                for (int i = 0; i < 32 && b * 32 + i < width; i++) {
                    uint8_t byte = p[b * 18 + 2 + (i >> 1)];
                    int q = ((i & 1) ? byte >> 4 : byte & 15) - 8;
                    out[b * 32 + i] = (float)q * scale;
                }
            }
            return 0;
        } else if (row_b >= (size_t)width * 2) {
            const uint16_t *p = (const uint16_t *)(raw + (size_t)row * row_b);
            for (int i = 0; i < width; i++) out[i] = half_to_float(p[i]);
            return 0;
        }
    }
    if (t->dtype == QWN_DT_F32) {
        memcpy(out, raw + (size_t)row * width * 4, (size_t)width * 4);
        return 0;
    }
    if (t->dtype == QWN_DT_F16 || t->dtype == QWN_DT_BF16) {
        const uint16_t *p = (const uint16_t *)raw + (size_t)row * width;
        int i = 0;
#if defined(__AVX2__)
        if (t->dtype == QWN_DT_F16) {
#if defined(__F16C__)
            for (; i <= width - 8; i += 8) {
                __m128i h8 = _mm_loadu_si128((const __m128i *)(p + i));
                __m256 f8 = _mm256_cvtph_ps(h8);
                _mm256_storeu_ps(out + i, f8);
            }
#endif
        } else if (t->dtype == QWN_DT_BF16) {
            for (; i <= width - 8; i += 8) {
                __m128i h8 = _mm_loadu_si128((const __m128i *)(p + i));
                __m256i u32 = _mm256_cvtepu16_epi32(h8);
                __m256i f32bits = _mm256_slli_epi32(u32, 16);
                _mm256_storeu_si256((__m256i *)(out + i), f32bits);
            }
        }
#endif
        for (; i < width; i++)
            out[i] = t->dtype == QWN_DT_F16 ? half_to_float(p[i]) : bf16_to_float(p[i]);
        return 0;
    }
    return -1;
}

#if QWN_AVX512_RUNTIME_COMPILED
__attribute__((target("avx512f,fma")))
static inline float qwn_dot_f32_avx512(const float *a, const float *b, int K) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    int k = 0;
    for (; k <= K - 32; k += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_loadu_ps(b + k), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k + 16), _mm512_loadu_ps(b + k + 16), acc1);
    }
    for (; k <= K - 16; k += 16)
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_loadu_ps(b + k), acc0);
    float sum = hsum_ps_avx512(_mm512_add_ps(acc0, acc1));
    for (; k < K; k++) sum += a[k] * b[k];
    return sum;
}
#endif

int qwn_matmul_f32(const QwnModel *m, const QwnTensorDesc *w,
                   const float *x, int M, int K, int N,
                   QwnScratch *scratch, float *y) {
    if (!w || w->n_dims != 2 || w->shape[0] != (uint64_t)K ||
        w->shape[1] != (uint64_t)N) return -1;
    if (w->dtype == QWN_DT_Q4_0)
        return qwn_matmul_q4_0_f32(m, w, x, M, K, N, scratch, y);
    if (w->dtype == QWN_DT_Q2_K || w->dtype == QWN_DT_Q3_K ||
        w->dtype == QWN_DT_Q8_K) {
        const uint8_t *raw = (const uint8_t *)qwn_data(m, w);
        if (!raw) return -1;
        int block_bytes = w->dtype == QWN_DT_Q2_K ? 84 :
                          w->dtype == QWN_DT_Q3_K ? 110 : 292;
        int blocks = (K + 255) / 256;
        size_t row_bytes = (size_t)blocks * block_bytes;
        if (row_bytes * (size_t)N > w->byte_size) return -1;
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if(N > 16)
#endif
        for (int n = 0; n < N; n++) {
            const uint8_t *row = raw + (size_t)n * row_bytes;
            for (int token = 0; token < M; token++) {
                const float *xr = x + (size_t)token * K;
                float sum = 0.0f;
                for (int k = 0; k < K; k++)
                    sum += xr[k] * qwn_k_value(row + (size_t)(k / 256) * block_bytes,
                                               w->dtype, k % 256);
                y[(size_t)token * N + n] = sum;
            }
        }
        return 0;
    }
    if (w->dtype == QWN_DT_HYPER_VSQ2)
        return qwn_matmul_hypervsq2_f32(m, w, x, M, K, N, scratch, y);
    if (w->dtype == QWN_DT_Q8_0) {
        return qwn_matmul_q8_0_f32(m, w, x, M, K, N, scratch, y);
    }
    if (w->dtype == QWN_DT_VSQ || w->dtype == QWN_DT_VSQ_ULTRA ||
        w->dtype == QWN_DT_HYPER_VSQ)
        return qwn_matmul_packed_f32(m, w, x, M, K, N, y);
    if (!scratch || K > scratch->padded_k) return -1;

    if (w->dtype == QWN_DT_F32) {
        const float *raw = (const float *)qwn_data(m, w);
        if (!raw) return -1;
        const QwnCpuFeatures *cpu = qwn_get_cpu_features();
        const int use_avx512 =
#if QWN_AVX512_RUNTIME_COMPILED
            (cpu && cpu->forced_mode != 1 && cpu->forced_mode != 2 && cpu->has_avx512f);
#else
            0;
        (void)cpu;
#endif
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if(N > 16)
#endif
        for (int n = 0; n < N; n++) {
            const float *row_p = raw + (size_t)n * K;
            for (int token = 0; token < M; token++) {
                const float *xr = x + (size_t)token * K;
                float sum = 0.0f;
#if QWN_AVX512_RUNTIME_COMPILED
                if (use_avx512) {
                    sum = qwn_dot_f32_avx512(xr, row_p, K);
                } else
#endif
                {
#if defined(__AVX2__)
                    __m256 sum_vec = _mm256_setzero_ps();
                    int k = 0;
                    for (; k <= K - 8; k += 8) {
                        __m256 vx = _mm256_loadu_ps(xr + k);
                        __m256 vw = _mm256_loadu_ps(row_p + k);
                        sum_vec = _mm256_fmadd_ps(vx, vw, sum_vec);
                    }
                    float tmp[8]; _mm256_storeu_ps(tmp, sum_vec);
                    sum = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
                    for (; k < K; k++) sum += xr[k] * row_p[k];
#else
                    for (int k = 0; k < K; k++) sum += xr[k] * row_p[k];
#endif
                }
                y[(size_t)token * N + n] = sum;
            }
        }
        return 0;
    }

    float *row = scratch->row_f32;
    for (int n = 0; n < N; n++) {
        if (qwn_row_f32(m,w,n,row,K) != 0) return -1;
        for (int token = 0; token < M; token++) {
            float sum = 0.0f;
            const float *xr = x + (size_t)token * K;
            for (int k = 0; k < K; k++) sum += xr[k] * row[k];
            y[(size_t)token * N + n] = sum;
        }
    }
    return 0;
}

int qwn_matmul_q4_0_f32_batch(const QwnModel *m, const QwnTensorDesc *weights,
                              const float *x, int M, int K, int N,
                              QwnScratch *scratch, float *y) {
    return qwn_matmul_q4_0_f32(m, weights, x, M, K, N, scratch, y);
}

int qwn_matmul_group_f32(const QwnModel *m, int count,
                         const QwnTensorDesc *const *weights, const int *Ns,
                         const float *x, int M, int K,
                         QwnScratch *scratch, float *const *ys) {
    if (!m || !weights || !Ns || !x || !ys || count < 1 || M < 1 || K < 1)
        return -1;
    if (count == 1)
        return qwn_matmul_f32(m, weights[0], x, M, K, Ns[0], scratch, ys[0]);
    if (count > 4 || !weights[0]) goto fallback;

    const uint32_t dt = weights[0]->dtype;
    if ((K & 31) != 0 || (dt != QWN_DT_Q8_0 && dt != QWN_DT_Q4_0)) goto fallback;
    if (dt == QWN_DT_Q8_0 && strcmp(qwn_q8_0_kernel_name(), "avx2") != 0) goto fallback;

    const int blocks = K / 32;
    const size_t row_bytes = (size_t)blocks * (dt == QWN_DT_Q8_0 ? 34u : 18u);
    int total_N = 0;
    for (int i = 0; i < count; i++) {
        const QwnTensorDesc *w = weights[i];
        int N = Ns[i];
        if (!w || !ys[i] || N < 1 || w->dtype != dt || w->n_dims != 2 ||
            w->shape[0] != (uint64_t)K || w->shape[1] != (uint64_t)N)
            goto fallback;
        if ((w->byte_offset & 63ULL) != 0 || w->byte_offset > m->file_size ||
            row_bytes * (size_t)N > m->file_size - w->byte_offset ||
            row_bytes * (size_t)N > w->byte_size)
            goto fallback;
        total_N += N;
    }

    if (dt == QWN_DT_Q4_0) {
        if (!scratch || M > scratch->max_tokens || K > scratch->padded_k) goto fallback;
        quantize_tokens(x, M, K, scratch);
    }

    const int step = (M > 1 && total_N >= 256) ? 16 : qwn_omp_chunk_size(total_N, blocks);
    int chunk_base[5];
    chunk_base[0] = 0;
    for (int i = 0; i < count; i++) {
        int c = (Ns[i] + step - 1) / step;
        chunk_base[i + 1] = chunk_base[i] + c;
    }
    const int total_chunks = chunk_base[count];
    const QwnCpuFeatures *cpu = qwn_get_cpu_features();
    const int use_avx512 =
#if QWN_AVX512_RUNTIME_COMPILED
        (cpu && cpu->forced_mode != 1 && cpu->forced_mode != 2 &&
         cpu->has_avx512f && cpu->has_avx512bw);
#else
        0;
    (void)cpu;
#endif
    const int use_avx512_vnni =
#if QWN_AVX512_RUNTIME_COMPILED
        use_avx512 && cpu->has_avx512vl && cpu->has_avx512_vnni;
#else
        0;
#endif

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(total_chunks > 1)
#endif
    for (int gc = 0; gc < total_chunks; gc++) {
        int p = 0;
        while (p + 1 < count && gc >= chunk_base[p + 1]) p++;
        const int n = (gc - chunk_base[p]) * step;
        const int N = Ns[p];
        int chunk = N - n;
        if (chunk > step) chunk = step;
        const uint8_t *rows = m->base + weights[p]->byte_offset + (size_t)n * row_bytes;
        float *yp = ys[p];

        if (dt == QWN_DT_Q8_0) {
            if (M == 1) {
                qwn_gemv_q8_0_rows(rows, x, blocks, chunk, row_bytes, yp + n);
            } else {
                const int tm_step = use_avx512 ? 8 : 4;
                for (int t0 = 0; t0 < M; t0 += tm_step) {
                    int tm = M - t0;
                    if (tm > tm_step) tm = tm_step;
                    const float *xs[8];
                    float *outs[8];
                    for (int t = 0; t < tm; t++) {
                        xs[t] = x + (size_t)(t0 + t) * K;
                        outs[t] = yp + (size_t)(t0 + t) * N + n;
                    }
#if QWN_AVX512_RUNTIME_COMPILED
                    if (use_avx512)
                        qwn_gemm_q8_0_chunk_avx512(rows, xs, tm, blocks, chunk, row_bytes, outs);
                    else
#endif
                    {
#if defined(__AVX2__) && defined(__F16C__)
                        qwn_gemm_q8_0_chunk_avx2(rows, xs, tm, blocks, chunk, row_bytes, outs);
#else
                        for (int t = 0; t < tm; t++)
                            qwn_gemv_q8_0_rows(rows, xs[t], blocks, chunk, row_bytes, outs[t]);
#endif
                    }
                }
            }
        } else {
            if (M == 1) {
                const int8_t *q8 = scratch->q8;
                const float x_scale = scratch->token_scales[0];
                const int32_t *asums = scratch->activation_sum_enabled ? scratch->activation_sums : NULL;
                qwn_gemv_q4_0_rows(rows, q8, asums, x_scale, blocks, chunk, row_bytes, yp + n);
            } else {
                const int tm_step = use_avx512_vnni ? 8 : 4;
                for (int t0 = 0; t0 < M; t0 += tm_step) {
                    int tm = M - t0;
                    if (tm > tm_step) tm = tm_step;
                    const int8_t *q8p[8];
                    const int32_t *asump[8];
                    float xscales[8];
                    float *outs[8];
                    for (int t = 0; t < tm; t++) {
                        q8p[t] = scratch->q8 + (size_t)(t0 + t) * scratch->padded_k;
                        asump[t] = scratch->activation_sum_enabled
                            ? scratch->activation_sums + (size_t)(t0 + t) * scratch->activation_sum_blocks
                            : NULL;
                        xscales[t] = scratch->token_scales[t0 + t];
                        outs[t] = yp + (size_t)(t0 + t) * N + n;
                    }
#if QWN_AVX512_RUNTIME_COMPILED
                    if (use_avx512_vnni)
                        qwn_gemm_q4_0_chunk_avx512_vnni(rows, q8p, asump, xscales, tm,
                                                        blocks, chunk, row_bytes, outs);
                    else
#endif
                    {
#if defined(__AVX2__)
                        qwn_gemm_q4_0_chunk_avx2(rows, q8p, asump, xscales, tm,
                                                 blocks, chunk, row_bytes, outs);
#else
                        for (int t = 0; t < tm; t++)
                            qwn_gemv_q4_0_rows(rows, q8p[t], asump[t], xscales[t],
                                               blocks, chunk, row_bytes, outs[t]);
#endif
                    }
                }
            }
        }
    }
    return 0;

fallback:
    for (int i = 0; i < count; i++) {
        if (M > 1) {
            if (weights[i]->dtype == QWN_DT_Q8_0 &&
                qwn_matmul_q8_0_f32_batch(m, weights[i], x, M, K, Ns[i], scratch, ys[i]) == 0)
                continue;
            if (weights[i]->dtype == QWN_DT_Q4_0 &&
                qwn_matmul_q4_0_f32_batch(m, weights[i], x, M, K, Ns[i], scratch, ys[i]) == 0)
                continue;
        }
        if (qwn_matmul_f32(m, weights[i], x, M, K, Ns[i], scratch, ys[i]) != 0)
            return -1;
    }
    return 0;
}

int qwn_run_hardware_probe(int max_threads, QwnHardwareProbe *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    const double t_total0 = qwn_kernel_wall_seconds();
    const QwnCpuFeatures *cpu = qwn_get_cpu_features();
    snprintf(out->isa_name, sizeof(out->isa_name), "%s",
             cpu->has_avx512f && cpu->has_avx512_vnni ? "avx512-vnni" :
             cpu->has_avx512f ? "avx512" :
             cpu->has_vnni ? "avx2-vnni" :
             cpu->has_avx2 ? "avx2" : "scalar");
    snprintf(out->q8_kernel_name, sizeof(out->q8_kernel_name), "%s", qwn_q8_0_kernel_name());

#if defined(_OPENMP)
    const int orig_threads = omp_get_max_threads();
    int hw_cap = max_threads > 0 ? max_threads : orig_threads;
    if (hw_cap < 1) hw_cap = 1;
#else
    const int orig_threads = 1;
    int hw_cap = 1;
    (void)max_threads;
#endif
    out->physical_cores = hw_cap;

    const int K = 4096;
    const int N_q4 = 131072; /* 288 MiB Q4_0: exceeds 80+ MiB L2+L3 caches to probe true DRAM bandwidth */
    const int N_q8 = 65536;  /* 272 MiB Q8_0: exceeds L2+L3 caches */
    const int N_max = N_q4 > N_q8 ? N_q4 : N_q8;
    const size_t q4_bytes = (size_t)N_q4 * (size_t)(K / 32) * 18u;
    const size_t q8_bytes = (size_t)N_q8 * (size_t)(K / 32) * 34u;

    uint8_t *q4_buf = (uint8_t *)aligned_malloc64(q4_bytes);
    uint8_t *q8_buf = (uint8_t *)aligned_malloc64(q8_bytes);
    float *x = (float *)aligned_malloc64((size_t)K * sizeof(float));
    float *y = (float *)aligned_malloc64((size_t)N_max * sizeof(float));
    if (!q4_buf || !q8_buf || !x || !y) {
        aligned_free64(q4_buf);
        aligned_free64(q8_buf);
        aligned_free64(x);
        aligned_free64(y);
        return -1;
    }

    QwnScratch scratch;
    if (qwn_scratch_init(&scratch, 1, K) != 0) {
        aligned_free64(q4_buf);
        aligned_free64(q8_buf);
        aligned_free64(x);
        aligned_free64(y);
        return -1;
    }

    /* Populate finite FP16 scales (0x3C00 = 1.0) and deterministic nibbles/bytes
     * so dequantization hits the exact hot path with zero subnormals/NaNs. */
    for (int i = 0; i < K; i++) x[i] = sinf((float)(i + 1) * 0.01f);
    memset(q4_buf, 0x79, q4_bytes);
    for (int r = 0; r < N_q4; r++) {
        uint8_t *rp = q4_buf + (size_t)r * (size_t)(K / 32) * 18u;
        for (int b = 0; b < K / 32; b++) {
            rp[(size_t)b * 18u + 0] = 0x00;
            rp[(size_t)b * 18u + 1] = 0x3C;
        }
    }
    memset(q8_buf, 0x05, q8_bytes);
    for (int r = 0; r < N_q8; r++) {
        uint8_t *rp = q8_buf + (size_t)r * (size_t)(K / 32) * 34u;
        for (int b = 0; b < K / 32; b++) {
            rp[(size_t)b * 34u + 0] = 0x00;
            rp[(size_t)b * 34u + 1] = 0x3C;
        }
    }

    QwnModel mq4, mq8;
    memset(&mq4, 0, sizeof(mq4));
    memset(&mq8, 0, sizeof(mq8));
    mq4.base = q4_buf; mq4.file_size = q4_bytes;
    mq8.base = q8_buf; mq8.file_size = q8_bytes;

    QwnTensorDesc tq4, tq8;
    memset(&tq4, 0, sizeof(tq4));
    memset(&tq8, 0, sizeof(tq8));
    tq4.dtype = QWN_DT_Q4_0; tq4.n_dims = 2; tq4.shape[0] = (uint64_t)K; tq4.shape[1] = (uint64_t)N_q4; tq4.byte_size = q4_bytes;
    tq8.dtype = QWN_DT_Q8_0; tq8.n_dims = 2; tq8.shape[0] = (uint64_t)K; tq8.shape[1] = (uint64_t)N_q8; tq8.byte_size = q8_bytes;

    const int raw_cands[6] = {1, 4, 8, 12, 16, hw_cap};
    int cands[8];
    int n_cands = 0;
    for (int i = 0; i < 6; i++) {
        int c = raw_cands[i];
        if (c < 1 || c > hw_cap) continue;
        int dup = 0;
        for (int j = 0; j < n_cands; j++) if (cands[j] == c) { dup = 1; break; }
        if (!dup) cands[n_cands++] = c;
    }

    out->tested_count = n_cands;
    out->optimal_threads = hw_cap;
    const int reps = 2;
    for (int ci = 0; ci < n_cands; ci++) {
        int t = cands[ci];
#if defined(_OPENMP)
        omp_set_num_threads(t);
#endif
        out->tested_threads[ci] = t;
        qwn_matmul_q4_0_f32(&mq4, &tq4, x, 1, K, N_q4, &scratch, y);
        double q4_t0 = qwn_kernel_wall_seconds();
        for (int r = 0; r < reps; r++) qwn_matmul_q4_0_f32(&mq4, &tq4, x, 1, K, N_q4, &scratch, y);
        double q4_dt = qwn_kernel_wall_seconds() - q4_t0;
        double q4_gbs = q4_dt > 0.0 ? ((double)q4_bytes * reps) / (q4_dt * 1e9) : 0.0;

        qwn_matmul_q8_0_f32(&mq8, &tq8, x, 1, K, N_q8, &scratch, y);
        double q8_t0 = qwn_kernel_wall_seconds();
        for (int r = 0; r < reps; r++) qwn_matmul_q8_0_f32(&mq8, &tq8, x, 1, K, N_q8, &scratch, y);
        double q8_dt = qwn_kernel_wall_seconds() - q8_t0;
        double q8_gbs = q8_dt > 0.0 ? ((double)q8_bytes * reps) / (q8_dt * 1e9) : 0.0;

        out->q4_gb_s_by_thread[ci] = q4_gbs;
        out->q8_gb_s_by_thread[ci] = q8_gbs;
        if (t == 1) out->single_thread_q4_0_gb_s = q4_gbs;
        if (q4_gbs > out->best_q4_0_gb_s) {
            out->best_q4_0_gb_s = q4_gbs;
            out->optimal_threads = t;
        }
        if (q8_gbs > out->best_q8_0_gb_s) out->best_q8_0_gb_s = q8_gbs;
    }
    for (int ci = 0; ci < n_cands; ci++) {
        if (out->q4_gb_s_by_thread[ci] >= out->best_q4_0_gb_s * 0.98) {
            out->optimal_threads = out->tested_threads[ci];
            break;
        }
    }
    out->peak_tok_per_sec_est_7b_q4 = out->best_q4_0_gb_s / 4.2;
    out->peak_tok_per_sec_est_27b_q4 = out->best_q4_0_gb_s / 14.5;
#if defined(_OPENMP)
    omp_set_num_threads(orig_threads);
#endif
    qwn_scratch_destroy(&scratch);
    aligned_free64(q4_buf);
    aligned_free64(q8_buf);
    aligned_free64(x);
    aligned_free64(y);
    out->probe_duration_ms = (qwn_kernel_wall_seconds() - t_total0) * 1000.0;
    return 0;
}
