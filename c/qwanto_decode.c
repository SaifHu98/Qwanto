#if !defined(_WIN32)
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#endif

#include "qwanto_decode.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#ifdef _WIN32
#include <direct.h>
#include <windows.h>
#else
#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <unistd.h>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__AVX2__) || ((defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__)))
#include <immintrin.h>
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))
#include <cpuid.h>
#define QWN_SHANI_COMPILED 1
#else
#define QWN_SHANI_COMPILED 0
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && defined(__F16C__) && (defined(__clang__) || defined(__GNUC__))
#define QWN_DECODE_AVX512_COMPILED 1
#else
#define QWN_DECODE_AVX512_COMPILED 0
#endif

#if defined(__AVX2__)
static inline float qwn_hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

/* Vectorized IEEE-accurate expf(x) (< 2e-7 relative error) via Cody-Waite
 * range reduction + degree-6 Horner minimax polynomial. */
static inline __m256 qwn_fast_exp_avx2(__m256 x) {
    const __m256 lo_lim = _mm256_set1_ps(-87.336544f);
    const __m256 hi_lim = _mm256_set1_ps(88.722839f);
    x = _mm256_max_ps(_mm256_min_ps(x, hi_lim), lo_lim);
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187045e-6f);
    __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(kf, ln2_hi, x);
    r = _mm256_fnmadd_ps(kf, ln2_lo, r);
    __m256 p = _mm256_set1_ps(0.00138888889f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.00833333333f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.04166666667f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.16666666667f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    __m256i ki = _mm256_cvtps_epi32(kf);
    __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23));
    return _mm256_mul_ps(p, pow2n);
}
#endif

#if QWN_DECODE_AVX512_COMPILED
__attribute__((target("avx512f,fma")))
static inline float qwn_hsum512_ps(__m512 v) {
    __m256 lo = _mm512_castps512_ps256(v);
    __m256 hi = _mm256_castsi256_ps(_mm512_extracti64x4_epi64(_mm512_castps_si512(v), 1));
    return qwn_hsum256_ps(_mm256_add_ps(lo, hi));
}

__attribute__((target("avx512f,fma")))
static inline __m512 qwn_fast_exp_avx512(__m512 x) {
    const __m512 lo_lim = _mm512_set1_ps(-87.336544f);
    const __m512 hi_lim = _mm512_set1_ps(88.722839f);
    x = _mm512_max_ps(_mm512_min_ps(x, hi_lim), lo_lim);
    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo = _mm512_set1_ps(1.428606765330187045e-6f);
    __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(kf, ln2_hi, x);
    r = _mm512_fnmadd_ps(kf, ln2_lo, r);
    __m512 p = _mm512_set1_ps(0.00138888889f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.00833333333f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.04166666667f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.16666666667f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    __m512i ki = _mm512_cvtps_epi32(kf);
    __m512 pow2n = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23));
    return _mm512_mul_ps(p, pow2n);
}

__attribute__((target("avx512f,fma")))
static void qwn_silu_inplace_avx512(float *x, int n) {
    const __m512 ones = _mm512_set1_ps(1.0f);
    const __m512 zeros = _mm512_setzero_ps();
    int i = 0;
    for (; i <= n - 16; i += 16) {
        __m512 v = _mm512_loadu_ps(x + i);
        __m512 e = qwn_fast_exp_avx512(_mm512_sub_ps(zeros, v));
        _mm512_storeu_ps(x + i, _mm512_div_ps(v, _mm512_add_ps(ones, e)));
    }
    for (; i < n; i++) {
        float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
}

__attribute__((target("avx512f,fma")))
static void qwn_silu_mul_avx512(float *out, const float *gate, const float *up, int n) {
    const __m512 ones = _mm512_set1_ps(1.0f);
    const __m512 zeros = _mm512_setzero_ps();
    int i = 0;
    for (; i <= n - 16; i += 16) {
        __m512 g = _mm512_loadu_ps(gate + i);
        __m512 u = _mm512_loadu_ps(up + i);
        __m512 e = qwn_fast_exp_avx512(_mm512_sub_ps(zeros, g));
        __m512 silu = _mm512_div_ps(g, _mm512_add_ps(ones, e));
        _mm512_storeu_ps(out + i, _mm512_mul_ps(silu, u));
    }
    for (; i < n; i++) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__attribute__((target("avx512f,fma")))
static void qwn_apply_gate_silu_avx512(float *out, const float *gate, int n) {
    const __m512 ones = _mm512_set1_ps(1.0f);
    const __m512 zeros = _mm512_setzero_ps();
    int i = 0;
    for (; i <= n - 16; i += 16) {
        __m512 o = _mm512_loadu_ps(out + i);
        __m512 g = _mm512_loadu_ps(gate + i);
        __m512 e = qwn_fast_exp_avx512(_mm512_sub_ps(zeros, g));
        __m512 silu = _mm512_div_ps(g, _mm512_add_ps(ones, e));
        _mm512_storeu_ps(out + i, _mm512_mul_ps(o, silu));
    }
    for (; i < n; i++) {
        float g = gate[i];
        out[i] *= g / (1.0f + expf(-g));
    }
}
#endif

static inline int qwn_decode_use_avx512(void) {
#if QWN_DECODE_AVX512_COMPILED
    const QwnCpuFeatures *cpu = qwn_get_cpu_features();
    return cpu && cpu->forced_mode != 1 && cpu->forced_mode != 2 && cpu->has_avx512f;
#else
    return 0;
#endif
}

static void qwn_silu_inplace(float *x, int n) {
#if QWN_DECODE_AVX512_COMPILED
    if (qwn_decode_use_avx512()) { qwn_silu_inplace_avx512(x, n); return; }
#endif
#if defined(__AVX2__)
    const __m256 ones = _mm256_set1_ps(1.0f);
    const __m256 neg0 = _mm256_set1_ps(-0.0f);
    int i = 0;
    for (; i <= n - 8; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 e = qwn_fast_exp_avx2(_mm256_xor_ps(v, neg0));
        _mm256_storeu_ps(x + i, _mm256_div_ps(v, _mm256_add_ps(ones, e)));
    }
    for (; i < n; i++) {
        float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
#else
    for (int i = 0; i < n; i++) {
        float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
#endif
}

static void qwn_silu_mul(float *out, const float *gate, const float *up, int n) {
#if QWN_DECODE_AVX512_COMPILED
    if (qwn_decode_use_avx512()) { qwn_silu_mul_avx512(out, gate, up, n); return; }
#endif
#if defined(__AVX2__)
    const __m256 ones = _mm256_set1_ps(1.0f);
    const __m256 neg0 = _mm256_set1_ps(-0.0f);
    int i = 0;
    for (; i <= n - 8; i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 u = _mm256_loadu_ps(up + i);
        __m256 e = qwn_fast_exp_avx2(_mm256_xor_ps(g, neg0));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_div_ps(g, _mm256_add_ps(ones, e)), u));
    }
    for (; i < n; i++) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
#else
    for (int i = 0; i < n; i++) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
#endif
}

static void qwn_apply_gate_silu(float *out, const float *gate, int n) {
#if QWN_DECODE_AVX512_COMPILED
    if (qwn_decode_use_avx512()) { qwn_apply_gate_silu_avx512(out, gate, n); return; }
#endif
#if defined(__AVX2__)
    const __m256 ones = _mm256_set1_ps(1.0f);
    const __m256 neg0 = _mm256_set1_ps(-0.0f);
    int i = 0;
    for (; i <= n - 8; i += 8) {
        __m256 o = _mm256_loadu_ps(out + i);
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 e = qwn_fast_exp_avx2(_mm256_xor_ps(g, neg0));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(o, _mm256_div_ps(g, _mm256_add_ps(ones, e))));
    }
    for (; i < n; i++) {
        float g = gate[i];
        out[i] *= g / (1.0f + expf(-g));
    }
#else
    for (int i = 0; i < n; i++) {
        float g = gate[i];
        out[i] *= g / (1.0f + expf(-g));
    }
#endif
}

static void qwn_debug_dump(const struct QwnDecoder *, const char *, int, int,
                           const float *, int);

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static void vec_add(float *dst, const float *src, int n);

double qwn_decode_wall_seconds(void) {
#ifdef _WIN32
    static LARGE_INTEGER frequency;
    static int initialized = 0;
    LARGE_INTEGER counter;
    if (!initialized) {
        QueryPerformanceFrequency(&frequency);
        initialized = 1;
    }
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart / (double)frequency.QuadPart;
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
        return (double)clock() / (double)CLOCKS_PER_SEC;
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
#endif
}

typedef struct {
    uint32_t state[8];
    uint64_t bit_count;
    uint8_t block[64];
    size_t used;
} QwnSha256;

static uint32_t qwn_sha256_rotr(uint32_t value, unsigned count) {
    return (value >> count) | (value << (32u - count));
}

static void qwn_sha256_transform(QwnSha256 *ctx, const uint8_t block[64]) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t words[64];
    uint32_t a, b, c, d, e, f, g, h;
    for (int i = 0; i < 16; i++) {
        words[i] = ((uint32_t)block[i * 4] << 24) |
                   ((uint32_t)block[i * 4 + 1] << 16) |
                   ((uint32_t)block[i * 4 + 2] << 8) |
                   (uint32_t)block[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = qwn_sha256_rotr(words[i - 15], 7) ^
                      qwn_sha256_rotr(words[i - 15], 18) ^ (words[i - 15] >> 3);
        uint32_t s1 = qwn_sha256_rotr(words[i - 2], 17) ^
                      qwn_sha256_rotr(words[i - 2], 19) ^ (words[i - 2] >> 10);
        words[i] = words[i - 16] + s0 + words[i - 7] + s1;
    }
    a = ctx->state[0]; b = ctx->state[1]; c = ctx->state[2]; d = ctx->state[3];
    e = ctx->state[4]; f = ctx->state[5]; g = ctx->state[6]; h = ctx->state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t s1 = qwn_sha256_rotr(e, 6) ^ qwn_sha256_rotr(e, 11) ^ qwn_sha256_rotr(e, 25);
        uint32_t choose = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + s1 + choose + k[i] + words[i];
        uint32_t s0 = qwn_sha256_rotr(a, 2) ^ qwn_sha256_rotr(a, 13) ^ qwn_sha256_rotr(a, 22);
        uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = s0 + majority;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

#if QWN_SHANI_COMPILED
static int qwn_cpu_has_shani(void) {
    static int cached = -1;
    if (cached >= 0) return cached;
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid_max(0, NULL) || __get_cpuid_max(0, NULL) < 7) {
        cached = 0;
        return 0;
    }
    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    int has_sse41 = ((ecx & (1u << 19)) != 0u) && ((ecx & (1u << 9)) != 0u);
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    cached = (has_sse41 && (ebx & (1u << 29)) != 0u) ? 1 : 0;
    return cached;
}

__attribute__((target("sha,sse4.1,ssse3")))
static void qwn_sha256_transform_shani_blocks(QwnSha256 *ctx, const uint8_t *data, size_t nblocks) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    const __m128i bswap = _mm_set_epi64x(0x0c0d0e0f08090a0bLL, 0x0405060700010203LL);
    __m128i s0 = _mm_loadu_si128((const __m128i *)&ctx->state[0]);
    __m128i s1 = _mm_loadu_si128((const __m128i *)&ctx->state[4]);
    __m128i r0 = _mm_shuffle_epi32(s0, 0x1B);
    __m128i r1 = _mm_shuffle_epi32(s1, 0x1B);
    __m128i STATE0 = _mm_unpackhi_epi64(r1, r0);
    __m128i STATE1 = _mm_unpacklo_epi64(r1, r0);

    for (size_t blk = 0; blk < nblocks; blk++) {
        const uint8_t *bp = data + blk * 64u;
        const __m128i ABEF_SAVE = STATE0;
        const __m128i CDGH_SAVE = STATE1;

        __m128i MSG0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(bp + 0)), bswap);
        __m128i MSG = _mm_add_epi32(MSG0, _mm_loadu_si128((const __m128i *)&k[0]));
        STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
        STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, _mm_shuffle_epi32(MSG, 0x0E));

        __m128i MSG1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(bp + 16)), bswap);
        MSG = _mm_add_epi32(MSG1, _mm_loadu_si128((const __m128i *)&k[4]));
        STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
        STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, _mm_shuffle_epi32(MSG, 0x0E));
        MSG0 = _mm_sha256msg1_epu32(MSG0, MSG1);

        __m128i MSG2 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(bp + 32)), bswap);
        MSG = _mm_add_epi32(MSG2, _mm_loadu_si128((const __m128i *)&k[8]));
        STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
        STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, _mm_shuffle_epi32(MSG, 0x0E));
        MSG1 = _mm_sha256msg1_epu32(MSG1, MSG2);

        __m128i MSG3 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(bp + 48)), bswap);
        MSG = _mm_add_epi32(MSG3, _mm_loadu_si128((const __m128i *)&k[12]));
        STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
        STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, _mm_shuffle_epi32(MSG, 0x0E));

        for (int ki = 16; ki < 64; ki += 16) {
            MSG0 = _mm_add_epi32(MSG0, _mm_alignr_epi8(MSG3, MSG2, 4));
            MSG0 = _mm_sha256msg2_epu32(MSG0, MSG3);
            MSG = _mm_add_epi32(MSG0, _mm_loadu_si128((const __m128i *)&k[ki]));
            STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
            STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, _mm_shuffle_epi32(MSG, 0x0E));
            MSG2 = _mm_sha256msg1_epu32(MSG2, MSG3);

            MSG1 = _mm_add_epi32(MSG1, _mm_alignr_epi8(MSG0, MSG3, 4));
            MSG1 = _mm_sha256msg2_epu32(MSG1, MSG0);
            MSG = _mm_add_epi32(MSG1, _mm_loadu_si128((const __m128i *)&k[ki + 4]));
            STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
            STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, _mm_shuffle_epi32(MSG, 0x0E));
            MSG3 = _mm_sha256msg1_epu32(MSG3, MSG0);

            MSG2 = _mm_add_epi32(MSG2, _mm_alignr_epi8(MSG1, MSG0, 4));
            MSG2 = _mm_sha256msg2_epu32(MSG2, MSG1);
            MSG = _mm_add_epi32(MSG2, _mm_loadu_si128((const __m128i *)&k[ki + 8]));
            STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
            STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, _mm_shuffle_epi32(MSG, 0x0E));
            if (ki < 48) MSG0 = _mm_sha256msg1_epu32(MSG0, MSG1);

            MSG3 = _mm_add_epi32(MSG3, _mm_alignr_epi8(MSG2, MSG1, 4));
            MSG3 = _mm_sha256msg2_epu32(MSG3, MSG2);
            MSG = _mm_add_epi32(MSG3, _mm_loadu_si128((const __m128i *)&k[ki + 12]));
            STATE1 = _mm_sha256rnds2_epu32(STATE1, STATE0, MSG);
            STATE0 = _mm_sha256rnds2_epu32(STATE0, STATE1, _mm_shuffle_epi32(MSG, 0x0E));
            if (ki < 48) MSG1 = _mm_sha256msg1_epu32(MSG1, MSG2);
        }

        STATE0 = _mm_add_epi32(STATE0, ABEF_SAVE);
        STATE1 = _mm_add_epi32(STATE1, CDGH_SAVE);
    }

    r0 = _mm_shuffle_epi32(STATE0, 0x1B);
    r1 = _mm_shuffle_epi32(STATE1, 0x1B);
    _mm_storeu_si128((__m128i *)&ctx->state[0], _mm_unpacklo_epi64(r0, r1));
    _mm_storeu_si128((__m128i *)&ctx->state[4], _mm_unpackhi_epi64(r0, r1));
}
#endif

static void qwn_sha256_init(QwnSha256 *ctx) {
    static const uint32_t initial[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    memcpy(ctx->state, initial, sizeof(initial));
    ctx->bit_count = 0;
    ctx->used = 0;
}

static void qwn_sha256_update(QwnSha256 *ctx, const uint8_t *data, size_t length) {
    if (ctx->used > 0 && length > 0) {
        size_t take = sizeof(ctx->block) - ctx->used;
        if (take > length) take = length;
        memcpy(ctx->block + ctx->used, data, take);
        ctx->used += take;
        ctx->bit_count += (uint64_t)take * 8u;
        data += take;
        length -= take;
        if (ctx->used == sizeof(ctx->block)) {
            qwn_sha256_transform(ctx, ctx->block);
            ctx->used = 0;
        }
    }
    if (length >= 64u) {
        size_t full_blocks = length / 64u;
        size_t full_bytes = full_blocks * 64u;
#if QWN_SHANI_COMPILED
        if (qwn_cpu_has_shani()) {
            qwn_sha256_transform_shani_blocks(ctx, data, full_blocks);
        } else
#endif
        {
            for (size_t b = 0; b < full_blocks; b++)
                qwn_sha256_transform(ctx, data + b * 64u);
        }
        ctx->bit_count += (uint64_t)full_bytes * 8u;
        data += full_bytes;
        length -= full_bytes;
    }
    if (length > 0) {
        memcpy(ctx->block + ctx->used, data, length);
        ctx->used += length;
        ctx->bit_count += (uint64_t)length * 8u;
    }
}

static void qwn_sha256_final(QwnSha256 *ctx, uint8_t digest[32]) {
    uint64_t bits = ctx->bit_count;
    ctx->block[ctx->used++] = 0x80;
    if (ctx->used > 56) {
        memset(ctx->block + ctx->used, 0, sizeof(ctx->block) - ctx->used);
        qwn_sha256_transform(ctx, ctx->block);
        ctx->used = 0;
    }
    memset(ctx->block + ctx->used, 0, 56 - ctx->used);
    for (int i = 0; i < 8; i++) ctx->block[56 + i] = (uint8_t)(bits >> (56 - i * 8));
    qwn_sha256_transform(ctx, ctx->block);
    for (int i = 0; i < 8; i++) {
        digest[i * 4] = (uint8_t)(ctx->state[i] >> 24);
        digest[i * 4 + 1] = (uint8_t)(ctx->state[i] >> 16);
        digest[i * 4 + 2] = (uint8_t)(ctx->state[i] >> 8);
        digest[i * 4 + 3] = (uint8_t)ctx->state[i];
    }
}

int qwn_sha256_file_hex(const char *path, char output[65]) {
    const size_t io_buf_bytes = 4u * 1024u * 1024u;
    uint8_t stack_buf[64 * 1024];
    uint8_t *buf = (uint8_t *)malloc(io_buf_bytes);
    size_t buf_cap = buf ? io_buf_bytes : sizeof(stack_buf);
    if (!buf) buf = stack_buf;

    uint8_t digest[32];
    QwnSha256 ctx;
    qwn_sha256_init(&ctx);

    int ok = 0;
#ifdef _WIN32
    HANDLE hFile = INVALID_HANDLE_VALUE;
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path ? path : "", -1, NULL, 0);
    if (wlen > 0) {
        wchar_t *wpath = (wchar_t *)malloc((size_t)wlen * sizeof(wchar_t));
        if (wpath) {
            MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath, wlen);
            hFile = CreateFileW(wpath, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                NULL, OPEN_EXISTING,
                                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
            free(wpath);
        }
    }
    if (hFile == INVALID_HANDLE_VALUE) {
        if (buf != stack_buf) free(buf);
        return -1;
    }
    for (;;) {
        DWORD nr = 0;
        DWORD want = buf_cap > 0x7fffffffu ? 0x7fffffffu : (DWORD)buf_cap;
        if (!ReadFile(hFile, buf, want, &nr, NULL)) {
            ok = -1;
            break;
        }
        if (nr == 0) break;
        qwn_sha256_update(&ctx, buf, (size_t)nr);
    }
    CloseHandle(hFile);
#else
    FILE *file = fopen(path, "rb");
    if (!file) {
        if (buf != stack_buf) free(buf);
        return -1;
    }
    setvbuf(file, NULL, _IOFBF, 1024 * 1024);
    size_t count;
    while ((count = fread(buf, 1, buf_cap, file)) > 0)
        qwn_sha256_update(&ctx, buf, count);
    ok = ferror(file) ? -1 : 0;
    fclose(file);
#endif
    if (buf != stack_buf) free(buf);
    if (ok != 0) return -1;
    qwn_sha256_final(&ctx, digest);
    for (int i = 0; i < 32; i++) snprintf(output + i * 2, 3, "%02x", digest[i]);
    output[64] = '\0';
    return 0;
}

static size_t up64(size_t n) { return (n + 63u) & ~63u; }

static void *alloc64(size_t bytes) {
#ifdef _WIN32
    return _aligned_malloc(up64(bytes), 64);
#else
    void *p = NULL; return posix_memalign(&p, 64, up64(bytes)) == 0 ? p : NULL;
#endif
}
static void free64(void *p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

static uint64_t env_gib_bytes(const char *name) {
    const char *value = getenv(name);
    if (!value || !*value) return 0;
    char *end = NULL;
    double gib = strtod(value, &end);
    if (end == value || gib <= 0.0) return 0;
    if (gib > (double)(SIZE_MAX / (size_t)(1u << 30)))
        return SIZE_MAX;
    return (uint64_t)(gib * (double)(1u << 30));
}

/* Host physical memory used to size the default RAM tier. This is only a
 * placement hint: an explicit RAM_GB always wins, and the tier remains a
 * budget the planner must respect. */
static uint64_t host_available_ram_bytes(void) {
#ifdef _WIN32
    MEMORYSTATUSEX status;
    memset(&status, 0, sizeof(status));
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status))
        return (uint64_t)((double)status.ullAvailPhys * 0.75);
#elif defined(_SC_AVPHYS_PAGES) && defined(_SC_PAGESIZE)
    long pages = sysconf(_SC_AVPHYS_PAGES);
    long page_size = sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_size > 0)
        return (uint64_t)((double)pages * (double)page_size * 0.75);
#endif
    return 0;
}

/* Up-front prefetch is a latency hint, not a residency policy: a large model
 * must not stall model open by streaming its entire RAM tier from disk. */
#define QWN_INITIAL_PREFETCH_CAP ((uint64_t)1u << 30)

static void init_residency(QwnDecoder *d) {
    d->residency_items = (QwnPlacement *)calloc(d->model.hdr.n_tensors,
                                                  sizeof(QwnPlacement));
    if (!d->residency_items) return;
    uint64_t gpu_budget = 0;
#ifdef COLI_CUDA
    if (d->cuda_enabled) {
        uint64_t configured = env_gib_bytes("CUDA_EXPERT_GB");
        for (int i = 0; i < d->cuda_device_count; i++) {
            size_t free_bytes = 0, total_bytes = 0;
            if (coli_cuda_mem_info(d->cuda_devices[i], &free_bytes, &total_bytes)) {
                size_t budget = configured ? (size_t)(configured / (uint64_t)d->cuda_device_count)
                                            : (size_t)((double)free_bytes * 0.90);
                d->cuda_budget_bytes[i] = budget;
                gpu_budget += budget;
            }
        }
    }
#endif
    uint64_t ram_budget = env_gib_bytes("RAM_GB");
    if (ram_budget == 0) ram_budget = host_available_ram_bytes();
    d->residency.items = d->residency_items;
    d->residency.capacity = d->model.hdr.n_tensors;
    if (qwn_plan_residency(&d->model, gpu_budget, ram_budget, &d->residency) != 0)
        return;
    uint64_t prefetched = 0;
    if (!d->runtime_config.no_prefetch) {
        for (uint32_t i = 0; i < d->residency.count; i++) {
            const QwnPlacement *placement = &d->residency.items[i];
            if (placement->tier != QWN_TIER_RAM) continue;
            if (prefetched >= QWN_INITIAL_PREFETCH_CAP) break;
            const QwnTensorDesc *tensor = qwn_tensor_at(&d->model, placement->tensor_index);
            if (tensor && qwn_prefetch(&d->model, tensor) == 0) {
                d->prefetch_calls++;
                prefetched += tensor->byte_size;
            }
        }
    }
}

static void qwn_cuda_unload(QwnDecoder *d) {
    if (!d || !d->qwn_cuda.handle) return;
    if (d->qwn_cuda.context.opaque) {
        if (d->qwn_cuda.resident_active && d->qwn_cuda.resident.opaque &&
            d->qwn_cuda.resident_destroy) {
            d->qwn_cuda.resident_destroy(&d->qwn_cuda.context,
                                         &d->qwn_cuda.resident);
            d->qwn_cuda.resident_active = 0;
        }
        for (uint32_t i = 0; i < d->qwn_cuda.kv_cache_count; i++) {
            if (d->qwn_cuda.kv_caches[i].opaque && d->qwn_cuda.kv_cache_destroy)
                d->qwn_cuda.kv_cache_destroy(&d->qwn_cuda.context,
                                             &d->qwn_cuda.kv_caches[i]);
        }
        for (uint32_t i = 0; i < d->qwn_cuda.weight_count; i++) {
            if (d->qwn_cuda.weights[i].tensor.opaque && d->qwn_cuda.release_tensor) {
                d->qwn_cuda.release_tensor(&d->qwn_cuda.context,
                                            &d->qwn_cuda.weights[i].tensor);
            }
        }
        if (d->qwn_cuda.context_destroy)
            d->qwn_cuda.context_destroy(&d->qwn_cuda.context);
    }
#ifdef _WIN32
    FreeLibrary((HMODULE)d->qwn_cuda.handle);
#else
    dlclose(d->qwn_cuda.handle);
#endif
    memset(&d->qwn_cuda, 0, sizeof(d->qwn_cuda));
}

static void *qwn_cuda_symbol(void *handle, const char *name) {
#ifdef _WIN32
    return (void *)GetProcAddress((HMODULE)handle, name);
#else
    return dlsym(handle, name);
#endif
}

static int decoder_has_moe(const QwnDecoder *d);

static void qwn_cuda_sync_telemetry(QwnDecoder *d, const QwnCudaTelemetry *telemetry) {
    if (!d || !telemetry) return;
    d->runtime_metrics.cuda_matmul_count = telemetry->gpu_matmul_count;
    d->runtime_metrics.cuda_upload_bytes = telemetry->gpu_upload_bytes;
    d->runtime_metrics.cuda_resident_bytes = (size_t)telemetry->gpu_resident_bytes;
    d->runtime_metrics.cuda_device = telemetry->device_id;
    d->runtime_metrics.gpu_kernel_launch_count = telemetry->gpu_kernel_launch_count;
    d->runtime_metrics.gpu_projection_count = telemetry->gpu_projection_count;
    d->runtime_metrics.gpu_upload_count = telemetry->gpu_upload_count;
    d->runtime_metrics.unsupported_projection_count = telemetry->unsupported_projection_count;
    d->runtime_metrics.gpu_kernel_ms = telemetry->gpu_kernel_ms;
    d->runtime_metrics.gpu_transfer_ms = telemetry->gpu_transfer_ms;
    d->runtime_metrics.gpu_sync_ms = telemetry->gpu_sync_ms;
    d->runtime_metrics.kv_cache_allocated_bytes = telemetry->kv_cache_resident_bytes;
    d->runtime_metrics.kv_cache_kernel_count = telemetry->kv_cache_kernel_count;
    d->runtime_metrics.kv_cache_active = 1;
    snprintf(d->runtime_metrics.kv_cache_mode_actual,
             sizeof(d->runtime_metrics.kv_cache_mode_actual), "fp16");
    snprintf(d->runtime_metrics.kv_cache_kernel,
             sizeof(d->runtime_metrics.kv_cache_kernel), "%s",
             telemetry->kv_cache_kernel_type[0] ? telemetry->kv_cache_kernel_type : "fp16-cuda-resident");
    snprintf(d->runtime_metrics.cuda_kernel_type,
             sizeof(d->runtime_metrics.cuda_kernel_type), "%s",
             telemetry->kernel_type);
    snprintf(d->runtime_metrics.backend, sizeof(d->runtime_metrics.backend), "cuda");
    snprintf(d->runtime_metrics.kernel, sizeof(d->runtime_metrics.kernel), "%s",
             telemetry->kernel_type);
}

static int qwn_cuda_fill_upload(const QwnModel *m, const QwnTensorDesc *t,
                                int allow_fp16, QwnCudaTensorUpload *u) {
    if (!m || !t || !u || t->n_dims != 2) return -1;
    memset(u, 0, sizeof(*u));
    qwn_cuda_abi_header_init(&u->header, (uint32_t)sizeof(*u));
    u->host_data = qwn_data(m, t);
    u->data_bytes = t->byte_size;
    u->cols = (uint32_t)t->shape[0];
    u->rows = (uint32_t)t->shape[1];
    if (!u->host_data || u->cols == 0 || u->rows == 0) return -1;
    if (t->dtype == QWN_DT_HYPER_VSQ2) {
        u->dtype = QWN_CUDA_TENSOR_HYPERVSQ2_74;
        u->block_bytes = QWN_CUDA_HYPERVSQ2_BLOCK_BYTES;
        return 0;
    }
    if (t->dtype == QWN_DT_Q8_0) {
        u->dtype = QWN_CUDA_TENSOR_Q8_0_34;
        u->block_bytes = 34;
        return 0;
    }
    if (t->dtype == QWN_DT_Q4_0) {
        u->dtype = QWN_CUDA_TENSOR_Q4_0_18;
        u->block_bytes = 18;
        return 0;
    }
    if (t->dtype == QWN_DT_F32) {
        u->dtype = QWN_CUDA_TENSOR_F32_4;
        u->block_bytes = 4;
        return 0;
    }
    if (allow_fp16 && t->dtype == QWN_DT_F16) {
        u->dtype = QWN_CUDA_TENSOR_F16_2;
        u->block_bytes = 2;
        return 0;
    }
    if (allow_fp16 && t->dtype == QWN_DT_BF16) {
        u->dtype = QWN_CUDA_TENSOR_BF16_2;
        u->block_bytes = 2;
        return 0;
    }
    return -1;
}

static void init_cuda_resident(QwnDecoder *d) {
    if (!d || !d->qwn_cuda.available || !d->qwn_cuda.resident_create ||
        !d->qwn_cuda.resident_forward || d->use_q8_kv || d->use_turboquant ||
        d->use_turboquant_paper ||
        qwn_decoder_has_native_mtp(d) || getenv("QWN_DUMP_DIR") ||
        d->runtime_config.backend == QWN_RUNTIME_BACKEND_CPU)
        return;
    const char *disable_res = getenv("QWN_DISABLE_CUDA_RESIDENT");
    if (disable_res && (strcmp(disable_res, "1") == 0 || strcmp(disable_res, "true") == 0))
        return;

    const QwnConfig *c = &d->cfg;
    const int D = c->hidden;
    QwnCudaResidentLayerDesc *ldescs = (QwnCudaResidentLayerDesc *)calloc(
        (size_t)c->layers, sizeof(QwnCudaResidentLayerDesc));
    if (!ldescs) return;
    QwnCudaTensorUpload **moe_gate_arrs = (QwnCudaTensorUpload **)calloc(
        (size_t)c->layers, sizeof(QwnCudaTensorUpload *));
    QwnCudaTensorUpload **moe_up_arrs = (QwnCudaTensorUpload **)calloc(
        (size_t)c->layers, sizeof(QwnCudaTensorUpload *));
    QwnCudaTensorUpload **moe_down_arrs = (QwnCudaTensorUpload **)calloc(
        (size_t)c->layers, sizeof(QwnCudaTensorUpload *));
    if (!moe_gate_arrs || !moe_up_arrs || !moe_down_arrs) {
        free(ldescs); free(moe_gate_arrs); free(moe_up_arrs); free(moe_down_arrs);
        return;
    }

    QwnCudaResidentModelDesc mdesc;
    memset(&mdesc, 0, sizeof(mdesc));
    qwn_cuda_abi_header_init(&mdesc.header, (uint32_t)sizeof(mdesc));
    mdesc.hidden = (uint32_t)D;
    mdesc.intermediate = (uint32_t)c->intermediate;
    mdesc.layers = (uint32_t)c->layers;
    mdesc.heads = (uint32_t)c->heads;
    mdesc.kv_heads = (uint32_t)c->kv_heads;
    mdesc.head_dim = (uint32_t)c->head_dim;
    mdesc.vocab = (uint32_t)c->vocab;
    mdesc.max_ctx = (uint32_t)c->max_ctx;
    mdesc.max_prefill_batch = (uint32_t)(d->prefill_batch > 1 ? d->prefill_batch : 128);
    mdesc.rope_half = (uint32_t)d->rope_cache_half;
    mdesc.ssm_inner = (uint32_t)c->ssm_inner;
    mdesc.ssm_state = (uint32_t)c->ssm_state;
    mdesc.ssm_groups = (uint32_t)c->ssm_groups;
    mdesc.ssm_conv_kernel = (uint32_t)c->ssm_conv_kernel;
    mdesc.rms_eps = c->rms_eps;
    mdesc.rope_theta = c->rope_theta;
    mdesc.lm_head_tied = (d->lm_head_weight == d->embed_weight) ? 1u : 0u;
    mdesc.layer_count = (uint32_t)c->layers;
    mdesc.layer_descs = ldescs;
    mdesc.final_norm_f32 = d->final_norm_f32 ? d->final_norm_f32
                         : (d->norm_weights + (size_t)(2 * c->layers) * D);
    mdesc.rope_cos_table = d->rope_cos_cache;
    mdesc.rope_sin_table = d->rope_sin_cache;

    int ok = (qwn_cuda_fill_upload(&d->model, d->embed_weight, 1, &mdesc.embed) == 0);
    if (ok && !mdesc.lm_head_tied)
        ok = (qwn_cuda_fill_upload(&d->model, d->lm_head_weight, 0, &mdesc.lm_head) == 0);
    else if (ok)
        mdesc.lm_head = mdesc.embed;

    for (int l = 0; l < c->layers && ok; l++) {
        const QwnLayerTensors *lt = &d->layer_cache[l];
        QwnCudaResidentLayerDesc *ld = &ldescs[l];
        qwn_cuda_abi_header_init(&ld->header, (uint32_t)sizeof(*ld));
        ld->is_ssm = (uint32_t)lt->is_ssm;
        ld->q_out = (uint32_t)lt->q_out;
        ld->q_proj_out = (uint32_t)(lt->q_proj_out ? lt->q_proj_out : lt->q_out);
        ld->q_gate_out = (uint32_t)lt->q_gate_out;
        ld->k_out = (uint32_t)lt->k_out;
        ld->v_out = (uint32_t)lt->v_out;
        ld->o_in = (uint32_t)((lt->o_proj && lt->o_proj->n_dims == 2) ? lt->o_proj->shape[0] : lt->q_out);
        ld->ffn_out = (uint32_t)(lt->ffn_out ? lt->ffn_out : c->intermediate);
        int hd_this = (lt->q_out && c->heads) ? (lt->q_out / c->heads) : c->head_dim;
        ld->rope_dim = (uint32_t)((c->rope_dim > 0 && c->rope_dim <= hd_this) ? c->rope_dim : hd_this);
        ld->input_norm_f32 = lt->input_norm_f32 ? lt->input_norm_f32 : (d->norm_weights + (size_t)(2 * l) * D);
        ld->post_norm_f32 = lt->post_norm_f32 ? lt->post_norm_f32 : (d->norm_weights + (size_t)(2 * l + 1) * D);
        ld->o_bias_f32 = lt->o_bias_f32;
        if (lt->gate_proj && lt->up_proj && lt->down_proj) {
            if (qwn_cuda_fill_upload(&d->model, lt->gate_proj, 0, &ld->gate_proj) != 0 ||
                qwn_cuda_fill_upload(&d->model, lt->up_proj, 0, &ld->up_proj) != 0 ||
                qwn_cuda_fill_upload(&d->model, lt->down_proj, 0, &ld->down_proj) != 0) {
                ok = 0; break;
            }
        } else if (!lt->is_moe) {
            ok = 0; break;
        }
        if (lt->is_moe) {
            int E = lt->moe_expert_count;
            int K = lt->moe_topk;
            if (!lt->moe_router || E < 1 || E > QWN_MOE_MAX_EXPERTS || K < 1 || K > 16 ||
                qwn_cuda_fill_upload(&d->model, lt->moe_router, 0, &ld->moe_router) != 0) {
                ok = 0; break;
            }
            ld->is_moe = 1u;
            ld->moe_expert_count = (uint32_t)E;
            ld->moe_topk = (uint32_t)K;
            ld->moe_norm_topk = (uint32_t)lt->moe_norm_topk;
            ld->moe_intermediate = (lt->moe_experts[0].gate_proj && lt->moe_experts[0].gate_proj->n_dims == 2)
                ? (uint32_t)lt->moe_experts[0].gate_proj->shape[1]
                : (uint32_t)c->intermediate;
            moe_gate_arrs[l] = (QwnCudaTensorUpload *)calloc((size_t)E, sizeof(QwnCudaTensorUpload));
            moe_up_arrs[l] = (QwnCudaTensorUpload *)calloc((size_t)E, sizeof(QwnCudaTensorUpload));
            moe_down_arrs[l] = (QwnCudaTensorUpload *)calloc((size_t)E, sizeof(QwnCudaTensorUpload));
            if (!moe_gate_arrs[l] || !moe_up_arrs[l] || !moe_down_arrs[l]) {
                ok = 0; break;
            }
            for (int e = 0; e < E; e++) {
                if (qwn_cuda_fill_upload(&d->model, lt->moe_experts[e].gate_proj, 0, &moe_gate_arrs[l][e]) != 0 ||
                    qwn_cuda_fill_upload(&d->model, lt->moe_experts[e].up_proj, 0, &moe_up_arrs[l][e]) != 0 ||
                    qwn_cuda_fill_upload(&d->model, lt->moe_experts[e].down_proj, 0, &moe_down_arrs[l][e]) != 0) {
                    ok = 0; break;
                }
            }
            if (!ok) break;
            ld->moe_gate_projs = moe_gate_arrs[l];
            ld->moe_up_projs = moe_up_arrs[l];
            ld->moe_down_projs = moe_down_arrs[l];
        }
        if (lt->is_ssm) {
            if (!lt->ssm_a_f32 || !lt->ssm_dt_f32 || !lt->ssm_norm_f32 || !lt->ssm_conv_f32 ||
                qwn_cuda_fill_upload(&d->model, lt->ssm_qkv, 0, &ld->ssm_qkv) != 0 ||
                qwn_cuda_fill_upload(&d->model, lt->ssm_gate, 0, &ld->ssm_gate) != 0 ||
                qwn_cuda_fill_upload(&d->model, lt->ssm_alpha, 0, &ld->ssm_alpha) != 0 ||
                qwn_cuda_fill_upload(&d->model, lt->ssm_beta, 0, &ld->ssm_beta) != 0 ||
                qwn_cuda_fill_upload(&d->model, lt->ssm_out, 0, &ld->ssm_out) != 0) {
                ok = 0; break;
            }
            ld->ssm_a_f32 = lt->ssm_a_f32;
            ld->ssm_dt_f32 = lt->ssm_dt_f32;
            ld->ssm_norm_f32 = lt->ssm_norm_f32;
            ld->ssm_conv_f32 = lt->ssm_conv_f32;
        } else {
            if (!lt->q_proj || !lt->k_proj || !lt->v_proj || !lt->o_proj ||
                qwn_cuda_fill_upload(&d->model, lt->q_proj, 0, &ld->q_proj) != 0 ||
                qwn_cuda_fill_upload(&d->model, lt->k_proj, 0, &ld->k_proj) != 0 ||
                qwn_cuda_fill_upload(&d->model, lt->v_proj, 0, &ld->v_proj) != 0 ||
                qwn_cuda_fill_upload(&d->model, lt->o_proj, 0, &ld->o_proj) != 0) {
                ok = 0; break;
            }
            if ((lt->o_proj && lt->o_proj->shape[0] != (uint64_t)lt->q_out) ||
                (lt->q_bias && !lt->q_bias_f32) || (lt->k_bias && !lt->k_bias_f32) ||
                (lt->v_bias && !lt->v_bias_f32) || (lt->o_bias && !lt->o_bias_f32) ||
                (lt->q_norm && !lt->q_norm_f32) || (lt->k_norm && !lt->k_norm_f32)) {
                ok = 0; break;
            }
            ld->q_norm_f32 = lt->q_norm_f32;
            ld->k_norm_f32 = lt->k_norm_f32;
            ld->q_bias_f32 = lt->q_bias_f32;
            ld->k_bias_f32 = lt->k_bias_f32;
            ld->v_bias_f32 = lt->v_bias_f32;
        }
    }

    if (ok) {
        qwn_cuda_abi_header_init(&d->qwn_cuda.resident.header,
                                 (uint32_t)sizeof(d->qwn_cuda.resident));
        if (d->qwn_cuda.resident_create(&d->qwn_cuda.context, &mdesc,
                                        &d->qwn_cuda.resident) == QWN_CUDA_STATUS_OK) {
            d->qwn_cuda.resident_active = 1;
            QwnCudaTelemetry telemetry;
            memset(&telemetry, 0, sizeof(telemetry));
            qwn_cuda_abi_header_init(&telemetry.header, (uint32_t)sizeof(telemetry));
            if (d->qwn_cuda.get_telemetry(&d->qwn_cuda.context, &telemetry) == QWN_CUDA_STATUS_OK)
                qwn_cuda_sync_telemetry(d, &telemetry);
        }
    }
    for (int l = 0; l < c->layers; l++) {
        free(moe_gate_arrs[l]);
        free(moe_up_arrs[l]);
        free(moe_down_arrs[l]);
    }
    free(moe_gate_arrs);
    free(moe_up_arrs);
    free(moe_down_arrs);
    free(ldescs);
}

static int qwn_cuda_load(QwnDecoder *d, int gpu_id, int required) {
    char module_candidate[1024] = {0};
    const char *candidates[2] = { NULL, NULL };
#ifdef _WIN32
    DWORD module_len = GetModuleFileNameA(NULL, module_candidate, sizeof(module_candidate));
    if (module_len > 0 && module_len < sizeof(module_candidate)) {
        char *slash = strrchr(module_candidate, '\\');
        if (slash) {
            slash[1] = '\0';
            strncat(module_candidate, "qwn_cuda.dll", sizeof(module_candidate) - strlen(module_candidate) - 1);
            char canonical_path[sizeof(module_candidate)];
            DWORD canonical_len = GetFullPathNameA(module_candidate,
                                                    (DWORD)sizeof(canonical_path),
                                                    canonical_path, NULL);
            if (canonical_len > 0 && canonical_len < sizeof(canonical_path))
                snprintf(module_candidate, sizeof(module_candidate), "%s", canonical_path);
            candidates[0] = module_candidate;
        }
    }
#else
    Dl_info info;
    memset(&info, 0, sizeof(info));
    if (dladdr((void *)&qwn_cuda_load, &info) != 0 && info.dli_fname) {
        snprintf(module_candidate, sizeof(module_candidate), "%s", info.dli_fname);
        char *slash = strrchr(module_candidate, '/');
        if (slash) {
            slash[1] = '\0';
            strncat(module_candidate, "qwn_cuda.so",
                    sizeof(module_candidate) - strlen(module_candidate) - 1);
            char canonical_path[PATH_MAX];
            if (realpath(module_candidate, canonical_path))
                snprintf(module_candidate, sizeof(module_candidate), "%s", canonical_path);
            candidates[0] = module_candidate;
        }
    }
#endif
    void *handle = NULL;
    const char *loaded_path = NULL;
    for (size_t i = 0; i < 1; i++) {
        if (!candidates[i] || !*candidates[i]) continue;
#ifdef _WIN32
        handle = (void *)LoadLibraryExA(candidates[i], NULL,
                                        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                        LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
#else
        handle = dlopen(candidates[i], RTLD_NOW | RTLD_LOCAL);
#endif
        if (handle) {
            loaded_path = candidates[i];
            break;
        }
    }
    if (loaded_path) {
        if (qwn_sha256_file_hex(loaded_path, d->runtime_metrics.cuda_dll_hash) != 0)
            snprintf(d->runtime_metrics.cuda_dll_hash, sizeof(d->runtime_metrics.cuda_dll_hash), "Unavailable");
    }
    if (!handle) {
        fprintf(stderr, required ? "[ERROR] CUDA backend requested but qwn_cuda.dll was not found.\n" :
                                  "[INFO] CUDA DLL not found; auto backend remains on CPU.\n");
        snprintf(d->runtime_metrics.cuda_backend_reason,
                 sizeof(d->runtime_metrics.cuda_backend_reason),
                 "qwn_cuda_dll_absent_from_runtime_directory");
        return -1;
    }
    d->qwn_cuda.handle = handle;
    d->qwn_cuda.query = (QwnCudaAbiQueryFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_query");
    d->qwn_cuda.get_capabilities = (QwnCudaCapabilityQueryFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_get_capabilities");
    d->qwn_cuda.enumerate_devices = (QwnCudaEnumerateDevicesFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_enumerate_devices");
    d->qwn_cuda.context_create = (QwnCudaContextCreateFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_context_create");
    d->qwn_cuda.context_destroy = (QwnCudaContextDestroyFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_context_destroy");
    d->qwn_cuda.upload_tensor = (QwnCudaTensorUploadFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_upload_tensor");
    d->qwn_cuda.release_tensor = (QwnCudaTensorReleaseFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_release_tensor");
    d->qwn_cuda.kv_cache_create = (QwnCudaKvCreateFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_kv_cache_create");
    d->qwn_cuda.kv_cache_destroy = (QwnCudaKvDestroyFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_kv_cache_destroy");
    d->qwn_cuda.kv_cache_append = (QwnCudaKvAppendFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_kv_cache_append");
    d->qwn_cuda.kv_cache_attention = (QwnCudaKvAttentionFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_kv_cache_attention");
    d->qwn_cuda.kv_cache_reset = (QwnCudaKvResetFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_kv_cache_reset");
    d->qwn_cuda.gemv_hypervsq2 = (QwnCudaGemvFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_hypervsq2_gemv");
    d->qwn_cuda.gemm_hypervsq2 = (QwnCudaGemmFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_hypervsq2_gemm");
    /* Q8_0/Q4_0 GEMV entry points are optional so an older DLL still serves
     * HyperVSQ-2 models; the explicit-CUDA gate below rejects a Q8_0/Q4_0
     * model when the loaded DLL does not advertise and export them. */
    d->qwn_cuda.gemv_q8_0 = (QwnCudaGemvFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_q8_0_gemv");
    d->qwn_cuda.gemv_q4_0 = (QwnCudaGemvFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_q4_0_gemv");
    d->qwn_cuda.gemv_f32 = (QwnCudaGemvFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_f32_gemv");
    d->qwn_cuda.synchronize = (QwnCudaSynchronizeFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_synchronize");
    d->qwn_cuda.get_telemetry = (QwnCudaTelemetryFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_get_telemetry");
    d->qwn_cuda.last_error = (QwnCudaLastErrorFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_last_error");
    d->qwn_cuda.resident_create = (QwnCudaResidentCreateFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_resident_create");
    d->qwn_cuda.resident_destroy = (QwnCudaResidentDestroyFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_resident_destroy");
    d->qwn_cuda.resident_reset = (QwnCudaResidentResetFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_resident_reset");
    d->qwn_cuda.resident_prefill = (QwnCudaResidentPrefillFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_resident_prefill");
    d->qwn_cuda.resident_forward = (QwnCudaResidentForwardFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_resident_forward");
    d->qwn_cuda.resident_forward_greedy = (QwnCudaResidentForwardGreedyFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_resident_forward_greedy");
    d->qwn_cuda.resident_checkpoint_save = (QwnCudaResidentCheckpointSaveFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_resident_checkpoint_save");
    d->qwn_cuda.resident_checkpoint_restore = (QwnCudaResidentCheckpointRestoreFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_resident_checkpoint_restore");
    d->qwn_cuda.resident_verify_greedy = (QwnCudaResidentVerifyGreedyFn)qwn_cuda_symbol(handle, "qwn_cuda_abi_resident_verify_greedy");
    if (!d->qwn_cuda.query || !d->qwn_cuda.get_capabilities ||
        !d->qwn_cuda.enumerate_devices || !d->qwn_cuda.context_create ||
        !d->qwn_cuda.context_destroy || !d->qwn_cuda.upload_tensor ||
        !d->qwn_cuda.release_tensor || !d->qwn_cuda.gemv_hypervsq2 ||
        !d->qwn_cuda.gemm_hypervsq2 || !d->qwn_cuda.synchronize ||
        !d->qwn_cuda.get_telemetry || !d->qwn_cuda.last_error) {
        fprintf(stderr, required ? "[ERROR] CUDA DLL lacks the versioned qwnrun ABI; legacy CUDA DLLs are rejected.\n" :
                                  "[WARN] CUDA DLL lacks the versioned qwnrun ABI; auto backend remains on CPU.\n");
        snprintf(d->runtime_metrics.cuda_backend_reason,
                 sizeof(d->runtime_metrics.cuda_backend_reason),
                 "qwn_cuda_dll_missing_versioned_abi_%u", QWN_CUDA_ABI_VERSION);
        qwn_cuda_unload(d);
        return -1;
    }
    qwn_cuda_abi_header_init(&d->qwn_cuda.capabilities.header,
                             (uint32_t)sizeof(d->qwn_cuda.capabilities));
    if (d->qwn_cuda.query(&d->qwn_cuda.capabilities) != QWN_CUDA_STATUS_OK ||
        d->qwn_cuda.capabilities.header.abi_version != QWN_CUDA_ABI_VERSION ||
        d->qwn_cuda.capabilities.header.struct_size < sizeof(QwnCudaAbiInfo) ||
        !(d->qwn_cuda.capabilities.capability_bits & QWN_CUDA_CAP_HYPERVSQ2_GEMV) ||
        d->qwn_cuda.capabilities.hypervsq2_block_bytes != QWN_CUDA_HYPERVSQ2_BLOCK_BYTES ||
        d->qwn_cuda.capabilities.hypervsq2_block_elements != QWN_CUDA_HYPERVSQ2_BLOCK_ELEMENTS) {
        fprintf(stderr, required ? "[ERROR] CUDA DLL ABI or HyperVSQ-2 74-byte capability check failed.\n" :
                                  "[WARN] CUDA DLL ABI/capability check failed; auto backend remains on CPU.\n");
        snprintf(d->runtime_metrics.cuda_backend_reason,
                 sizeof(d->runtime_metrics.cuda_backend_reason),
                 "abi_capability_or_hypervsq2_layout_rejected");
        qwn_cuda_unload(d);
        return -1;
    }
    if (strcmp(d->runtime_config.kv_cache_mode, "q8") == 0 &&
        (!(d->qwn_cuda.capabilities.capability_bits & QWN_CUDA_CAP_Q8_KV) ||
         !d->qwn_cuda.kv_cache_create || !d->qwn_cuda.kv_cache_destroy ||
         !d->qwn_cuda.kv_cache_append || !d->qwn_cuda.kv_cache_attention ||
         !d->qwn_cuda.kv_cache_reset)) {
        fprintf(stderr, required ? "[ERROR] CUDA Q8 KV-cache capability is unavailable.\n" :
                                  "[WARN] CUDA Q8 KV-cache capability is unavailable; auto backend remains mixed CPU/GPU.\n");
        snprintf(d->runtime_metrics.cuda_backend_reason,
                 sizeof(d->runtime_metrics.cuda_backend_reason),
                 "cuda_q8_kv_capability_unavailable");
        if (required) {
            qwn_cuda_unload(d);
            return -1;
        }
    }
    if ((strcmp(d->runtime_config.kv_cache_mode, "turboquant-q4") == 0 ||
         strcmp(d->runtime_config.kv_cache_mode, "qwn-q4-kv") == 0 ||
         strcmp(d->runtime_config.kv_cache_mode, "turboquant-paper") == 0)) {
        fprintf(stderr, required ? "[ERROR] CUDA TurboQuant KV kernels are unavailable.\n" :
                                  "[WARN] CUDA TurboQuant KV kernels are unavailable; auto backend remains mixed CPU/GPU.\n");
        snprintf(d->runtime_metrics.cuda_backend_reason,
                 sizeof(d->runtime_metrics.cuda_backend_reason),
                 "cuda_qwn_q4_kv_capability_unavailable");
        if (required) {
            qwn_cuda_unload(d);
            return -1;
        }
    }
    qwn_cuda_abi_header_init(&d->qwn_cuda.capabilities.header,
                             (uint32_t)sizeof(d->qwn_cuda.capabilities));
    if (d->qwn_cuda.get_capabilities(&d->qwn_cuda.capabilities) != QWN_CUDA_STATUS_OK ||
        d->qwn_cuda.capabilities.header.abi_version != QWN_CUDA_ABI_VERSION ||
        d->qwn_cuda.capabilities.header.struct_size < sizeof(QwnCudaAbiInfo) ||
        !(d->qwn_cuda.capabilities.capability_bits & QWN_CUDA_CAP_HYPERVSQ2_GEMV) ||
        d->qwn_cuda.capabilities.hypervsq2_block_bytes != QWN_CUDA_HYPERVSQ2_BLOCK_BYTES ||
        d->qwn_cuda.capabilities.hypervsq2_block_elements != QWN_CUDA_HYPERVSQ2_BLOCK_ELEMENTS) {
        fprintf(stderr, required ? "[ERROR] CUDA capability query failed.\n" :
                                  "[WARN] CUDA capability query failed; auto backend remains on CPU.\n");
        snprintf(d->runtime_metrics.cuda_backend_reason,
                 sizeof(d->runtime_metrics.cuda_backend_reason),
                 "cuda_capability_query_failed");
        qwn_cuda_unload(d);
        return -1;
    }
    QwnCudaDeviceInfo devices[16];
    memset(devices, 0, sizeof(devices));
    uint32_t device_count = 0;
    if (d->qwn_cuda.enumerate_devices(devices, 16, &device_count) != QWN_CUDA_STATUS_OK ||
        device_count == 0 || gpu_id < 0 ||
        (uint32_t)gpu_id >= device_count ||
        (uint32_t)gpu_id >= (uint32_t)(sizeof(devices) / sizeof(devices[0]))) {
        fprintf(stderr, required ? "[ERROR] requested CUDA device is unavailable.\n" :
                                  "[WARN] requested CUDA device is unavailable; auto backend remains on CPU.\n");
        snprintf(d->runtime_metrics.cuda_backend_reason,
                 sizeof(d->runtime_metrics.cuda_backend_reason),
                 "cuda_device_index_%d_not_enumerated", gpu_id);
        qwn_cuda_unload(d);
        return -1;
    }
    QwnCudaContextOptions options;
    memset(&options, 0, sizeof(options));
    qwn_cuda_abi_header_init(&options.header, (uint32_t)sizeof(options));
    options.device_id = gpu_id;
    options.memory_budget_bytes = d->runtime_config.gpu_memory_budget_bytes;
    options.context_size = (uint64_t)d->runtime_config.context_size;
    qwn_cuda_abi_header_init(&d->qwn_cuda.context.header,
                             (uint32_t)sizeof(d->qwn_cuda.context));
    if (d->qwn_cuda.context_create(&options, &d->qwn_cuda.context) != QWN_CUDA_STATUS_OK) {
        fprintf(stderr, required ? "[ERROR] CUDA context creation failed.\n" :
                                  "[WARN] CUDA context creation failed; auto backend remains on CPU.\n");
        snprintf(d->runtime_metrics.cuda_backend_reason,
                 sizeof(d->runtime_metrics.cuda_backend_reason),
                 "cuda_context_creation_failed_device_%d", gpu_id);
        qwn_cuda_unload(d);
        return -1;
    }
    d->qwn_cuda.available = 1;
    d->runtime_metrics.cuda_device = gpu_id;
    snprintf(d->runtime_metrics.cuda_backend_reason,
             sizeof(d->runtime_metrics.cuda_backend_reason),
             "versioned_abi_%u_loaded_device_%d", QWN_CUDA_ABI_VERSION, gpu_id);
    fprintf(stderr, "[INFO] qwn_cuda.dll ABI %u loaded: GPU %d (%s)\n",
            QWN_CUDA_ABI_VERSION, gpu_id, devices[gpu_id].name);
    return 0;
}

static float half_to_float(uint16_t h) {
    uint32_t sign=(h>>15)&1, exp=(h>>10)&31, mant=h&1023, bits;
    if(exp==0) bits=sign<<31;
    else if(exp==31) bits=(sign<<31)|0x7f800000u|(mant<<13);
    else bits=(sign<<31)|((exp+112)<<23)|(mant<<13);
    float f; memcpy(&f,&bits,4); return f;
}

static uint16_t float_to_half(float f) {
    uint32_t b; memcpy(&b,&f,4);
    uint32_t sign=b>>31, exp=(b>>23)&255, mant=b&0x7fffff;
    if(exp==255) return (uint16_t)((sign<<15)|0x7c00|!!mant);
    int e=(int)exp-127+15;
    if(e<=0) return (uint16_t)(sign<<15);
    if(e>=31) return (uint16_t)((sign<<15)|0x7c00);
    return (uint16_t)((sign<<15)|((uint32_t)e<<10)|(mant>>13));
}

static int cfg_int(jval *root, const char *name, int fallback) {
    jval *v=json_get(root,name); return v ? (int)v->num : fallback;
}
static float cfg_float(jval *root, const char *name, float fallback) {
    jval *v=json_get(root,name); return v ? (float)v->num : fallback;
}

static int load_config(QwnDecoder *d) {
    QwnConfig *c=&d->cfg;
    if (d->model.hdr.arch_dims[0] > 0) {
        c->hidden = (int)d->model.hdr.arch_dims[0];
        c->intermediate = (int)d->model.hdr.arch_dims[1];
        c->heads = (int)d->model.hdr.arch_dims[2];
        c->kv_heads = (int)d->model.hdr.arch_dims[3];
        c->head_dim = (int)d->model.hdr.arch_dims[4];
        c->q_head_dim = c->k_head_dim = c->v_head_dim = c->head_dim;
        if (d->model.hdr.q_dim && c->heads)
            c->q_head_dim = (int)(d->model.hdr.q_dim / (uint64_t)c->heads);
        if (d->model.hdr.k_dim && c->kv_heads)
            c->k_head_dim = (int)(d->model.hdr.k_dim / (uint64_t)c->kv_heads);
        if (d->model.hdr.v_dim && c->kv_heads)
            c->v_head_dim = (int)(d->model.hdr.v_dim / (uint64_t)c->kv_heads);
        c->layers = (int)d->model.hdr.arch_dims[5];
        c->vocab = (int)d->model.hdr.arch_dims[6];
        c->max_ctx = (int)d->model.hdr.arch_dims[7];
        if (c->max_ctx <= 0) c->max_ctx = 4096;
        c->bos_id = -1;
        c->eos_id = -1;
        c->rms_eps = 1e-6f;
        c->rope_theta = 10000.0f;
    }
    const QwnTensorDesc *t=qwn_find(&d->model,"__qwn.config");
    if(t && t->dtype==QWN_DT_BYTES && t->numel>=2) {
        char *json=(char*)malloc((size_t)t->numel+1);
        if(json) {
            memcpy(json,qwn_data(&d->model,t),(size_t)t->numel); json[t->numel]=0;
            char *arena=NULL; jval *root=json_parse(json,&arena);
            if(root) {
                if (cfg_int(root,"hidden_size",0)>0) c->hidden=cfg_int(root,"hidden_size",c->hidden);
                if (cfg_int(root,"intermediate_size",0)>0) c->intermediate=cfg_int(root,"intermediate_size",c->intermediate);
                if (cfg_int(root,"num_hidden_layers",0)>0) c->layers=cfg_int(root,"num_hidden_layers",c->layers);
                if (cfg_int(root,"num_attention_heads",0)>0) c->heads=cfg_int(root,"num_attention_heads",c->heads);
                 c->kv_heads=cfg_int(root,"num_key_value_heads",c->kv_heads ? c->kv_heads : c->heads);
                 c->head_dim=cfg_int(root,"head_dim",c->heads?c->hidden/c->heads:0);
                 c->q_head_dim=cfg_int(root,"q_head_dim",c->head_dim);
                 c->k_head_dim=cfg_int(root,"k_head_dim",c->head_dim);
                 c->v_head_dim=cfg_int(root,"v_head_dim",c->k_head_dim);
                if (cfg_int(root,"vocab_size",0)>0) c->vocab=cfg_int(root,"vocab_size",c->vocab);
                c->max_ctx=cfg_int(root,"max_position_embeddings",c->max_ctx);
                c->bos_id=cfg_int(root,"bos_token_id",c->bos_id);
                c->eos_id=cfg_int(root,"eos_token_id",c->eos_id);
                c->rms_eps=cfg_float(root,"rms_norm_eps",c->rms_eps);
                c->rope_theta=cfg_float(root,"rope_theta",c->rope_theta);
                if (c->rope_theta == 10000.0f && (c->vocab > 100000 || c->max_ctx > 32768)) {
                    c->rope_theta = 10000000.0f; /* Qwen 2/3/4/Flash-Next standard base theta */
                }
                c->tie_embeddings=cfg_int(root,"tie_word_embeddings",0);
                c->is_qwen35=cfg_int(root,"is_qwen35",0);
                c->total_layers=cfg_int(root,"total_layers",c->layers);
                c->mtp_layers=cfg_int(root,"mtp_layers",0);
                c->mtp_layer_start=cfg_int(root,"mtp_layer_start",c->layers);
                c->n_routed_experts=cfg_int(root,"n_routed_experts",0);
                c->num_experts_per_tok=cfg_int(root,"num_experts_per_tok",0);
                c->norm_topk_prob=cfg_int(root,"norm_topk_prob",1);
                c->ssm_inner=cfg_int(root,"ssm_inner",0);
                c->ssm_state=cfg_int(root,"ssm_state",0);
                c->ssm_groups=cfg_int(root,"ssm_groups",0);
                c->ssm_dt_rank=cfg_int(root,"ssm_dt_rank",0);
                c->ssm_conv_kernel=cfg_int(root,"ssm_conv_kernel",0);
                c->rope_dim=cfg_int(root,"rope_dim",0);
            }
            free(json);
        }
    }
    if (c->q_head_dim <= 0) c->q_head_dim = c->head_dim;
    if (c->k_head_dim <= 0) c->k_head_dim = c->head_dim;
    if (c->v_head_dim <= 0) c->v_head_dim = c->k_head_dim;
    if (c->rope_dim <= 0 || c->rope_dim > c->head_dim) c->rope_dim = c->head_dim;
    return c->hidden>0&&c->intermediate>0&&c->layers>0&&c->heads>0&&
           c->kv_heads>0&&c->head_dim>0&&c->q_head_dim>0&&
           c->k_head_dim>0&&c->v_head_dim>0&&c->vocab>0 ? 0:-1;
}

static void qwn_register_stop_token(QwnConfig *c, int id) {
    if (!c || id < 0 || id == c->eos_id) return;
    for (int i = 0; i < c->n_stop_ids; i++) {
        if (c->stop_ids[i] == id) return;
    }
    if (c->n_stop_ids < 16) c->stop_ids[c->n_stop_ids++] = id;
}

static int load_tokenizer(QwnDecoder *d) {
    const QwnTensorDesc *t=qwn_find(&d->model,"__qwn.tokenizer");
    if(!t || t->dtype!=QWN_DT_BYTES || t->numel<2)return -1;
    char *json=(char*)malloc((size_t)t->numel+1); if(!json)return -1;
    memcpy(json,qwn_data(&d->model,t),(size_t)t->numel);json[t->numel]=0;
    tok_load_memory(&d->tokenizer,json);
    d->cfg.n_stop_ids = 0;
    static const char *const stop_strs[] = {
        "<|im_end|>", "<|im_start|>", "<|endoftext|>", "<|end_of_text|>",
        "<|eot_id|>", "<|user|>", "<|assistant|>", "<|system|>",
        "<|observation|>", "<|start_of_role|>", "<|end_of_role|>",
        "</sop>", "<|student|>", NULL
    };
    for (int id = 0; id < d->tokenizer.n_ids; id++) {
        const char *s = d->tokenizer.id2str[id];
        if (!s || s[0] != '<') continue;
        for (int k = 0; stop_strs[k]; k++) {
            if (strcmp(s, stop_strs[k]) == 0) {
                qwn_register_stop_token(&d->cfg, id);
                break;
            }
        }
    }
    return 0;
}

static int vector_f32(const QwnModel *m,const QwnTensorDesc *t,float *out,int n){
    if(!t||t->n_dims!=1||t->shape[0]!=(uint64_t)n)return -1;
    const uint8_t *p=(const uint8_t*)qwn_data(m,t);if(!p)return -1;
    if(t->dtype==QWN_DT_F32){memcpy(out,p,(size_t)n*4);return 0;}
    if(t->dtype==QWN_DT_F16||t->dtype==QWN_DT_BF16){
        const uint16_t *h=(const uint16_t*)p;
        for(int i=0;i<n;i++){
            if(t->dtype==QWN_DT_F16)out[i]=half_to_float(h[i]);
            else{uint32_t b=(uint32_t)h[i]<<16;memcpy(&out[i],&b,4);}
        }return 0;
    }return -1;
}

static const QwnTensorDesc *layer_tensor(const QwnDecoder *d,int layer,const char *suffix){
    char name[128];
    snprintf(name,sizeof(name),"model.layers.%d.%s",layer,suffix);
    const QwnTensorDesc *t = qwn_find(&d->model,name);
    if(t) return t;
    snprintf(name,sizeof(name),"blk.%d.%s",layer,suffix);
    t = qwn_find(&d->model,name);
    if(t) return t;
    /* GGUF naming aliases */
    if(strstr(suffix, "self_attn.gdn_qkv.weight")) {
        snprintf(name,sizeof(name),"blk.%d.attn_qkv.weight",layer);
        t = qwn_find(&d->model,name); if(t) return t;
    }
    if(strstr(suffix, "self_attn.gdn_gate.weight")) {
        snprintf(name,sizeof(name),"blk.%d.attn_gate.weight",layer);
        t = qwn_find(&d->model,name); if(t) return t;
    }
    if(strstr(suffix, "self_attn.gdn_alpha.weight")) {
        snprintf(name,sizeof(name),"blk.%d.ssm_alpha.weight",layer);
        t = qwn_find(&d->model,name); if(t) return t;
    }
    if(strstr(suffix, "self_attn.gdn_beta.weight")) {
        snprintf(name,sizeof(name),"blk.%d.ssm_beta.weight",layer);
        t = qwn_find(&d->model,name); if(t) return t;
    }
    if(strstr(suffix, "self_attn.gdn_a")) {
        snprintf(name,sizeof(name),"blk.%d.ssm_a",layer);
        t = qwn_find(&d->model,name); if(t) return t;
    }
    if(strstr(suffix, "self_attn.gdn_dt.bias")) {
        snprintf(name,sizeof(name),"blk.%d.ssm_dt.bias",layer);
        t = qwn_find(&d->model,name); if(t) return t;
    }
    if(strstr(suffix, "self_attn.gdn_conv1d.weight")) {
        snprintf(name,sizeof(name),"blk.%d.ssm_conv1d.weight",layer);
        t = qwn_find(&d->model,name); if(t) return t;
    }
    if(strstr(suffix, "self_attn.gdn_norm.weight")) {
        snprintf(name,sizeof(name),"blk.%d.ssm_norm.weight",layer);
        t = qwn_find(&d->model,name); if(t) return t;
    }
    if(strstr(suffix, "self_attn.gdn_out.weight")) {
        snprintf(name,sizeof(name),"blk.%d.ssm_out.weight",layer);
        t = qwn_find(&d->model,name); if(t) return t;
    }
    if(strstr(suffix, "self_attn.q_proj.weight")) {
        snprintf(name,sizeof(name),"blk.%d.attn_q.weight",layer);
        t = qwn_find(&d->model,name); if(t) return t;
    }
    if(strstr(suffix, "self_attn.k_proj.weight")) {
        snprintf(name,sizeof(name),"blk.%d.attn_k.weight",layer);
        t = qwn_find(&d->model,name); if(t) return t;
    }
    if(strstr(suffix, "self_attn.v_proj.weight")) {
        snprintf(name,sizeof(name),"blk.%d.attn_v.weight",layer);
        t = qwn_find(&d->model,name); if(t) return t;
    }
    if(strstr(suffix, "self_attn.o_proj.weight")) {
        snprintf(name,sizeof(name),"blk.%d.attn_output.weight",layer);
        t = qwn_find(&d->model,name); if(t) return t;
    }
    if(strstr(suffix, "self_attn.q_norm.weight")) {
        snprintf(name,sizeof(name),"blk.%d.attn_q_norm.weight",layer);
        t = qwn_find(&d->model,name); if(t) return t;
    }
    if(strstr(suffix, "self_attn.k_norm.weight")) {
        snprintf(name,sizeof(name),"blk.%d.attn_k_norm.weight",layer);
        t = qwn_find(&d->model,name); if(t) return t;
    }
    if(strstr(suffix, "post_attention_layernorm.weight")) {
        snprintf(name,sizeof(name),"blk.%d.post_attention_norm.weight",layer);
        t = qwn_find(&d->model,name);
        if(t) return t;
    }
    if(strstr(suffix, "input_layernorm.weight")) {
        snprintf(name,sizeof(name),"blk.%d.input_norm.weight",layer);
        t = qwn_find(&d->model,name);
        if(t) return t;
    }
    return NULL;
}

static int required_tensors(QwnDecoder *d){
    if(!qwn_find(&d->model,"model.embed_tokens.weight") && !qwn_find(&d->model,"token_embd.weight"))return -1;
    if(!qwn_find(&d->model,"model.norm.weight") && !qwn_find(&d->model,"output_norm.weight"))return -1;
    return 0;
}

#if defined(__AVX2__) || ((defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__)))
#include <immintrin.h>
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))
#include <cpuid.h>
#define QWN_SHANI_COMPILED 1
#else
#define QWN_SHANI_COMPILED 0
#endif

/* ---- Per-decoder precomputed RoPE frequency table ---- */
static void rope_cache_ensure(QwnDecoder *d, int max_ctx, int half_dim, float theta) {
    if (d->rope_cos_cache && d->rope_cache_ctx >= max_ctx &&
        d->rope_cache_half >= half_dim)
        return;
    free(d->rope_cos_cache); free(d->rope_sin_cache);
    d->rope_cache_ctx = max_ctx;
    d->rope_cache_half = half_dim;
    size_t n = (size_t)max_ctx * (size_t)half_dim;
    d->rope_cos_cache = (float *)malloc(n * sizeof(float));
    d->rope_sin_cache = (float *)malloc(n * sizeof(float));
    if (!d->rope_cos_cache || !d->rope_sin_cache) {
        free(d->rope_cos_cache); free(d->rope_sin_cache);
        d->rope_cos_cache = d->rope_sin_cache = NULL;
        d->rope_cache_ctx = d->rope_cache_half = 0;
        return;
    }
    for (int pos = 0; pos < max_ctx; pos++) {
        for (int i = 0; i < half_dim; i++) {
            float angle = (float)pos * powf(theta, -2.0f * i / (2 * half_dim));
            d->rope_cos_cache[(size_t)pos * half_dim + i] = cosf(angle);
            d->rope_sin_cache[(size_t)pos * half_dim + i] = sinf(angle);
        }
    }
}

#if QWN_DECODE_AVX512_COMPILED
__attribute__((target("avx512f,fma")))
static void rmsnorm_avx512(float *out, const float *x, const float *w, int n, float eps) {
    __m512 sum_vec = _mm512_setzero_ps();
    int i = 0;
    for (; i <= n - 16; i += 16) {
        __m512 vx = _mm512_loadu_ps(x + i);
        sum_vec = _mm512_fmadd_ps(vx, vx, sum_vec);
    }
    float ss = qwn_hsum512_ps(sum_vec);
    for (; i < n; i++) ss += x[i] * x[i];
    __m512 inv_vec = _mm512_set1_ps(1.0f / sqrtf((ss / (float)n) + eps));
    i = 0;
    for (; i <= n - 16; i += 16) {
        __m512 vx = _mm512_loadu_ps(x + i);
        __m512 vw = _mm512_loadu_ps(w + i);
        _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_mul_ps(vx, inv_vec), vw));
    }
    float inv = 1.0f / sqrtf((ss / (float)n) + eps);
    for (; i < n; i++) out[i] = x[i] * inv * w[i];
}
#endif

static void rmsnorm(float *out,const float *x,const float *w,int n,float eps){
#if QWN_DECODE_AVX512_COMPILED
    if (n >= 16 && qwn_decode_use_avx512()) {
        rmsnorm_avx512(out, x, w, n, eps);
        return;
    }
#endif
#if defined(__AVX2__)
    if (n % 8 == 0) {
        __m256 sum_vec = _mm256_setzero_ps();
        for (int i = 0; i < n; i += 8) {
            __m256 vx = _mm256_loadu_ps(&x[i]);
            sum_vec = _mm256_fmadd_ps(vx, vx, sum_vec);
        }
        float tmp[8];
        _mm256_storeu_ps(tmp, sum_vec);
        float ss = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
        float inv = 1.0f / sqrtf((ss / (float)n) + eps);
        __m256 inv_vec = _mm256_set1_ps(inv);
        for (int i = 0; i < n; i += 8) {
            __m256 vx = _mm256_loadu_ps(&x[i]);
            __m256 vw = _mm256_loadu_ps(&w[i]);
            __m256 res = _mm256_mul_ps(_mm256_mul_ps(vx, inv_vec), vw);
            _mm256_storeu_ps(&out[i], res);
        }
        return;
    }
#endif
    double ss=0;for(int i=0;i<n;i++)ss+=(double)x[i]*x[i];
    float inv=1.0f/sqrtf((float)(ss/n)+eps);
    for(int i=0;i<n;i++)out[i]=x[i]*inv*w[i];
}

static void head_rmsnorm(float *x,int heads,int dim,const float *w,float eps){
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if((size_t)heads * (size_t)dim >= 8192)
#endif
    for(int h=0;h<heads;h++){
        float *row=x+(size_t)h*dim;
#if defined(__AVX2__)
        if (dim % 8 == 0) {
            __m256 sum_vec = _mm256_setzero_ps();
            for (int i = 0; i < dim; i += 8) {
                __m256 vx = _mm256_loadu_ps(&row[i]);
                sum_vec = _mm256_fmadd_ps(vx, vx, sum_vec);
            }
            float tmp[8]; _mm256_storeu_ps(tmp, sum_vec);
            float ss = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
            float inv = 1.0f / sqrtf((ss / (float)dim) + eps);
            __m256 inv_vec = _mm256_set1_ps(inv);
            for (int i = 0; i < dim; i += 8) {
                __m256 vx = _mm256_loadu_ps(&row[i]);
                __m256 vw = _mm256_loadu_ps(&w[i]);
                _mm256_storeu_ps(&row[i], _mm256_mul_ps(_mm256_mul_ps(vx, inv_vec), vw));
            }
            continue;
        }
#endif
        double ss=0;
        for(int i=0;i<dim;i++)ss+=(double)row[i]*row[i];
        float inv=1.0f/sqrtf((float)(ss/dim)+eps);
        for(int i=0;i<dim;i++)row[i]=row[i]*inv*w[i];
    }
}

/* Rotary embedding over the first ``rotary_dim`` lanes of each head.
 * ``stride`` is the full head width; partial-rotary models (Qwen3.5 uses
 * rotary_dim=head_dim*partial_rotary_factor) leave the remaining lanes
 * untouched instead of rotating the whole head. */
static void rope(const QwnDecoder *d, float *v, int heads, int stride,
                 int rotary_dim, int pos, float theta) {
    if (rotary_dim <= 0 || rotary_dim > stride) rotary_dim = stride;
    if (rotary_dim & 1) rotary_dim--;
    int half = rotary_dim / 2;
    if (half <= 0) return;
    /* Use precomputed table if available */
    if (d->rope_cos_cache && pos < d->rope_cache_ctx && half <= d->rope_cache_half) {
        const float *ct = d->rope_cos_cache + (size_t)pos * d->rope_cache_half;
        const float *st = d->rope_sin_cache + (size_t)pos * d->rope_cache_half;
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if((size_t)heads * (size_t)half >= 8192)
#endif
        for (int h = 0; h < heads; h++) {
            float *row = v + (size_t)h * stride;
#if defined(__AVX2__)
            int i = 0;
            for (; i <= half - 8; i += 8) {
                __m256 a = _mm256_loadu_ps(&row[i]);
                __m256 b = _mm256_loadu_ps(&row[i + half]);
                __m256 c = _mm256_loadu_ps(&ct[i]);
                __m256 s = _mm256_loadu_ps(&st[i]);
                _mm256_storeu_ps(&row[i],        _mm256_fmsub_ps(a, c, _mm256_mul_ps(b, s)));
                _mm256_storeu_ps(&row[i + half], _mm256_fmadd_ps(a, s, _mm256_mul_ps(b, c)));
            }
            for (; i < half; i++) {
                float a = row[i], b = row[i + half];
                row[i]        = a * ct[i] - b * st[i];
                row[i + half] = a * st[i] + b * ct[i];
            }
#else
            for (int i = 0; i < half; i++) {
                float a = row[i], b = row[i + half];
                row[i]        = a * ct[i] - b * st[i];
                row[i + half] = a * st[i] + b * ct[i];
            }
#endif
        }
        return;
    }
    /* Fallback for uncached positions */
    for (int h = 0; h < heads; h++) for (int i = 0; i < half; i++) {
        float angle = (float)pos * powf(theta, -2.0f * i / (float)rotary_dim);
        float c = cosf(angle), s = sinf(angle);
        float *row = v + (size_t)h * stride;
        float a = row[i], b = row[i + half];
        row[i] = a * c - b * s; row[i + half] = a * s + b * c;
    }
}

static void softmax(float *x,int n){
    float max=-INFINITY;
#if defined(__AVX2__)
    if (n >= 8) {
        __m256 vmax = _mm256_set1_ps(-INFINITY);
        int i = 0;
        for (; i <= n - 8; i += 8)
            vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(x + i));
        float tmp[8]; _mm256_storeu_ps(tmp, vmax);
        for (int j = 0; j < 8; j++) if (tmp[j] > max) max = tmp[j];
        for (; i < n; i++) if (x[i] > max) max = x[i];
    } else
#endif
    { for(int i=0;i<n;i++) if(x[i]>max) max=x[i]; }
    double sum=0;
    for(int i=0;i<n;i++){x[i]=expf(x[i]-max);sum+=x[i];}
    float inv=1.0f/(float)sum;
#if defined(__AVX2__)
    if (n >= 8) {
        __m256 vinv = _mm256_set1_ps(inv);
        int i = 0;
        for (; i <= n - 8; i += 8)
            _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv));
        for (; i < n; i++) x[i] *= inv;
    } else
#endif
    { for(int i=0;i<n;i++) x[i]*=inv; }
}

static int logical_tensor_category(const QwnDecoder *d, const QwnTensorDesc *w) {
    if (w == d->lm_head_weight) return QWN_LOGICAL_LM_HEAD;
    if (w == d->embed_weight) return QWN_LOGICAL_EMBEDDING;
    for (int layer = 0; layer < d->cfg.layers; layer++) {
        const QwnLayerTensors *lt = &d->layer_cache[layer];
        if (w == lt->q_proj || w == lt->k_proj || w == lt->v_proj ||
            w == lt->o_proj || w == lt->q_bias || w == lt->k_bias ||
            w == lt->v_bias || w == lt->o_bias || w == lt->q_norm ||
            w == lt->k_norm || w == lt->input_norm || w == lt->post_norm)
            return QWN_LOGICAL_ATTENTION;
        if (w == lt->gate_proj || w == lt->up_proj || w == lt->down_proj)
            return QWN_LOGICAL_FFN;
    }
    return QWN_LOGICAL_OTHER;
}

/* Batched Q8_0 projection on the resident CUDA tensor.  The CUDA ABI's
 * q8_0_gemv_f32 kernel already has a batch grid dimension; the per-token
 * matmul path only ever passes batch=1.  This helper reuses the exact same
 * kernel and arithmetic, uploading the whole fp32 activation tile once and
 * downloading one row-major output tile, instead of one host round trip per
 * token.  Returns 0 on success, 1 when the caller should use its CPU/fallback
 * path, and -1 for a hard error in explicit-CUDA mode. */
static int cuda_matmul_q8_batch(QwnDecoder *d, const QwnTensorDesc *w,
                                const float *x, int batch, int in, int out,
                                float *y) {
    if (!d || !w || !x || !y || batch <= 1 ||
        !d->qwn_cuda.available || w->dtype != QWN_DT_Q8_0 ||
        !d->qwn_cuda.gemv_q8_0)
        return 1;
    uint32_t slot = d->qwn_cuda.weight_count;
    for (uint32_t i = 0; i < d->qwn_cuda.weight_count; i++) {
        if (d->qwn_cuda.weights[i].desc == w) { slot = i; break; }
    }
    if (slot == d->qwn_cuda.weight_count &&
        slot < QWN_CUDA_MAX_RESIDENT_TENSORS) {
        QwnCudaTensorUpload upload;
        memset(&upload, 0, sizeof(upload));
        qwn_cuda_abi_header_init(&upload.header, (uint32_t)sizeof(upload));
        upload.host_data = qwn_data(&d->model, w);
        upload.data_bytes = w->byte_size;
        upload.dtype = QWN_CUDA_TENSOR_Q8_0_34;
        upload.rows = (uint32_t)out;
        upload.cols = (uint32_t)in;
        upload.block_bytes = 34;
        QwnCudaTensorHandle tensor;
        memset(&tensor, 0, sizeof(tensor));
        qwn_cuda_abi_header_init(&tensor.header, (uint32_t)sizeof(tensor));
        if (d->qwn_cuda.upload_tensor(&d->qwn_cuda.context, &upload, &tensor) ==
            QWN_CUDA_STATUS_OK) {
            d->qwn_cuda.weights[slot].desc = w;
            d->qwn_cuda.weights[slot].tensor = tensor;
            d->qwn_cuda.weight_count++;
        }
    }
    if (slot >= d->qwn_cuda.weight_count) {
        if (d->runtime_config.backend == QWN_RUNTIME_BACKEND_CUDA) {
            fprintf(stderr, "[ERROR] CUDA batched projection could not upload %s tensor.\n",
                    qwn_dtype_name(w->dtype));
            return -1;
        }
        return 1;
    }
    QwnCudaGemmRequest request;
    memset(&request, 0, sizeof(request));
    qwn_cuda_abi_header_init(&request.header, (uint32_t)sizeof(request));
    request.tensor = d->qwn_cuda.weights[slot].tensor;
    request.input_q8 = (const int8_t *)x;
    request.input_scale = 1.0f;
    request.output = y;
    request.batch = (uint32_t)batch;
    request.rows = (uint32_t)out;
    request.cols = (uint32_t)in;
    request.input_stride = (uint32_t)in;
    request.output_stride = (uint32_t)out;
    request.input_mode = QWN_CUDA_INPUT_F32;
    QwnCudaTelemetry telemetry;
    memset(&telemetry, 0, sizeof(telemetry));
    qwn_cuda_abi_header_init(&telemetry.header, (uint32_t)sizeof(telemetry));
    int cuda_result = d->qwn_cuda.gemv_q8_0(
        &d->qwn_cuda.context, &request, &telemetry);
    if (cuda_result == QWN_CUDA_STATUS_OK && telemetry.gpu_matmul_count > 0) {
        d->runtime_metrics.cuda_matmul_count = telemetry.gpu_matmul_count;
        d->runtime_metrics.cuda_upload_bytes = telemetry.gpu_upload_bytes;
        d->runtime_metrics.cuda_resident_bytes =
            (size_t)telemetry.gpu_resident_bytes;
        d->runtime_metrics.cuda_device = telemetry.device_id;
        d->runtime_metrics.gpu_kernel_launch_count =
            telemetry.gpu_kernel_launch_count;
        d->runtime_metrics.gpu_projection_count =
            telemetry.gpu_projection_count;
        d->runtime_metrics.gpu_upload_count = telemetry.gpu_upload_count;
        d->runtime_metrics.unsupported_projection_count =
            telemetry.unsupported_projection_count;
        d->runtime_metrics.gpu_kernel_ms = telemetry.gpu_kernel_ms;
        d->runtime_metrics.gpu_transfer_ms = telemetry.gpu_transfer_ms;
        d->runtime_metrics.gpu_sync_ms = telemetry.gpu_sync_ms;
        snprintf(d->runtime_metrics.cuda_kernel_type,
                 sizeof(d->runtime_metrics.cuda_kernel_type), "%s",
                 telemetry.kernel_type);
        snprintf(d->runtime_metrics.backend,
                 sizeof(d->runtime_metrics.backend), "cuda");
        snprintf(d->runtime_metrics.kernel,
                 sizeof(d->runtime_metrics.kernel), "%s",
                 telemetry.kernel_type);
        return 0;
    }
    char cuda_detail[256] = {0};
    if (d->qwn_cuda.last_error)
        d->qwn_cuda.last_error(cuda_detail, (uint32_t)sizeof(cuda_detail));
    if (d->runtime_config.backend == QWN_RUNTIME_BACKEND_CUDA) {
        fprintf(stderr, "[ERROR] CUDA batched projection failed (%s).\n",
                cuda_detail[0] ? cuda_detail : "no GPU matmul reported");
        return -1;
    }
    fprintf(stderr, "[WARN] qwn CUDA batched projection failed; auto backend returns to CPU.\n");
    qwn_cuda_unload(d);
    d->runtime_metrics.cpu_fallback_count++;
    return 1;
}

static int matmul(QwnDecoder *d,const QwnTensorDesc *w,const float *x,
                  int in,int out,float *y){
    if (!d || !w) return -1;
    qwn_scratch_record_tensor_access(&d->scratch, logical_tensor_category(d, w),
                                     w->byte_size, d->position > 0);
    if (d->qwn_cuda.available && w) {
        int cuda_result = QWN_CUDA_STATUS_UNSUPPORTED;
        QwnCudaGemvFn cuda_gemv = NULL;
        uint32_t cuda_dtype = 0;
        uint32_t cuda_block_bytes = 0;
        uint32_t cuda_input_mode = QWN_CUDA_INPUT_Q8;
        if (w->dtype == QWN_DT_HYPER_VSQ2) {
            cuda_gemv = d->qwn_cuda.gemv_hypervsq2;
            cuda_dtype = QWN_CUDA_TENSOR_HYPERVSQ2_74;
            cuda_block_bytes = QWN_CUDA_HYPERVSQ2_BLOCK_BYTES;
            cuda_input_mode = QWN_CUDA_INPUT_Q8;
        } else if (w->dtype == QWN_DT_Q8_0) {
            cuda_gemv = d->qwn_cuda.gemv_q8_0;
            cuda_dtype = QWN_CUDA_TENSOR_Q8_0_34;
            cuda_block_bytes = 34;
            cuda_input_mode = QWN_CUDA_INPUT_F32;
        } else if (w->dtype == QWN_DT_Q4_0) {
            cuda_gemv = d->qwn_cuda.gemv_q4_0;
            cuda_dtype = QWN_CUDA_TENSOR_Q4_0_18;
            cuda_block_bytes = 18;
            cuda_input_mode = QWN_CUDA_INPUT_Q8;
        } else if (w->dtype == QWN_DT_F32) {
            cuda_gemv = d->qwn_cuda.gemv_f32;
            cuda_dtype = QWN_CUDA_TENSOR_F32_4;
            cuda_block_bytes = 4;
            cuda_input_mode = QWN_CUDA_INPUT_F32;
            if (!cuda_gemv &&
                d->runtime_config.backend == QWN_RUNTIME_BACKEND_CUDA) {
                fprintf(stderr, "[ERROR] CUDA backend requested but the loaded "
                                "qwn_cuda.dll has no fp32 GEMV kernel for an "
                                "fp32 projection.\n");
                return -1;
            }
        }
        if (cuda_gemv) {
            uint32_t slot = d->qwn_cuda.weight_count;
            for (uint32_t i = 0; i < d->qwn_cuda.weight_count; i++) {
                if (d->qwn_cuda.weights[i].desc == w) {
                    slot = i;
                    break;
                }
            }
            if (slot == d->qwn_cuda.weight_count && slot < QWN_CUDA_MAX_RESIDENT_TENSORS) {
                QwnCudaTensorUpload upload;
                memset(&upload, 0, sizeof(upload));
                qwn_cuda_abi_header_init(&upload.header, (uint32_t)sizeof(upload));
                upload.host_data = qwn_data(&d->model, w);
                upload.data_bytes = w->byte_size;
                upload.dtype = cuda_dtype;
                upload.rows = (uint32_t)out;
                upload.cols = (uint32_t)in;
                upload.block_bytes = cuda_block_bytes;
                QwnCudaTensorHandle tensor;
                memset(&tensor, 0, sizeof(tensor));
                qwn_cuda_abi_header_init(&tensor.header, (uint32_t)sizeof(tensor));
                if (d->qwn_cuda.upload_tensor(&d->qwn_cuda.context, &upload, &tensor) ==
                    QWN_CUDA_STATUS_OK) {
                    d->qwn_cuda.weights[slot].desc = w;
                    d->qwn_cuda.weights[slot].tensor = tensor;
                    d->qwn_cuda.weight_count++;
                }
            }
            if (slot < d->qwn_cuda.weight_count) {
                const int8_t *q8 = NULL;
                float x_scale = 1.0f;
                int input_ready = 0;
                if (cuda_input_mode == QWN_CUDA_INPUT_F32) {
                    /* Q8_0 keeps fp32 activations, matching the CPU kernel. */
                    q8 = (const int8_t *)x;
                    input_ready = 1;
                } else if (qwn_prepare_cuda_activation(x, in, &d->scratch, &q8,
                                                       &x_scale) == 0) {
                    input_ready = 1;
                }
                if (input_ready) {
                    QwnCudaGemmRequest request;
                    memset(&request, 0, sizeof(request));
                    qwn_cuda_abi_header_init(&request.header, (uint32_t)sizeof(request));
                    request.tensor = d->qwn_cuda.weights[slot].tensor;
                    request.input_q8 = q8;
                    request.input_scale = x_scale;
                    request.output = y;
                    request.batch = 1;
                    request.rows = (uint32_t)out;
                    request.cols = (uint32_t)in;
                    request.input_stride = (uint32_t)in;
                    request.output_stride = (uint32_t)out;
                    request.input_mode = cuda_input_mode;
                    QwnCudaTelemetry telemetry;
                    memset(&telemetry, 0, sizeof(telemetry));
                    qwn_cuda_abi_header_init(&telemetry.header, (uint32_t)sizeof(telemetry));
                    cuda_result = cuda_gemv(
                        &d->qwn_cuda.context, &request, &telemetry);
                    if (cuda_result == QWN_CUDA_STATUS_OK &&
                        telemetry.gpu_matmul_count > 0) {
                        d->runtime_metrics.cuda_matmul_count = telemetry.gpu_matmul_count;
                        d->runtime_metrics.cuda_upload_bytes = telemetry.gpu_upload_bytes;
                        d->runtime_metrics.cuda_resident_bytes =
                            (size_t)telemetry.gpu_resident_bytes;
                        d->runtime_metrics.cuda_device = telemetry.device_id;
                        d->runtime_metrics.gpu_kernel_launch_count =
                            telemetry.gpu_kernel_launch_count;
                        d->runtime_metrics.gpu_projection_count =
                            telemetry.gpu_projection_count;
                        d->runtime_metrics.gpu_upload_count = telemetry.gpu_upload_count;
                        d->runtime_metrics.unsupported_projection_count =
                            telemetry.unsupported_projection_count;
                        d->runtime_metrics.gpu_kernel_ms = telemetry.gpu_kernel_ms;
                        d->runtime_metrics.gpu_transfer_ms = telemetry.gpu_transfer_ms;
                        d->runtime_metrics.gpu_sync_ms = telemetry.gpu_sync_ms;
                        snprintf(d->runtime_metrics.cuda_kernel_type,
                                 sizeof(d->runtime_metrics.cuda_kernel_type), "%s",
                                 telemetry.kernel_type);
                        snprintf(d->runtime_metrics.backend,
                                 sizeof(d->runtime_metrics.backend), "cuda");
                        snprintf(d->runtime_metrics.kernel,
                                 sizeof(d->runtime_metrics.kernel), "%s",
                                 telemetry.kernel_type);
                        if (w->dtype == QWN_DT_F32)
                            d->runtime_metrics.cuda_f32_gemv_count++;
                        return 0;
                    }
                }
            }
        }
        if (cuda_gemv) {
            char cuda_detail[256] = {0};
            if (d->qwn_cuda.last_error)
                d->qwn_cuda.last_error(cuda_detail, (uint32_t)sizeof(cuda_detail));
            if (d->runtime_config.backend == QWN_RUNTIME_BACKEND_CUDA) {
                fprintf(stderr, "[ERROR] CUDA projection failed for %s tensor (%s).\n",
                        qwn_dtype_name(w->dtype),
                        cuda_detail[0] ? cuda_detail : "no GPU matmul reported");
                return -1;
            }
            fprintf(stderr, "[WARN] qwn CUDA projection failed; auto backend returns to CPU.\n");
            qwn_cuda_unload(d);
            d->runtime_metrics.cpu_fallback_count++;
        } else {
            d->runtime_metrics.unsupported_projection_count++;
            d->runtime_metrics.cpu_fallback_count++;
        }
    }
#ifdef COLI_CUDA
    if(d->cuda_enabled && w && w->dtype==QWN_DT_Q4_0){
        int slot=-1;
        for(int i=0;i<d->cuda_weight_count;i++)if(d->cuda_weights[i].desc==w){slot=i;break;}
        if(slot<0 && d->cuda_weight_count<(int)(sizeof(d->cuda_weights)/sizeof(d->cuda_weights[0])))
            slot=d->cuda_weight_count++;
        if(slot>=0){
            int is_new = d->cuda_weights[slot].desc == NULL;
            if(d->cuda_weights[slot].desc==NULL){
                d->cuda_weights[slot].desc=w;
                int start = slot % d->cuda_device_count;
                int selected = -1;
                size_t bytes = w->byte_size;
                for (int n = 0; n < d->cuda_device_count; n++) {
                    int index = (start + n) % d->cuda_device_count;
                    if (d->cuda_resident_bytes[index] <=
                        d->cuda_budget_bytes[index] &&
                        bytes <= d->cuda_budget_bytes[index] -
                                d->cuda_resident_bytes[index]) {
                        selected = index;
                        break;
                    }
                }
                if (selected < 0) {
                    d->cuda_weights[slot].desc = NULL;
                    d->cuda_weight_count--;
                    return qwn_matmul_f32(&d->model,w,x,1,in,out,&d->scratch,y);
                }
                d->cuda_weights[slot].device = d->cuda_devices[selected];
            }
            if(coli_cuda_qwn_matmul(&d->cuda_weights[slot].tensor,y,x,
                                    qwn_data(&d->model,w),1,in,out,
                                    d->cuda_weights[slot].device)) {
                if (is_new) {
                    for (int i = 0; i < d->cuda_device_count; i++) {
                        if (d->cuda_devices[i] == d->cuda_weights[slot].device) {
                            d->cuda_resident_bytes[i] += w->byte_size;
                            break;
                        }
                    }
                }
                return 0;
            }
            d->cuda_enabled=0; /* broken CUDA path falls back for the session */
        }
    }
#endif
    return qwn_matmul_f32(&d->model,w,x,1,in,out,&d->scratch,y);
}

static int matmul_group(QwnDecoder *d, int count, const QwnTensorDesc *const *ws,
                        const float *x, int tokens, int in,
                        const int *outs, float *const *ys) {
    if (!d || count < 1 || count > 4) return -1;
    if (d->qwn_cuda.available
#ifdef COLI_CUDA
        || d->cuda_enabled
#endif
        ) {
        for (int i = 0; i < count; i++) {
            for (int t = 0; t < tokens; t++) {
                if (matmul(d, ws[i], x + (size_t)t * in, in, outs[i],
                           ys[i] + (size_t)t * outs[i]) != 0)
                    return -1;
            }
        }
        return 0;
    }
    for (int i = 0; i < count; i++) {
        if (!ws[i]) return -1;
        qwn_scratch_record_tensor_access(&d->scratch, logical_tensor_category(d, ws[i]),
                                         (uint64_t)tokens * ws[i]->byte_size,
                                         d->position > 0);
    }
    return qwn_matmul_group_f32(&d->model, count, ws, outs, x, tokens, in, &d->scratch, ys);
}

static void add_bias_f32(const float *b, float *x, int n) {
    if (!b || !x || n <= 0) return;
#if defined(__AVX2__)
    int i = 0;
    for (; i <= n - 8; i += 8) {
        _mm256_storeu_ps(x + i, _mm256_add_ps(_mm256_loadu_ps(x + i),
                                              _mm256_loadu_ps(b + i)));
    }
    for (; i < n; i++) x[i] += b[i];
#else
    for (int i = 0; i < n; i++) x[i] += b[i];
#endif
}

static void add_bias(const QwnDecoder *d,const QwnTensorDesc *b,float *x,int n){
    if(!b)return;float *tmp=d->scratch.row_f32;
    if(vector_f32(&d->model,b,tmp,n)==0)add_bias_f32(tmp,x,n);
}

static inline void add_bias_cached(const QwnDecoder *d,const float *cached,
                                   const QwnTensorDesc *b,float *x,int n){
    if(cached){add_bias_f32(cached,x,n);return;}
    add_bias(d,b,x,n);
}

static float qwn_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    float e = expf(x);
    return e / (1.0f + e);
}

static int moe_select_scores(const QwnLayerTensors *lt, const float *scores,
                             int count, int topk, int *selected, float *weights) {
    for (int k = 0; k < topk; k++) { selected[k] = -1; weights[k] = -INFINITY; }
    for (int expert = 0; expert < count; expert++) {
        float score = scores[expert];
        for (int k = 0; k < topk; k++) {
            if (score > weights[k]) {
                for (int move = topk - 1; move > k; move--) {
                    selected[move] = selected[move - 1]; weights[move] = weights[move - 1];
                }
                selected[k] = expert; weights[k] = score;
                break;
            }
        }
    }
    float peak = weights[0], denom = 0.0f;
    if (lt->moe_norm_topk) {
        for (int k = 0; k < topk; k++) { weights[k] = expf(weights[k] - peak); denom += weights[k]; }
    } else {
        float all_peak = scores[0];
        for (int expert = 1; expert < count; expert++) if (scores[expert] > all_peak) all_peak = scores[expert];
        for (int expert = 0; expert < count; expert++) denom += expf(scores[expert] - all_peak);
        for (int k = 0; k < topk; k++) weights[k] = expf(weights[k] - all_peak);
    }
    if (denom <= 0.0f || !isfinite(denom)) return -1;
    for (int k = 0; k < topk; k++) weights[k] /= denom;
    return 0;
}

static int forward_moe(QwnDecoder *d, const QwnLayerTensors *lt, int hidden) {
    int selected[QWN_MOE_MAX_TOPK];
    float weights[QWN_MOE_MAX_TOPK];
    int count = lt->moe_expert_count;
    int topk = lt->moe_topk;
    if (!lt->moe_router || count < 1 || count > QWN_MOE_MAX_EXPERTS ||
        topk < 1 || topk > QWN_MOE_MAX_TOPK) return -1;
    uint64_t f32_gemv_before = d->runtime_metrics.cuda_f32_gemv_count;
    if (matmul(d, lt->moe_router, d->xb, hidden, count, d->moe_router) != 0) return -1;
    if (lt->moe_router->dtype == QWN_DT_F32)
        d->runtime_metrics.cuda_f32_router_gemv_count +=
            d->runtime_metrics.cuda_f32_gemv_count - f32_gemv_before;
    if (moe_select_scores(lt, d->moe_router, count, topk, selected, weights) != 0) return -1;
#ifdef QWN_MOE_TRACE
    {
        int layer = (int)(lt - d->layer_cache);
        int pos = d->position;
        float ids[QWN_MOE_MAX_TOPK], ws[QWN_MOE_MAX_TOPK];
        qwn_debug_dump(d,"moe_router",layer,pos,d->moe_router,count);
        for (int k = 0; k < topk; k++) { ids[k] = (float)selected[k]; ws[k] = weights[k]; }
        qwn_debug_dump(d,"moe_topk",layer,pos,ids,topk);
        qwn_debug_dump(d,"moe_weights",layer,pos,ws,topk);
        qwn_debug_dump(d,"moe_input",layer,pos,d->moe_input,hidden);
    }
#endif
    /* The down projection writes into d->xb; keep the normalized input intact
     * so every top-k expert sees the same token, not the previous expert's
     * output. */
    memcpy(d->moe_input, d->xb, (size_t)hidden * sizeof(float));
    memset(d->moe_out, 0, (size_t)hidden * sizeof(float));
    for (int k = 0; k < topk; k++) {
        const QwnMoeExpert *expert = &lt->moe_experts[selected[k]];
        int intermediate = (int)expert->gate_proj->shape[1];
        const QwnTensorDesc *gws[2] = { expert->gate_proj, expert->up_proj };
        const int gns[2] = { intermediate, intermediate };
        float *gys[2] = { d->gate, d->up };
        if (matmul_group(d, 2, gws, d->moe_input, 1, hidden, gns, gys)) return -1;
        qwn_silu_mul(d->hidden, d->gate, d->up, intermediate);
        if (matmul(d, expert->down_proj, d->hidden, intermediate, hidden, d->xb)) return -1;
#ifdef QWN_MOE_TRACE
        {
            char kind[32];
            snprintf(kind,sizeof(kind),"moe_k%d_expert",k);
            qwn_debug_dump(d,kind,(int)(lt - d->layer_cache),d->position,d->xb,hidden);
        }
#endif
        for (int i = 0; i < hidden; i++) d->moe_out[i] += weights[k] * d->xb[i];
    }
#ifdef QWN_MOE_TRACE
    qwn_debug_dump(d,"moe_combine",(int)(lt - d->layer_cache),d->position,d->moe_out,hidden);
#endif
    vec_add(d->x, d->moe_out, hidden);
    return 0;
}

static float qwn_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

#if QWN_DECODE_AVX512_COMPILED
/* Single-pass ZMM register-resident GDN update for state_dim == 128 (or any
 * multiple of 16): keeps kr/qr in ZMM registers across all rows j and writes
 * the state matrix row once instead of twice. */
__attribute__((target("avx512f,fma")))
static void gdn_update_head_avx512_128(float *s, const float *kr, const float *qr,
                                       const float *vr, float decay, float beta,
                                       float inv_sqrt_dim, float *orow) {
    const __m512 vdecay = _mm512_set1_ps(decay);
    const __m512 k0 = _mm512_loadu_ps(kr + 0);
    const __m512 k1 = _mm512_loadu_ps(kr + 16);
    const __m512 k2 = _mm512_loadu_ps(kr + 32);
    const __m512 k3 = _mm512_loadu_ps(kr + 48);
    const __m512 k4 = _mm512_loadu_ps(kr + 64);
    const __m512 k5 = _mm512_loadu_ps(kr + 80);
    const __m512 k6 = _mm512_loadu_ps(kr + 96);
    const __m512 k7 = _mm512_loadu_ps(kr + 112);

    const __m512 q0 = _mm512_loadu_ps(qr + 0);
    const __m512 q1 = _mm512_loadu_ps(qr + 16);
    const __m512 q2 = _mm512_loadu_ps(qr + 32);
    const __m512 q3 = _mm512_loadu_ps(qr + 48);
    const __m512 q4 = _mm512_loadu_ps(qr + 64);
    const __m512 q5 = _mm512_loadu_ps(qr + 80);
    const __m512 q6 = _mm512_loadu_ps(qr + 96);
    const __m512 q7 = _mm512_loadu_ps(qr + 112);

    for (int j = 0; j < 128; j++) {
        float *row = s + (size_t)j * 128;
        if (j + 2 < 128) _mm_prefetch((const char *)(s + (size_t)(j + 2) * 128), _MM_HINT_T0);
        __m512 r0 = _mm512_mul_ps(_mm512_loadu_ps(row + 0), vdecay);
        __m512 r1 = _mm512_mul_ps(_mm512_loadu_ps(row + 16), vdecay);
        __m512 r2 = _mm512_mul_ps(_mm512_loadu_ps(row + 32), vdecay);
        __m512 r3 = _mm512_mul_ps(_mm512_loadu_ps(row + 48), vdecay);
        __m512 r4 = _mm512_mul_ps(_mm512_loadu_ps(row + 64), vdecay);
        __m512 r5 = _mm512_mul_ps(_mm512_loadu_ps(row + 80), vdecay);
        __m512 r6 = _mm512_mul_ps(_mm512_loadu_ps(row + 96), vdecay);
        __m512 r7 = _mm512_mul_ps(_mm512_loadu_ps(row + 112), vdecay);

        __m512 vd0 = _mm512_mul_ps(r0, k0);
        __m512 vd1 = _mm512_mul_ps(r1, k1);
        vd0 = _mm512_fmadd_ps(r2, k2, vd0);
        vd1 = _mm512_fmadd_ps(r3, k3, vd1);
        vd0 = _mm512_fmadd_ps(r4, k4, vd0);
        vd1 = _mm512_fmadd_ps(r5, k5, vd1);
        vd0 = _mm512_fmadd_ps(r6, k6, vd0);
        vd1 = _mm512_fmadd_ps(r7, k7, vd1);
        float dot = qwn_hsum512_ps(_mm512_add_ps(vd0, vd1));

        const __m512 vdelta = _mm512_set1_ps((vr[j] - dot) * beta);
        r0 = _mm512_fmadd_ps(vdelta, k0, r0);
        r1 = _mm512_fmadd_ps(vdelta, k1, r1);
        r2 = _mm512_fmadd_ps(vdelta, k2, r2);
        r3 = _mm512_fmadd_ps(vdelta, k3, r3);
        r4 = _mm512_fmadd_ps(vdelta, k4, r4);
        r5 = _mm512_fmadd_ps(vdelta, k5, r5);
        r6 = _mm512_fmadd_ps(vdelta, k6, r6);
        r7 = _mm512_fmadd_ps(vdelta, k7, r7);

        _mm512_storeu_ps(row + 0, r0);
        _mm512_storeu_ps(row + 16, r1);
        _mm512_storeu_ps(row + 32, r2);
        _mm512_storeu_ps(row + 48, r3);
        _mm512_storeu_ps(row + 64, r4);
        _mm512_storeu_ps(row + 80, r5);
        _mm512_storeu_ps(row + 96, r6);
        _mm512_storeu_ps(row + 112, r7);

        __m512 vq0 = _mm512_mul_ps(r0, q0);
        __m512 vq1 = _mm512_mul_ps(r1, q1);
        vq0 = _mm512_fmadd_ps(r2, q2, vq0);
        vq1 = _mm512_fmadd_ps(r3, q3, vq1);
        vq0 = _mm512_fmadd_ps(r4, q4, vq0);
        vq1 = _mm512_fmadd_ps(r5, q5, vq1);
        vq0 = _mm512_fmadd_ps(r6, q6, vq0);
        vq1 = _mm512_fmadd_ps(r7, q7, vq1);
        orow[j] = qwn_hsum512_ps(_mm512_add_ps(vq0, vq1)) * inv_sqrt_dim;
    }
}
#endif

static void gdn_update_head(float *s, int state_dim, const float *kr, const float *qr,
                            const float *vr, float decay, float beta,
                            float inv_sqrt_dim, float *orow, int use_avx512) {
#if QWN_DECODE_AVX512_COMPILED
    if (use_avx512 && state_dim == 128) {
        gdn_update_head_avx512_128(s, kr, qr, vr, decay, beta, inv_sqrt_dim, orow);
        return;
    }
#else
    (void)use_avx512;
#endif
    for (int j = 0; j < state_dim; j++) {
        float *row = s + (size_t)j * state_dim;
        float dot = 0.0f;
        float qdot = 0.0f;
#if defined(__AVX2__)
        if ((state_dim & 7) == 0) {
            const __m256 vdecay = _mm256_set1_ps(decay);
            __m256 vdot = _mm256_setzero_ps();
            for (int i = 0; i < state_dim; i += 8) {
                __m256 r = _mm256_mul_ps(_mm256_loadu_ps(row + i), vdecay);
                _mm256_storeu_ps(row + i, r);
                vdot = _mm256_fmadd_ps(r, _mm256_loadu_ps(kr + i), vdot);
            }
            dot = qwn_hsum256_ps(vdot);
            const __m256 vdelta = _mm256_set1_ps((vr[j] - dot) * beta);
            __m256 vqdot = _mm256_setzero_ps();
            for (int i = 0; i < state_dim; i += 8) {
                __m256 r = _mm256_fmadd_ps(vdelta, _mm256_loadu_ps(kr + i), _mm256_loadu_ps(row + i));
                _mm256_storeu_ps(row + i, r);
                vqdot = _mm256_fmadd_ps(r, _mm256_loadu_ps(qr + i), vqdot);
            }
            qdot = qwn_hsum256_ps(vqdot);
        } else
#endif
        {
            for (int i = 0; i < state_dim; i++) { row[i] *= decay; dot += row[i] * kr[i]; }
            float delta = (vr[j] - dot) * beta;
            for (int i = 0; i < state_dim; i++) row[i] += delta * kr[i];
            for (int i = 0; i < state_dim; i++) qdot += row[i] * qr[i];
        }
        orow[j] = qdot * inv_sqrt_dim;
    }
}

/* Single-token Qwen3.8 Gated DeltaNet path.  The state layout matches the
 * llama.cpp GDN reference: each value head owns a [state,state] matrix stored
 * transposed so the recurrent update and query are contiguous by row. */
static int forward_deltanet(QwnDecoder *d, const QwnLayerTensors *lt) {
    const int D = d->cfg.hidden;
    const int inner = d->cfg.ssm_inner;
    const int state_dim = d->cfg.ssm_state;
    const int groups = d->cfg.ssm_groups;
    const int conv_kernel = d->cfg.ssm_conv_kernel;
    if (!lt || !lt->ssm_qkv || !lt->ssm_gate || !d->ssm_states ||
        !d->ssm_conv_states || state_dim <= 0 || groups <= 0) {
        fprintf(stderr, "[gdn] guard1 lt=%p qkv=%p gate=%p states=%p conv=%p state=%d groups=%d\n",
                (void*)lt, (void*)(lt?lt->ssm_qkv:0), (void*)(lt?lt->ssm_gate:0),
                (void*)d->ssm_states, (void*)d->ssm_conv_states, state_dim, groups);
        return -1;
    }
    const int qk = (inner - groups * state_dim) / 2;
    const int vdim = groups * state_dim;
    if (qk <= 0 || qk * 2 + vdim != inner ||
        lt->ssm_qkv->shape[1] != (uint64_t)inner ||
        lt->ssm_gate->shape[1] != (uint64_t)vdim) {
        fprintf(stderr, "[gdn] split fail qk=%d vdim=%d inner=%d qkv_out=%llu gate_out=%llu\n",
                qk, vdim, inner, (unsigned long long)lt->ssm_qkv->shape[1],
                (unsigned long long)lt->ssm_gate->shape[1]);
        return -1;
    }
    const QwnTensorDesc *gdn_ws[4] = { lt->ssm_qkv, lt->ssm_gate, lt->ssm_alpha, lt->ssm_beta };
    const int gdn_ns[4] = { inner, vdim, groups, groups };
    float *gdn_ys[4] = { d->hidden, d->gate, d->k, d->v };
    if (matmul_group(d, 4, gdn_ws, d->xb, 1, D, gdn_ns, gdn_ys) != 0) {
        fprintf(stderr, "[gdn] matmul group fail\n");
        return -1;
    }
    qwn_debug_dump(d, "qkv", (int)(lt - d->layer_cache), d->position,
                   d->hidden, inner);
    const float *a = lt->ssm_a_f32 ? lt->ssm_a_f32 : d->q;
    const float *dt = lt->ssm_dt_f32 ? lt->ssm_dt_f32 : (d->q + groups);
    const float *norm_w = lt->ssm_norm_f32 ? lt->ssm_norm_f32 : d->scratch.row_f32;
    if (!lt->ssm_a_f32 && vector_f32(&d->model, lt->ssm_a, d->q, groups) != 0) {
        fprintf(stderr, "[gdn] vector a fail\n");
        return -1;
    }
    if (!lt->ssm_dt_f32 && vector_f32(&d->model, lt->ssm_dt, d->q + groups, groups) != 0) {
        fprintf(stderr, "[gdn] vector dt fail\n");
        return -1;
    }
    if (!lt->ssm_norm_f32 && vector_f32(&d->model, lt->ssm_norm, d->scratch.row_f32, state_dim) != 0) {
        fprintf(stderr, "[gdn] vector norm fail\n");
        return -1;
    }

    const size_t conv_stride = d->ssm_conv_layer_stride;
    float *conv_state = d->ssm_conv_states +
                        (size_t)(lt - d->layer_cache) * conv_stride;
    if (conv_kernel > 4) return -1;
    if (lt->ssm_conv_f32) {
        const float *conv_base = lt->ssm_conv_f32;
        for (int channel = 0; channel < inner; channel++) {
            const float *weights = conv_base + (size_t)channel * conv_kernel;
            float *history = conv_state + (size_t)channel * (conv_kernel - 1);
            float sum = d->hidden[channel] * weights[conv_kernel - 1];
            for (int i = 0; i < conv_kernel - 1; i++) sum += history[i] * weights[i];
            for (int i = 0; i + 1 < conv_kernel - 1; i++) history[i] = history[i + 1];
            history[conv_kernel - 2] = d->hidden[channel];
            d->hidden[channel] = sum;
        }
        qwn_silu_inplace(d->hidden, inner);
    } else {
        for (int channel = 0; channel < inner; channel++) {
            float weights[4] = {0, 0, 0, 0};
            if (qwn_row_f32(&d->model, lt->ssm_conv1d,
                            channel, weights, conv_kernel) != 0)
                return -1;
            float *history = conv_state + (size_t)channel * (conv_kernel - 1);
            float sum = d->hidden[channel] * weights[conv_kernel - 1];
            for (int i = 0; i < conv_kernel - 1; i++) sum += history[i] * weights[i];
            for (int i = 0; i + 1 < conv_kernel - 1; i++) history[i] = history[i + 1];
            history[conv_kernel - 2] = d->hidden[channel];
            d->hidden[channel] = sum;
        }
        qwn_silu_inplace(d->hidden, inner);
    }
    qwn_debug_dump(d, "conv", (int)(lt - d->layer_cache), d->position,
                   d->hidden, inner);

    float *q = d->hidden;
    float *k = d->hidden + qk;
    float *v = d->hidden + 2 * qk;
    const int q_heads = qk / state_dim;
    if (q_heads <= 0 || groups % q_heads != 0) return -1;
    /* HF expands k/q heads with repeat_interleave, so value head h reads
     * k/q head h / (num_v_heads / num_k_heads) -- not h % q_heads, which
     * tiles the heads and scrambles the recurrent state. */
    const int k_head_repeat = groups / q_heads;
    for (int h = 0; h < q_heads; h++) {
        float *qr = q + h * state_dim;
        float *kr = k + h * state_dim;
        double qn = 0.0, kn = 0.0;
        for (int i = 0; i < state_dim; i++) { qn += (double)qr[i] * qr[i]; kn += (double)kr[i] * kr[i]; }
        float qi = 1.0f / sqrtf((float)qn + 1e-12f);
        float ki = 1.0f / sqrtf((float)kn + 1e-12f);
        for (int i = 0; i < state_dim; i++) { qr[i] *= qi; kr[i] *= ki; }
    }

    float *out = d->ctx;
    float *state_base = d->ssm_states +
                        (size_t)(lt - d->layer_cache) * d->ssm_state_layer_stride;
    if (getenv("QWN_DEBUG_GDN") && (lt - d->layer_cache) == 0 && d->position == 0) {
        fprintf(stderr, "[gdn] A=%g,%g dt=%g,%g alpha=%g,%g beta=%g,%g\n",
                a[0], a[1], dt[0], dt[1], d->k[0], d->k[1], d->v[0], d->v[1]);
    }
    const float inv_sqrt_dim = 1.0f / sqrtf((float)state_dim);
    const int use_avx512 = qwn_decode_use_avx512();
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(groups > 1)
#endif
    for (int h = 0; h < groups; h++) {
        const int kh = k_head_repeat > 0 ? h / k_head_repeat : (h % q_heads);
        const float *qr = q + kh * state_dim;
        const float *kr = k + kh * state_dim;
        const float *vr = v + h * state_dim;
        float *orow = out + h * state_dim;
        float *s = state_base + (size_t)h * state_dim * state_dim;
        float decay_arg = d->k[h] + dt[h];
        float decay = expf(fmaxf(-60.0f, fminf(20.0f,
                         a[h] * qwn_softplus(decay_arg))));
        float beta = qwn_sigmoid(d->v[h]);
        gdn_update_head(s, state_dim, kr, qr, vr, decay, beta, inv_sqrt_dim, orow, use_avx512);
    }
    qwn_debug_dump(d, "gdnraw", (int)(lt - d->layer_cache), d->position,
                   out, vdim);
    head_rmsnorm(out, groups, state_dim, norm_w, d->cfg.rms_eps);
    qwn_apply_gate_silu(out, d->gate, vdim);
    qwn_debug_dump(d, "gdnout", (int)(lt - d->layer_cache), d->position,
                   out, vdim);
    if (matmul(d, lt->ssm_out, out, vdim, D, d->xb) != 0) return -1;
    add_bias_cached(d, lt->o_bias_f32, lt->o_bias, d->xb, D);
    vec_add(d->x, d->xb, D);
    qwn_debug_dump(d, "mixer", (int)(lt - d->layer_cache), d->position,
                   d->x, D);
    return 0;
}

static void apply_attention_gate(const QwnDecoder *d, const QwnLayerTensors *lt,
                                 float *ctx, int q_width, int head_dim) {
    if (!lt || lt->q_gate_out != q_width) return;
    for (int i = 0; i < q_width; i++) ctx[i] *= qwn_sigmoid(d->gate[i]);
    (void)head_dim;
}

static int load_norms(QwnDecoder *d){
    /* Per-layer norms are now loaded lazily through QwnLayerTensors
     * (input_norm, post_norm, final_norm_weight).  This routine is
     * kept as a compatibility stub that only fetches the fallback
     * path used when no per-layer norm tensor is available. */
    int D=d->cfg.hidden;
    for(int l=0;l<d->cfg.layers;l++){
        const QwnLayerTensors *lt = &d->layer_cache[l];
        if (!lt->input_norm) {
            const QwnTensorDesc *fallback = layer_tensor(d,l,"input_layernorm.weight");
            if (fallback && vector_f32(&d->model, fallback,
                                         d->norm_weights+(size_t)(2*l)*D, D) != 0) return -1;
        }
        if (!lt->post_norm) {
            const QwnTensorDesc *fallback = layer_tensor(d,l,"post_attention_layernorm.weight");
            if (fallback && vector_f32(&d->model, fallback,
                                         d->norm_weights+(size_t)(2*l+1)*D, D) != 0) return -1;
        }
    }
    const QwnTensorDesc *fn = qwn_find(&d->model,"model.norm.weight");
    if(!fn) fn = qwn_find(&d->model,"output_norm.weight");
    if(!fn) fn = qwn_find(&d->model,"norm.weight");
    return fn ? vector_f32(&d->model,fn,d->norm_weights+(size_t)(2*d->cfg.layers)*D,D) : 0;
}

/* Resolve all per-layer tensor descriptors once at load time.
 * Per-layer dims are computed from the actual tensor shapes; the
 * fallback path uses the global head_dim when a layer is missing the
 * relevant projection.
 */
static int build_layer_cache(QwnDecoder *d) {
    const int cache_layers = d->cfg.total_layers > d->cfg.layers ?
                             d->cfg.total_layers : d->cfg.layers;
    d->layer_cache = (QwnLayerTensors *)malloc((size_t)cache_layers * sizeof(QwnLayerTensors));
    if (!d->layer_cache) return -1;
    for (int l = 0; l < cache_layers; l++) {
        QwnLayerTensors *lt = &d->layer_cache[l];
        memset(lt, 0, sizeof(*lt));
        lt->q_proj   = layer_tensor(d, l, "self_attn.q_proj.weight");
        lt->k_proj   = layer_tensor(d, l, "self_attn.k_proj.weight");
        lt->v_proj   = layer_tensor(d, l, "self_attn.v_proj.weight");
        lt->o_proj   = layer_tensor(d, l, "self_attn.o_proj.weight");
        lt->q_bias   = layer_tensor(d, l, "self_attn.q_proj.bias");
        lt->k_bias   = layer_tensor(d, l, "self_attn.k_proj.bias");
        lt->v_bias   = layer_tensor(d, l, "self_attn.v_proj.bias");
        lt->o_bias   = layer_tensor(d, l, "self_attn.o_proj.bias");
        lt->q_norm   = layer_tensor(d, l, "self_attn.q_norm.weight");
        lt->k_norm   = layer_tensor(d, l, "self_attn.k_norm.weight");
        lt->input_norm  = layer_tensor(d, l, "input_layernorm.weight");
        if (!lt->input_norm) lt->input_norm = layer_tensor(d, l, "attention_norm.weight");
        lt->post_norm   = layer_tensor(d, l, "post_attention_layernorm.weight");
        if (!lt->post_norm) lt->post_norm = layer_tensor(d, l, "ffn_norm.weight");
        lt->gate_proj = layer_tensor(d, l, "mlp.gate_proj.weight");
        if (!lt->gate_proj) lt->gate_proj = layer_tensor(d, l, "feed_forward.w1.weight");
        lt->up_proj   = layer_tensor(d, l, "mlp.up_proj.weight");
        if (!lt->up_proj) lt->up_proj = layer_tensor(d, l, "feed_forward.w3.weight");
        lt->down_proj = layer_tensor(d, l, "mlp.down_proj.weight");
        if (!lt->down_proj) lt->down_proj = layer_tensor(d, l, "feed_forward.w2.weight");
        lt->mtp_eh_proj = layer_tensor(d, l, "mtp.eh_proj.weight");
        if (!lt->mtp_eh_proj) lt->mtp_eh_proj = layer_tensor(d, l, "nextn.eh_proj.weight");
        lt->mtp_enorm = layer_tensor(d, l, "mtp.enorm.weight");
        if (!lt->mtp_enorm) lt->mtp_enorm = layer_tensor(d, l, "nextn.enorm.weight");
        lt->mtp_hnorm = layer_tensor(d, l, "mtp.hnorm.weight");
        if (!lt->mtp_hnorm) lt->mtp_hnorm = layer_tensor(d, l, "nextn.hnorm.weight");
        lt->mtp_shared_head_norm = layer_tensor(d, l, "mtp.shared_head_norm.weight");
        if (!lt->mtp_shared_head_norm)
            lt->mtp_shared_head_norm = layer_tensor(d, l, "nextn.shared_head_norm.weight");
        lt->mtp_embed = layer_tensor(d, l, "mtp.embed_tokens.weight");
        if (!lt->mtp_embed) lt->mtp_embed = layer_tensor(d, l, "nextn.embed_tokens.weight");
        lt->mtp_head = layer_tensor(d, l, "mtp.shared_head_head.weight");
        if (!lt->mtp_head) lt->mtp_head = layer_tensor(d, l, "nextn.shared_head_head.weight");
        /* Per-layer output dims come straight from the tensor shapes
         * so models with variable head_dim per layer (Qwen3.5 hybrid,
         * MLA, etc.) load and run correctly. */
        lt->ssm_qkv = layer_tensor(d, l, "self_attn.gdn_qkv.weight");
        lt->ssm_gate = layer_tensor(d, l, "self_attn.gdn_gate.weight");
        lt->ssm_alpha = layer_tensor(d, l, "self_attn.gdn_alpha.weight");
        lt->ssm_beta = layer_tensor(d, l, "self_attn.gdn_beta.weight");
        lt->ssm_a = layer_tensor(d, l, "self_attn.gdn_a");
        lt->ssm_dt = layer_tensor(d, l, "self_attn.gdn_dt.bias");
        lt->ssm_conv1d = layer_tensor(d, l, "self_attn.gdn_conv1d.weight");
        lt->ssm_norm = layer_tensor(d, l, "self_attn.gdn_norm.weight");
        lt->ssm_out = layer_tensor(d, l, "self_attn.gdn_out.weight");
        if (lt->q_proj && lt->q_proj->n_dims == 2) {
            lt->q_proj_out = (int)lt->q_proj->shape[1];
            lt->q_out = lt->q_proj_out;
            if (d->cfg.is_qwen35 && d->cfg.heads > 0 &&
                d->cfg.q_head_dim > 0 &&
                lt->q_proj_out == 2 * d->cfg.heads * d->cfg.q_head_dim) {
                lt->q_out = lt->q_proj_out / 2;
                lt->q_gate_out = lt->q_out;
            }
        } else if (d->cfg.heads && d->cfg.q_head_dim) {
            lt->q_out = d->cfg.heads * d->cfg.q_head_dim;
        }
        if (lt->k_proj && lt->k_proj->n_dims == 2) {
            lt->k_out = (int)lt->k_proj->shape[1];
        } else if (d->cfg.kv_heads && d->cfg.k_head_dim) {
            lt->k_out = d->cfg.kv_heads * d->cfg.k_head_dim;
        }
        if (lt->v_proj && lt->v_proj->n_dims == 2) {
            lt->v_out = (int)lt->v_proj->shape[1];
        } else if (d->cfg.kv_heads && d->cfg.v_head_dim) {
            lt->v_out = d->cfg.kv_heads * d->cfg.v_head_dim;
        }
        if (getenv("QWN_DEBUG_ATTN") && l == 3) {
            fprintf(stderr, "[dbg] build l3 q_proj_out=%d q_out=%d q_gate=%d heads=%d qhd=%d is35=%d\n",
                    lt->q_proj_out, lt->q_out, lt->q_gate_out,
                    d->cfg.heads, d->cfg.q_head_dim, d->cfg.is_qwen35);
        }
        if (lt->q_out && d->cfg.heads) lt->q_head_dim = lt->q_out / d->cfg.heads;
        if (lt->k_out && d->cfg.kv_heads) lt->k_head_dim = lt->k_out / d->cfg.kv_heads;
        if (lt->v_out && d->cfg.kv_heads) lt->v_head_dim = lt->v_out / d->cfg.kv_heads;
        if (lt->up_proj && lt->up_proj->n_dims == 2) {
            lt->ffn_in  = (int)lt->up_proj->shape[0];   /* up_proj rows */
            lt->ffn_out = (int)lt->up_proj->shape[1];
        }
        if (lt->down_proj && lt->down_proj->n_dims == 2) {
            lt->ffn_down_out = (int)lt->down_proj->shape[1];
        }
        char namebuf[160];
        /* SSM detection: Qwen3 hybrid layers have no attention
         * projections but they do have a mixer block. */
        if (!lt->q_proj && !lt->k_proj && !lt->v_proj) {
            if (layer_tensor(d, l, "mixer.in_proj.weight") ||
                layer_tensor(d, l, "mixer.x_proj.weight") ||
                layer_tensor(d, l, "ssm.in_proj.weight"))
                lt->is_ssm = 1;
        }
        /* Only the complete GDN tensor contract is a native DeltaNet layer.
         * Older projected fixtures may retain auxiliary SSM tensors without
         * the recurrent projections; those layers stay on the historical
         * FFN-only compatibility path. */
        if (lt->ssm_qkv && lt->ssm_gate && lt->ssm_alpha && lt->ssm_beta &&
            lt->ssm_a && lt->ssm_dt && lt->ssm_conv1d && lt->ssm_norm &&
            lt->ssm_out) {
            lt->is_ssm = 1;
            d->cfg.is_qwen35 = 1;
            if (d->cfg.ssm_inner <= 0) {
                d->cfg.ssm_inner = (int)lt->ssm_qkv->shape[1];
                d->cfg.ssm_state = (int)lt->ssm_norm->shape[0];
                d->cfg.ssm_groups = (int)lt->ssm_a->shape[0];
                d->cfg.ssm_conv_kernel = (int)lt->ssm_conv1d->shape[0];
                d->cfg.ssm_dt_rank = d->cfg.ssm_groups;
            }
        }
        /* Resolve routed-expert descriptors once. The forward path only
         * walks these pointers; it never formats names or searches tensors. */
        lt->moe_router = layer_tensor(d, l, "mlp.gate.weight");
        if (!lt->moe_router) lt->moe_router = layer_tensor(d, l, "block_sparse_moe.gate.weight");
        for (int e = 0; e < 256; e++) {
            snprintf(namebuf, sizeof(namebuf),
                     "model.layers.%d.mlp.experts.%d.gate_proj.weight", l, e);
            lt->moe_experts[e].gate_proj = qwn_find(&d->model, namebuf);
            snprintf(namebuf, sizeof(namebuf),
                     "model.layers.%d.mlp.experts.%d.up_proj.weight", l, e);
            lt->moe_experts[e].up_proj = qwn_find(&d->model, namebuf);
            snprintf(namebuf, sizeof(namebuf),
                     "model.layers.%d.mlp.experts.%d.down_proj.weight", l, e);
            lt->moe_experts[e].down_proj = qwn_find(&d->model, namebuf);
            if (!lt->moe_experts[e].gate_proj) {
                snprintf(namebuf, sizeof(namebuf),
                         "model.layers.%d.block_sparse_moe.experts.%d.w1.weight", l, e);
                lt->moe_experts[e].gate_proj = qwn_find(&d->model, namebuf);
                snprintf(namebuf, sizeof(namebuf),
                         "model.layers.%d.block_sparse_moe.experts.%d.w3.weight", l, e);
                lt->moe_experts[e].up_proj = qwn_find(&d->model, namebuf);
                snprintf(namebuf, sizeof(namebuf),
                         "model.layers.%d.block_sparse_moe.experts.%d.w2.weight", l, e);
                lt->moe_experts[e].down_proj = qwn_find(&d->model, namebuf);
            }
            if (!lt->moe_experts[e].gate_proj) break;
            if (!lt->moe_experts[e].up_proj || !lt->moe_experts[e].down_proj ||
                lt->moe_experts[e].gate_proj->n_dims != 2 ||
                lt->moe_experts[e].up_proj->n_dims != 2 ||
                lt->moe_experts[e].down_proj->n_dims != 2 ||
                lt->moe_experts[e].gate_proj->shape[0] != (uint64_t)d->cfg.hidden ||
                lt->moe_experts[e].up_proj->shape[0] != (uint64_t)d->cfg.hidden ||
                lt->moe_experts[e].gate_proj->shape[1] != lt->moe_experts[e].up_proj->shape[1] ||
                lt->moe_experts[e].down_proj->shape[0] != lt->moe_experts[e].gate_proj->shape[1] ||
                lt->moe_experts[e].down_proj->shape[1] != (uint64_t)d->cfg.hidden)
                return -2;
            lt->moe_expert_count++;
            if ((int)lt->moe_experts[e].gate_proj->shape[1] > lt->moe_intermediate)
                lt->moe_intermediate = (int)lt->moe_experts[e].gate_proj->shape[1];
        }
        lt->is_moe = lt->moe_expert_count > 0;
        if (lt->is_moe) {
            if (!lt->moe_router || lt->moe_router->n_dims != 2 ||
                lt->moe_router->shape[0] != (uint64_t)d->cfg.hidden ||
                lt->moe_router->shape[1] != (uint64_t)lt->moe_expert_count)
                return -2;
            lt->moe_topk = d->cfg.num_experts_per_tok > 0 ? d->cfg.num_experts_per_tok : 2;
            if (lt->moe_topk > lt->moe_expert_count) lt->moe_topk = lt->moe_expert_count;
            lt->moe_norm_topk = d->cfg.norm_topk_prob;
            if (lt->moe_topk < 1 || lt->moe_topk > QWN_MOE_MAX_TOPK) return -2;
        }
        if (l >= d->cfg.mtp_layer_start && l < d->cfg.mtp_layer_start + d->cfg.mtp_layers) {
            if (!lt->mtp_eh_proj || !lt->mtp_enorm || !lt->mtp_hnorm ||
                !lt->mtp_shared_head_norm || lt->mtp_eh_proj->n_dims != 2 ||
                lt->mtp_eh_proj->shape[0] != (uint64_t)(2 * d->cfg.hidden) ||
                lt->mtp_eh_proj->shape[1] != (uint64_t)d->cfg.hidden ||
                lt->mtp_enorm->n_dims != 1 || lt->mtp_hnorm->n_dims != 1 ||
                lt->mtp_shared_head_norm->n_dims != 1 ||
                lt->mtp_enorm->shape[0] != (uint64_t)d->cfg.hidden ||
                lt->mtp_hnorm->shape[0] != (uint64_t)d->cfg.hidden ||
                lt->mtp_shared_head_norm->shape[0] != (uint64_t)d->cfg.hidden)
                return -2;
        }
        /* Some legacy projected QWN fixtures intentionally contain an
         * FFN-only layer.  Skip attention validation for those layers, but
         * do not classify them as DeltaNet: only an actual GDN tensor set
         * may enter the recurrent path. */
        if (lt->is_ssm) {
            if (!lt->ssm_qkv || !lt->ssm_gate || !lt->ssm_alpha ||
                !lt->ssm_beta || !lt->ssm_a || !lt->ssm_dt ||
                !lt->ssm_conv1d || !lt->ssm_norm || !lt->ssm_out ||
                !lt->gate_proj || !lt->up_proj || !lt->down_proj ||
                lt->ssm_qkv->n_dims != 2 || lt->ssm_gate->n_dims != 2 ||
                lt->ssm_out->n_dims != 2 || lt->ssm_conv1d->n_dims != 2 ||
                lt->ssm_qkv->shape[0] != (uint64_t)d->cfg.hidden ||
                lt->ssm_gate->shape[0] != (uint64_t)d->cfg.hidden ||
                lt->ssm_out->shape[1] != (uint64_t)d->cfg.hidden ||
                lt->ssm_conv1d->shape[0] != (uint64_t)d->cfg.ssm_conv_kernel)
                return -2;
        } else if (!lt->is_moe && lt->q_proj && lt->k_proj && lt->v_proj && lt->o_proj &&
                   (!lt->gate_proj || !lt->up_proj || !lt->down_proj ||
            lt->q_proj->n_dims != 2 || lt->k_proj->n_dims != 2 ||
            lt->v_proj->n_dims != 2 || lt->o_proj->n_dims != 2 ||
            lt->gate_proj->n_dims != 2 || lt->up_proj->n_dims != 2 ||
            lt->down_proj->n_dims != 2)) return -1;
if (!lt->is_ssm && !lt->is_moe && lt->q_proj && lt->k_proj && lt->v_proj && lt->o_proj &&
    (!d->cfg.heads || !d->cfg.kv_heads ||
            lt->q_out % d->cfg.heads != 0 ||
            lt->k_out % d->cfg.kv_heads != 0 ||
            lt->v_out % d->cfg.kv_heads != 0 ||
            /* Some hybrid models use different head_dim for Q vs O;
             * only require Q and KV to share head_dim, not O. */
            lt->k_out != lt->v_out ||
            lt->q_proj->shape[0] != (uint64_t)d->cfg.hidden ||
            lt->k_proj->shape[0] != (uint64_t)d->cfg.hidden ||
            lt->v_proj->shape[0] != (uint64_t)d->cfg.hidden ||
            /* Allow o_proj input to differ from q_out (different head_dim) */
            lt->o_proj->shape[1] != (uint64_t)d->cfg.hidden ||
            lt->gate_proj->shape[0] != (uint64_t)d->cfg.hidden ||
            lt->up_proj->shape[0] != (uint64_t)d->cfg.hidden ||
            lt->gate_proj->shape[1] != lt->up_proj->shape[1] ||
            lt->down_proj->shape[0] != lt->gate_proj->shape[1] ||
            lt->down_proj->shape[1] != (uint64_t)d->cfg.hidden)) return -2;
}
    d->embed_weight = qwn_find(&d->model, "model.embed_tokens.weight");
    if(!d->embed_weight) d->embed_weight = qwn_find(&d->model, "token_embd.weight");
    d->lm_head_weight = qwn_find(&d->model, "lm_head.weight");
    if (!d->lm_head_weight) d->lm_head_weight = qwn_find(&d->model, "output.weight");
    if (!d->lm_head_weight) d->lm_head_weight = d->embed_weight;
    /* Final norm: try a few known names */
    d->final_norm_weight = qwn_find(&d->model, "model.norm.weight");
    if (!d->final_norm_weight) d->final_norm_weight = qwn_find(&d->model, "output_norm.weight");
    if (!d->final_norm_weight) d->final_norm_weight = qwn_find(&d->model, "norm.weight");
    if (d->final_norm_weight) {
        d->final_norm_f32 = (float *)alloc64((size_t)d->cfg.hidden * sizeof(float));
        if (d->final_norm_f32 &&
            vector_f32(&d->model, d->final_norm_weight, d->final_norm_f32,
                       d->cfg.hidden) != 0) {
            free64(d->final_norm_f32);
            d->final_norm_f32 = NULL;
        }
    }
    for (int l = 0; l < cache_layers; l++) {
        QwnLayerTensors *lt = &d->layer_cache[l];
        int D = d->cfg.hidden;
        int hd = lt->q_head_dim > 0 ? lt->q_head_dim : d->cfg.head_dim;
        int qpw = lt->q_proj_out ? lt->q_proj_out : lt->q_out;
        if (lt->input_norm && D > 0) {
            lt->input_norm_f32 = (float *)alloc64((size_t)D * sizeof(float));
            if (lt->input_norm_f32 && vector_f32(&d->model, lt->input_norm, lt->input_norm_f32, D) != 0) {
                free64(lt->input_norm_f32); lt->input_norm_f32 = NULL;
            }
        }
        if (lt->post_norm && D > 0) {
            lt->post_norm_f32 = (float *)alloc64((size_t)D * sizeof(float));
            if (lt->post_norm_f32 && vector_f32(&d->model, lt->post_norm, lt->post_norm_f32, D) != 0) {
                free64(lt->post_norm_f32); lt->post_norm_f32 = NULL;
            }
        }
        if (lt->q_norm && hd > 0) {
            lt->q_norm_f32 = (float *)alloc64((size_t)hd * sizeof(float));
            if (lt->q_norm_f32 && vector_f32(&d->model, lt->q_norm, lt->q_norm_f32, hd) != 0) {
                free64(lt->q_norm_f32); lt->q_norm_f32 = NULL;
            }
        }
        if (lt->k_norm && hd > 0) {
            lt->k_norm_f32 = (float *)alloc64((size_t)hd * sizeof(float));
            if (lt->k_norm_f32 && vector_f32(&d->model, lt->k_norm, lt->k_norm_f32, hd) != 0) {
                free64(lt->k_norm_f32); lt->k_norm_f32 = NULL;
            }
        }
        if (lt->q_bias && qpw > 0) {
            lt->q_bias_f32 = (float *)alloc64((size_t)qpw * sizeof(float));
            if (lt->q_bias_f32 && vector_f32(&d->model, lt->q_bias, lt->q_bias_f32, qpw) != 0) {
                free64(lt->q_bias_f32); lt->q_bias_f32 = NULL;
            }
        }
        if (lt->k_bias && lt->k_out > 0) {
            lt->k_bias_f32 = (float *)alloc64((size_t)lt->k_out * sizeof(float));
            if (lt->k_bias_f32 && vector_f32(&d->model, lt->k_bias, lt->k_bias_f32, lt->k_out) != 0) {
                free64(lt->k_bias_f32); lt->k_bias_f32 = NULL;
            }
        }
        if (lt->v_bias && lt->v_out > 0) {
            lt->v_bias_f32 = (float *)alloc64((size_t)lt->v_out * sizeof(float));
            if (lt->v_bias_f32 && vector_f32(&d->model, lt->v_bias, lt->v_bias_f32, lt->v_out) != 0) {
                free64(lt->v_bias_f32); lt->v_bias_f32 = NULL;
            }
        }
        if (lt->o_bias && D > 0) {
            lt->o_bias_f32 = (float *)alloc64((size_t)D * sizeof(float));
            if (lt->o_bias_f32 && vector_f32(&d->model, lt->o_bias, lt->o_bias_f32, D) != 0) {
                free64(lt->o_bias_f32); lt->o_bias_f32 = NULL;
            }
        }
        if (lt->is_ssm) {
            int g = d->cfg.ssm_groups, sd = d->cfg.ssm_state;
            int inner = d->cfg.ssm_inner, ck = d->cfg.ssm_conv_kernel;
            if (lt->ssm_a && g > 0) {
                lt->ssm_a_f32 = (float *)alloc64((size_t)g * sizeof(float));
                if (lt->ssm_a_f32 && vector_f32(&d->model, lt->ssm_a, lt->ssm_a_f32, g) != 0) {
                    free64(lt->ssm_a_f32); lt->ssm_a_f32 = NULL;
                }
            }
            if (lt->ssm_dt && g > 0) {
                lt->ssm_dt_f32 = (float *)alloc64((size_t)g * sizeof(float));
                if (lt->ssm_dt_f32 && vector_f32(&d->model, lt->ssm_dt, lt->ssm_dt_f32, g) != 0) {
                    free64(lt->ssm_dt_f32); lt->ssm_dt_f32 = NULL;
                }
            }
            if (lt->ssm_norm && sd > 0) {
                lt->ssm_norm_f32 = (float *)alloc64((size_t)sd * sizeof(float));
                if (lt->ssm_norm_f32 && vector_f32(&d->model, lt->ssm_norm, lt->ssm_norm_f32, sd) != 0) {
                    free64(lt->ssm_norm_f32); lt->ssm_norm_f32 = NULL;
                }
            }
            if (lt->ssm_conv1d && inner > 0 && ck > 0 && ck <= 4) {
                lt->ssm_conv_f32 = (float *)alloc64((size_t)inner * (size_t)ck * sizeof(float));
                if (lt->ssm_conv_f32) {
                    for (int ch = 0; ch < inner; ch++) {
                        if (qwn_row_f32(&d->model, lt->ssm_conv1d, ch,
                                        lt->ssm_conv_f32 + (size_t)ch * ck, ck) != 0) {
                            free64(lt->ssm_conv_f32); lt->ssm_conv_f32 = NULL;
                            break;
                        }
                    }
                }
            }
        }
    }
    return 0;
}

static int qwn_is_hex64(const char *s) {
    if (!s) return 0;
    for (size_t i = 0; i < 64; i++) {
        unsigned char c = (unsigned char)s[i];
        int is_hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        if (!is_hex) return 0;
    }
    return s[64] == '\0';
}

static int qwn_hex_eq_ci(const char *a, const char *b) {
    if (!a || !b) return 0;
    for (size_t i = 0; i < 64; i++) {
        unsigned char ca = (unsigned char)a[i];
        unsigned char cb = (unsigned char)b[i];
        if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca + ('a' - 'A'));
        if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb + ('a' - 'A'));
        if (ca != cb || ca == '\0') return 0;
    }
    return a[64] == '\0' && b[64] == '\0';
}

static void qwn_jval_free(jval *v) {
    if (!v) return;
    if (v->t == J_STR) free(v->str);
    if (v->t == J_ARR || v->t == J_OBJ) {
        for (int i = 0; i < v->len; i++) {
            if (v->t == J_OBJ && v->keys) free(v->keys[i]);
            if (v->kids) qwn_jval_free(v->kids[i]);
        }
        free(v->keys);
        free(v->kids);
    }
    free(v);
}

static void qwn_hex_to_lower64(const char *src, char dst[65]) {
    for (size_t i = 0; i < 64; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + ('a' - 'A'));
        dst[i] = (char)c;
    }
    dst[64] = '\0';
}

static int qwn_file_size_u64(const char *path, uint64_t *size_out) {
    if (!path || !*path || !size_out) return -1;
#ifdef _WIN32
    struct _stat64 st;
    if (_stat64(path, &st) != 0 || st.st_size < 0) return -1;
    *size_out = (uint64_t)st.st_size;
#else
    struct stat st;
    if (stat(path, &st) != 0 || st.st_size < 0) return -1;
    *size_out = (uint64_t)st.st_size;
#endif
    return 0;
}

static void qwn_resolve_realpath_buf(const char *path, char out[2048]) {
    out[0] = '\0';
    if (!path || !*path) return;
#ifdef _WIN32
    if (_fullpath(out, path, 2048) == NULL) snprintf(out, 2048, "%s", path);
#else
    if (realpath(path, out) != NULL) return;
    if (path[0] == '/') {
        snprintf(out, 2048, "%s", path);
        return;
    }
    char cwd[1024];
    if (getcwd(cwd, sizeof(cwd)) != NULL) {
        snprintf(out, 2048, "%s/%s", cwd, path);
    } else {
        snprintf(out, 2048, "%s", path);
    }
#endif
}

static jval *qwn_parse_json_file_bounded(const char *path, size_t max_bytes, int *file_exists) {
    if (file_exists) *file_exists = 0;
    if (!path || !*path) return NULL;
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (file_exists) *file_exists = 1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long fsz = ftell(fp);
    if (fsz <= 0 || (size_t)fsz > max_bytes || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    char *buf = (char *)malloc((size_t)fsz + 1);
    if (!buf) { fclose(fp); return NULL; }
    size_t rd = fread(buf, 1, (size_t)fsz, fp);
    fclose(fp);
    if (rd != (size_t)fsz) { free(buf); return NULL; }
    buf[rd] = '\0';
    jval *root = json_parse(buf, NULL);
    free(buf);
    if (!root || root->t != J_OBJ) {
        qwn_jval_free(root);
        return NULL;
    }
    return root;
}

/* Parse sibling "<model>.manifest.json" if present.
 * Sets *has_manifest = 1 and fills out[65] on valid manifest;
 * 0 if absent; -1 if present but corrupted or missing a valid SHA-256. */
static void qwn_read_sidecar_manifest_sha256(const char *model_path, char out[65], int *has_manifest) {
    *has_manifest = 0;
    out[0] = '\0';
    if (!model_path || !*model_path) return;
    size_t mlen = strlen(model_path);
    const char *suffix = ".manifest.json";
    size_t slen = strlen(suffix);
    if (mlen + slen + 1 > 2048) {
        *has_manifest = -1;
        return;
    }
    char mpath[2048];
    memcpy(mpath, model_path, mlen);
    memcpy(mpath + mlen, suffix, slen + 1);
    int exists = 0;
    jval *root = qwn_parse_json_file_bounded(mpath, 65536, &exists);
    if (!exists) return;
    *has_manifest = -1;
    if (!root) return;
    jval *v = json_get(root, "output_sha256");
    if (!v || v->t != J_STR || !v->str) v = json_get(root, "sha256");
    if (v && v->t == J_STR && v->str && qwn_is_hex64(v->str)) {
        qwn_hex_to_lower64(v->str, out);
        *has_manifest = 1;
    }
    qwn_jval_free(root);
}

static int qwn_path_eq_rel(const char *a, const char *b) {
    if (!a || !b) return 0;
    while (*a && *b) {
        char ca = (*a == '\\') ? '/' : *a;
        char cb = (*b == '\\') ? '/' : *b;
#ifdef _WIN32
        if (ca >= 'A' && ca <= 'Z') ca = (char)(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = (char)(cb - 'A' + 'a');
#endif
        if (ca != cb) return 0;
        a++; b++;
    }
    return *a == '\0' && *b == '\0';
}

static int qwn_path_matches_target_file(const char *model_path, const char *manifest_root,
                                        const char *target_file) {
    if (!model_path || !target_file || !*target_file) return 0;
    char norm_model[2048];
    char norm_target[1024];
    snprintf(norm_model, sizeof(norm_model), "%s", model_path);
    snprintf(norm_target, sizeof(norm_target), "%s", target_file);
    for (char *p = norm_model; *p; p++) if (*p == '\\') *p = '/';
    for (char *p = norm_target; *p; p++) if (*p == '\\') *p = '/';
    const char *t_rel = norm_target;
    if (strncmp(t_rel, "./", 2) == 0) t_rel += 2;
    if (manifest_root && *manifest_root) {
        char combined[2048];
        size_t rlen = strlen(manifest_root);
        while (rlen > 0 && (manifest_root[rlen - 1] == '/' || manifest_root[rlen - 1] == '\\')) rlen--;
        if (rlen > 0 && rlen + 1 + strlen(t_rel) + 1 < sizeof(combined)) {
            memcpy(combined, manifest_root, rlen);
            combined[rlen] = '/';
            snprintf(combined + rlen + 1, sizeof(combined) - rlen - 1, "%s", t_rel);
            for (char *p = combined; *p; p++) if (*p == '\\') *p = '/';
            if (qwn_path_eq_rel(norm_model, combined)) return 1;
        }
    }
    const char *m_rel = norm_model;
    while (strncmp(m_rel, "./", 2) == 0) m_rel += 2;
    while (strncmp(m_rel, "../", 3) == 0) m_rel += 3;
    if (qwn_path_eq_rel(m_rel, t_rel)) return 1;
    size_t ml = strlen(norm_model), tl = strlen(t_rel);
    if (ml > tl && norm_model[ml - tl - 1] == '/' && qwn_path_eq_rel(norm_model + (ml - tl), t_rel))
        return 1;
    return 0;
}

static int qwn_find_repo_root(const char *resolved_model, char root_dir[2048]) {
    static const char *markers[] = {
        "docs/model-manifest.json",
        "experiments/certification/certified_models.json"
    };
    root_dir[0] = '\0';
    if (resolved_model && *resolved_model) {
        char probe_dir[2048];
        snprintf(probe_dir, sizeof(probe_dir), "%s", resolved_model);
        for (int depth = 0; depth < 8; depth++) {
            char *slash = NULL;
            for (char *p = probe_dir; *p; p++) if (*p == '/' || *p == '\\') slash = p;
            if (!slash) break;
            *slash = '\0';
            if (!probe_dir[0]) break;
            for (int m = 0; m < 2; m++) {
                char cand[2048];
                if (snprintf(cand, sizeof(cand), "%s/%s", probe_dir, markers[m]) < (int)sizeof(cand)) {
                    FILE *fp = fopen(cand, "rb");
                    if (fp) {
                        fclose(fp);
                        snprintf(root_dir, 2048, "%s", probe_dir);
                        return 1;
                    }
                }
            }
        }
    }
    static const char *fallback_roots[] = { ".", "..", "../.." };
    for (int k = 0; k < 3; k++) {
        for (int m = 0; m < 2; m++) {
            char cand[256];
            snprintf(cand, sizeof(cand), "%s/%s", fallback_roots[k], markers[m]);
            FILE *fp = fopen(cand, "rb");
            if (fp) {
                fclose(fp);
                snprintf(root_dir, 2048, "%s", fallback_roots[k]);
                return 1;
            }
        }
    }
    return 0;
}

static void qwn_scan_manifest_file(const char *resolved_model, const char *root_dir,
                                   const char *rel_manifest, const char *path_field,
                                   const char *sha_field, char out[65],
                                   int *has_manifest, int *is_blocked, int *has_conflict,
                                   int *manifest_corrupt) {
    char cand[2048];
    if (snprintf(cand, sizeof(cand), "%s/%s", root_dir, rel_manifest) >= (int)sizeof(cand)) return;
    int exists = 0;
    jval *root = qwn_parse_json_file_bounded(cand, 1048576, &exists);
    if (!exists) return;
    if (!root) {
        *manifest_corrupt = 1;
        return;
    }
    jval *models = json_get(root, "models");
    if (models && models->t == J_ARR) {
        for (int i = 0; i < models->len; i++) {
            jval *entry = models->kids[i];
            if (!entry || entry->t != J_OBJ) continue;
            jval *tf = json_get(entry, path_field);
            if (!tf || tf->t != J_STR || !tf->str) continue;
            if (!qwn_path_matches_target_file(resolved_model, root_dir, tf->str)) continue;

            jval *st = json_get(entry, "status");
            jval *blk = json_get(entry, "blocked");
            if ((blk && blk->t == J_BOOL && blk->boolean) ||
                (st && st->t == J_STR && st->str && strcmp(st->str, "BLOCKED") == 0)) {
                *is_blocked = 1;
            }
            jval *sha = json_get(entry, sha_field);
            if (sha && sha->t == J_STR && sha->str && qwn_is_hex64(sha->str)) {
                char lower[65];
                qwn_hex_to_lower64(sha->str, lower);
                if (*has_manifest && !qwn_hex_eq_ci(out, lower)) {
                    *has_conflict = 1;
                } else {
                    memcpy(out, lower, 65);
                    *has_manifest = 1;
                }
            }
            break;
        }
    }
    qwn_jval_free(root);
}

/* Reads docs/model-manifest.json and experiments/certification/certified_models.json
 * when discoverable from model_path ancestors or CWD. */
static void qwn_read_repo_manifest_info(const char *model_path, char out[65],
                                        int *has_manifest, int *is_blocked,
                                        int *has_conflict, int *manifest_corrupt) {
    *has_manifest = 0;
    *is_blocked = 0;
    *has_conflict = 0;
    *manifest_corrupt = 0;
    out[0] = '\0';
    if (!model_path || !*model_path) return;

    char resolved[2048];
    qwn_resolve_realpath_buf(model_path, resolved);

    char root_dir[2048];
    if (!qwn_find_repo_root(resolved, root_dir)) return;

    qwn_scan_manifest_file(resolved, root_dir, "docs/model-manifest.json",
                           "target_file", "target_sha256",
                           out, has_manifest, is_blocked, has_conflict, manifest_corrupt);
    qwn_scan_manifest_file(resolved, root_dir, "experiments/certification/certified_models.json",
                           "artifact", "sha256",
                           out, has_manifest, is_blocked, has_conflict, manifest_corrupt);
}

static int qwn_env_is_disabled_flag(const char *val) {
    if (!val || !*val) return 0;
    return qwn_path_eq_rel(val, "0") || qwn_path_eq_rel(val, "false") ||
           qwn_path_eq_rel(val, "no") || qwn_path_eq_rel(val, "off");
}

static int qwn_resolve_verified_registry_path(char out[2048]) {
    out[0] = '\0';
    const char *override = getenv("QWANTO_VERIFIED_MODELS_FILE");
    if (override && *override) {
        qwn_resolve_realpath_buf(override, out);
        return 1;
    }
    const char *disable_settings = getenv("QWANTO_DISABLE_SETTINGS");
    if (disable_settings && strcmp(disable_settings, "1") == 0) {
        return 0;
    }
    const char *model_root = getenv("QWANTO_MODEL_ROOT");
    if (model_root && *model_root) {
        char resolved_root[2048];
        qwn_resolve_realpath_buf(model_root, resolved_root);
        char *slash = NULL;
        for (char *p = resolved_root; *p; p++) if (*p == '/' || *p == '\\') slash = p;
        if (slash && slash > resolved_root) {
            *slash = '\0';
            snprintf(out, 2048, "%s/verified-models.json", resolved_root);
            return 1;
        }
    }
#ifdef _WIN32
    const char *base = getenv("LOCALAPPDATA");
    if (base && *base) {
        snprintf(out, 2048, "%s\\Qwanto\\verified-models.json", base);
        return 1;
    }
    const char *home = getenv("USERPROFILE");
    if (home && *home) {
        snprintf(out, 2048, "%s\\AppData\\Local\\Qwanto\\verified-models.json", home);
        return 1;
    }
#elif defined(__APPLE__)
    const char *home = getenv("HOME");
    if (home && *home) {
        snprintf(out, 2048, "%s/Library/Application Support/Qwanto/verified-models.json", home);
        return 1;
    }
#else
    const char *xdg = getenv("XDG_DATA_HOME");
    if (xdg && *xdg) {
        snprintf(out, 2048, "%s/qwanto/verified-models.json", xdg);
        return 1;
    }
    const char *home = getenv("HOME");
    if (home && *home) {
        snprintf(out, 2048, "%s/.local/share/qwanto/verified-models.json", home);
        return 1;
    }
#endif
    return 0;
}

static void qwn_read_verified_registry_sha256(const char *model_path, uint64_t actual_size,
                                              char out[65], int *has_registry,
                                              int *size_mismatch, int *registry_corrupt) {
    *has_registry = 0;
    *size_mismatch = 0;
    *registry_corrupt = 0;
    out[0] = '\0';

    char reg_path[2048];
    if (!qwn_resolve_verified_registry_path(reg_path)) return;

    int exists = 0;
    jval *root = qwn_parse_json_file_bounded(reg_path, 4 * 1024 * 1024, &exists);
    if (!exists) return;
    if (!root) {
        *registry_corrupt = 1;
        return;
    }

    char resolved_model[2048];
    qwn_resolve_realpath_buf(model_path, resolved_model);

    for (int i = 0; i < root->len; i++) {
        const char *k = root->keys ? root->keys[i] : NULL;
        jval *entry = root->kids ? root->kids[i] : NULL;
        if (!k || !qwn_path_eq_rel(k, resolved_model)) continue;
        if (!entry || entry->t != J_OBJ) {
            *registry_corrupt = 1;
            break;
        }
        jval *sz = json_get(entry, "size_bytes");
        if (sz && sz->t == J_NUM) {
            if (sz->num < 0.0 || (uint64_t)(sz->num + 0.5) != actual_size) {
                *size_mismatch = 1;
                break;
            }
        }
        jval *sha = json_get(entry, "sha256");
        if (!sha || sha->t != J_STR || !sha->str || !qwn_is_hex64(sha->str)) {
            *registry_corrupt = 1;
            break;
        }
        qwn_hex_to_lower64(sha->str, out);
        *has_registry = 1;
        break;
    }
    qwn_jval_free(root);
}

static int qwn_resolve_model_pin(const char *path, const char *cli_expected_sha,
                                 int check_registry, char out_pinned[65],
                                 const char **error) {
    const char *verify_sha = getenv("QWANTO_VERIFY_SHA256");
    const char *expected_env = getenv("QWANTO_EXPECTED_SHA256");
    out_pinned[0] = '\0';

    if (qwn_env_is_disabled_flag(verify_sha)) {
        if (error) *error = "cannot bypass SHA-256 verification via QWANTO_VERIFY_SHA256";
        return -1;
    }

    char manifest_sha[65];
    char repo_sha[65];
    char reg_sha[65];
    int has_manifest = 0;
    int has_repo_manifest = 0;
    int repo_blocked = 0;
    int repo_conflict = 0;
    int repo_corrupt = 0;

    qwn_read_sidecar_manifest_sha256(path, manifest_sha, &has_manifest);
    if (has_manifest < 0) {
        if (error) *error = "corrupted or invalid sidecar .manifest.json";
        return -1;
    }
    qwn_read_repo_manifest_info(path, repo_sha, &has_repo_manifest,
                                &repo_blocked, &repo_conflict, &repo_corrupt);
    if (repo_corrupt) {
        if (error) *error = "corrupted repository model manifest";
        return -1;
    }
    if (repo_blocked) {
        if (error) *error = "model is marked BLOCKED in repository model manifest";
        return -1;
    }
    if (repo_conflict) {
        if (error) *error = "conflicting SHA-256 entries in repository manifests";
        return -1;
    }
    if (has_manifest == 1 && has_repo_manifest == 1 && !qwn_hex_eq_ci(manifest_sha, repo_sha)) {
        if (error) *error = "sidecar manifest SHA-256 disagrees with repository manifest";
        return -1;
    }

    if (has_manifest == 1) {
        memcpy(out_pinned, manifest_sha, 65);
    } else if (has_repo_manifest == 1) {
        memcpy(out_pinned, repo_sha, 65);
    }

    if (check_registry) {
        uint64_t actual_size = 0;
        if (qwn_file_size_u64(path, &actual_size) != 0) {
            if (error) *error = "failed to stat model file for integrity check";
            return -1;
        }
        int has_reg = 0, reg_sz_mismatch = 0, reg_corrupt = 0;
        qwn_read_verified_registry_sha256(path, actual_size, reg_sha,
                                          &has_reg, &reg_sz_mismatch, &reg_corrupt);
        if (reg_corrupt) {
            if (error) *error = "verified model registry is unreadable or corrupted";
            return -1;
        }
        if (reg_sz_mismatch) {
            if (error) *error = "model size mismatch against verified registry";
            return -1;
        }
        if (has_reg) {
            if (out_pinned[0] != '\0' && !qwn_hex_eq_ci(out_pinned, reg_sha)) {
                if (error) *error = "verified registry SHA-256 disagrees with manifest SHA-256";
                return -1;
            }
            if (out_pinned[0] == '\0') memcpy(out_pinned, reg_sha, 65);
        }
    }

    if (expected_env && *expected_env) {
        if (!qwn_is_hex64(expected_env)) {
            if (error) *error = "invalid QWANTO_EXPECTED_SHA256 digest format";
            return -1;
        }
        char lower_env[65];
        qwn_hex_to_lower64(expected_env, lower_env);
        if (out_pinned[0] != '\0' && !qwn_hex_eq_ci(lower_env, out_pinned)) {
            if (error) *error = "QWANTO_EXPECTED_SHA256 disagrees with pinned SHA-256";
            return -1;
        }
        memcpy(out_pinned, lower_env, 65);
    }

    if (cli_expected_sha && *cli_expected_sha) {
        if (!qwn_is_hex64(cli_expected_sha)) {
            if (error) *error = "invalid --expected-sha256 digest format";
            return -1;
        }
        char lower_cli[65];
        qwn_hex_to_lower64(cli_expected_sha, lower_cli);
        if (out_pinned[0] != '\0' && !qwn_hex_eq_ci(lower_cli, out_pinned)) {
            if (error) *error = "--expected-sha256 disagrees with pinned SHA-256";
            return -1;
        }
        memcpy(out_pinned, lower_cli, 65);
    }

    if (out_pinned[0] == '\0') {
        if (error) {
            *error = "model SHA-256 verification required: provide repository/sidecar .manifest.json, --expected-sha256, QWANTO_EXPECTED_SHA256, or register via --register-model";
        }
        return -1;
    }
    return 0;
}

static int qwn_ensure_parent_dirs(const char *file_path) {
    char buf[2048];
    snprintf(buf, sizeof(buf), "%s", file_path);
    for (char *p = buf; *p; p++) {
#ifdef _WIN32
        if (*p == '/') *p = '\\';
        if (*p == '\\') {
            if (p == buf || (p == buf + 2 && buf[1] == ':')) continue;
            *p = '\0';
            _mkdir(buf);
            *p = '\\';
        }
#else
        if (*p == '/') {
            if (p == buf) continue;
            *p = '\0';
            mkdir(buf, 0755);
            *p = '/';
        }
#endif
    }
    return 0;
}

static void qwn_fprint_json_escaped(FILE *fp, const char *s) {
    fputc('"', fp);
    for (; s && *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"') fputs("\\\"", fp);
        else if (c == '\\') fputs("\\\\", fp);
        else if (c == '\n') fputs("\\n", fp);
        else if (c == '\r') fputs("\\r", fp);
        else if (c == '\t') fputs("\\t", fp);
        else if (c < 0x20) fprintf(fp, "\\u%04x", (unsigned int)c);
        else fputc((int)c, fp);
    }
    fputc('"', fp);
}

int qwn_register_verified_model(const char *path, const char *expected_sha256,
                                const char **error) {
    if (error) *error = NULL;
    if (!path || !*path) {
        if (error) *error = "model path is required for registration";
        return -1;
    }

    QwnModel probe;
    memset(&probe, 0, sizeof(probe));
    if (qwn_open(path, &probe, error) != 0) {
        return -1;
    }
    qwn_close(&probe);

    char pinned_sha[65];
    if (qwn_resolve_model_pin(path, expected_sha256, 0, pinned_sha, error) != 0) {
        return -1;
    }

    char actual_sha[65];
    if (qwn_sha256_file_hex(path, actual_sha) != 0) {
        if (error) *error = "failed to compute model SHA-256 digest";
        return -1;
    }
    if (!qwn_hex_eq_ci(actual_sha, pinned_sha)) {
        if (error) *error = "model SHA-256 integrity mismatch (cannot register untrusted or tampered file)";
        return -1;
    }

    uint64_t size_bytes = 0;
    if (qwn_file_size_u64(path, &size_bytes) != 0) {
        if (error) *error = "failed to stat model file during registration";
        return -1;
    }

    char reg_path[2048];
    if (!qwn_resolve_verified_registry_path(reg_path)) {
        if (error) *error = "verified model registry disabled (set QWANTO_VERIFIED_MODELS_FILE when QWANTO_DISABLE_SETTINGS=1)";
        return -1;
    }

    int exists = 0;
    jval *existing = qwn_parse_json_file_bounded(reg_path, 4 * 1024 * 1024, &exists);
    if (exists && !existing) {
        if (error) *error = "existing verified model registry is unreadable or corrupted";
        return -1;
    }

    char resolved_model[2048];
    qwn_resolve_realpath_buf(path, resolved_model);

    qwn_ensure_parent_dirs(reg_path);
    char part_path[2048];
    if (snprintf(part_path, sizeof(part_path), "%s.part", reg_path) >= (int)sizeof(part_path)) {
        qwn_jval_free(existing);
        if (error) *error = "verified registry path exceeds maximum length";
        return -1;
    }

    FILE *fp = fopen(part_path, "wb");
    if (!fp) {
        qwn_jval_free(existing);
        if (error) *error = "failed to open verified model registry for writing";
        return -1;
    }

    fputs("{\n", fp);
    int first = 1;
    if (existing && existing->t == J_OBJ) {
        for (int i = 0; i < existing->len; i++) {
            const char *k = existing->keys ? existing->keys[i] : NULL;
            jval *v = existing->kids ? existing->kids[i] : NULL;
            if (!k || !v || v->t != J_OBJ || qwn_path_eq_rel(k, resolved_model)) continue;
            jval *sha = json_get(v, "sha256");
            jval *sz = json_get(v, "size_bytes");
            jval *ts = json_get(v, "verified_at_unix");
            if (!sha || sha->t != J_STR || !sha->str || !qwn_is_hex64(sha->str)) continue;
            uint64_t esz = (sz && sz->t == J_NUM && sz->num >= 0.0) ? (uint64_t)(sz->num + 0.5) : 0ULL;
            long long ets = (ts && ts->t == J_NUM) ? (long long)ts->num : 0LL;
            if (!first) fputs(",\n", fp);
            first = 0;
            fputs("  ", fp);
            qwn_fprint_json_escaped(fp, k);
            fputs(": {\n    \"sha256\": ", fp);
            qwn_fprint_json_escaped(fp, sha->str);
            fprintf(fp, ",\n    \"size_bytes\": %llu,\n    \"verified_at_unix\": %lld\n  }",
                    (unsigned long long)esz, ets);
        }
    }
    qwn_jval_free(existing);

    if (!first) fputs(",\n", fp);
    fputs("  ", fp);
    qwn_fprint_json_escaped(fp, resolved_model);
    fputs(": {\n    \"sha256\": ", fp);
    qwn_fprint_json_escaped(fp, actual_sha);
    fprintf(fp, ",\n    \"size_bytes\": %llu,\n    \"verified_at_unix\": %lld\n  }\n}\n",
            (unsigned long long)size_bytes, (long long)time(NULL));

    int flush_err = ferror(fp) || fflush(fp) != 0;
    if (fclose(fp) != 0 || flush_err) {
        remove(part_path);
        if (error) *error = "failed to write verified model registry";
        return -1;
    }

#ifdef _WIN32
    if (!MoveFileExA(part_path, reg_path, MOVEFILE_REPLACE_EXISTING)) {
        remove(part_path);
        if (error) *error = "failed to replace verified model registry atomically";
        return -1;
    }
#else
    if (rename(part_path, reg_path) != 0) {
        remove(part_path);
        if (error) *error = "failed to replace verified model registry atomically";
        return -1;
    }
#endif
    return 0;
}

int qwn_decoder_open(QwnDecoder *d,const char *path,int ctx_size,const char **error){
    QwnRuntimeConfig config;
    qwn_runtime_config_default(&config);
    config.context_size = ctx_size > 0 ? ctx_size : config.context_size;
    return qwn_decoder_open_with_config(d, path, &config, error);
}

int qwn_decoder_open_with_config(QwnDecoder *d,const char *path,
                                 const QwnRuntimeConfig *config,
                                 const char **error){
    static const char *ERR_CONFIG="unsupported/missing Llama-Qwen config";
    static const char *ERR_TENSORS="missing or inconsistent dense Transformer tensors";
    static const char *ERR_SHAPE="unsupported native architecture or Q/K/V shape";
    static const char *ERR_MEMORY="native decoder allocation failed";
    int D, I, Hd, Q, KV, V, max_dim;
    int max_q_out=0, max_kv_out=0, max_ffn_out=0;
    size_t floats, kv_elems, kv_bytes;
    float *p;
    int quantized_kv_mode;
    double kv_started;
    double tokenizer_started;
    double startup_started = qwn_decode_wall_seconds();

    memset(d,0,sizeof(*d));if(error)*error=NULL;
    d->startup_started_seconds = startup_started;
    snprintf(d->runtime_metrics.cuda_dll_hash,
             sizeof(d->runtime_metrics.cuda_dll_hash), "Unavailable");
    qwn_runtime_config_default(&d->runtime_config);
    if (config) d->runtime_config = *config;
    if (qwn_runtime_kv_cache_mode_parse(d->runtime_config.kv_cache_mode,
                                        &d->runtime_config.kv_cache_mode_typed) != 0) {
        if (error) *error = "invalid typed KV-cache mode";
        return -1;
    }
    if (qwn_runtime_config_validate(&d->runtime_config, NULL, 0) != 0) {
        if (error) *error = "invalid runtime configuration";
        return -1;
    }
    {
        char kernel_error[128];
        if (qwn_select_cpu_kernel(d->runtime_config.kernel, kernel_error, sizeof(kernel_error)) != 0) {
            if (error) *error = "requested CPU kernel is unavailable on this host";
            fprintf(stderr, "[ERROR] %s\n", kernel_error);
            return -1;
        }
    }
#if defined(_OPENMP)
    if (d->runtime_config.cpu_threads > 0)
        omp_set_num_threads(d->runtime_config.cpu_threads);
    d->runtime_metrics.openmp_runtime_loaded = omp_get_max_threads() > 0;
#else
    d->runtime_metrics.openmp_runtime_loaded = 0;
#endif
    d->runtime_metrics.requested_cpu_threads = d->runtime_config.cpu_threads;
    if (path) snprintf(d->model_path, sizeof(d->model_path), "%s", path);
    if(qwn_open(path,&d->model,error)!=0)return -1;
    {
        char pinned_sha[65];
        if (qwn_resolve_model_pin(path, d->runtime_config.expected_sha256,
                                  1, pinned_sha, error) != 0) {
            goto fail;
        }
        if (qwn_sha256_file_hex(path, d->model_sha256) != 0) {
            if (error) *error = "failed to compute model SHA-256 digest";
            goto fail;
        }
        if (!qwn_hex_eq_ci(d->model_sha256, pinned_sha)) {
            if (error) *error = "model SHA-256 integrity mismatch (tampered or corrupted file)";
            goto fail;
        }
    }
    d->startup_metrics.file_open_ms = d->model.open_metrics.file_open_ms;
    d->startup_metrics.mmap_ms = d->model.open_metrics.mmap_ms;
    d->startup_metrics.metadata_parse_ms = d->model.open_metrics.metadata_parse_ms;
    if (strcmp(d->runtime_config.quantization, "auto") != 0) {
        uint32_t wanted = strcmp(d->runtime_config.quantization, "q4_0") == 0 ? QWN_DT_Q4_0 :
                          strcmp(d->runtime_config.quantization, "hyper_vsq2") == 0 ? QWN_DT_HYPER_VSQ2 :
                          strcmp(d->runtime_config.quantization, "fp16") == 0 ? QWN_DT_F16 : QWN_DT_F32;
        int found = 0;
        for (uint32_t i = 0; i < d->model.hdr.n_tensors; i++) {
            const QwnTensorDesc *tensor = qwn_tensor_at(&d->model, i);
            if (tensor && tensor->dtype == wanted) { found = 1; break; }
        }
        if (!found) {
            if (error) *error = "requested quantization is not present in the QWN model";
            goto fail;
        }
    }
    if(load_config(d)!=0){if(error)*error=ERR_CONFIG;goto fail;}
    tokenizer_started = qwn_decode_wall_seconds();
    if(load_tokenizer(d)!=0){if(error)*error=ERR_CONFIG;goto fail;}
    d->startup_metrics.tokenizer_init_ms =
        (qwn_decode_wall_seconds() - tokenizer_started) * 1000.0;
    if(d->runtime_config.context_size>0&&d->runtime_config.context_size<d->cfg.max_ctx)
        d->cfg.max_ctx=d->runtime_config.context_size;
    if(required_tensors(d)!=0){if(error)*error=ERR_TENSORS;goto fail;}
    /* Resolve per-layer tensors + dims first so we can size the
     * buffers for the largest layer, not the global head_dim product. */
    {
        int cache_rc = build_layer_cache(d);
        if(cache_rc != 0){
            if(error)*error = cache_rc == -2 ? ERR_SHAPE : ERR_TENSORS;
            goto fail;
        }
    }
    for (int l = 0; l < (d->cfg.total_layers > d->cfg.layers ? d->cfg.total_layers : d->cfg.layers); l++) {
        const QwnLayerTensors *lt = &d->layer_cache[l];
        if (lt->q_out  > max_q_out)  max_q_out  = lt->q_out;
        if (lt->k_out > max_kv_out) max_kv_out = lt->k_out;
        if (lt->ffn_out > max_ffn_out) max_ffn_out = lt->ffn_out;
        if (lt->moe_intermediate > max_ffn_out) max_ffn_out = lt->moe_intermediate;
    }
for (int l = 0; l < d->cfg.layers; l++) {
        const QwnLayerTensors *lt = &d->layer_cache[l];
        /* SSM / hybrid layers legitimately have zero attention dims.
         * Skip them when enforcing uniform shape across layers. */
        if (lt->is_ssm || !lt->q_proj || !lt->k_proj || !lt->v_proj ||
            !lt->o_proj) continue;
        if (lt->q_out != max_q_out || lt->k_out != max_kv_out ||
            lt->v_out != max_kv_out) {
            if (error) *error = ERR_SHAPE;
            goto fail;
        }
    }
    /* Fallback to the global dim when no layer advertised it
     * (e.g. the head_dim config block was absent). */
    Hd = d->cfg.head_dim;
    if (max_q_out  == 0) max_q_out  = d->cfg.heads  * Hd;
    if (max_kv_out == 0) max_kv_out = d->cfg.kv_heads * Hd;
    if (max_ffn_out == 0) max_ffn_out = d->cfg.intermediate;
    D=d->cfg.hidden; I=max_ffn_out;
    if (I < max_q_out * 2) I = max_q_out * 2;
    if (I < 2 * D) I = 2 * D;
    Q=max_q_out; KV=max_kv_out; V=d->cfg.vocab;
    max_dim=D>I?D:I;if(Q>max_dim)max_dim=Q;if(V>max_dim)max_dim=V;
    /* Chunked-prefill workspace: one set of row buffers for a whole chunk.
     * Sized by the largest projection width, not by the vocabulary. */
    {
        int prefill_dim = D;
        if (I > prefill_dim) prefill_dim = I;
        if (Q > prefill_dim) prefill_dim = Q;
        if (2 * max_q_out > prefill_dim) prefill_dim = 2 * max_q_out;
        if (d->cfg.ssm_inner > prefill_dim) prefill_dim = d->cfg.ssm_inner;
        if (d->cfg.ssm_groups * d->cfg.ssm_state > prefill_dim)
            prefill_dim = d->cfg.ssm_groups * d->cfg.ssm_state;
        for (int l = 0; l < d->cfg.layers; l++) {
            const QwnLayerTensors *lt = &d->layer_cache[l];
            if (lt->moe_expert_count > prefill_dim) prefill_dim = lt->moe_expert_count;
        }
        d->prefill_capacity = d->runtime_config.prefill_batch;
        const char *pf_env = getenv("QWN_PREFILL_BATCH");
        if (pf_env && *pf_env) {
            char *pf_end = NULL;
            long pf_value = strtol(pf_env, &pf_end, 10);
            if (pf_end != pf_env && *pf_end == '\0' && pf_value >= 0 && pf_value <= 128)
                d->prefill_capacity = (int)pf_value;
        }
        if (d->prefill_capacity > 128) d->prefill_capacity = 128;
        if (d->prefill_capacity > 1) {
            size_t pf_elems = (size_t)d->prefill_capacity * (size_t)prefill_dim;
            int has_moe = 0;
            for (int l = 0; l < d->cfg.layers; l++)
                if (d->layer_cache[l].is_moe) has_moe = 1;
            float **pf_slots[8] = {&d->pf_x, &d->pf_xb, &d->pf_proj, &d->pf_proj2,
                                   &d->pf_ctx, &d->pf_swiglu, &d->pf_k, &d->pf_v};
            int pf_ok = 1;
            for (int pf_i = 0; pf_i < 8; pf_i++) {
                *pf_slots[pf_i] = (float *)alloc64(pf_elems * sizeof(float));
                if (!*pf_slots[pf_i]) pf_ok = 0;
            }
            d->pf_norm = (float *)alloc64((size_t)prefill_dim * 2 * sizeof(float));
            d->pf_conv = (float *)alloc64((size_t)prefill_dim * 4 * sizeof(float));
            if (!d->pf_norm || !d->pf_conv) pf_ok = 0;
            if (has_moe) {
                size_t moe_elems = (size_t)d->prefill_capacity *
                                   (size_t)QWN_MOE_MAX_TOPK * (size_t)D;
                d->pf_moe_slots = (float *)alloc64(moe_elems * sizeof(float));
                if (!d->pf_moe_slots) pf_ok = 0;
            }
            if (!pf_ok) {
                for (int pf_i = 0; pf_i < 8; pf_i++) {
                    free64(*pf_slots[pf_i]);
                    *pf_slots[pf_i] = NULL;
                }
                free64(d->pf_moe_slots); d->pf_moe_slots = NULL;
                free64(d->pf_norm); d->pf_norm = NULL;
                free64(d->pf_conv); d->pf_conv = NULL;
                d->prefill_capacity = 0;
                fprintf(stderr, "[WARN] prefill workspace allocation failed; per-token prefill stays active.\n");
            } else {
                d->prefill_batch = d->prefill_capacity;
                d->prefill_max_dim = prefill_dim;
            }
        }
    }
    const int scratch_tokens = d->prefill_capacity > 1 ? d->prefill_capacity : 16;
    if(qwn_scratch_init(&d->scratch,scratch_tokens,max_dim)!=0){if(error)*error=ERR_MEMORY;goto fail;}
    floats=(size_t)D*4+(size_t)Q*2+(size_t)KV*2+(size_t)d->cfg.heads*(size_t)d->cfg.max_ctx+
           (size_t)I*3+(size_t)V+(size_t)QWN_MOE_MAX_EXPERTS+(size_t)D*2+
           (size_t)(2*d->cfg.layers+1)*D;
    d->arena_bytes=up64(floats*sizeof(float));d->arena=alloc64(d->arena_bytes);
    if(!d->arena){if(error)*error=ERR_MEMORY;goto fail;}
    p=(float*)d->arena;
    d->x=p;p+=D;d->xb=p;p+=D;d->q=p;p+=Q;d->k=p;p+=KV;d->v=p;p+=KV;
    d->ctx=p;p+=Q;d->att=p;p+=(size_t)d->cfg.heads*(size_t)d->cfg.max_ctx;d->gate=p;p+=I;
    d->up=p;p+=I;d->hidden=p;p+=I;d->logits=p;p+=V;d->moe_router=p;p+=QWN_MOE_MAX_EXPERTS;
    d->moe_out=p;p+=D;d->moe_input=p;p+=D;d->norm_weights=p;
    if (d->cfg.is_qwen35) {
        if (d->cfg.ssm_inner <= 0 || d->cfg.ssm_state <= 0 ||
            d->cfg.ssm_groups <= 0 || d->cfg.ssm_conv_kernel < 2 ||
            d->cfg.ssm_inner < d->cfg.ssm_groups * d->cfg.ssm_state) {
            if (error) *error = ERR_SHAPE;
            goto fail;
        }
        d->ssm_state_layer_stride = (size_t)d->cfg.ssm_groups *
                                    (size_t)d->cfg.ssm_state *
                                    (size_t)d->cfg.ssm_state;
        d->ssm_conv_layer_stride = (size_t)d->cfg.ssm_inner *
                                   (size_t)(d->cfg.ssm_conv_kernel - 1);
        size_t state_bytes = (size_t)d->cfg.layers *
                             d->ssm_state_layer_stride * sizeof(float);
        size_t conv_bytes = (size_t)d->cfg.layers *
                            d->ssm_conv_layer_stride * sizeof(float);
        d->ssm_states = (float *)alloc64(state_bytes);
        d->ssm_conv_states = (float *)alloc64(conv_bytes);
        if (!d->ssm_states || !d->ssm_conv_states) {
            if (error) *error = ERR_MEMORY;
            goto fail;
        }
        memset(d->ssm_states, 0, state_bytes);
        memset(d->ssm_conv_states, 0, conv_bytes);
    }
    quantized_kv_mode = strcmp(d->runtime_config.kv_cache_mode, "q8") == 0 ||
                        strcmp(d->runtime_config.kv_cache_mode, "turboquant-q4") == 0 ||
                        strcmp(d->runtime_config.kv_cache_mode, "qwn-q4-kv") == 0 ||
                        strcmp(d->runtime_config.kv_cache_mode, "turboquant-paper") == 0;
    kv_started = qwn_decode_wall_seconds();
    kv_elems=(size_t)d->cfg.layers*d->cfg.max_ctx*max_kv_out;
    int kv_head_dim = d->cfg.kv_heads ? max_kv_out / d->cfg.kv_heads : 0;
    int page_blocks = (d->cfg.max_ctx + QWN_PAGE_BLOCK_SIZE - 1) / QWN_PAGE_BLOCK_SIZE;
    if (!quantized_kv_mode && kv_head_dim > 0 &&
        qwn_kv_pool_init(&d->paged_kv, page_blocks, d->cfg.layers,
                         d->cfg.kv_heads, kv_head_dim) == 0 &&
        qwn_block_table_init(&d->paged_table, 0, page_blocks) == 0) {
        d->kv_gather_stride = (size_t)d->cfg.max_ctx * (size_t)kv_head_dim;
        size_t gather_bytes = (size_t)d->cfg.heads * d->kv_gather_stride * sizeof(uint16_t);
        d->kv_gather_key = (uint16_t *)alloc64(gather_bytes);
        d->kv_gather_value = (uint16_t *)alloc64(gather_bytes);
        if (d->kv_gather_key && d->kv_gather_value) {
            d->use_paged_kv = 1;
        } else {
            free64(d->kv_gather_key); free64(d->kv_gather_value);
            d->kv_gather_key = d->kv_gather_value = NULL;
            qwn_block_table_free(&d->paged_kv, &d->paged_table);
            qwn_kv_pool_free(&d->paged_kv);
        }
    }
    if (!quantized_kv_mode && !d->use_paged_kv) {
        kv_bytes=up64(kv_elems*sizeof(uint16_t));
        d->kv_allocation=alloc64(kv_bytes*2);if(!d->kv_allocation){if(error)*error=ERR_MEMORY;goto fail;}
        d->key_cache=(uint16_t*)d->kv_allocation;
        d->value_cache=(uint16_t*)((uint8_t*)d->kv_allocation+kv_bytes);
        memset(d->kv_allocation,0,kv_bytes*2);
    }
    if (d->cfg.mtp_layers == 1 && d->cfg.mtp_layer_start >= 0 &&
        d->cfg.mtp_layer_start < d->cfg.total_layers) {
        const QwnLayerTensors *mtp = &d->layer_cache[d->cfg.mtp_layer_start];
        const int mtp_kv = mtp->k_out;
        if (mtp_kv <= 0) { if (error) *error = ERR_SHAPE; goto fail; }
        d->mtp_last_hidden = (float *)alloc64((size_t)D * sizeof(float));
        d->mtp_state_hidden = (float *)alloc64((size_t)D * sizeof(float));
        d->mtp_concat = (float *)alloc64((size_t)(2 * D) * sizeof(float));
        kv_bytes = up64((size_t)d->cfg.max_ctx * (size_t)mtp_kv * sizeof(uint16_t));
        d->mtp_kv_allocation = alloc64(kv_bytes * 2);
        if (!d->mtp_last_hidden || !d->mtp_state_hidden || !d->mtp_concat ||
            !d->mtp_kv_allocation) {
            if (error) *error = ERR_MEMORY;
            goto fail;
        }
        d->mtp_key_cache = (uint16_t *)d->mtp_kv_allocation;
        d->mtp_value_cache = (uint16_t *)((uint8_t *)d->mtp_kv_allocation + kv_bytes);
        memset(d->mtp_kv_allocation, 0, kv_bytes * 2);
    }
    d->startup_metrics.kv_cache_alloc_ms =
        (qwn_decode_wall_seconds() - kv_started) * 1000.0;
    if(load_norms(d)!=0){if(error)*error=ERR_TENSORS;goto fail;}
#ifdef COLI_CUDA
    d->cuda_device_count = 0;
    const char *gpu_list = getenv("COLI_GPUS");
    if (!gpu_list || !*gpu_list) gpu_list = getenv("COLI_GPU");
    if (!gpu_list || !*gpu_list || strcmp(gpu_list, "auto") == 0) {
        d->cuda_devices[0] = 0;
        d->cuda_device_count = 1;
    } else if (strcmp(gpu_list, "none") != 0) {
        char list_copy[256];
        strncpy(list_copy, gpu_list, sizeof(list_copy) - 1);
        list_copy[sizeof(list_copy) - 1] = '\0';
        char *part = strtok(list_copy, ",");
        while (part && d->cuda_device_count < COLI_CUDA_MAX_DEVICES) {
            char *end = NULL;
            long value = strtol(part, &end, 10);
            if (end == part || *end != '\0' || value < 0 || value > 1024) {
                d->cuda_device_count = 0;
                break;
            }
            d->cuda_devices[d->cuda_device_count++] = (int)value;
            part = strtok(NULL, ",");
        }
    }
    d->cuda_enabled = d->cuda_device_count > 0 &&
                      coli_cuda_init(d->cuda_devices, d->cuda_device_count);
    if (!d->cuda_enabled) d->cuda_device_count = 0;
#endif
    const char *seed_text = getenv("QWANTO_SEED");
    d->rng_state = d->runtime_config.seed > 0 ? (uint64_t)d->runtime_config.seed :
                   (seed_text && *seed_text ? strtoull(seed_text, NULL, 10)
                                            : 0x9e3779b97f4a7c15ULL);
    if (d->rng_state == 0) d->rng_state = 0x9e3779b97f4a7c15ULL;
    /* Cache selection is typed and comes only from RuntimeConfig.  The old
     * QWN_TURBOQUANT environment switch was intentionally removed: a cache
     * mode is not active until its representation has been allocated and a
     * real token has been appended/read. */
    if (strcmp(d->runtime_config.kv_cache_mode, "q8") == 0) {
        d->use_q8_kv = 1;
        d->q8_layers = (QwnQ8Cache *)calloc((size_t)d->cfg.layers,
                                             sizeof(QwnQ8Cache));
        if (!d->q8_layers) {
            if (error) *error = ERR_MEMORY;
            goto fail;
        }
        for (int l = 0; l < d->cfg.layers; l++) {
            int layer_kv_out = d->layer_cache[l].k_out > 0 ?
                               d->layer_cache[l].k_out : max_kv_out;
            int kv_hd = d->cfg.kv_heads ? layer_kv_out / d->cfg.kv_heads : 0;
            if (qwn_q8_cache_init(&d->q8_layers[l], d->cfg.max_ctx,
                                  d->cfg.kv_heads, kv_hd) != 0) {
                if (error) *error = ERR_MEMORY;
                goto fail;
            }
        }
    } else if (strcmp(d->runtime_config.kv_cache_mode, "turboquant-q4") == 0 ||
               strcmp(d->runtime_config.kv_cache_mode, "qwn-q4-kv") == 0) {
        d->use_turboquant = 1;
        d->turboquant_layers = (TurboQuantCache *)calloc(
            (size_t)d->cfg.layers, sizeof(TurboQuantCache));
        if (!d->turboquant_layers) {
            if (error) *error = ERR_MEMORY;
            goto fail;
        }
        for (int l = 0; l < d->cfg.layers; l++) {
            int layer_kv_out = d->layer_cache[l].k_out > 0 ?
                               d->layer_cache[l].k_out : max_kv_out;
            int kv_hd = d->cfg.kv_heads ? layer_kv_out / d->cfg.kv_heads : 0;
            if (qwn_turboquant_init(&d->turboquant_layers[l], d->cfg.max_ctx,
                                    d->cfg.kv_heads, kv_hd) != 0) {
                if (error) *error = ERR_MEMORY;
                goto fail;
            }
        }
    } else if (strcmp(d->runtime_config.kv_cache_mode, "turboquant-paper") == 0) {
        d->use_turboquant_paper = 1;
        d->turboquant_paper_layers = (QwnTurboQuantPaperCache *)calloc(
            (size_t)d->cfg.layers, sizeof(QwnTurboQuantPaperCache));
        if (!d->turboquant_paper_layers) { if (error) *error = ERR_MEMORY; goto fail; }
        for (int l = 0; l < d->cfg.layers; l++) {
            int layer_kv_out = d->layer_cache[l].k_out > 0 ? d->layer_cache[l].k_out : max_kv_out;
            int kv_hd = d->cfg.kv_heads ? layer_kv_out / d->cfg.kv_heads : 0;
            if (qwn_turboquant_paper_cache_init(&d->turboquant_paper_layers[l],
                                                d->cfg.max_ctx, d->cfg.kv_heads, kv_hd,
                                                4, d->rng_state + (uint64_t)l) != 0) {
                if (error) *error = ERR_MEMORY;
                goto fail;
            }
        }
    }
    if (d->q8_layers) {
        for (int l = 0; l < d->cfg.layers; l++)
            d->runtime_metrics.kv_cache_allocated_bytes +=
                (uint64_t)d->q8_layers[l].total_bytes;
    } else if (d->turboquant_layers) {
        for (int l = 0; l < d->cfg.layers; l++)
            d->runtime_metrics.kv_cache_allocated_bytes +=
                (uint64_t)d->turboquant_layers[l].total_bytes;
    } else if (d->turboquant_paper_layers) {
        for (int l = 0; l < d->cfg.layers; l++)
            d->runtime_metrics.kv_cache_allocated_bytes +=
                (uint64_t)d->turboquant_paper_layers[l].total_bytes;
    }
    snprintf(d->runtime_metrics.kv_cache_kernel,
             sizeof(d->runtime_metrics.kv_cache_kernel), "Unavailable");
    snprintf(d->runtime_metrics.kv_cache_algorithm,
             sizeof(d->runtime_metrics.kv_cache_algorithm),
                     d->use_turboquant_paper ? "TurboQuant-paper-QJL-reference" :
                     d->use_turboquant ? "QWN-Q4-KV-scalar" :
             d->use_q8_kv ? "Q8-symmetric" : "FP16");
    snprintf(d->runtime_metrics.kv_cache_mode_actual,
             sizeof(d->runtime_metrics.kv_cache_mode_actual), "Unavailable");
    d->runtime_metrics.cuda_device = d->runtime_config.gpu_device >= 0 ? d->runtime_config.gpu_device : 0;
    snprintf(d->runtime_metrics.backend, sizeof(d->runtime_metrics.backend),
             d->runtime_config.backend == QWN_RUNTIME_BACKEND_CUDA ? "cuda-pending" : "cpu");
    {
        int has_hypervsq2_tensor = 0;
        for (uint32_t ti = 0; ti < d->model.hdr.n_tensors; ti++) {
            const QwnTensorDesc *t = qwn_tensor_at(&d->model, ti);
            if (t && t->dtype == QWN_DT_HYPER_VSQ2) { has_hypervsq2_tensor = 1; break; }
        }
        snprintf(d->runtime_metrics.kernel, sizeof(d->runtime_metrics.kernel), "%s",
                 has_hypervsq2_tensor ? qwn_cpu_kernel_name() : qwn_q8_0_kernel_name());
    }
    {
        int cuda_required = d->runtime_config.backend == QWN_RUNTIME_BACKEND_CUDA;
        /* Non-resident routed MoE models issue hundreds of synchronous per-op
         * H2D/kernel/D2H transfers per token under ABI 1 (~14.5 tok/s on CUDA vs
         * ~63 tok/s on CPU). Unless --backend cuda is explicitly requested, auto
         * routes non-resident MoE models to CPU based on measured performance. */
        int prefer_cpu_moe = (d->runtime_config.backend == QWN_RUNTIME_BACKEND_AUTO &&
                              decoder_has_moe(d));
        if (prefer_cpu_moe) {
            snprintf(d->runtime_metrics.backend, sizeof(d->runtime_metrics.backend), "cpu");
            snprintf(d->runtime_metrics.cuda_backend_reason,
                     sizeof(d->runtime_metrics.cuda_backend_reason),
                     "auto_policy_non_resident_moe_prefers_cpu");
            snprintf(d->runtime_metrics.dispatch_reason,
                     sizeof(d->runtime_metrics.dispatch_reason),
                     "auto_policy_non_resident_moe_prefers_cpu");
        } else if (d->runtime_config.backend != QWN_RUNTIME_BACKEND_CPU &&
                   qwn_cuda_load(d, d->runtime_metrics.cuda_device, cuda_required) != 0 && cuda_required) {
            if (error) *error = "CUDA backend requested but qwn_cuda.dll/device is unavailable";
            goto fail;
        }
    }
    if (d->runtime_config.backend == QWN_RUNTIME_BACKEND_CUDA) {
        /* CUDA ABI 1 executes HyperVSQ-2, Q8_0 and Q4_0 projections. Every
         * other weight dtype (VSQ, K-quant, F16) falls through to the CPU
         * matmul, so a model mixing in one of those would accelerate part of
         * its projections and silently decode the rest on the CPU. The gate
         * therefore requires every matrix tensor to use a dtype the loaded
         * DLL can execute. A dense artifact keeps only 1-D float auxiliaries
         * plus the Gated-DeltaNet conv filter, which is read as rows through
         * qwn_row_f32 rather than as a projection, which is why both are
         * exempt. The message names the first offender by index and dtype;
         * the buffer is static so it outlives the failed open. */
        const int cache_layers = d->cfg.total_layers > 0 ? d->cfg.total_layers
                                                         : d->cfg.layers;
        uint32_t hyper_matrix = 0;
        uint32_t q8_matrix = 0;
        uint32_t q4_matrix = 0;
        uint32_t f32_matrix = 0;
        uint32_t other_matrix = 0;
        uint32_t first_index = 0;
        uint32_t first_dtype = 0;
        for (uint32_t i = 0; i < d->model.hdr.n_tensors; i++) {
            const QwnTensorDesc *t = qwn_tensor_at(&d->model, i);
            if (!t || t->n_dims < 2) continue;
            /* The Gated-DeltaNet conv filter is the only 2-D tensor the
             * decoder reads as rows (qwn_row_f32), never as a projection. */
            int is_conv_filter = 0;
            for (int l = 0; d->layer_cache && l < cache_layers && !is_conv_filter; l++)
                is_conv_filter = d->layer_cache[l].ssm_conv1d == t;
            if (is_conv_filter) continue;
            if (t->dtype == QWN_DT_HYPER_VSQ2) {
                hyper_matrix++;
                continue;
            }
            if (t->dtype == QWN_DT_Q8_0) {
                q8_matrix++;
                continue;
            }
            if (t->dtype == QWN_DT_Q4_0) {
                q4_matrix++;
                continue;
            }
            if (t->dtype == QWN_DT_F32) {
                f32_matrix++;
                continue;
            }
            if (other_matrix == 0) {
                first_index = i;
                first_dtype = t->dtype;
            }
            other_matrix++;
        }
        (void)hyper_matrix;
        if (other_matrix > 0) {
            static char mixed_model_error[352];
            snprintf(mixed_model_error, sizeof(mixed_model_error),
                     "CUDA backend requested but %u of %u matrix tensors use a dtype "
                     "CUDA ABI 1 cannot execute (first at tensor index %u, dtype %s); "
                     "supported projection dtypes are HyperVSQ-2, Q8_0, Q4_0 and F32, so "
                     "the remaining projections would silently run on the CPU",
                     other_matrix, hyper_matrix + q8_matrix + q4_matrix + f32_matrix + other_matrix,
                     first_index, qwn_dtype_name(first_dtype));
            if (error) *error = mixed_model_error;
            goto fail;
        }
        if (q8_matrix > 0 &&
            (!(d->qwn_cuda.capabilities.capability_bits & QWN_CUDA_CAP_Q8_0_GEMV) ||
             !d->qwn_cuda.gemv_q8_0)) {
            if (error) *error = "CUDA backend requested but qwn_cuda.dll does not "
                                "provide the Q8_0 GEMV kernel";
            goto fail;
        }
        if (q4_matrix > 0 &&
            (!(d->qwn_cuda.capabilities.capability_bits & QWN_CUDA_CAP_Q4_0_GEMV) ||
             !d->qwn_cuda.gemv_q4_0)) {
            if (error) *error = "CUDA backend requested but qwn_cuda.dll does not "
                                "provide the Q4_0 GEMV kernel";
            goto fail;
        }
        if (f32_matrix > 0 &&
            (!(d->qwn_cuda.capabilities.capability_bits & QWN_CUDA_CAP_F32_GEMV) ||
             !d->qwn_cuda.gemv_f32)) {
            if (error) *error = "CUDA backend requested but qwn_cuda.dll does not "
                                "provide the F32 GEMV kernel";
            goto fail;
        }
    }
    if (d->use_q8_kv && d->qwn_cuda.available &&
        d->qwn_cuda.kv_cache_create && d->qwn_cuda.kv_cache_destroy &&
        d->qwn_cuda.kv_cache_append && d->qwn_cuda.kv_cache_attention &&
        d->qwn_cuda.kv_cache_reset) {
        int cuda_kv_ok = 1;
        for (int l = 0; l < d->cfg.layers; l++) {
            int layer_kv_out = d->layer_cache[l].k_out > 0 ?
                               d->layer_cache[l].k_out : max_kv_out;
            if (layer_kv_out <= 0 || d->cfg.kv_heads <= 0 ||
                layer_kv_out % d->cfg.kv_heads != 0) {
                cuda_kv_ok = 0;
                break;
            }
            QwnCudaKvCacheOptions options;
            memset(&options, 0, sizeof(options));
            qwn_cuda_abi_header_init(&options.header, (uint32_t)sizeof(options));
            options.max_tokens = (uint32_t)d->cfg.max_ctx;
            options.kv_heads = (uint32_t)d->cfg.kv_heads;
            options.head_dim = (uint32_t)(layer_kv_out / d->cfg.kv_heads);
            QwnCudaKvCacheHandle cache;
            memset(&cache, 0, sizeof(cache));
            qwn_cuda_abi_header_init(&cache.header, (uint32_t)sizeof(cache));
            if (d->qwn_cuda.kv_cache_count >= QWN_CUDA_MAX_RESIDENT_KV_CACHES ||
                d->qwn_cuda.kv_cache_create(&d->qwn_cuda.context, &options, &cache) !=
                    QWN_CUDA_STATUS_OK) {
                cuda_kv_ok = 0;
                break;
            }
            d->qwn_cuda.kv_caches[d->qwn_cuda.kv_cache_count++] = cache;
        }
        if (cuda_kv_ok && d->qwn_cuda.kv_cache_count == (uint32_t)d->cfg.layers) {
            d->use_cuda_q8_kv = 1;
            snprintf(d->runtime_metrics.kv_cache_algorithm,
                     sizeof(d->runtime_metrics.kv_cache_algorithm), "Q8-CUDA");
        } else {
            for (uint32_t i = 0; i < d->qwn_cuda.kv_cache_count; i++)
                d->qwn_cuda.kv_cache_destroy(&d->qwn_cuda.context,
                                              &d->qwn_cuda.kv_caches[i]);
            d->qwn_cuda.kv_cache_count = 0;
            if (d->runtime_config.backend == QWN_RUNTIME_BACKEND_CUDA) {
                if (error) *error = "CUDA Q8 KV-cache allocation failed";
                goto fail;
            }
            snprintf(d->runtime_metrics.cuda_backend_reason,
                     sizeof(d->runtime_metrics.cuda_backend_reason),
                     "cuda_q8_kv_allocation_failed_auto_cpu_kv");
        }
    } else if (d->use_q8_kv && d->runtime_config.backend == QWN_RUNTIME_BACKEND_CUDA) {
        if (error) *error = "CUDA Q8 KV-cache functions are unavailable";
        goto fail;
    }
    if (d->embed_weight) {
        const uint8_t *first = (const uint8_t *)qwn_data(&d->model, d->embed_weight);
        if (first) {
            volatile uint8_t first_tensor_byte = first[0];
            (void)first_tensor_byte;
            d->startup_metrics.first_tensor_touch_ms =
                (qwn_decode_wall_seconds() - startup_started) * 1000.0;
        }
    }
    {
        double preload_started = qwn_decode_wall_seconds();
        init_residency(d);
        d->startup_metrics.advisory_preload_ms =
            (qwn_decode_wall_seconds() - preload_started) * 1000.0;
    }
    /* Precompute RoPE table once at load time */
    rope_cache_ensure(d, d->cfg.max_ctx, d->cfg.rope_dim / 2, d->cfg.rope_theta);
    init_cuda_resident(d);
    d->startup_metrics.model_load_ms =
        (qwn_decode_wall_seconds() - startup_started) * 1000.0;
    qwn_decoder_refresh_runtime_metrics(d);
    return 0;
fail:qwn_decoder_close(d);return -1;
}

const QwnRuntimeMetrics *qwn_decoder_metrics(const QwnDecoder *d) {
    return d ? &d->runtime_metrics : NULL;
}

void qwn_decoder_refresh_runtime_metrics(QwnDecoder *d) {
    if (!d) return;
    d->runtime_metrics.requested_cpu_threads = d->runtime_config.cpu_threads;
    d->runtime_metrics.hypervsq2_matmul_count = d->scratch.hypervsq2_matmul_calls;
    d->runtime_metrics.hypervsq2_worker_participations =
        d->scratch.hypervsq2_worker_participations;
    d->runtime_metrics.hypervsq2_last_active_threads =
        d->scratch.hypervsq2_last_active_threads;
    d->runtime_metrics.hypervsq2_max_active_threads =
        d->scratch.hypervsq2_max_active_threads;
    d->runtime_metrics.hypervsq2_logical_weight_bytes =
        d->scratch.hypervsq2_logical_weight_bytes;
    d->runtime_metrics.hypervsq2_logical_flops =
        d->scratch.hypervsq2_logical_flops;
    d->runtime_metrics.hypervsq2_delayed_reduction_invocation_count =
        d->scratch.hypervsq2_delayed_reduction_invocation_count;
    d->runtime_metrics.logical_tensor_visits = d->scratch.logical_tensor_visits;
    d->runtime_metrics.logical_repeated_tensor_accesses =
        d->scratch.logical_repeated_tensor_accesses;
    d->runtime_metrics.logical_tensors_skipped = d->scratch.logical_tensors_skipped;
    d->runtime_metrics.logical_embedding_bytes = d->scratch.logical_embedding_bytes;
    d->runtime_metrics.logical_attention_bytes = d->scratch.logical_attention_bytes;
    d->runtime_metrics.logical_ffn_bytes = d->scratch.logical_ffn_bytes;
    d->runtime_metrics.logical_lm_head_bytes = d->scratch.logical_lm_head_bytes;
    d->runtime_metrics.logical_other_weight_bytes = d->scratch.logical_other_weight_bytes;
    d->runtime_metrics.logical_kv_bytes = d->scratch.logical_kv_bytes;
    d->runtime_metrics.logical_activation_bytes = d->scratch.logical_activation_bytes;
    d->runtime_metrics.logical_temporary_bytes = d->scratch.logical_temporary_bytes;
    d->runtime_metrics.hypervsq2_kernel_ms =
        d->scratch.hypervsq2_kernel_ms;
    d->runtime_metrics.hypervsq2_reductions_per_row =
        d->scratch.hypervsq2_reductions_per_row;
    snprintf(d->runtime_metrics.hypervsq2_reduction_mode,
             sizeof(d->runtime_metrics.hypervsq2_reduction_mode), "%s",
             d->scratch.hypervsq2_reduction_mode[0] ?
             d->scratch.hypervsq2_reduction_mode : "Unavailable");
    snprintf(d->runtime_metrics.dispatch_reason,
             sizeof(d->runtime_metrics.dispatch_reason), "%s",
             d->scratch.hypervsq2_dispatch_reason[0]
                 ? d->scratch.hypervsq2_dispatch_reason
                 : (d->runtime_metrics.dispatch_reason[0]
                        ? d->runtime_metrics.dispatch_reason
                        : "Unavailable"));
    if (d->scratch.hypervsq2_matmul_calls > 0) {
        d->runtime_metrics.active_cpu_threads =
            d->scratch.hypervsq2_last_active_threads;
        if (strcmp(d->runtime_metrics.backend, "cuda") != 0) {
            snprintf(d->runtime_metrics.kernel, sizeof(d->runtime_metrics.kernel),
                     "%s", d->scratch.hypervsq2_kernel);
        }
    } else {
        d->runtime_metrics.active_cpu_threads = 0;
    }
}

const QwnGenerationMetrics *qwn_decoder_generation_metrics(const QwnDecoder *d) {
    return d ? &d->generation_metrics : NULL;
}

const QwnStartupMetrics *qwn_decoder_startup_metrics(const QwnDecoder *d) {
    return d ? &d->startup_metrics : NULL;
}

void qwn_decoder_reset(QwnDecoder *d){
    if (!d) return;
    if (d->qwn_cuda.resident_active && d->qwn_cuda.resident_reset) {
        d->qwn_cuda.resident_reset(&d->qwn_cuda.context, &d->qwn_cuda.resident);
    }
    if (d->use_cuda_q8_kv && d->qwn_cuda.kv_cache_reset) {
        for (uint32_t i = 0; i < d->qwn_cuda.kv_cache_count; i++)
            d->qwn_cuda.kv_cache_reset(&d->qwn_cuda.context,
                                       &d->qwn_cuda.kv_caches[i]);
    }
    d->position = 0;
    d->prefix_complete_len = 0;
    d->mtp_position = 0;
    d->mtp_chain_active = 0;
    if (d->mtp_last_hidden) memset(d->mtp_last_hidden, 0, (size_t)d->cfg.hidden * sizeof(float));
    if (d->mtp_state_hidden) memset(d->mtp_state_hidden, 0, (size_t)d->cfg.hidden * sizeof(float));
    if (d->mtp_kv_allocation && d->cfg.mtp_layers == 1) {
        const QwnLayerTensors *mtp = &d->layer_cache[d->cfg.mtp_layer_start];
        size_t bytes = up64((size_t)d->cfg.max_ctx * (size_t)mtp->k_out * sizeof(uint16_t)) * 2;
        memset(d->mtp_kv_allocation, 0, bytes);
    }
    memset(&d->generation_metrics, 0, sizeof(d->generation_metrics));
    d->runtime_metrics.final_lm_head_calls = 0;
    d->runtime_metrics.intermediate_lm_head_calls = 0;
    d->runtime_metrics.final_lm_head_ms = 0.0;
    d->runtime_metrics.intermediate_lm_head_ms = 0.0;
    d->runtime_metrics.early_exit_decisions = 0;
    d->runtime_metrics.layers_skipped = 0;
    d->runtime_metrics.tokens_saved = 0;
    d->runtime_metrics.swiglu_calls = 0;
    d->runtime_metrics.swiglu_elements = 0;
    d->runtime_metrics.swiglu_ms = 0.0;
    if (d->ssm_states) {
        memset(d->ssm_states, 0, (size_t)d->cfg.layers *
               d->ssm_state_layer_stride * sizeof(float));
    }
    if (d->ssm_conv_states) {
        memset(d->ssm_conv_states, 0, (size_t)d->cfg.layers *
               d->ssm_conv_layer_stride * sizeof(float));
    }
    if (d->use_paged_kv) {
        qwn_block_table_free(&d->paged_kv, &d->paged_table);
        qwn_block_table_init(&d->paged_table, 0,
                             (d->cfg.max_ctx + QWN_PAGE_BLOCK_SIZE - 1) /
                             QWN_PAGE_BLOCK_SIZE);
    }
    if (d->use_turboquant && d->turboquant_layers) {
        for (int l = 0; l < d->cfg.layers; l++) {
            d->turboquant_layers[l].n_tokens = 0;
        }
    }
    if (d->use_turboquant_paper && d->turboquant_paper_layers) {
        for (int l = 0; l < d->cfg.layers; l++) qwn_turboquant_paper_cache_reset(&d->turboquant_paper_layers[l]);
    }
    if (d->use_q8_kv && d->q8_layers) {
        for (int l = 0; l < d->cfg.layers; l++) qwn_q8_cache_reset(&d->q8_layers[l]);
    }
}

static void decoder_record_tokens(QwnDecoder *d, int start_pos, const int *tokens, int count) {
    if (!d || !tokens || count <= 0 || start_pos < 0) return;
    int needed = start_pos + count;
    if (!d->token_history || needed > d->token_history_cap) {
        int new_cap = d->cfg.max_ctx > needed ? d->cfg.max_ctx : needed;
        int *buf = (int *)realloc(d->token_history, (size_t)new_cap * sizeof(int));
        if (!buf) return;
        d->token_history = buf;
        d->token_history_cap = new_cap;
    }
    memcpy(d->token_history + start_pos, tokens, (size_t)count * sizeof(int));
}

typedef struct {
#ifdef _WIN32
    CRITICAL_SECTION mu;
    CONDITION_VARIABLE cv;
    HANDLE thread;
#else
    pthread_mutex_t mu;
    pthread_cond_t cv;
    pthread_t thread;
#endif
    const QwnModel *model;
    const QwnTensorDesc *tensors[8];
    uint32_t count;
    int pending;
    int busy;
    int stop;
    int active;
} QwnPrefetchWorker;

#ifdef _WIN32
static DWORD WINAPI qwn_prefetch_worker_main(LPVOID arg) {
    QwnPrefetchWorker *w = (QwnPrefetchWorker *)arg;
    for (;;) {
        const QwnModel *m = NULL;
        const QwnTensorDesc *ts[8] = {0};
        uint32_t cnt = 0;
        EnterCriticalSection(&w->mu);
        while (!w->pending && !w->stop) {
            SleepConditionVariableCS(&w->cv, &w->mu, INFINITE);
        }
        if (w->stop) {
            LeaveCriticalSection(&w->mu);
            break;
        }
        m = w->model;
        cnt = w->count;
        for (uint32_t i = 0; i < cnt && i < 8; i++) ts[i] = w->tensors[i];
        w->pending = 0;
        w->busy = 1;
        LeaveCriticalSection(&w->mu);
        if (m && cnt > 0) qwn_prefetch_batch(m, ts, cnt);
        EnterCriticalSection(&w->mu);
        w->busy = 0;
        LeaveCriticalSection(&w->mu);
    }
    return 0;
}
#else
static void *qwn_prefetch_worker_main(void *arg) {
    QwnPrefetchWorker *w = (QwnPrefetchWorker *)arg;
    for (;;) {
        const QwnModel *m = NULL;
        const QwnTensorDesc *ts[8] = {0};
        uint32_t cnt = 0;
        pthread_mutex_lock(&w->mu);
        while (!w->pending && !w->stop) {
            pthread_cond_wait(&w->cv, &w->mu);
        }
        if (w->stop) {
            pthread_mutex_unlock(&w->mu);
            break;
        }
        m = w->model;
        cnt = w->count;
        for (uint32_t i = 0; i < cnt && i < 8; i++) ts[i] = w->tensors[i];
        w->pending = 0;
        w->busy = 1;
        pthread_mutex_unlock(&w->mu);
        if (m && cnt > 0) qwn_prefetch_batch(m, ts, cnt);
        pthread_mutex_lock(&w->mu);
        w->busy = 0;
        pthread_mutex_unlock(&w->mu);
    }
    return NULL;
}
#endif

static void qwn_prefetch_worker_destroy(QwnDecoder *d) {
    if (!d || !d->prefetch_worker) return;
    QwnPrefetchWorker *w = (QwnPrefetchWorker *)d->prefetch_worker;
    d->prefetch_worker = NULL;
#ifdef _WIN32
    EnterCriticalSection(&w->mu);
    w->stop = 1;
    WakeConditionVariable(&w->cv);
    LeaveCriticalSection(&w->mu);
    if (w->active && w->thread) {
        WaitForSingleObject(w->thread, INFINITE);
        CloseHandle(w->thread);
    }
    DeleteCriticalSection(&w->mu);
#else
    pthread_mutex_lock(&w->mu);
    w->stop = 1;
    pthread_cond_signal(&w->cv);
    pthread_mutex_unlock(&w->mu);
    if (w->active) pthread_join(w->thread, NULL);
    pthread_cond_destroy(&w->cv);
    pthread_mutex_destroy(&w->mu);
#endif
    free(w);
}

static void qwn_prefetch_worker_submit(QwnDecoder *d, const QwnTensorDesc **tensors, uint32_t count) {
    if (!d || !tensors || count == 0) return;
    if (count > 8) count = 8;
    if (!d->prefetch_worker) {
        QwnPrefetchWorker *w = (QwnPrefetchWorker *)calloc(1, sizeof(QwnPrefetchWorker));
        if (!w) {
            qwn_prefetch_batch(&d->model, tensors, count);
            return;
        }
        w->model = &d->model;
#ifdef _WIN32
        InitializeCriticalSection(&w->mu);
        InitializeConditionVariable(&w->cv);
        w->thread = CreateThread(NULL, 0, qwn_prefetch_worker_main, w, 0, NULL);
        if (!w->thread) {
            DeleteCriticalSection(&w->mu);
            free(w);
            qwn_prefetch_batch(&d->model, tensors, count);
            return;
        }
        w->active = 1;
#else
        pthread_mutex_init(&w->mu, NULL);
        pthread_cond_init(&w->cv, NULL);
        if (pthread_create(&w->thread, NULL, qwn_prefetch_worker_main, w) != 0) {
            pthread_cond_destroy(&w->cv);
            pthread_mutex_destroy(&w->mu);
            free(w);
            qwn_prefetch_batch(&d->model, tensors, count);
            return;
        }
        w->active = 1;
#endif
        d->prefetch_worker = w;
    }
    QwnPrefetchWorker *w = (QwnPrefetchWorker *)d->prefetch_worker;
#ifdef _WIN32
    EnterCriticalSection(&w->mu);
    if (!w->busy) {
        for (uint32_t i = 0; i < count; i++) w->tensors[i] = tensors[i];
        w->count = count;
        w->pending = 1;
        WakeConditionVariable(&w->cv);
    }
    LeaveCriticalSection(&w->mu);
#else
    pthread_mutex_lock(&w->mu);
    if (!w->busy) {
        for (uint32_t i = 0; i < count; i++) w->tensors[i] = tensors[i];
        w->count = count;
        w->pending = 1;
        pthread_cond_signal(&w->cv);
    }
    pthread_mutex_unlock(&w->mu);
#endif
}

void qwn_decoder_close(QwnDecoder *d){
    if(!d)return;qwn_prefetch_worker_destroy(d);qwn_scratch_destroy(&d->scratch);free64(d->arena);
    if (d->layer_cache) {
        const int cache_layers = d->cfg.total_layers > d->cfg.layers ?
                                 d->cfg.total_layers : d->cfg.layers;
        for (int l = 0; l < cache_layers; l++) {
            QwnLayerTensors *lt = &d->layer_cache[l];
            free64(lt->input_norm_f32); free64(lt->post_norm_f32);
            free64(lt->q_norm_f32); free64(lt->k_norm_f32);
            free64(lt->q_bias_f32); free64(lt->k_bias_f32);
            free64(lt->v_bias_f32); free64(lt->o_bias_f32);
            free64(lt->ssm_a_f32); free64(lt->ssm_dt_f32);
            free64(lt->ssm_norm_f32); free64(lt->ssm_conv_f32);
        }
    }
    free64(d->final_norm_f32);
    free(d->layer_cache);
#ifdef COLI_CUDA
    for(int i=0;i<d->cuda_weight_count;i++)if(d->cuda_weights[i].tensor)coli_cuda_tensor_free(d->cuda_weights[i].tensor);
    if(d->cuda_enabled)coli_cuda_shutdown();
#endif
    qwn_cuda_unload(d);
    free(d->residency_items);
    free(d->rope_cos_cache);
    free(d->rope_sin_cache);
    free(d->token_history);
    d->token_history = NULL;
    d->token_history_cap = 0;
    free64(d->kv_gather_key);
    free64(d->kv_gather_value);
    qwn_block_table_free(&d->paged_kv, &d->paged_table);
    qwn_kv_pool_free(&d->paged_kv);
    if (d->turboquant_layers) {
        for (int l = 0; l < d->cfg.layers; l++) {
            qwn_turboquant_free(&d->turboquant_layers[l]);
        }
        free(d->turboquant_layers);
        d->turboquant_layers = NULL;
    }
    if (d->turboquant_paper_layers) {
        for (int l = 0; l < d->cfg.layers; l++) qwn_turboquant_paper_cache_free(&d->turboquant_paper_layers[l]);
        free(d->turboquant_paper_layers);
        d->turboquant_paper_layers = NULL;
    }
    if (d->q8_layers) {
        for (int l = 0; l < d->cfg.layers; l++) qwn_q8_cache_free(&d->q8_layers[l]);
        free(d->q8_layers);
        d->q8_layers = NULL;
    }
    free64(d->ssm_states);
    free64(d->ssm_conv_states);
    free64(d->mtp_last_hidden);
    free64(d->mtp_state_hidden);
    free64(d->mtp_concat);
    free64(d->mtp_kv_allocation);
    free64(d->pf_x); free64(d->pf_xb); free64(d->pf_proj); free64(d->pf_proj2);
    free64(d->pf_ctx); free64(d->pf_swiglu);     free64(d->pf_k); free64(d->pf_v);
    free64(d->pf_moe_slots);
    free64(d->pf_norm); free64(d->pf_conv); free64(d->pf_logits);
    free64(d->kv_allocation);qwn_close(&d->model);memset(d,0,sizeof(*d));
}

/* AVX2 vectorized residual addition */
#if QWN_DECODE_AVX512_COMPILED
__attribute__((target("avx512f")))
static void vec_add_avx512(float *dst, const float *src, int n) {
    int i = 0;
    for (; i <= n - 16; i += 16) {
        __m512 a = _mm512_loadu_ps(dst + i);
        __m512 b = _mm512_loadu_ps(src + i);
        _mm512_storeu_ps(dst + i, _mm512_add_ps(a, b));
    }
    for (; i < n; i++) dst[i] += src[i];
}
#endif

static void vec_add(float *dst, const float *src, int n) {
#if QWN_DECODE_AVX512_COMPILED
    if (n >= 16 && qwn_decode_use_avx512()) {
        vec_add_avx512(dst, src, n);
        return;
    }
#endif
#if defined(__AVX2__)
    int i = 0;
    for (; i <= n - 8; i += 8) {
        __m256 a = _mm256_loadu_ps(dst + i);
        __m256 b = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_add_ps(a, b));
    }
    for (; i < n; i++) dst[i] += src[i];
#else
    for (int i = 0; i < n; i++) dst[i] += src[i];
#endif
}

/* Developer-only layer dump used to diff the native graph against a
 * reference implementation.  Disabled unless QWN_DUMP_DIR is set. */
static void qwn_debug_dump(const QwnDecoder *d, const char *kind, int layer,
                           int pos, const float *v, int n) {
    const char *dir = getenv("QWN_DUMP_DIR");
    if (!dir || !*dir || !v || n <= 0) return;
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s_%02d_p%04d.f32", dir, kind, layer, pos);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(v, sizeof(float), (size_t)n, f);
    fclose(f);
}

int qwn_decoder_forward_thinking(QwnDecoder *d,int token,const float **out_logits,QwnThinkingConfig *config){
    if (config && config->level == QWN_THINK_LOW) {
        fprintf(stderr, "thinking_level=low is disabled: partial-layer truncation is unsupported\n");
        return -1;
    }
    QwnConfig *c=&d->cfg;
    int D=c->hidden;
    int H=c->heads;
    int HK=c->kv_heads;
    int HD=c->head_dim;
    int pos=d->position;
    if(token<0||token>=c->vocab||pos>=c->max_ctx){
        fprintf(stderr, "forward err bounds: token=%d vocab=%d pos=%d max_ctx=%d\n", token, c->vocab, pos, c->max_ctx);
        return -1;
    }
    decoder_record_tokens(d, pos, &token, 1);
    if (d->qwn_cuda.resident_active && d->qwn_cuda.resident_forward) {
        uint32_t max_layers = (uint32_t)c->layers;
        int32_t cp1 = -1, cp2 = -1;
        float threshold = 1.0f, think_temp = 1.0f;
        if (config) {
            if (config->level == QWN_THINK_MEDIUM && c->layers >= 4) {
                cp1 = c->layers / 2;
                cp2 = (c->layers * 3) / 4;
                threshold = (float)config->early_exit_threshold / 100.0f;
                think_temp = config->temp_threshold > 0.0f ? config->temp_threshold : 1.0f;
            }
        }
        int32_t exit_layer = (int32_t)(max_layers - 1u);
        float last_conf = 0.0f;
        QwnCudaTelemetry telemetry;
        memset(&telemetry, 0, sizeof(telemetry));
        qwn_cuda_abi_header_init(&telemetry.header, (uint32_t)sizeof(telemetry));
        if (d->qwn_cuda.resident_forward(
                &d->qwn_cuda.context, &d->qwn_cuda.resident, (int32_t)token,
                max_layers, cp1, cp2, threshold, think_temp, d->logits,
                &exit_layer, config ? &last_conf : NULL, &telemetry) != QWN_CUDA_STATUS_OK) {
            return -1;
        }
        qwn_cuda_sync_telemetry(d, &telemetry);
        d->runtime_metrics.final_lm_head_calls++;
        if (config) {
            config->last_exit_layer = exit_layer;
            config->last_confidence = last_conf;
            if (config->confidence_buffer && exit_layer >= 0 && exit_layer < c->layers)
                config->confidence_buffer[exit_layer] = last_conf;
            if (exit_layer + 1 < c->layers)
                d->runtime_metrics.layers_skipped += (uint64_t)(c->layers - (exit_layer + 1));
        }
        d->position++;
        if ((!config || exit_layer + 1 >= c->layers) && d->prefix_complete_len == pos)
            d->prefix_complete_len = pos + 1;
        if (out_logits) *out_logits = d->logits;
        if (d->startup_metrics.first_real_forward_ms <= 0.0 &&
            d->startup_started_seconds > 0.0)
            d->startup_metrics.first_real_forward_ms =
                (qwn_decode_wall_seconds() - d->startup_started_seconds) * 1000.0;
        return 0;
    }
    /* Logical execution accounting: these are descriptor/buffer accesses
     * requested by the decoder, not DRAM traffic.  Keep the categories
     * explicit so roofline evidence cannot silently turn them into hardware
     * counter claims. */
    d->scratch.logical_activation_bytes += (uint64_t)(
        (3 * D + 3 * c->intermediate + 2 * (H * HD) + 2 * (HK * HD) +
         H * c->max_ctx + c->vocab) * sizeof(float));
    d->scratch.logical_temporary_bytes += (uint64_t)(
        d->scratch.padded_k * sizeof(int8_t) +
        d->scratch.activation_sum_blocks * sizeof(int32_t));
    if (d->embed_weight) {
        uint64_t row_bytes = d->embed_weight->numel > 0 ?
            (d->embed_weight->byte_size * (uint64_t)D) / d->embed_weight->numel : 0;
        qwn_scratch_record_tensor_access(&d->scratch, QWN_LOGICAL_EMBEDDING,
                                         row_bytes, pos > 0);
    }
    if(qwn_row_f32(&d->model,d->embed_weight,token,d->x,D)!=0){
        fprintf(stderr, "forward err embed: token=%d D=%d embed_dtype=%d numel=%llu byte_size=%llu\n",
                token, D, d->embed_weight ? (int)d->embed_weight->dtype : -1,
                (unsigned long long)(d->embed_weight?d->embed_weight->numel:0),
                (unsigned long long)(d->embed_weight?d->embed_weight->byte_size:0));
        return -1;
    }
    qwn_debug_dump(d, "embed", 0, pos, d->x, D);
    if (d->use_paged_kv && qwn_block_table_append_token(&d->paged_kv,
                                                         &d->paged_table) != 0) {
        fprintf(stderr, "forward err: paged KV pool exhausted at position %d\n", pos);
        return -1;
    }
    for(int l=0;l<c->layers;l++){
        const QwnLayerTensors *lt = &d->layer_cache[l];
        if (!lt->q_proj) d->scratch.logical_tensors_skipped++;
        if (!lt->k_proj) d->scratch.logical_tensors_skipped++;
        if (!lt->v_proj) d->scratch.logical_tensors_skipped++;
        if (!lt->o_proj) d->scratch.logical_tensors_skipped++;
        if (!lt->gate_proj) d->scratch.logical_tensors_skipped++;
        if (!lt->up_proj) d->scratch.logical_tensors_skipped++;
        if (!lt->down_proj) d->scratch.logical_tensors_skipped++;
        /* Per-layer output dims: each layer can have its own head_dim
         * (Qwen3.5 hybrid, MLA, dense models with non-uniform GQA). */
        int Q  = lt->q_out  ? lt->q_out  : (H  ? H  * HD : 0);
        int KV = lt->k_out ? lt->k_out : (HK ? HK * HD : 0);
        int I  = lt->ffn_out ? lt->ffn_out : c->intermediate;
        int O_IN = (lt->o_proj && lt->o_proj->n_dims == 2) ? (int)lt->o_proj->shape[0] : (H ? H * HD : Q);
        int hd_this = (Q && H) ? Q / H : HD;
        /* Overlap NVMe layer-ahead prefetch with layer compute via background worker
         * whenever weights spill past host RAM; keep cold pos==0 warm-up synchronous. */
        if(!d->runtime_config.no_prefetch &&
           l + 1 < c->layers && (pos == 0 || d->residency.nvme_bytes > 0)) {
            const QwnLayerTensors *next = &d->layer_cache[l+1];
            const QwnTensorDesc *batch_tensors[7] = {
                next->is_ssm ? next->ssm_qkv : next->q_proj,
                next->is_ssm ? next->ssm_gate : next->k_proj,
                next->v_proj,
                next->is_ssm ? next->ssm_out : next->o_proj,
                next->gate_proj, next->up_proj, next->down_proj
            };
            if (d->residency.nvme_bytes > 0)
                qwn_prefetch_worker_submit(d, batch_tensors, 7);
            else
                qwn_prefetch_batch(&d->model, batch_tensors, 7);
        }
        /* Pre-attention norm: prefer cached per-layer input_layernorm.weight */
        if (lt->input_norm_f32) {
            rmsnorm(d->xb, d->x, lt->input_norm_f32, D, c->rms_eps);
        } else if (lt->input_norm && vector_f32(&d->model, lt->input_norm, d->scratch.row_f32, D) == 0) {
            rmsnorm(d->xb, d->x, d->scratch.row_f32, D, c->rms_eps);
        } else {
            rmsnorm(d->xb,d->x,d->norm_weights+(size_t)(2*l)*D,D,c->rms_eps);
        }
        if (lt->is_ssm) {
            if (forward_deltanet(d, lt) != 0) {
                fprintf(stderr, "layer %d DeltaNet execution failed\n", l);
                return -1;
            }
        } else if (lt->q_proj && lt->k_proj && lt->v_proj && Q && KV) {
            int q_projection_width = lt->q_proj_out ? lt->q_proj_out : Q;
            const QwnTensorDesc *qkv_ws[3] = { lt->q_proj, lt->k_proj, lt->v_proj };
            const int qkv_ns[3] = { q_projection_width, KV, KV };
            float *qkv_ys[3] = { d->hidden, d->k, d->v };
            if (matmul_group(d, 3, qkv_ws, d->xb, 1, D, qkv_ns, qkv_ys) != 0) {
                fprintf(stderr, "layer %d attn matmul failed\n", l);
                return -1;
            }
            add_bias_cached(d, lt->q_bias_f32, lt->q_bias, d->hidden, q_projection_width);
            if (lt->q_gate_out == Q) {
                /* Qwen3.5 packs [query(head_width), gate(head_width)] per
                 * head, not two global halves.  Splitting at Q mixes the
                 * query lanes of one head with the gate lanes of another. */
                for (int h = 0; h < H; h++) {
                    memcpy(d->q + (size_t)h * hd_this,
                           d->hidden + (size_t)(2 * h) * hd_this,
                           (size_t)hd_this * sizeof(float));
                    memcpy(d->gate + (size_t)h * hd_this,
                           d->hidden + (size_t)(2 * h + 1) * hd_this,
                           (size_t)hd_this * sizeof(float));
                }
            } else {
                memcpy(d->q, d->hidden, (size_t)Q * sizeof(float));
            }
            add_bias_cached(d, lt->k_bias_f32, lt->k_bias, d->k, KV);
            add_bias_cached(d, lt->v_bias_f32, lt->v_bias, d->v, KV);
            if (lt->q_norm_f32 && hd_this)
                head_rmsnorm(d->q, H, hd_this, lt->q_norm_f32, c->rms_eps);
            else if(lt->q_norm&&hd_this&&vector_f32(&d->model,lt->q_norm,d->scratch.row_f32,hd_this)==0)
                head_rmsnorm(d->q,H,hd_this,d->scratch.row_f32,c->rms_eps);
            if (lt->k_norm_f32 && hd_this)
                head_rmsnorm(d->k, HK, hd_this, lt->k_norm_f32, c->rms_eps);
            else if(lt->k_norm&&hd_this&&vector_f32(&d->model,lt->k_norm,d->scratch.row_f32,hd_this)==0)
                head_rmsnorm(d->k,HK,hd_this,d->scratch.row_f32,c->rms_eps);
            if (getenv("QWN_DEBUG_ATTN") && l == 3) {
                double gs = 0.0;
                for (int i = 0; i < Q; i++)
                    gs += 1.0 / (1.0 + exp(-(double)d->gate[i]));
                fprintf(stderr, "[dbg] l=3 gate_mean_sigmoid=%.4f gate0=%g gate1=%g\n",
                        gs / Q, d->gate[0], d->gate[1]);
            }
            const int rope_dim = (c->rope_dim > 0 && c->rope_dim <= hd_this)
                                 ? c->rope_dim : hd_this;
            rope(d,d->q,H,hd_this,rope_dim,pos,c->rope_theta);
            rope(d,d->k,HK,hd_this,rope_dim,pos,c->rope_theta);
            if (getenv("QWN_DEBUG_ATTN") && (l == 3 || l == 0)) {
                fprintf(stderr, "[dbg] l=%d rope_dim=%d hd=%d q0=%g q32=%g q64=%g q128=%g\n",
                        l, rope_dim, hd_this, d->q[0], d->q[32], d->q[64], d->q[128]);
            }
            if (d->use_q8_kv && d->q8_layers) {
                if (d->use_cuda_q8_kv) {
                    QwnCudaKvAppendRequest append_request;
                    QwnCudaTelemetry telemetry;
                    memset(&append_request, 0, sizeof(append_request));
                    memset(&telemetry, 0, sizeof(telemetry));
                    qwn_cuda_abi_header_init(&append_request.header,
                                             (uint32_t)sizeof(append_request));
                    qwn_cuda_abi_header_init(&append_request.cache.header,
                                             (uint32_t)sizeof(append_request.cache));
                    append_request.cache = d->qwn_cuda.kv_caches[l];
                    append_request.host_key = d->k;
                    append_request.host_value = d->v;
                    append_request.n_channels = (uint32_t)KV;
                    append_request.token = (uint32_t)pos;
                    qwn_cuda_abi_header_init(&telemetry.header,
                                             (uint32_t)sizeof(telemetry));
                    if (d->qwn_cuda.kv_cache_append(&d->qwn_cuda.context,
                                                    &append_request,
                                                    &telemetry) != QWN_CUDA_STATUS_OK) {
                        fprintf(stderr, "layer %d CUDA Q8 KV append failed\n", l);
                        return -1;
                    }
                    QwnCudaKvAttentionRequest attention_request;
                    memset(&attention_request, 0, sizeof(attention_request));
                    qwn_cuda_abi_header_init(&attention_request.header,
                                             (uint32_t)sizeof(attention_request));
                    attention_request.cache = d->qwn_cuda.kv_caches[l];
                    attention_request.host_query = d->q;
                    attention_request.host_output = d->ctx;
                    attention_request.query_heads = (uint32_t)H;
                    attention_request.kv_heads = (uint32_t)HK;
                    attention_request.head_dim = (uint32_t)hd_this;
                    attention_request.position = (uint32_t)pos;
                    attention_request.scale = 1.0f / sqrtf((float)hd_this);
                    if (d->qwn_cuda.kv_cache_attention(&d->qwn_cuda.context,
                                                       &attention_request,
                                                       &telemetry) != QWN_CUDA_STATUS_OK) {
                        fprintf(stderr, "layer %d CUDA Q8 KV attention failed\n", l);
                        return -1;
                    }
                    d->runtime_metrics.kv_cache_append_count++;
                    d->runtime_metrics.kv_cache_attention_reads +=
                        (uint64_t)(pos + 1) * (uint64_t)H;
                    d->runtime_metrics.kv_cache_active = 1;
                    snprintf(d->runtime_metrics.kv_cache_mode_actual,
                             sizeof(d->runtime_metrics.kv_cache_mode_actual), "q8");
                    d->runtime_metrics.kv_cache_allocated_bytes =
                        telemetry.kv_cache_resident_bytes;
                    d->runtime_metrics.kv_cache_kernel_count =
                        telemetry.kv_cache_kernel_count;
                    d->runtime_metrics.kv_cache_upload_bytes =
                        telemetry.kv_cache_upload_bytes;
                    d->runtime_metrics.kv_cache_kernel_ms =
                        telemetry.kv_cache_kernel_ms;
                    d->runtime_metrics.kv_cache_transfer_ms =
                        telemetry.kv_cache_transfer_ms;
                    snprintf(d->runtime_metrics.kv_cache_kernel,
                             sizeof(d->runtime_metrics.kv_cache_kernel), "%s",
                             telemetry.kv_cache_kernel_type);
                    d->scratch.logical_kv_bytes +=
                        (uint64_t)d->q8_layers[l].total_bytes /
                        (uint64_t)(d->q8_layers[l].max_tokens > 0 ?
                                   d->q8_layers[l].max_tokens : 1);
                    apply_attention_gate(d, lt, d->ctx, Q, hd_this);
                    if (lt->o_proj && matmul(d, lt->o_proj, d->ctx, O_IN, D, d->xb) == 0) {
                        add_bias(d, lt->o_bias, d->xb, D);
                        vec_add(d->x, d->xb, D);
                    }
                } else {
                const double kv_start = qwn_decode_wall_seconds();
                if (qwn_q8_cache_append(&d->q8_layers[l], d->k, d->v, KV) != 0)
                    return -1;
                d->runtime_metrics.kv_cache_append_count++;
                d->runtime_metrics.kv_cache_active = 1;
                snprintf(d->runtime_metrics.kv_cache_mode_actual,
                         sizeof(d->runtime_metrics.kv_cache_mode_actual), "q8");
                snprintf(d->runtime_metrics.kv_cache_kernel,
                         sizeof(d->runtime_metrics.kv_cache_kernel),
                         "q8-scalar");
                d->scratch.logical_kv_bytes +=
                    (uint64_t)d->q8_layers[l].total_bytes /
                    (uint64_t)(d->q8_layers[l].max_tokens > 0 ?
                               d->q8_layers[l].max_tokens : 1);
                memset(d->ctx, 0, (size_t)Q * sizeof(float));
                float scale = 1.0f / sqrtf((float)hd_this);
                float ratio = (HK > 0) ? ((float)H / HK) : 1.0f;
                d->runtime_metrics.kv_cache_attention_reads +=
                    (uint64_t)(pos + 1) * (uint64_t)H;
#if defined(_OPENMP)
                #pragma omp parallel for schedule(static) if(H > 1)
#endif
                for (int h = 0; h < H; h++) {
                    int kh = (int)((float)h / ratio);
                    qwn_q8_cache_attention_head(
                        d->q + h * hd_this, &d->q8_layers[l], kh, pos, scale,
                        d->att + (size_t)h * c->max_ctx,
                        d->ctx + h * hd_this);
                }
                d->runtime_metrics.kv_cache_kernel_count += (uint64_t)H + 1u;
                d->runtime_metrics.kv_cache_kernel_ms +=
                    (qwn_decode_wall_seconds() - kv_start) * 1000.0;
                apply_attention_gate(d, lt, d->ctx, Q, hd_this);
                if (lt->o_proj && matmul(d, lt->o_proj, d->ctx, O_IN, D, d->xb) == 0) {
                    add_bias(d, lt->o_bias, d->xb, D);
                    vec_add(d->x, d->xb, D);
                }
                }
            } else if (d->use_turboquant_paper && d->turboquant_paper_layers) {
                const double kv_start = qwn_decode_wall_seconds();
                QwnTurboQuantPaperCache *paper = &d->turboquant_paper_layers[l];
                if (qwn_turboquant_paper_cache_append(paper, d->k, d->v, KV) != 0) return -1;
                d->runtime_metrics.kv_cache_append_count++;
                d->runtime_metrics.kv_cache_active = 1;
                snprintf(d->runtime_metrics.kv_cache_mode_actual,
                         sizeof(d->runtime_metrics.kv_cache_mode_actual), "turboquant-paper");
                snprintf(d->runtime_metrics.kv_cache_kernel,
                         sizeof(d->runtime_metrics.kv_cache_kernel), "paper-qjl-reference");
                memset(d->ctx, 0, (size_t)Q * sizeof(float));
                float scale = 1.0f / sqrtf((float)hd_this);
                float ratio = (HK > 0) ? ((float)H / HK) : 1.0f;
                d->scratch.logical_kv_bytes += (uint64_t)paper->token_stride * 2u;
                d->runtime_metrics.kv_cache_attention_reads += (uint64_t)(pos + 1) * (uint64_t)H;
#if defined(_OPENMP)
                #pragma omp parallel for schedule(static) if(H > 1)
#endif
                for (int h = 0; h < H; h++) {
                    int kh = (int)((float)h / ratio);
                    float *scores = d->att + (size_t)h * c->max_ctx;
                    float *context = d->ctx + h * hd_this;
                    for (int t = 0; t <= pos; t++)
                        scores[t] = qwn_turboquant_paper_dot_key(paper, t, kh, d->q + h * hd_this) * scale;
                    softmax(scores, pos + 1);
                    for (int t = 0; t <= pos; t++)
                        qwn_turboquant_paper_accum_value(paper, t, kh, scores[t], context);
                }
                d->runtime_metrics.kv_cache_kernel_count += (uint64_t)H + 1u;
                d->runtime_metrics.kv_cache_kernel_ms += (qwn_decode_wall_seconds() - kv_start) * 1000.0;
                apply_attention_gate(d, lt, d->ctx, Q, hd_this);
                if (lt->o_proj && matmul(d, lt->o_proj, d->ctx, O_IN, D, d->xb) == 0) {
                    add_bias(d, lt->o_bias, d->xb, D);
                    vec_add(d->x, d->xb, D);
                }
            } else if (d->use_turboquant && d->turboquant_layers) {
                const double kv_start = qwn_decode_wall_seconds();
                qwn_turboquant_quantize_token(d->k, d->turboquant_layers[l].packed_k + (size_t)pos * d->turboquant_layers[l].token_stride_k, KV);
                qwn_turboquant_quantize_token(d->v, d->turboquant_layers[l].packed_v + (size_t)pos * d->turboquant_layers[l].token_stride_v, KV);
                d->runtime_metrics.kv_cache_append_count++;
                d->runtime_metrics.kv_cache_active = 1;
                snprintf(d->runtime_metrics.kv_cache_mode_actual,
                             sizeof(d->runtime_metrics.kv_cache_mode_actual), "qwn-q4-kv");
                snprintf(d->runtime_metrics.kv_cache_kernel,
                         sizeof(d->runtime_metrics.kv_cache_kernel),
                         "qwn-q4-scalar-or-avx");
                d->scratch.logical_kv_bytes +=
                    (uint64_t)(d->turboquant_layers[l].token_stride_k +
                               d->turboquant_layers[l].token_stride_v);
                memset(d->ctx, 0, (size_t)Q * sizeof(float));
                float scale = 1.0f / sqrtf((float)hd_this);
                float ratio = (HK > 0) ? ((float)H / HK) : 1.0f;
                d->scratch.logical_kv_bytes +=
                    (uint64_t)(pos + 1) *
                    (uint64_t)(d->turboquant_layers[l].token_stride_k +
                               d->turboquant_layers[l].token_stride_v) *
                    (uint64_t)H;
                d->runtime_metrics.kv_cache_attention_reads +=
                    (uint64_t)(pos + 1) * (uint64_t)H;
#if defined(_OPENMP)
                #pragma omp parallel for schedule(static) if(H > 1)
#endif
                for (int h = 0; h < H; h++) {
                    int kh = (int)((float)h / ratio);
                    qwn_turboquant_attention_head(
                        d->q + h * hd_this,
                        &d->turboquant_layers[l],
                        l, h, kh, pos, scale,
                        d->att + (size_t)h * c->max_ctx,
                        d->ctx + h * hd_this
                    );
                }
                d->runtime_metrics.kv_cache_kernel_count += (uint64_t)H + 1u;
                d->runtime_metrics.kv_cache_kernel_ms +=
                    (qwn_decode_wall_seconds() - kv_start) * 1000.0;
                apply_attention_gate(d, lt, d->ctx, Q, hd_this);
                if (lt->o_proj && matmul(d, lt->o_proj, d->ctx, O_IN, D, d->xb) == 0) {
                    add_bias(d, lt->o_bias, d->xb, D);
                    vec_add(d->x, d->xb, D);
                }
            } else if (d->use_paged_kv) {
                if (qwn_paged_kv_write(&d->paged_kv, &d->paged_table, l, pos,
                                       d->k, d->v) != 0) return -1;
                d->runtime_metrics.kv_cache_active = 1;
                d->runtime_metrics.kv_cache_append_count++;
                snprintf(d->runtime_metrics.kv_cache_mode_actual,
                         sizeof(d->runtime_metrics.kv_cache_mode_actual), "fp16");
                d->scratch.logical_kv_bytes +=
                    (uint64_t)2 * (uint64_t)KV * sizeof(uint16_t);
                memset(d->ctx, 0, (size_t)Q * sizeof(float));
                if (HK > 0 && (H % HK) == 0 && (H / HK) <= 16 && hd_this <= 512 &&
                    hd_this == d->paged_kv.head_dim) {
                    d->scratch.logical_kv_bytes +=
                        (uint64_t)2 * (uint64_t)(pos + 1) * (uint64_t)HK *
                        (uint64_t)hd_this * sizeof(uint16_t);
                    qwn_paged_attention_flash_all(&d->paged_kv, &d->paged_table,
                                                  l, H, HK, d->q, d->ctx,
                                                  qwn_decode_use_avx512());
                } else {
#if defined(_OPENMP)
                    #pragma omp parallel for schedule(static) if(H > 1 && ((size_t)(pos + 1) * (size_t)H) >= 256)
#endif
                    for (int h = 0; h < H; h++) {
                        int kh = (h * HK) / H;
                        d->scratch.logical_kv_bytes +=
                            (uint64_t)2 * (uint64_t)(pos + 1) * (uint64_t)hd_this * sizeof(uint16_t);
                        qwn_paged_attention_gather_head(
                            &d->paged_kv, &d->paged_table, l, h, kh,
                            d->q + h * hd_this,
                            d->kv_gather_key + (size_t)h * d->kv_gather_stride,
                            d->kv_gather_value + (size_t)h * d->kv_gather_stride,
                            d->att + (size_t)h * c->max_ctx,
                            d->ctx + h * hd_this);
                    }
                }
                apply_attention_gate(d, lt, d->ctx, Q, hd_this);
                if (lt->o_proj && matmul(d,lt->o_proj,d->ctx,O_IN,D,d->xb)==0) {
                    add_bias(d,lt->o_bias,d->xb,D);
                    vec_add(d->x, d->xb, D);
                }
            } else {
            size_t layer_base=(size_t)l*c->max_ctx*KV;
            size_t pos_base=layer_base+(size_t)pos*KV;
            d->scratch.logical_kv_bytes +=
                (uint64_t)2 * (uint64_t)KV * sizeof(uint16_t);
            /* F16C KV cache write: batch convert float32 -> float16 */
#if defined(__AVX2__) && defined(__F16C__)
            {
                int i = 0;
                for (; i <= KV - 8; i += 8) {
                    __m256 fk = _mm256_loadu_ps(d->k + i);
                    __m256 fv = _mm256_loadu_ps(d->v + i);
                    __m128i hk = _mm256_cvtps_ph(fk, _MM_FROUND_TO_NEAREST_INT);
                    __m128i hv = _mm256_cvtps_ph(fv, _MM_FROUND_TO_NEAREST_INT);
                    _mm_storeu_si128((__m128i *)(d->key_cache + pos_base + i), hk);
                    _mm_storeu_si128((__m128i *)(d->value_cache + pos_base + i), hv);
                }
                for (; i < KV; i++) {
                    d->key_cache[pos_base+i]=float_to_half(d->k[i]);
                    d->value_cache[pos_base+i]=float_to_half(d->v[i]);
                }
            }
#else
            for(int i=0;i<KV;i++){d->key_cache[pos_base+i]=float_to_half(d->k[i]);
                                  d->value_cache[pos_base+i]=float_to_half(d->v[i]);}
#endif
            d->runtime_metrics.kv_cache_active = 1;
            d->runtime_metrics.kv_cache_append_count++;
            snprintf(d->runtime_metrics.kv_cache_mode_actual,
                     sizeof(d->runtime_metrics.kv_cache_mode_actual), "fp16");
            memset(d->ctx,0,(size_t)Q*sizeof(float));
            float scale=1.0f/sqrtf((float)hd_this);
            float ratio = (HK > 0) ? ((float)H / HK) : 1.0f;
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) if(H > 1)
#endif
            for(int h=0;h<H;h++){
                int kh=(int)((float)h/ratio);
                float *att_head=d->att+(size_t)h*c->max_ctx;
                float *ctx_head=d->ctx+h*hd_this;
                d->scratch.logical_kv_bytes +=
                    (uint64_t)2 * (uint64_t)(pos + 1) * (uint64_t)hd_this * sizeof(uint16_t);
                for(int t=0;t<=pos;t++){
                    const uint16_t *kc=d->key_cache+layer_base+(size_t)t*KV+kh*hd_this;
                    float score=0.0f;
#if defined(__AVX2__) && defined(__F16C__)
                    {
                        int j = 0;
                        __m256 sum256 = _mm256_setzero_ps();
                        for (; j <= hd_this - 8; j += 8) {
                            __m256 qv = _mm256_loadu_ps(d->q + h * hd_this + j);
                            __m128i kh128 = _mm_loadu_si128((const __m128i *)(kc + j));
                            __m256 kf = _mm256_cvtph_ps(kh128);
                            sum256 = _mm256_fmadd_ps(qv, kf, sum256);
                        }
                        float tmp[8];
                        _mm256_storeu_ps(tmp, sum256);
                        for (int k = 0; k < 8; k++) score += tmp[k];
                        for (; j < hd_this; j++) score += d->q[h * hd_this + j] * half_to_float(kc[j]);
                    }
#else
                    for(int j=0;j<hd_this;j++) score+=d->q[h*hd_this+j]*half_to_float(kc[j]);
#endif
                    att_head[t]=score*scale;
                }
                softmax(att_head,pos+1);
                for(int t=0;t<=pos;t++){
                    const uint16_t *vc=d->value_cache+layer_base+(size_t)t*KV+kh*hd_this;
                    float sc=att_head[t];
#if defined(__AVX2__) && defined(__F16C__)
                    {
                        int j = 0;
                        __m256 sv = _mm256_set1_ps(sc);
                        for (; j <= hd_this - 8; j += 8) {
                            __m128i vh128 = _mm_loadu_si128((const __m128i *)(vc + j));
                            __m256 vf = _mm256_cvtph_ps(vh128);
                            __m256 ov = _mm256_loadu_ps(ctx_head + j);
                            ov = _mm256_fmadd_ps(sv, vf, ov);
                            _mm256_storeu_ps(ctx_head + j, ov);
                        }
                        for (; j < hd_this; j++) ctx_head[j] += sc * half_to_float(vc[j]);
                    }
#else
                    for(int j=0;j<hd_this;j++) ctx_head[j] += sc * half_to_float(vc[j]);
#endif
                }
            }
            apply_attention_gate(d, lt, d->ctx, Q, hd_this);
            if (getenv("QWN_DEBUG_ATTN") && l == 3) {
                fprintf(stderr, "[dbg] l=3 ctx0=%g ctx1=%g ctx256=%g\n",
                        d->ctx[0], d->ctx[1], d->ctx[256]);
            }
            if(lt->o_proj && matmul(d,lt->o_proj,d->ctx,O_IN,D,d->xb)==0) {
                add_bias_cached(d, lt->o_bias_f32, lt->o_bias, d->xb, D);
                vec_add(d->x, d->xb, D);
            }
            }
        }
        if (getenv("QWN_DEBUG_ATTN") && l == 3) {
            double cn = 0.0, xn = 0.0;
            for (int i = 0; i < Q; i++) cn += (double)d->ctx[i] * d->ctx[i];
            for (int i = 0; i < D; i++) xn += (double)d->x[i] * d->x[i];
            fprintf(stderr, "[dbg] l=3 post-attn ctx_norm=%.3f x_norm=%.3f ctx0=%g\n",
                    sqrt(cn), sqrt(xn), d->ctx[0]);
        }
        /* Pre-FFN norm: full RMS with cached per-layer gamma if available */
        if (lt->post_norm_f32) {
            rmsnorm(d->xb, d->x, lt->post_norm_f32, D, c->rms_eps);
        } else if (lt->post_norm && vector_f32(&d->model, lt->post_norm, d->scratch.row_f32, D) == 0) {
            rmsnorm(d->xb, d->x, d->scratch.row_f32, D, c->rms_eps);
        } else {
            rmsnorm(d->xb,d->x,d->norm_weights+(size_t)(2*l+1)*D,D,c->rms_eps);
        }
        if (lt->is_moe) {
            if (forward_moe(d, lt, D) != 0) return -1;
            qwn_debug_dump(d, "layer", l, pos, d->x, D);
            continue;
        }
        if(lt->gate_proj && lt->up_proj && lt->down_proj && I) {
            const QwnTensorDesc *ffn_ws[2] = { lt->gate_proj, lt->up_proj };
            const int ffn_ns[2] = { I, I };
            float *ffn_ys[2] = { d->gate, d->up };
            if(matmul_group(d, 2, ffn_ws, d->xb, 1, D, ffn_ns, ffn_ys)) return -1;
            double swiglu_started = qwn_decode_wall_seconds();
            qwn_silu_mul(d->hidden, d->gate, d->up, I);
            d->runtime_metrics.swiglu_calls++;
            d->runtime_metrics.swiglu_elements += (uint64_t)I;
            d->runtime_metrics.swiglu_ms +=
                (qwn_decode_wall_seconds() - swiglu_started) * 1000.0;
            if(matmul(d,lt->down_proj,d->hidden,I,D,d->xb))return -1;
            vec_add(d->x, d->xb, D);
        }
        qwn_debug_dump(d, "layer", l, pos, d->x, D);

        /* Configurable Thinking Dynamic Checks */
        if (config) {
            if (config->level == QWN_THINK_MEDIUM && (l == c->layers / 2 || l == (c->layers * 3) / 4) && (l + 1 < c->layers)) {
                if (d->final_norm_f32) {
                    rmsnorm(d->xb, d->x, d->final_norm_f32, D, c->rms_eps);
                } else if (d->final_norm_weight && vector_f32(&d->model, d->final_norm_weight, d->scratch.row_f32, D) == 0) {
                    rmsnorm(d->xb, d->x, d->scratch.row_f32, D, c->rms_eps);
                } else {
                    rmsnorm(d->xb, d->x, d->norm_weights + (size_t)(2 * c->layers) * D, D, c->rms_eps);
                }
                double intermediate_lm_head_started = qwn_decode_wall_seconds();
                int intermediate_lm_head_rc = matmul(d, d->lm_head_weight, d->xb,
                                                      D, c->vocab, d->logits);
                d->runtime_metrics.intermediate_lm_head_calls++;
                d->runtime_metrics.intermediate_lm_head_ms +=
                    (qwn_decode_wall_seconds() - intermediate_lm_head_started) * 1000.0;
                d->runtime_metrics.early_exit_decisions++;
                if (intermediate_lm_head_rc == 0) {
                    float conf = qwn_thinking_compute_confidence(d->logits, c->vocab, config->temp_threshold);
                    if (config->confidence_buffer) {
                        config->confidence_buffer[l] = conf;
                    }
                    config->last_confidence = conf;
                    if (conf >= (float)config->early_exit_threshold / 100.0f) {
                        config->last_exit_layer = l;
                        d->runtime_metrics.layers_skipped += (uint64_t)(c->layers - (l + 1));
                        d->position++;
                        if (out_logits) *out_logits = d->logits;
                        if (d->startup_metrics.first_real_forward_ms <= 0.0 &&
                            d->startup_started_seconds > 0.0)
                            d->startup_metrics.first_real_forward_ms =
                                (qwn_decode_wall_seconds() - d->startup_started_seconds) * 1000.0;
                        return 0;
                    }
                }
            }
        }
    }
    /* Final norm: full RMS with cached per-layer gamma if available */
    if (d->final_norm_f32) {
        rmsnorm(d->xb, d->x, d->final_norm_f32, D, c->rms_eps);
    } else if (d->final_norm_weight &&
        vector_f32(&d->model, d->final_norm_weight, d->scratch.row_f32, D) == 0) {
        rmsnorm(d->xb, d->x, d->scratch.row_f32, D, c->rms_eps);
    } else {
        rmsnorm(d->xb,d->x,d->norm_weights+(size_t)(2*c->layers)*D,D,c->rms_eps);
    }
    if (d->mtp_last_hidden) memcpy(d->mtp_last_hidden, d->xb, (size_t)D * sizeof(float));
    double final_lm_head_started = qwn_decode_wall_seconds();
    int final_lm_head_rc = matmul(d,d->lm_head_weight,d->xb,D,c->vocab,d->logits);
    d->runtime_metrics.final_lm_head_calls++;
    d->runtime_metrics.final_lm_head_ms +=
        (qwn_decode_wall_seconds() - final_lm_head_started) * 1000.0;
    if(final_lm_head_rc) {
        fprintf(stderr, "lm_head matmul failed: D=%d vocab=%d lm_head=%p shape=(%llu,%llu)\n",
                D, c->vocab, (void*)d->lm_head_weight,
                (unsigned long long)(d->lm_head_weight?d->lm_head_weight->shape[0]:0),
                (unsigned long long)(d->lm_head_weight?d->lm_head_weight->shape[1]:0));
        return -1;
    }
    d->position++;
    if (d->prefix_complete_len == pos) d->prefix_complete_len = pos + 1;
    if (config) {
        config->last_exit_layer = c->layers - 1;
        config->last_confidence = qwn_thinking_compute_confidence(d->logits, c->vocab, config->temp_threshold);
        if (config->confidence_buffer) {
            config->confidence_buffer[c->layers - 1] = config->last_confidence;
        }
    }
    if(out_logits)*out_logits=d->logits;
    if (d->startup_metrics.first_real_forward_ms <= 0.0 &&
        d->startup_started_seconds > 0.0)
        d->startup_metrics.first_real_forward_ms =
            (qwn_decode_wall_seconds() - d->startup_started_seconds) * 1000.0;
    return 0;
}

int qwn_decoder_forward(QwnDecoder *d,int token,const float **out_logits){
    return qwn_decoder_forward_thinking(d, token, out_logits, NULL);
}

int qwn_decoder_has_native_mtp(const QwnDecoder *d) {
    if (!d || d->cfg.mtp_layers != 1 || d->cfg.mtp_layer_start < 0 ||
        d->cfg.mtp_layer_start >= d->cfg.total_layers || !d->layer_cache)
        return 0;
    const QwnLayerTensors *lt = &d->layer_cache[d->cfg.mtp_layer_start];
    return d->mtp_last_hidden && d->mtp_concat && d->mtp_key_cache &&
           d->mtp_value_cache && d->mtp_state_hidden && lt->mtp_eh_proj && lt->mtp_enorm &&
           lt->mtp_hnorm && lt->mtp_shared_head_norm && lt->q_proj &&
           lt->k_proj && lt->v_proj && lt->o_proj;
}

static int qwn_decoder_mtp_forward_impl(QwnDecoder *d, int token,
                                        int use_chain, const float **out_logits) {
    if (!qwn_decoder_has_native_mtp(d) || (use_chain && !d->mtp_chain_active) ||
        token < 0 || token >= d->cfg.vocab ||
        d->position <= 0 || d->mtp_position >= d->cfg.max_ctx)
        return -1;
    const QwnConfig *c = &d->cfg;
    const QwnLayerTensors *lt = &d->layer_cache[c->mtp_layer_start];
    const int D = c->hidden, H = c->heads, HK = c->kv_heads;
    const int Q = lt->q_out, KV = lt->k_out;
    const int q_projection_width = lt->q_proj_out ? lt->q_proj_out : Q;
    const int O_IN = (int)lt->o_proj->shape[0];
    const int I = lt->ffn_out;
    const int hd = H > 0 ? Q / H : 0;
    const int pos = d->mtp_position;
    const QwnTensorDesc *embed = lt->mtp_embed ? lt->mtp_embed : d->embed_weight;
    const QwnTensorDesc *head = lt->mtp_head ? lt->mtp_head : d->lm_head_weight;
    if (!embed || !head || !lt->post_norm || !lt->gate_proj || !lt->up_proj ||
        !lt->down_proj || D <= 0 || H <= 0 || HK <= 0 || Q <= 0 || KV <= 0 ||
        hd <= 0 || KV % HK != 0 || I <= 0 || O_IN != Q || q_projection_width > I)
        return -1;

    if (qwn_row_f32(&d->model, embed, token, d->x, D) != 0 ||
        vector_f32(&d->model, lt->mtp_enorm, d->scratch.row_f32, D) != 0)
        return -1;
    rmsnorm(d->mtp_concat, d->x, d->scratch.row_f32, D, c->rms_eps);
    if (vector_f32(&d->model, lt->mtp_hnorm, d->scratch.row_f32, D) != 0)
        return -1;
    rmsnorm(d->mtp_concat + D,
            use_chain ? d->mtp_state_hidden : d->mtp_last_hidden,
            d->scratch.row_f32, D, c->rms_eps);
    if (matmul(d, lt->mtp_eh_proj, d->mtp_concat, 2 * D, D, d->x) != 0)
        return -1;
    memcpy(d->mtp_concat, d->x, (size_t)D * sizeof(float));

    if (vector_f32(&d->model, lt->input_norm, d->scratch.row_f32, D) != 0)
        return -1;
    rmsnorm(d->xb, d->x, d->scratch.row_f32, D, c->rms_eps);
    if (matmul(d, lt->q_proj, d->xb, D, q_projection_width, d->hidden) != 0 ||
        matmul(d, lt->k_proj, d->xb, D, KV, d->k) != 0 ||
        matmul(d, lt->v_proj, d->xb, D, KV, d->v) != 0)
        return -1;
    add_bias(d, lt->q_bias, d->hidden, q_projection_width);
    if (lt->q_gate_out == Q) {
        for (int h = 0; h < H; h++) {
            memcpy(d->q + (size_t)h * hd,
                   d->hidden + (size_t)(2 * h) * hd, (size_t)hd * sizeof(float));
            memcpy(d->gate + (size_t)h * hd,
                   d->hidden + (size_t)(2 * h + 1) * hd, (size_t)hd * sizeof(float));
        }
    } else {
        memcpy(d->q, d->hidden, (size_t)Q * sizeof(float));
    }
    add_bias(d, lt->k_bias, d->k, KV);
    add_bias(d, lt->v_bias, d->v, KV);
    if (lt->q_norm && vector_f32(&d->model, lt->q_norm, d->scratch.row_f32, hd) == 0)
        head_rmsnorm(d->q, H, hd, d->scratch.row_f32, c->rms_eps);
    if (lt->k_norm && vector_f32(&d->model, lt->k_norm, d->scratch.row_f32, hd) == 0)
        head_rmsnorm(d->k, HK, hd, d->scratch.row_f32, c->rms_eps);
    const int rope_dim = (c->rope_dim > 0 && c->rope_dim <= hd)
                         ? c->rope_dim : hd;
    rope(d, d->q, H, hd, rope_dim, pos, c->rope_theta);
    rope(d, d->k, HK, hd, rope_dim, pos, c->rope_theta);

    const size_t offset = (size_t)pos * (size_t)KV;
    for (int i = 0; i < KV; i++) {
        d->mtp_key_cache[offset + i] = float_to_half(d->k[i]);
        d->mtp_value_cache[offset + i] = float_to_half(d->v[i]);
    }
    memset(d->ctx, 0, (size_t)Q * sizeof(float));
    const float scale = 1.0f / sqrtf((float)hd);
    for (int h = 0; h < H; h++) {
        const int kh = (h * HK) / H;
        float *scores = d->att + (size_t)h * c->max_ctx;
        float *context = d->ctx + h * hd;
        for (int t = 0; t <= pos; t++) {
            const uint16_t *key = d->mtp_key_cache + (size_t)t * KV + kh * hd;
            float dot = 0.0f;
            for (int j = 0; j < hd; j++) dot += d->q[h * hd + j] * half_to_float(key[j]);
            scores[t] = dot * scale;
        }
        softmax(scores, pos + 1);
        for (int t = 0; t <= pos; t++) {
            const uint16_t *value = d->mtp_value_cache + (size_t)t * KV + kh * hd;
            for (int j = 0; j < hd; j++) context[j] += scores[t] * half_to_float(value[j]);
        }
    }
    apply_attention_gate(d, lt, d->ctx, Q, hd);
    if (matmul(d, lt->o_proj, d->ctx, O_IN, D, d->xb) != 0) return -1;
    add_bias(d, lt->o_bias, d->xb, D);
    memcpy(d->x, d->mtp_concat, (size_t)D * sizeof(float));
    vec_add(d->x, d->xb, D);
    if (vector_f32(&d->model, lt->post_norm, d->scratch.row_f32, D) != 0)
        return -1;
    rmsnorm(d->xb, d->x, d->scratch.row_f32, D, c->rms_eps);
    if (lt->is_moe) {
        if (forward_moe(d, lt, D) != 0) return -1;
    } else {
        if (matmul(d, lt->gate_proj, d->xb, D, I, d->gate) != 0 ||
            matmul(d, lt->up_proj, d->xb, D, I, d->up) != 0)
            return -1;
        for (int i = 0; i < I; i++) d->hidden[i] =
            (d->gate[i] / (1.0f + expf(-d->gate[i]))) * d->up[i];
        if (matmul(d, lt->down_proj, d->hidden, I, D, d->xb) != 0) return -1;
        vec_add(d->x, d->xb, D);
    }
    if (vector_f32(&d->model, lt->mtp_shared_head_norm, d->scratch.row_f32, D) != 0)
        return -1;
    rmsnorm(d->xb, d->x, d->scratch.row_f32, D, c->rms_eps);
    if (matmul(d, head, d->xb, D, c->vocab, d->logits) != 0) return -1;
    memcpy(d->mtp_state_hidden, d->xb, (size_t)D * sizeof(float));
    d->mtp_chain_active = 1;
    d->mtp_position++;
    if (out_logits) *out_logits = d->logits;
    return 0;
}

int qwn_decoder_mtp_forward(QwnDecoder *d, int token, const float **out_logits) {
    return qwn_decoder_mtp_forward_impl(d, token, 0, out_logits);
}

int qwn_decoder_mtp_forward_chain(QwnDecoder *d, int token,
                                  const float **out_logits) {
    return qwn_decoder_mtp_forward_impl(d, token, 1, out_logits);
}

static float random01(uint64_t *state){
    *state ^= *state >> 12; *state ^= *state << 25; *state ^= *state >> 27;
    return (float)((*state * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
}

#if QWN_DECODE_AVX512_COMPILED
__attribute__((target("avx512f")))
static int sample_argmax_avx512(const float *logits, int vocab) {
    __m512 vmax = _mm512_loadu_ps(logits);
    int i = 16;
    for (; i <= vocab - 16; i += 16) {
        __m512 v = _mm512_loadu_ps(logits + i);
        vmax = _mm512_max_ps(vmax, v);
    }
    float max_val = _mm512_reduce_max_ps(vmax);
    for (; i < vocab; i++) if (logits[i] > max_val) max_val = logits[i];
    __m512 target = _mm512_set1_ps(max_val);
    for (int k = 0; k <= vocab - 16; k += 16) {
        __mmask16 m = _mm512_cmp_ps_mask(_mm512_loadu_ps(logits + k), target, _CMP_EQ_OQ);
        if (m) return k + __builtin_ctz((unsigned)m);
    }
    for (int k = (vocab & ~15); k < vocab; k++) {
        if (logits[k] == max_val) return k;
    }
    return 0;
}
#endif

static int sample_token(const float *logits,int vocab,float temperature,float top_p,
                        uint64_t *rng_state){
    if(temperature<=0.0f){
        int best=0;
#if QWN_DECODE_AVX512_COMPILED
        if (vocab >= 16 && qwn_decode_use_avx512())
            return sample_argmax_avx512(logits, vocab);
#endif
#if defined(__AVX2__)
        if (vocab >= 8) {
            __m256 vmax = _mm256_loadu_ps(logits);
            int i = 8;
            for (; i <= vocab - 8; i += 8) {
                __m256 v = _mm256_loadu_ps(logits + i);
                vmax = _mm256_max_ps(vmax, v);
            }
            float tmp[8]; _mm256_storeu_ps(tmp, vmax);
            float max_val = tmp[0];
            for (int j = 1; j < 8; j++) if (tmp[j] > max_val) max_val = tmp[j];
            for (int k = 0; k < vocab; k++) {
                if (logits[k] == max_val) { best = k; break; }
            }
            return best;
        }
#endif
        for(int i=1;i<vocab;i++)if(logits[i]>logits[best])best=i;
        return best;
    }
    enum{K=256};float val[K];int id[K],n=0;
    for(int token=0;token<vocab;token++){
        float x=logits[token]/temperature;
        int pos;
        if(n<K)pos=n++;
        else{if(x<=val[K-1])continue;pos=K-1;}
        while(pos>0&&x>val[pos-1]){if(pos<K){val[pos]=val[pos-1];id[pos]=id[pos-1];}pos--;}
        val[pos]=x;id[pos]=token;
    }
    float peak=val[0],sum=0.0f;for(int i=0;i<n;i++){val[i]=expf(val[i]-peak);sum+=val[i];}
    if(top_p<=0.0f||top_p>1.0f)top_p=1.0f;
    float cutoff=sum*top_p,cumulative=0.0f;int keep=n;
    for(int i=0;i<n;i++){cumulative+=val[i];if(cumulative>=cutoff){keep=i+1;break;}}
    float kept=0.0f;for(int i=0;i<keep;i++)kept+=val[i];
    float target=random01(rng_state)*kept;for(int i=0;i<keep;i++){target-=val[i];if(target<=0)return id[i];}
    return id[keep-1];
}

/* ------------------------------------------------------------------
 * Chunked prefill.
 *
 * The prompt is processed layer-by-layer over a chunk of tokens. Projection
 * matmuls use the batched Q8_0 kernel, so each weight chunk is fetched once
 * and reused by every token in the chunk. Attention and the Gated-DeltaNet
 * recurrence stay per-token because their state is sequential, but they call
 * the same primitives (paged KV, RoPE, head RMSNorm, recurrence) as the
 * single-token path, so logits and recurrent state are identical.
 * ------------------------------------------------------------------ */
static int prefill_matmul(QwnDecoder *d, const QwnTensorDesc *w,
                          const float *x, int tokens, int in, int out,
                          float *y) {
    if (!d || !w) return -1;
    qwn_scratch_record_tensor_access(&d->scratch, logical_tensor_category(d, w),
                                     w->byte_size, d->position > 0);
    if (tokens <= 1) return matmul(d, w, x, in, out, y);
    if (d->qwn_cuda.available && w->dtype == QWN_DT_Q8_0) {
        int cuda_result = cuda_matmul_q8_batch(d, w, x, tokens, in, out, y);
        if (cuda_result == 0) return 0;
        if (cuda_result < 0) return -1;
    }
    if (!d->qwn_cuda.available && w->dtype == QWN_DT_Q8_0 &&
        qwn_matmul_q8_0_f32_batch(&d->model, w, x, tokens, in, out,
                                  &d->scratch, y) == 0)
        return 0;
    if (!d->qwn_cuda.available && w->dtype == QWN_DT_Q4_0 &&
        qwn_matmul_q4_0_f32_batch(&d->model, w, x, tokens, in, out,
                                  &d->scratch, y) == 0)
        return 0;
    for (int t = 0; t < tokens; t++)
        if (matmul(d, w, x + (size_t)t * in, in, out,
                   y + (size_t)t * out) != 0) return -1;
    return 0;
}

static int prefill_attention_token(QwnDecoder *d, const QwnLayerTensors *lt,
                                   const float *q, const float *k, const float *v,
                                   const float *gate, int pos, int Q, int KV, int hd) {
    const int H = d->cfg.heads;
    const int HK = d->cfg.kv_heads;
    const int layer = (int)(lt - d->layer_cache);
    if (!q || !k || !v) return -1;
    float scale = 1.0f / sqrtf((float)hd);
    float ratio = (HK > 0) ? ((float)H / HK) : 1.0f;
    if (d->use_q8_kv && d->q8_layers && !d->qwn_cuda.available) {
        QwnQ8Cache *cache = &d->q8_layers[layer];
        if (qwn_q8_cache_append(cache, k, v, KV) != 0) return -1;
        if (gate) memcpy(d->gate, gate, (size_t)Q * sizeof(float));
        memset(d->ctx, 0, (size_t)Q * sizeof(float));
        for (int h = 0; h < H; h++) {
            int kh = (int)((float)h / ratio);
            qwn_q8_cache_attention_head(
                q + (size_t)h * hd, cache, kh, pos, scale,
                d->att + (size_t)h * d->cfg.max_ctx,
                d->ctx + (size_t)h * hd);
        }
        apply_attention_gate(d, lt, d->ctx, Q, hd);
        d->runtime_metrics.kv_cache_append_count++;
        d->runtime_metrics.kv_cache_attention_reads +=
            (uint64_t)(pos + 1) * (uint64_t)H;
        d->runtime_metrics.kv_cache_active = 1;
        snprintf(d->runtime_metrics.kv_cache_mode_actual,
                 sizeof(d->runtime_metrics.kv_cache_mode_actual), "q8");
        snprintf(d->runtime_metrics.kv_cache_kernel,
                 sizeof(d->runtime_metrics.kv_cache_kernel), "q8-scalar");
        return 0;
    }
    if (d->use_turboquant_paper && d->turboquant_paper_layers) {
        QwnTurboQuantPaperCache *paper = &d->turboquant_paper_layers[layer];
        if (qwn_turboquant_paper_cache_append(paper, k, v, KV) != 0) return -1;
        if (gate) memcpy(d->gate, gate, (size_t)Q * sizeof(float));
        memset(d->ctx, 0, (size_t)Q * sizeof(float));
        for (int h = 0; h < H; h++) {
            int kh = (int)((float)h / ratio);
            float *scores = d->att + (size_t)h * d->cfg.max_ctx;
            float *context = d->ctx + (size_t)h * hd;
            for (int t = 0; t <= pos; t++)
                scores[t] = qwn_turboquant_paper_dot_key(paper, t, kh,
                                                         q + (size_t)h * hd) * scale;
            softmax(scores, pos + 1);
            for (int t = 0; t <= pos; t++)
                qwn_turboquant_paper_accum_value(paper, t, kh, scores[t], context);
        }
        apply_attention_gate(d, lt, d->ctx, Q, hd);
        d->runtime_metrics.kv_cache_append_count++;
        d->runtime_metrics.kv_cache_attention_reads +=
            (uint64_t)(pos + 1) * (uint64_t)H;
        d->runtime_metrics.kv_cache_active = 1;
        snprintf(d->runtime_metrics.kv_cache_mode_actual,
                 sizeof(d->runtime_metrics.kv_cache_mode_actual),
                 "turboquant-paper");
        return 0;
    }
    if (d->use_turboquant && d->turboquant_layers) {
        TurboQuantCache *cache = &d->turboquant_layers[layer];
        qwn_turboquant_quantize_token(
            k, cache->packed_k + (size_t)pos * cache->token_stride_k, KV);
        qwn_turboquant_quantize_token(
            v, cache->packed_v + (size_t)pos * cache->token_stride_v, KV);
        if (gate) memcpy(d->gate, gate, (size_t)Q * sizeof(float));
        memset(d->ctx, 0, (size_t)Q * sizeof(float));
        for (int h = 0; h < H; h++) {
            int kh = (int)((float)h / ratio);
            qwn_turboquant_attention_head(
                q + (size_t)h * hd, cache, layer, h, kh, pos, scale,
                d->att + (size_t)h * d->cfg.max_ctx,
                d->ctx + (size_t)h * hd);
        }
        apply_attention_gate(d, lt, d->ctx, Q, hd);
        d->runtime_metrics.kv_cache_append_count++;
        d->runtime_metrics.kv_cache_attention_reads +=
            (uint64_t)(pos + 1) * (uint64_t)H;
        d->runtime_metrics.kv_cache_active = 1;
        snprintf(d->runtime_metrics.kv_cache_mode_actual,
                 sizeof(d->runtime_metrics.kv_cache_mode_actual), "qwn-q4-kv");
        return 0;
    }
    if (!d->use_paged_kv) return -1;
    /* Blocks for the whole chunk were allocated up front; bounce the logical
     * token count so this token attends only to positions <= pos. */
    d->paged_table.num_tokens = pos + 1;
    if (qwn_paged_kv_write(&d->paged_kv, &d->paged_table, layer, pos, k, v) != 0)
        return -1;
    if (gate) memcpy(d->gate, gate, (size_t)Q * sizeof(float));
    memset(d->ctx, 0, (size_t)Q * sizeof(float));
    if (HK > 0 && (H % HK) == 0 && (H / HK) <= 16 && hd <= 512 &&
        hd == d->paged_kv.head_dim) {
        qwn_paged_attention_flash_all(&d->paged_kv, &d->paged_table,
                                      layer, H, HK, q, d->ctx,
                                      qwn_decode_use_avx512());
    } else {
        for (int h = 0; h < H; h++) {
            int kh = (h * HK) / H;
            qwn_paged_attention_gather_head(
                &d->paged_kv, &d->paged_table, layer, h, kh, q + (size_t)h * hd,
                d->kv_gather_key + (size_t)h * d->kv_gather_stride,
                d->kv_gather_value + (size_t)h * d->kv_gather_stride,
                d->att + (size_t)h * d->cfg.max_ctx,
                d->ctx + (size_t)h * hd);
        }
    }
    apply_attention_gate(d, lt, d->ctx, Q, hd);
    d->runtime_metrics.kv_cache_append_count++;
    d->runtime_metrics.kv_cache_attention_reads += (uint64_t)(pos + 1) * (uint64_t)H;
    d->runtime_metrics.kv_cache_active = 1;
    snprintf(d->runtime_metrics.kv_cache_mode_actual,
             sizeof(d->runtime_metrics.kv_cache_mode_actual), "fp16");
    return 0;
}

static int prefill_deltanet_token(QwnDecoder *d, const QwnLayerTensors *lt,
                                  const float *qkv, const float *gate,
                                  const float *alpha, const float *beta,
                                  const float *a, const float *dt,
                                  const float *normw, const float *convw,
                                  int pos, float *out) {
    const int inner = d->cfg.ssm_inner;
    const int state_dim = d->cfg.ssm_state;
    const int groups = d->cfg.ssm_groups;
    const int conv_kernel = d->cfg.ssm_conv_kernel;
    const int layer = (int)(lt - d->layer_cache);
    const int qk = (inner - groups * state_dim) / 2;
    const int vdim = groups * state_dim;
    if (!qkv || !gate || !alpha || !beta || !a || !dt || !normw || !convw || !out ||
        state_dim <= 0 || groups <= 0 || qk <= 0 || 2 * qk + vdim != inner)
        return -1;
    float *work = d->pf_swiglu; /* free until the FFN phase of this layer */
    memcpy(work, qkv, (size_t)inner * sizeof(float));
    float *conv_state = d->ssm_conv_states + (size_t)layer * d->ssm_conv_layer_stride;
    for (int channel = 0; channel < inner; channel++) {
        const float *weights = convw + (size_t)channel * conv_kernel;
        float *history = conv_state + (size_t)channel * (conv_kernel - 1);
        float sum = work[channel] * weights[conv_kernel - 1];
        for (int i = 0; i < conv_kernel - 1; i++) sum += history[i] * weights[i];
        for (int i = 0; i + 1 < conv_kernel - 1; i++) history[i] = history[i + 1];
        history[conv_kernel - 2] = work[channel];
        work[channel] = sum;
    }
    qwn_silu_inplace(work, inner);
    float *q = work, *k = work + qk, *v = work + 2 * qk;
    const int q_heads = qk / state_dim;
    if (q_heads <= 0 || groups % q_heads != 0) return -1;
    const int k_head_repeat = groups / q_heads;
    for (int h = 0; h < q_heads; h++) {
        float *qr = q + h * state_dim;
        float *kr = k + h * state_dim;
        double qn = 0.0, kn = 0.0;
        for (int i = 0; i < state_dim; i++) {
            qn += (double)qr[i] * qr[i];
            kn += (double)kr[i] * kr[i];
        }
        float qi = 1.0f / sqrtf((float)qn + 1e-12f);
        float ki = 1.0f / sqrtf((float)kn + 1e-12f);
        for (int i = 0; i < state_dim; i++) { qr[i] *= qi; kr[i] *= ki; }
    }
    float *state_base = d->ssm_states + (size_t)layer * d->ssm_state_layer_stride;
    const float inv_sqrt_dim = 1.0f / sqrtf((float)state_dim);
    const int use_avx512 = qwn_decode_use_avx512();
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(groups > 1)
#endif
    for (int h = 0; h < groups; h++) {
        const int kh = k_head_repeat > 0 ? h / k_head_repeat : (h % q_heads);
        const float *qr = q + kh * state_dim;
        const float *kr = k + kh * state_dim;
        const float *vr = v + h * state_dim;
        float *orow = out + h * state_dim;
        float *s = state_base + (size_t)h * state_dim * state_dim;
        float decay_arg = alpha[h] + dt[h];
        float decay = expf(fmaxf(-60.0f, fminf(20.0f,
                         a[h] * qwn_softplus(decay_arg))));
        float b = qwn_sigmoid(beta[h]);
        gdn_update_head(s, state_dim, kr, qr, vr, decay, b, inv_sqrt_dim, orow, use_avx512);
    }
    head_rmsnorm(out, groups, state_dim, normw, d->cfg.rms_eps);
    qwn_apply_gate_silu(out, gate, vdim);
    (void)pos;
    return 0;
}

static int prefill_lm_head(QwnDecoder *d, const float *x, int rows, float *y) {
    if (!d || !x || !y || rows <= 0 || !d->lm_head_weight) return -1;
    if (rows > 1 && d->qwn_cuda.available &&
        d->lm_head_weight->dtype == QWN_DT_Q8_0) {
        int cuda_result = cuda_matmul_q8_batch(
            d, d->lm_head_weight, x, rows, d->cfg.hidden, d->cfg.vocab, y);
        if (cuda_result == 0) return 0;
        if (cuda_result < 0) return -1;
    }
    if (!d->qwn_cuda.available && d->lm_head_weight->dtype == QWN_DT_Q8_0)
        return qwn_matmul_q8_0_f32_batch(&d->model, d->lm_head_weight, x, rows,
                                         d->cfg.hidden, d->cfg.vocab,
                                         &d->scratch, y);
    if (!d->qwn_cuda.available && d->lm_head_weight->dtype == QWN_DT_Q4_0)
        return qwn_matmul_q4_0_f32_batch(&d->model, d->lm_head_weight, x, rows,
                                         d->cfg.hidden, d->cfg.vocab,
                                         &d->scratch, y);
    for (int t = 0; t < rows; t++)
        if (matmul(d, d->lm_head_weight, x + (size_t)t * d->cfg.hidden,
                   d->cfg.hidden, d->cfg.vocab,
                   y + (size_t)t * d->cfg.vocab) != 0) return -1;
    return 0;
}

static int decoder_has_moe(const QwnDecoder *d) {
    if (!d || !d->layer_cache) return 0;
    for (int l = 0; l < d->cfg.layers; l++)
        if (d->layer_cache[l].is_moe) return 1;
    return 0;
}

/* Batched routed-MoE FFN.  Tokens are bucketed by selected expert so each
 * expert's gate/up/down projections run as one batched matmul.  The slot array
 * keeps every token's top-k partial outputs; the final reduction walks k in
 * ascending order, matching the per-token forward_moe accumulation. */
static int prefill_moe(QwnDecoder *d, const QwnLayerTensors *lt, int tokens,int start_pos) {
    const int D = d->cfg.hidden;
    const int count = lt->moe_expert_count;
    const int topk = lt->moe_topk;
    if (!d->pf_moe_slots || !lt->moe_router || count < 1 ||
        count > QWN_MOE_MAX_EXPERTS || topk < 1 || topk > QWN_MOE_MAX_TOPK ||
        tokens < 1 || tokens > 128 || tokens > d->prefill_capacity)
        return -1;
    if ((size_t)tokens * (size_t)count >
        (size_t)d->prefill_capacity * (size_t)d->prefill_max_dim)
        return -1;
    d->runtime_metrics.moe_grouped_calls++;
    d->runtime_metrics.moe_grouped_tokens += (uint64_t)tokens;
    uint64_t f32_gemv_before = d->runtime_metrics.cuda_f32_gemv_count;
    if (prefill_matmul(d, lt->moe_router, d->pf_xb, tokens, D, count, d->pf_proj))
        return -1;
    if (lt->moe_router->dtype == QWN_DT_F32)
        d->runtime_metrics.cuda_f32_router_gemv_count +=
            d->runtime_metrics.cuda_f32_gemv_count - f32_gemv_before;

    int selected[128][QWN_MOE_MAX_TOPK];
    float weights[128][QWN_MOE_MAX_TOPK];
    for (int b = 0; b < tokens; b++) {
        if (moe_select_scores(lt, d->pf_proj + (size_t)b * count, count, topk,
                              selected[b], weights[b]) != 0)
            return -1;
    }
#ifdef QWN_MOE_TRACE
    for (int b = 0; b < tokens; b++) {
        int layer = (int)(lt - d->layer_cache);
        int pos = start_pos + b;
        float ids[QWN_MOE_MAX_TOPK], ws[QWN_MOE_MAX_TOPK];
        qwn_debug_dump(d,"moe_router",layer,pos,d->pf_proj + (size_t)b * count,count);
        for (int k = 0; k < topk; k++) {
            ids[k] = (float)selected[b][k]; ws[k] = weights[b][k];
        }
        qwn_debug_dump(d,"moe_topk",layer,pos,ids,topk);
        qwn_debug_dump(d,"moe_weights",layer,pos,ws,topk);
        qwn_debug_dump(d,"moe_input",layer,pos,d->pf_xb + (size_t)b * D,D);
    }
#endif
    {
        uint64_t h = d->runtime_metrics.moe_topk_hash;
        if (h == 0) h = 1469598103934665603ULL;
        for (int b = 0; b < tokens; b++)
            for (int k = 0; k < topk; k++) {
                h ^= (uint64_t)(uint32_t)(selected[b][k] + 1);
                h *= 1099511628211ULL;
            }
        d->runtime_metrics.moe_topk_hash = h;
    }

    int counts[QWN_MOE_MAX_EXPERTS];
    int offsets[QWN_MOE_MAX_EXPERTS + 1];
    int cursor[QWN_MOE_MAX_EXPERTS];
    int order[128 * QWN_MOE_MAX_TOPK];
    int slot[128 * QWN_MOE_MAX_TOPK];
    memset(counts, 0, sizeof(counts));
    for (int b = 0; b < tokens; b++)
        for (int k = 0; k < topk; k++) counts[selected[b][k]]++;
    offsets[0] = 0;
    for (int e = 0; e < count; e++) offsets[e + 1] = offsets[e] + counts[e];
    memcpy(cursor, offsets, sizeof(cursor));
    for (int b = 0; b < tokens; b++) {
        for (int k = 0; k < topk; k++) {
            int e = selected[b][k];
            int pos = cursor[e]++;
            order[pos] = b;
            slot[pos] = k;
        }
    }

    for (int e = 0; e < count; e++) {
        int group = counts[e];
        if (group == 0) continue;
        d->runtime_metrics.moe_grouped_experts++;
        const QwnMoeExpert *expert = &lt->moe_experts[e];
        if (!expert->gate_proj || !expert->up_proj || !expert->down_proj)
            return -1;
        int intermediate = (int)expert->gate_proj->shape[1];
        if (intermediate <= 0 || intermediate > d->prefill_max_dim) return -1;
        int off = offsets[e];
        for (int j = 0; j < group; j++) {
            int b = order[off + j];
            memcpy(d->pf_swiglu + (size_t)j * D, d->pf_xb + (size_t)b * D,
                   (size_t)D * sizeof(float));
        }
        const QwnTensorDesc *gws[2] = { expert->gate_proj, expert->up_proj };
        const int gns[2] = { intermediate, intermediate };
        float *gys[2] = { d->pf_proj, d->pf_proj2 };
        if (matmul_group(d, 2, gws, d->pf_swiglu, group, D, gns, gys))
            return -1;
        qwn_silu_mul(d->pf_swiglu, d->pf_proj, d->pf_proj2, group * intermediate);
        d->runtime_metrics.swiglu_calls++;
        d->runtime_metrics.swiglu_elements +=
            (uint64_t)intermediate * (uint64_t)group;
        if (prefill_matmul(d, expert->down_proj, d->pf_swiglu, group,
                           intermediate, D, d->pf_proj))
            return -1;
        for (int j = 0; j < group; j++) {
            int b = order[off + j];
            int k = slot[off + j];
            float *dst = d->pf_moe_slots + ((size_t)b * topk + k) * D;
            float *src = d->pf_proj + (size_t)j * D;
            memcpy(dst, src, (size_t)D * sizeof(float));
#ifdef QWN_MOE_TRACE
            {
                char kind[32];
                snprintf(kind,sizeof(kind),"moe_k%d_expert",k);
                qwn_debug_dump(d,kind,(int)(lt - d->layer_cache),start_pos + b,dst,D);
            }
#endif
        }
    }
    for (int b = 0; b < tokens; b++) {
        memset(d->moe_out, 0, (size_t)D * sizeof(float));
        for (int k = 0; k < topk; k++) {
            const float *src = d->pf_moe_slots + ((size_t)b * topk + k) * D;
            float w = weights[b][k];
            for (int i = 0; i < D; i++) d->moe_out[i] += w * src[i];
        }
#ifdef QWN_MOE_TRACE
        qwn_debug_dump(d,"moe_combine",(int)(lt - d->layer_cache),start_pos + b,
                       d->moe_out,D);
#endif
        vec_add(d->pf_x + (size_t)b * D, d->moe_out, D);
    }
    return 0;
}

typedef struct {
    int max_steps;
    int step_count;
    int ssm_layer_count;
    int inner;
    int groups;
    int *layer_indices;
    float *qkv;
    float *alpha;
    float *beta;
} QwnSsmReplayBuf;

static int prefill_chunk_ex(QwnDecoder *d, const int *ids, int total, int start_pos,
                            QwnThinkingConfig *think, float *batch_logits_out,
                            QwnSsmReplayBuf *ssm_replay) {
    const int D = d->cfg.hidden;
    const int H = d->cfg.heads;
    const int HK = d->cfg.kv_heads;
    const int HD = d->cfg.head_dim;
    const int final_tokens = d->use_paged_kv ? d->paged_table.num_tokens + total : 0;
    if (total > 128) return -1;
    if (think && think->level == QWN_THINK_LOW) return -1;
    if (ssm_replay) ssm_replay->step_count = (total <= ssm_replay->max_steps) ? total : ssm_replay->max_steps;
    int ssm_slot = 0;
    int any_early_exit = 0;
    int n = total; /* active rows; shrinks when a token exits early */
    int row_pos[128];
    for (int b = 0; b < n; b++) row_pos[b] = start_pos + b;
    const int last_pos = start_pos + total - 1;
    if (d->use_paged_kv) {
        for (int b = 0; b < total; b++)
            if (qwn_block_table_append_token(&d->paged_kv, &d->paged_table) != 0)
                return -1;
    }
    for (int b = 0; b < n; b++)
        if (qwn_row_f32(&d->model, d->embed_weight, ids[b],
                        d->pf_x + (size_t)b * D, D) != 0) return -1;
    for (int l = 0; l < d->cfg.layers; l++) {
        const QwnLayerTensors *lt = &d->layer_cache[l];
        int Q = lt->q_out ? lt->q_out : (H ? H * HD : 0);
        int KV = lt->k_out ? lt->k_out : (HK ? HK * HD : 0);
        int I = lt->ffn_out ? lt->ffn_out : d->cfg.intermediate;
        int O_IN = (lt->o_proj && lt->o_proj->n_dims == 2) ?
                   (int)lt->o_proj->shape[0] : (H ? H * HD : Q);
        int hd_this = (Q && H) ? Q / H : HD;
        const float *pre_norm = d->norm_weights + (size_t)(2 * l) * D;
        if (lt->input_norm_f32)
            pre_norm = lt->input_norm_f32;
        else if (lt->input_norm && vector_f32(&d->model, lt->input_norm, d->pf_norm, D) == 0)
            pre_norm = d->pf_norm;
        for (int b = 0; b < n; b++)
            rmsnorm(d->pf_xb + (size_t)b * D, d->pf_x + (size_t)b * D,
                    pre_norm, D, d->cfg.rms_eps);
        if (lt->is_ssm) {
            const int inner = d->cfg.ssm_inner;
            const int groups = d->cfg.ssm_groups;
            const int state_dim = d->cfg.ssm_state;
            const int conv_kernel = d->cfg.ssm_conv_kernel;
            const int vdim = groups * state_dim;
            if (inner <= 0 || vdim <= 0 || inner > d->prefill_max_dim ||
                vdim > d->prefill_max_dim || conv_kernel < 2 || conv_kernel > 4 ||
                inner * conv_kernel > d->prefill_max_dim * 4)
                return -1;
            const QwnTensorDesc *gdn_ws[4] = { lt->ssm_qkv, lt->ssm_gate, lt->ssm_alpha, lt->ssm_beta };
            const int gdn_ns[4] = { inner, vdim, groups, groups };
            float *gdn_ys[4] = { d->pf_proj, d->pf_proj2, d->pf_k, d->pf_v };
            if (matmul_group(d, 4, gdn_ws, d->pf_xb, n, D, gdn_ns, gdn_ys))
                return -1;
            if (ssm_replay && ssm_slot < ssm_replay->ssm_layer_count &&
                n <= ssm_replay->max_steps) {
                for (int b = 0; b < n; b++) {
                    size_t idx = (size_t)b * (size_t)ssm_replay->ssm_layer_count + (size_t)ssm_slot;
                    memcpy(ssm_replay->qkv + idx * (size_t)inner,
                           d->pf_proj + (size_t)b * inner, (size_t)inner * sizeof(float));
                    memcpy(ssm_replay->alpha + idx * (size_t)groups,
                           d->pf_k + (size_t)b * groups, (size_t)groups * sizeof(float));
                    memcpy(ssm_replay->beta + idx * (size_t)groups,
                           d->pf_v + (size_t)b * groups, (size_t)groups * sizeof(float));
                }
                ssm_slot++;
            }
            const float *a = lt->ssm_a_f32 ? lt->ssm_a_f32 : d->pf_norm;
            const float *dt = lt->ssm_dt_f32 ? lt->ssm_dt_f32 : (d->pf_norm + groups);
            const float *normw = lt->ssm_norm_f32 ? lt->ssm_norm_f32 : (d->pf_norm + 2 * groups);
            const float *convw = lt->ssm_conv_f32 ? lt->ssm_conv_f32 : d->pf_conv;
            if (!lt->ssm_a_f32 && vector_f32(&d->model, lt->ssm_a, d->pf_norm, groups) != 0)
                return -1;
            if (!lt->ssm_dt_f32 && vector_f32(&d->model, lt->ssm_dt, d->pf_norm + groups, groups) != 0)
                return -1;
            if (!lt->ssm_norm_f32 && vector_f32(&d->model, lt->ssm_norm, d->pf_norm + 2 * groups, state_dim) != 0)
                return -1;
            if (!lt->ssm_conv_f32) {
                for (int channel = 0; channel < inner; channel++)
                    if (qwn_row_f32(&d->model, lt->ssm_conv1d, channel,
                                    d->pf_conv + (size_t)channel * conv_kernel,
                                    conv_kernel) != 0) return -1;
            }
            for (int b = 0; b < n; b++) {
                if (prefill_deltanet_token(d, lt,
                        d->pf_proj + (size_t)b * inner,
                        d->pf_proj2 + (size_t)b * vdim,
                        d->pf_k + (size_t)b * groups,
                        d->pf_v + (size_t)b * groups,
                        a, dt, normw, convw, row_pos[b],
                        d->pf_ctx + (size_t)b * vdim) != 0)
                    return -1;
            }
            if (prefill_matmul(d, lt->ssm_out, d->pf_ctx, n, vdim, D, d->pf_xb))
                return -1;
            for (int b = 0; b < n; b++) {
                add_bias_cached(d, lt->o_bias_f32, lt->o_bias, d->pf_xb + (size_t)b * D, D);
                vec_add(d->pf_x + (size_t)b * D, d->pf_xb + (size_t)b * D, D);
            }
        } else if (lt->q_proj && lt->k_proj && lt->v_proj && Q && KV) {
            int q_projection_width = lt->q_proj_out ? lt->q_proj_out : Q;
            if (q_projection_width > d->prefill_max_dim || KV > d->prefill_max_dim ||
                O_IN > d->prefill_max_dim)
                return -1;
            const QwnTensorDesc *qkv_ws[3] = { lt->q_proj, lt->k_proj, lt->v_proj };
            const int qkv_ns[3] = { q_projection_width, KV, KV };
            float *qkv_ys[3] = { d->pf_proj, d->pf_k, d->pf_v };
            if (matmul_group(d, 3, qkv_ws, d->pf_xb, n, D, qkv_ns, qkv_ys))
                return -1;
            const float *qn = lt->q_norm_f32 ? lt->q_norm_f32 : d->pf_norm;
            const float *kn = lt->k_norm_f32 ? lt->k_norm_f32 : (d->pf_norm + hd_this);
            int have_qn = (lt->q_norm_f32 && hd_this) ||
                          (lt->q_norm && hd_this &&
                           vector_f32(&d->model, lt->q_norm, d->pf_norm, hd_this) == 0);
            int have_kn = (lt->k_norm_f32 && hd_this) ||
                          (lt->k_norm && hd_this &&
                           vector_f32(&d->model, lt->k_norm, d->pf_norm + hd_this, hd_this) == 0);
            const int rope_dim = (d->cfg.rope_dim > 0 && d->cfg.rope_dim <= hd_this)
                                 ? d->cfg.rope_dim : hd_this;
            for (int b = 0; b < n; b++) {
                float *hrow = d->pf_proj + (size_t)b * q_projection_width;
                add_bias_cached(d, lt->q_bias_f32, lt->q_bias, hrow, q_projection_width);
                if (lt->q_gate_out == Q) {
                    for (int h = 0; h < H; h++) {
                        memcpy(d->q + (size_t)h * hd_this,
                               hrow + (size_t)(2 * h) * hd_this,
                               (size_t)hd_this * sizeof(float));
                        memcpy(d->gate + (size_t)h * hd_this,
                               hrow + (size_t)(2 * h + 1) * hd_this,
                               (size_t)hd_this * sizeof(float));
                    }
                } else {
                    memcpy(d->q, hrow, (size_t)Q * sizeof(float));
                }
                memcpy(d->k, d->pf_k + (size_t)b * KV, (size_t)KV * sizeof(float));
                memcpy(d->v, d->pf_v + (size_t)b * KV, (size_t)KV * sizeof(float));
                add_bias_cached(d, lt->k_bias_f32, lt->k_bias, d->k, KV);
                add_bias_cached(d, lt->v_bias_f32, lt->v_bias, d->v, KV);
                if (have_qn) head_rmsnorm(d->q, H, hd_this, qn, d->cfg.rms_eps);
                if (have_kn) head_rmsnorm(d->k, HK, hd_this, kn, d->cfg.rms_eps);
                rope(d, d->q, H, hd_this, rope_dim, row_pos[b], d->cfg.rope_theta);
                rope(d, d->k, HK, hd_this, rope_dim, row_pos[b], d->cfg.rope_theta);
                if (prefill_attention_token(d, lt, d->q, d->k, d->v, d->gate,
                                            row_pos[b], Q, KV, hd_this) != 0)
                    return -1;
                memcpy(d->pf_ctx + (size_t)b * O_IN, d->ctx, (size_t)O_IN * sizeof(float));
            }
            if (prefill_matmul(d, lt->o_proj, d->pf_ctx, n, O_IN, D, d->pf_xb))
                return -1;
            for (int b = 0; b < n; b++) {
                add_bias_cached(d, lt->o_bias_f32, lt->o_bias, d->pf_xb + (size_t)b * D, D);
                vec_add(d->pf_x + (size_t)b * D, d->pf_xb + (size_t)b * D, D);
            }
        }
        const float *post_norm = d->norm_weights + (size_t)(2 * l + 1) * D;
        if (lt->post_norm_f32)
            post_norm = lt->post_norm_f32;
        else if (lt->post_norm && vector_f32(&d->model, lt->post_norm, d->pf_norm, D) == 0)
            post_norm = d->pf_norm;
        for (int b = 0; b < n; b++)
            rmsnorm(d->pf_xb + (size_t)b * D, d->pf_x + (size_t)b * D,
                    post_norm, D, d->cfg.rms_eps);
        if (lt->is_moe) {
            if (prefill_moe(d, lt, n, start_pos) != 0) return -1;
        } else if (lt->gate_proj && lt->up_proj && lt->down_proj && I) {
            if (I > d->prefill_max_dim) return -1;
            const QwnTensorDesc *ffn_ws[2] = { lt->gate_proj, lt->up_proj };
            const int ffn_ns[2] = { I, I };
            float *ffn_ys[2] = { d->pf_proj, d->pf_proj2 };
            if (matmul_group(d, 2, ffn_ws, d->pf_xb, n, D, ffn_ns, ffn_ys))
                return -1;
            qwn_silu_mul(d->pf_swiglu, d->pf_proj, d->pf_proj2, n * I);
            d->runtime_metrics.swiglu_calls++;
            d->runtime_metrics.swiglu_elements += (uint64_t)I * (uint64_t)n;
            if (prefill_matmul(d, lt->down_proj, d->pf_swiglu, n, I, D, d->pf_xb))
                return -1;
            for (int b = 0; b < n; b++)
                vec_add(d->pf_x + (size_t)b * D, d->pf_xb + (size_t)b * D, D);
        }
        if (think) {
            const int checkpoint = think->level == QWN_THINK_MEDIUM &&
                (l == d->cfg.layers / 2 || l == (d->cfg.layers * 3) / 4) &&
                (l + 1 < d->cfg.layers);
            if (checkpoint) {
                const float *fn = d->norm_weights +
                                  (size_t)(2 * d->cfg.layers) * D;
                if (d->final_norm_f32)
                    fn = d->final_norm_f32;
                else if (d->final_norm_weight &&
                    vector_f32(&d->model, d->final_norm_weight,
                               d->scratch.row_f32, D) == 0)
                    fn = d->scratch.row_f32;
                for (int b = 0; b < n; b++)
                    rmsnorm(d->pf_xb + (size_t)b * D, d->pf_x + (size_t)b * D,
                            fn, D, d->cfg.rms_eps);
                double lm_started = qwn_decode_wall_seconds();
                if (prefill_lm_head(d, d->pf_xb, n, d->pf_logits) != 0) return -1;
                d->runtime_metrics.intermediate_lm_head_calls += (uint64_t)n;
                d->runtime_metrics.intermediate_lm_head_ms +=
                    (qwn_decode_wall_seconds() - lm_started) * 1000.0;
                int exit_row[128];
                memset(exit_row, 0, sizeof(exit_row));
                int exit_count = 0;
                for (int b = 0; b < n; b++) {
                    float conf = qwn_thinking_compute_confidence(
                        d->pf_logits + (size_t)b * d->cfg.vocab,
                        d->cfg.vocab, think->temp_threshold);
                    d->runtime_metrics.early_exit_decisions++;
                    if (think->confidence_buffer) think->confidence_buffer[l] = conf;
                    int is_last = row_pos[b] == last_pos;
                    if (is_last) {
                        think->last_exit_layer = l;
                        think->last_confidence = conf;
                    }
                    if (conf >= (float)think->early_exit_threshold / 100.0f) {
                        d->runtime_metrics.layers_skipped +=
                            (uint64_t)(d->cfg.layers - (l + 1));
                        exit_row[b] = 1;
                        exit_count++;
                        if (is_last) {
                            memcpy(d->logits,
                                   d->pf_logits + (size_t)b * d->cfg.vocab,
                                   (size_t)d->cfg.vocab * sizeof(float));
                            memcpy(d->x, d->pf_x + (size_t)b * D,
                                   (size_t)D * sizeof(float));
                            memcpy(d->xb, d->pf_xb + (size_t)b * D,
                                   (size_t)D * sizeof(float));
                        }
                    }
                }
                if (exit_count) {
                    any_early_exit = 1;
                    int w = 0;
                    for (int b = 0; b < n; b++) {
                        if (!exit_row[b]) {
                            if (w != b) {
                                memmove(d->pf_x + (size_t)w * D,
                                        d->pf_x + (size_t)b * D,
                                        (size_t)D * sizeof(float));
                                row_pos[w] = row_pos[b];
                            }
                            w++;
                        }
                    }
                    n = w;
                    if (n == 0) break;
                }
            }
        }
    }
    if (batch_logits_out && n > 0) {
        const float *fn = d->norm_weights +
                          (size_t)(2 * d->cfg.layers) * D;
        if (d->final_norm_f32)
            fn = d->final_norm_f32;
        else if (d->final_norm_weight &&
            vector_f32(&d->model, d->final_norm_weight,
                       d->scratch.row_f32, D) == 0)
            fn = d->scratch.row_f32;
        for (int b = 0; b < n; b++)
            rmsnorm(d->pf_xb + (size_t)b * D, d->pf_x + (size_t)b * D,
                    fn, D, d->cfg.rms_eps);
        double lm_started = qwn_decode_wall_seconds();
        if (prefill_lm_head(d, d->pf_xb, n, batch_logits_out) != 0) return -1;
        d->runtime_metrics.final_lm_head_calls += (uint64_t)n;
        d->runtime_metrics.final_lm_head_ms +=
            (qwn_decode_wall_seconds() - lm_started) * 1000.0;
        memcpy(d->logits,
               batch_logits_out + (size_t)(n - 1) * d->cfg.vocab,
               (size_t)d->cfg.vocab * sizeof(float));
        memcpy(d->x, d->pf_x + (size_t)(n - 1) * D, (size_t)D * sizeof(float));
        memcpy(d->xb, d->pf_xb + (size_t)(n - 1) * D, (size_t)D * sizeof(float));
    } else if (think && n > 0) {
        const float *fn = d->norm_weights +
                          (size_t)(2 * d->cfg.layers) * D;
        if (d->final_norm_f32)
            fn = d->final_norm_f32;
        else if (d->final_norm_weight &&
            vector_f32(&d->model, d->final_norm_weight,
                       d->scratch.row_f32, D) == 0)
            fn = d->scratch.row_f32;
        for (int b = 0; b < n; b++)
            rmsnorm(d->pf_xb + (size_t)b * D, d->pf_x + (size_t)b * D,
                    fn, D, d->cfg.rms_eps);
        double lm_started = qwn_decode_wall_seconds();
        if (prefill_lm_head(d, d->pf_xb, n, d->pf_logits) != 0) return -1;
        d->runtime_metrics.final_lm_head_calls += (uint64_t)n;
        d->runtime_metrics.final_lm_head_ms +=
            (qwn_decode_wall_seconds() - lm_started) * 1000.0;
        for (int b = 0; b < n; b++) {
            float conf = qwn_thinking_compute_confidence(
                d->pf_logits + (size_t)b * d->cfg.vocab,
                d->cfg.vocab, think->temp_threshold);
            if (think->confidence_buffer)
                think->confidence_buffer[d->cfg.layers - 1] = conf;
            /* The per-token final tail sets the MTP hidden state for every
             * token that completes; the last completer wins. */
            if (d->mtp_last_hidden)
                memcpy(d->mtp_last_hidden, d->pf_xb + (size_t)b * D,
                       (size_t)D * sizeof(float));
            if (row_pos[b] == last_pos) {
                think->last_exit_layer = d->cfg.layers - 1;
                think->last_confidence = conf;
                memcpy(d->logits,
                       d->pf_logits + (size_t)b * d->cfg.vocab,
                       (size_t)d->cfg.vocab * sizeof(float));
                memcpy(d->x, d->pf_x + (size_t)b * D, (size_t)D * sizeof(float));
                memcpy(d->xb, d->pf_xb + (size_t)b * D, (size_t)D * sizeof(float));
            }
        }
    }
    decoder_record_tokens(d, start_pos, ids, total);
    if (d->use_paged_kv) d->paged_table.num_tokens = final_tokens;
    d->position = start_pos + total;
    if (!any_early_exit && d->prefix_complete_len == start_pos)
        d->prefix_complete_len = start_pos + total;
    return 0;
}

static int prefill_chunk(QwnDecoder *d, const int *ids, int total, int start_pos,
                         QwnThinkingConfig *think) {
    return prefill_chunk_ex(d, ids, total, start_pos, think, NULL, NULL);
}

int qwn_decoder_checkpoint_init(const QwnDecoder *d, QwnDecoderCheckpoint *cp) {
    if (!d || !cp) return -1;
    memset(cp, 0, sizeof(*cp));
    if (d->cfg.is_qwen35 && d->ssm_states && d->ssm_conv_states) {
        cp->ssm_state_bytes = (size_t)d->cfg.layers * d->ssm_state_layer_stride * sizeof(float);
        cp->ssm_conv_bytes = (size_t)d->cfg.layers * d->ssm_conv_layer_stride * sizeof(float);
        cp->ssm_states = (float *)alloc64(cp->ssm_state_bytes);
        cp->ssm_conv_states = (float *)alloc64(cp->ssm_conv_bytes);
        if (!cp->ssm_states || !cp->ssm_conv_states) {
            qwn_decoder_checkpoint_free(cp);
            return -1;
        }
    }
    return 0;
}

void qwn_decoder_checkpoint_free(QwnDecoderCheckpoint *cp) {
    if (!cp) return;
    free64(cp->ssm_states);
    free64(cp->ssm_conv_states);
    memset(cp, 0, sizeof(*cp));
}

void qwn_decoder_checkpoint_save(const QwnDecoder *d, QwnDecoderCheckpoint *cp) {
    if (!d || !cp) return;
    cp->position = d->position;
    cp->paged_num_tokens = d->use_paged_kv ? d->paged_table.num_tokens : d->position;
    if (cp->ssm_states && d->ssm_states && cp->ssm_state_bytes > 0)
        memcpy(cp->ssm_states, d->ssm_states, cp->ssm_state_bytes);
    if (cp->ssm_conv_states && d->ssm_conv_states && cp->ssm_conv_bytes > 0)
        memcpy(cp->ssm_conv_states, d->ssm_conv_states, cp->ssm_conv_bytes);
    cp->is_valid = 1;
}

void *qwn_decoder_ssm_replay_alloc(const QwnDecoder *d, int max_steps) {
    if (!d || !d->cfg.is_qwen35 || max_steps <= 0) return NULL;
    int ssm_layers = 0;
    for (int l = 0; l < d->cfg.layers; l++)
        if (d->layer_cache[l].is_ssm) ssm_layers++;
    if (ssm_layers <= 0) return NULL;
    QwnSsmReplayBuf *rb = (QwnSsmReplayBuf *)calloc(1, sizeof(QwnSsmReplayBuf));
    if (!rb) return NULL;
    rb->max_steps = max_steps;
    rb->ssm_layer_count = ssm_layers;
    rb->inner = d->cfg.ssm_inner;
    rb->groups = d->cfg.ssm_groups;
    rb->layer_indices = (int *)malloc((size_t)ssm_layers * sizeof(int));
    size_t total_slots = (size_t)max_steps * (size_t)ssm_layers;
    rb->qkv = (float *)alloc64(total_slots * (size_t)rb->inner * sizeof(float));
    rb->alpha = (float *)alloc64(total_slots * (size_t)rb->groups * sizeof(float));
    rb->beta = (float *)alloc64(total_slots * (size_t)rb->groups * sizeof(float));
    if (!rb->layer_indices || !rb->qkv || !rb->alpha || !rb->beta) {
        qwn_decoder_ssm_replay_free(rb);
        return NULL;
    }
    int idx = 0;
    for (int l = 0; l < d->cfg.layers; l++)
        if (d->layer_cache[l].is_ssm) rb->layer_indices[idx++] = l;
    return rb;
}

void qwn_decoder_ssm_replay_free(void *replay) {
    QwnSsmReplayBuf *rb = (QwnSsmReplayBuf *)replay;
    if (!rb) return;
    free(rb->layer_indices);
    free64(rb->qkv);
    free64(rb->alpha);
    free64(rb->beta);
    free(rb);
}

static void ssm_replay_state_step(QwnDecoder *d, const QwnLayerTensors *lt,
                                  const float *qkv, const float *alpha,
                                  const float *beta) {
    const int inner = d->cfg.ssm_inner;
    const int state_dim = d->cfg.ssm_state;
    const int groups = d->cfg.ssm_groups;
    const int conv_kernel = d->cfg.ssm_conv_kernel;
    const int layer = (int)(lt - d->layer_cache);
    const int qk = (inner - groups * state_dim) / 2;
    const int vdim = groups * state_dim;
    const float *a = lt->ssm_a_f32 ? lt->ssm_a_f32 : d->pf_norm;
    const float *dt = lt->ssm_dt_f32 ? lt->ssm_dt_f32 : (d->pf_norm + groups);
    const float *convw = lt->ssm_conv_f32 ? lt->ssm_conv_f32 : d->pf_conv;
    if (!lt->ssm_a_f32 && vector_f32(&d->model, lt->ssm_a, d->pf_norm, groups) != 0) return;
    if (!lt->ssm_dt_f32 && vector_f32(&d->model, lt->ssm_dt, d->pf_norm + groups, groups) != 0) return;
    if (!lt->ssm_conv_f32) {
        for (int channel = 0; channel < inner; channel++)
            if (qwn_row_f32(&d->model, lt->ssm_conv1d, channel,
                            d->pf_conv + (size_t)channel * conv_kernel, conv_kernel) != 0) return;
    }
    float *work = d->pf_swiglu;
    memcpy(work, qkv, (size_t)inner * sizeof(float));
    float *conv_state = d->ssm_conv_states + (size_t)layer * d->ssm_conv_layer_stride;
    for (int channel = 0; channel < inner; channel++) {
        const float *weights = convw + (size_t)channel * conv_kernel;
        float *history = conv_state + (size_t)channel * (conv_kernel - 1);
        float sum = work[channel] * weights[conv_kernel - 1];
        for (int i = 0; i < conv_kernel - 1; i++) sum += history[i] * weights[i];
        for (int i = 0; i + 1 < conv_kernel - 1; i++) history[i] = history[i + 1];
        history[conv_kernel - 2] = work[channel];
        work[channel] = sum;
    }
    qwn_silu_inplace(work, inner);
    float *q = work, *k = work + qk, *v = work + 2 * qk;
    const int q_heads = qk / state_dim;
    const int k_head_repeat = groups / q_heads;
    for (int h = 0; h < q_heads; h++) {
        float *qr = q + h * state_dim;
        float *kr = k + h * state_dim;
        double qn = 0.0, kn = 0.0;
        for (int i = 0; i < state_dim; i++) {
            qn += (double)qr[i] * qr[i];
            kn += (double)kr[i] * kr[i];
        }
        float qi = 1.0f / sqrtf((float)qn + 1e-12f);
        float ki = 1.0f / sqrtf((float)kn + 1e-12f);
        for (int i = 0; i < state_dim; i++) { qr[i] *= qi; kr[i] *= ki; }
    }
    float *state_base = d->ssm_states + (size_t)layer * d->ssm_state_layer_stride;
    const float inv_sqrt_dim = 1.0f / sqrtf((float)state_dim);
    const int use_avx512 = qwn_decode_use_avx512();
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(groups > 1)
#endif
    for (int h = 0; h < groups; h++) {
        const int kh = k_head_repeat > 0 ? h / k_head_repeat : (h % q_heads);
        const float *qr = q + kh * state_dim;
        const float *kr = k + kh * state_dim;
        const float *vr = v + h * state_dim;
        float dummy_out[256];
        float *s = state_base + (size_t)h * state_dim * state_dim;
        float decay_arg = alpha[h] + dt[h];
        float decay = expf(fmaxf(-60.0f, fminf(20.0f, a[h] * qwn_softplus(decay_arg))));
        float b = qwn_sigmoid(beta[h]);
        if (state_dim <= 256)
            gdn_update_head(s, state_dim, kr, qr, vr, decay, b, inv_sqrt_dim, dummy_out, use_avx512);
    }
    (void)vdim;
}

static void decoder_rewind_kv_caches(QwnDecoder *d, int target_pos, int target_paged) {
    d->position = target_pos;
    if (d->prefix_complete_len > target_pos) d->prefix_complete_len = target_pos;
    if (d->use_paged_kv) {
        int keep_blocks = (target_paged + QWN_PAGE_BLOCK_SIZE - 1) / QWN_PAGE_BLOCK_SIZE;
        while (d->paged_table.block_count > keep_blocks) {
            d->paged_table.block_count--;
            qwn_kv_pool_free_block(&d->paged_kv, d->paged_table.block_ids[d->paged_table.block_count]);
        }
        d->paged_table.num_tokens = target_paged;
    }
    if (d->use_q8_kv && d->q8_layers) {
        for (int l = 0; l < d->cfg.layers; l++) {
            d->q8_layers[l].n_tokens = target_pos;
            d->q8_layers[l].contract.valid_token_count = (uint32_t)target_pos;
        }
    }
    if (d->use_turboquant && d->turboquant_layers) {
        for (int l = 0; l < d->cfg.layers; l++)
            d->turboquant_layers[l].n_tokens = target_pos;
    }
    if (d->use_turboquant_paper && d->turboquant_paper_layers) {
        for (int l = 0; l < d->cfg.layers; l++)
            d->turboquant_paper_layers[l].n_tokens = target_pos;
    }
}

int qwn_decoder_checkpoint_restore_prefix(QwnDecoder *d,
                                          const QwnDecoderCheckpoint *cp,
                                          const void *ssm_replay_ptr,
                                          int keep_tokens) {
    if (!d || !cp || !cp->is_valid || keep_tokens < 0) return -1;
    int target_pos = cp->position + keep_tokens;
    int target_paged = cp->paged_num_tokens + keep_tokens;
    decoder_rewind_kv_caches(d, target_pos, target_paged);
    if (cp->ssm_states && d->ssm_states && cp->ssm_state_bytes > 0)
        memcpy(d->ssm_states, cp->ssm_states, cp->ssm_state_bytes);
    if (cp->ssm_conv_states && d->ssm_conv_states && cp->ssm_conv_bytes > 0)
        memcpy(d->ssm_conv_states, cp->ssm_conv_states, cp->ssm_conv_bytes);
    const QwnSsmReplayBuf *rb = (const QwnSsmReplayBuf *)ssm_replay_ptr;
    if (d->cfg.is_qwen35 && keep_tokens > 0 && rb && keep_tokens <= rb->step_count) {
        for (int s = 0; s < rb->ssm_layer_count; s++) {
            const QwnLayerTensors *lt = &d->layer_cache[rb->layer_indices[s]];
            for (int b = 0; b < keep_tokens; b++) {
                size_t idx = (size_t)b * (size_t)rb->ssm_layer_count + (size_t)s;
                ssm_replay_state_step(d, lt,
                                      rb->qkv + idx * (size_t)rb->inner,
                                      rb->alpha + idx * (size_t)rb->groups,
                                      rb->beta + idx * (size_t)rb->groups);
            }
        }
    }
    return 0;
}

int qwn_decoder_verify_batch(QwnDecoder *d, const int *tokens, int count,
                             float *logits_out, void *ssm_replay) {
    if (!d || !tokens || count <= 0 || !logits_out) return -1;
    if (d->position + count > d->cfg.max_ctx) return -1;
    if (count == 1) {
        const float *l = NULL;
        if (qwn_decoder_forward(d, tokens[0], &l) != 0) return -1;
        memcpy(logits_out, l, (size_t)d->cfg.vocab * sizeof(float));
        return 0;
    }
    int can_batch = !d->qwn_cuda.available && !d->use_turboquant_paper &&
                    d->prefill_batch >= 2 && d->pf_x && count <= d->prefill_capacity &&
                    (d->use_paged_kv || d->use_q8_kv || d->use_turboquant) &&
                    (!decoder_has_moe(d) || d->pf_moe_slots != NULL);
    if (can_batch && d->cfg.is_qwen35) {
        int vdim = d->cfg.ssm_groups * d->cfg.ssm_state;
        if (vdim <= 0 || vdim > d->prefill_max_dim ||
            d->cfg.ssm_inner > d->prefill_max_dim ||
            d->cfg.ssm_inner * d->cfg.ssm_conv_kernel > d->prefill_max_dim * 4)
            can_batch = 0;
    }
    if (can_batch) {
        return prefill_chunk_ex(d, tokens, count, d->position, NULL,
                                logits_out, (QwnSsmReplayBuf *)ssm_replay);
    }
    for (int i = 0; i < count; i++) {
        const float *l = NULL;
        if (qwn_decoder_forward(d, tokens[i], &l) != 0) return -1;
        memcpy(logits_out + (size_t)i * (size_t)d->cfg.vocab,
               l, (size_t)d->cfg.vocab * sizeof(float));
    }
    return 0;
}

int qwn_prefix_anchor_init(const QwnDecoder *d, QwnPrefixAnchor *anchor) {
    if (!d || !anchor) return -1;
    memset(anchor, 0, sizeof(*anchor));
    return qwn_decoder_checkpoint_init(d, &anchor->cp);
}

void qwn_prefix_anchor_free(QwnPrefixAnchor *anchor) {
    if (!anchor) return;
    qwn_decoder_checkpoint_free(&anchor->cp);
    free(anchor->tokens);
    memset(anchor, 0, sizeof(*anchor));
}

void qwn_prefix_anchor_capture(const QwnDecoder *d, QwnPrefixAnchor *anchor) {
    if (!d || !anchor || d->position <= 0) return;
    if (d->prefix_complete_len < d->position) return;
    if (!d->token_history || d->position > d->token_history_cap) return;
    if (d->position > anchor->cap) {
        int *buf = (int *)realloc(anchor->tokens, (size_t)d->position * sizeof(int));
        if (!buf) return;
        anchor->tokens = buf;
        anchor->cap = d->position;
    }
    memcpy(anchor->tokens, d->token_history, (size_t)d->position * sizeof(int));
    anchor->token_count = d->position;
    qwn_decoder_checkpoint_save(d, &anchor->cp);
}

int qwn_decoder_prepare_prefix_resume(QwnDecoder *d,
                                      const int *prompt, int prompt_count,
                                      QwnPrefixAnchor *anchor,
                                      int *out_reused_tokens) {
    if (out_reused_tokens) *out_reused_tokens = 0;
    if (!d || !prompt || prompt_count <= 0) return -1;
    if (anchor) anchor->next_capture_pos = 0;
    if (d->runtime_config.no_resume || d->qwn_cuda.resident_active) {
        qwn_decoder_reset(d);
        return 0;
    }
    int max_reuse = prompt_count - 1;
    if (max_reuse <= 0) {
        qwn_decoder_reset(d);
        return 0;
    }
    int hist_len = (d->token_history && d->position > 0 && d->position <= d->token_history_cap)
                   ? d->position : 0;
    if (hist_len > d->prefix_complete_len) hist_len = d->prefix_complete_len;
    int lcp = 0;
    while (lcp < max_reuse && lcp < hist_len && d->token_history[lcp] == prompt[lcp])
        lcp++;

    if (lcp > 0 && lcp == d->position) {
        if (out_reused_tokens) *out_reused_tokens = lcp;
        return 0;
    }

    int anchor_match = 0;
    if (anchor && anchor->cp.is_valid && anchor->tokens &&
        anchor->cp.position > 0 && anchor->cp.position <= anchor->token_count &&
        anchor->cp.position <= max_reuse) {
        int m = 0;
        while (m < anchor->cp.position && anchor->tokens[m] == prompt[m]) m++;
        if (m == anchor->cp.position) anchor_match = m;
    }

    if (!d->cfg.is_qwen35) {
        if (anchor_match > lcp) {
            if (qwn_decoder_checkpoint_restore_prefix(d, &anchor->cp, NULL, 0) == 0) {
                decoder_record_tokens(d, 0, anchor->tokens, anchor_match);
                if (out_reused_tokens) *out_reused_tokens = anchor_match;
                return 0;
            }
        }
        if (lcp > 0) {
            decoder_rewind_kv_caches(d, lcp, lcp);
            if (out_reused_tokens) *out_reused_tokens = lcp;
            return 0;
        }
    } else {
        if (anchor_match > 0) {
            if (qwn_decoder_checkpoint_restore_prefix(d, &anchor->cp, NULL, 0) == 0) {
                decoder_record_tokens(d, 0, anchor->tokens, anchor_match);
                if (out_reused_tokens) *out_reused_tokens = anchor_match;
                return 0;
            }
        }
        if (anchor && lcp > 0) {
            anchor->next_capture_pos = lcp;
        }
    }

    qwn_decoder_reset(d);
    return 0;
}

int qwn_decoder_prefill(QwnDecoder *d, const int *tokens, int count) {
    if (!d || !tokens || count <= 0) return -1;
    int skip = d->pending_resume_offset;
    QwnPrefixAnchor *anc = (QwnPrefixAnchor *)d->pending_anchor;
    d->pending_resume_offset = 0;
    d->pending_anchor = NULL;
    if (skip < 0 || skip >= count || d->qwn_cuda.resident_active) skip = 0;
    if (anc && !d->qwn_cuda.resident_active &&
        anc->next_capture_pos > skip && anc->next_capture_pos < count) {
        int split = anc->next_capture_pos;
        anc->next_capture_pos = 0;
        if (qwn_decoder_prefill(d, tokens + skip, split - skip) != 0) return -1;
        qwn_prefix_anchor_capture(d, anc);
        return qwn_decoder_prefill(d, tokens + split, count - split);
    }
    if (skip > 0) {
        tokens += skip;
        count -= skip;
    }
    if (d->qwn_cuda.resident_active && d->qwn_cuda.resident_prefill) {
        if (d->position + count > d->cfg.max_ctx) return -1;
        QwnCudaTelemetry telemetry;
        memset(&telemetry, 0, sizeof(telemetry));
        qwn_cuda_abi_header_init(&telemetry.header, (uint32_t)sizeof(telemetry));
        if (d->qwn_cuda.resident_prefill(
                &d->qwn_cuda.context, &d->qwn_cuda.resident,
                (const int32_t *)tokens, (uint32_t)count, (uint32_t)d->cfg.layers,
                1, d->logits, NULL, &telemetry) != QWN_CUDA_STATUS_OK)
            return -1;
        qwn_cuda_sync_telemetry(d, &telemetry);
        decoder_record_tokens(d, d->position, tokens, count);
        if (d->prefix_complete_len == d->position)
            d->prefix_complete_len = d->position + count;
        d->position += count;
        d->runtime_metrics.prefill_batch_calls++;
        d->runtime_metrics.prefill_batch_tokens += (uint64_t)count;
        d->runtime_metrics.prefill_batch_size = d->prefill_batch > 1 ? d->prefill_batch : 64;
        snprintf(d->runtime_metrics.prefill_batch_mode,
                 sizeof(d->runtime_metrics.prefill_batch_mode), "cuda-resident");
        d->runtime_metrics.final_lm_head_calls++;
        if (d->startup_metrics.first_real_forward_ms <= 0.0 &&
            d->startup_started_seconds > 0.0)
            d->startup_metrics.first_real_forward_ms =
                (qwn_decode_wall_seconds() - d->startup_started_seconds) * 1000.0;
        return 0;
    }
    if (count == 1) {
        const float *logits = NULL;
        return qwn_decoder_forward(d, tokens[0], &logits);
    }
    d->runtime_metrics.prefill_batch_calls = 0;
    d->runtime_metrics.prefill_batch_tokens = 0;
    if (d->prefill_batch < 2) {
        snprintf(d->runtime_metrics.prefill_batch_mode,
                 sizeof(d->runtime_metrics.prefill_batch_mode), "off");
        for (int i = 0; i < count; i++) {
            const float *logits = NULL;
            if (qwn_decoder_forward(d, tokens[i], &logits) != 0) return -1;
        }
        return 0;
    }
    const char *reason = NULL;
    if (d->use_turboquant_paper) {
        /* The paper cache's per-token reference attention is already the
         * bottleneck; the batch path is measurably slower (11.7 s vs 8.8 s
         * for 24 tokens), so keep it on the per-token path. */
        reason = "paper-kv";
    } else if (d->use_q8_kv || d->use_turboquant) {
        if (d->qwn_cuda.available) reason = "quantized-kv-cuda";
        else if ((d->use_q8_kv && !d->q8_layers) ||
                 (d->use_turboquant && !d->turboquant_layers))
            reason = "quantized-kv-unavailable";
    } else if (!d->use_paged_kv) reason = "paged-kv-unavailable";
    if (!reason && (!d->pf_x || d->prefill_capacity < 2)) reason = "no-workspace";
    if (!reason && decoder_has_moe(d) && !d->pf_moe_slots) reason = "moe-workspace";
    if (!reason && d->position + count > d->cfg.max_ctx) reason = "context-limit";
    if (!reason) {
        if (!reason && d->cfg.is_qwen35) {
            int vdim = d->cfg.ssm_groups * d->cfg.ssm_state;
            if (vdim <= 0 || vdim > d->prefill_max_dim ||
                d->cfg.ssm_inner > d->prefill_max_dim ||
                d->cfg.ssm_inner * d->cfg.ssm_conv_kernel > d->prefill_max_dim * 4)
                reason = "ssm-shape";
        }
    }
    if (reason) {
        if (strcmp(d->runtime_metrics.prefill_batch_mode, reason) != 0) {
            snprintf(d->runtime_metrics.prefill_batch_mode,
                     sizeof(d->runtime_metrics.prefill_batch_mode), "%s", reason);
            fprintf(stderr, "[prefill] batch disabled (%s); per-token prefill stays active.\n",
                    reason);
        }
        for (int i = 0; i < count; i++) {
            const float *logits = NULL;
            if (qwn_decoder_forward(d, tokens[i], &logits) != 0) return -1;
        }
        return 0;
    }
    int chunk = d->prefill_batch;
    if (chunk > d->prefill_capacity) chunk = d->prefill_capacity;
    if (chunk < 2) {
        for (int i = 0; i < count; i++) {
            const float *logits = NULL;
            if (qwn_decoder_forward(d, tokens[i], &logits) != 0) return -1;
        }
        return 0;
    }
    const int start = d->position;
    for (int off = 0; off < count; off += chunk) {
        int n = count - off;
        if (n > chunk) n = chunk;
        if (prefill_chunk(d, tokens + off, n, start + off, NULL) != 0) return -1;
        d->runtime_metrics.prefill_batch_calls++;
        d->runtime_metrics.prefill_batch_tokens += (uint64_t)n;
    }
    snprintf(d->runtime_metrics.prefill_batch_mode,
             sizeof(d->runtime_metrics.prefill_batch_mode), "q8-chunk");
    d->runtime_metrics.prefill_batch_size = chunk;
    int last_n = count % chunk;
    if (last_n == 0) last_n = chunk;
    memcpy(d->x, d->pf_x + (size_t)(last_n - 1) * d->cfg.hidden,
           (size_t)d->cfg.hidden * sizeof(float));
    d->position = start + count - 1;
    const float *final_norm = d->norm_weights +
                              (size_t)(2 * d->cfg.layers) * d->cfg.hidden;
    if (d->final_norm_f32)
        final_norm = d->final_norm_f32;
    else if (d->final_norm_weight &&
        vector_f32(&d->model, d->final_norm_weight, d->pf_norm, d->cfg.hidden) == 0)
        final_norm = d->pf_norm;
    rmsnorm(d->xb, d->x, final_norm, d->cfg.hidden, d->cfg.rms_eps);
    if (d->mtp_last_hidden)
        memcpy(d->mtp_last_hidden, d->xb,
               (size_t)d->cfg.hidden * sizeof(float));
    double lm_started = qwn_decode_wall_seconds();
    int lm_rc = matmul(d, d->lm_head_weight, d->xb, d->cfg.hidden,
                       d->cfg.vocab, d->logits);
    d->runtime_metrics.final_lm_head_calls++;
    d->runtime_metrics.final_lm_head_ms +=
        (qwn_decode_wall_seconds() - lm_started) * 1000.0;
    if (lm_rc != 0) return -1;
    d->position = start + count;
    if (d->startup_metrics.first_real_forward_ms <= 0.0 &&
        d->startup_started_seconds > 0.0)
        d->startup_metrics.first_real_forward_ms =
            (qwn_decode_wall_seconds() - d->startup_started_seconds) * 1000.0;
    return 0;
}

int qwn_decoder_generate_resumed(QwnDecoder *d, const int *prompt, int prompt_count,
                                 int resume_reused,
                                 int max_new_tokens, float temperature, float top_p,
                                 QwnPrefixAnchor *anchor,
                                 void (*callback)(const char *, int, void *), void *opaque) {
    if (!d) return -1;
    d->pending_resume_offset = resume_reused > 0 ? resume_reused : 0;
    d->pending_anchor = anchor;
    int rc = qwn_decoder_generate(d, prompt, prompt_count, max_new_tokens,
                                  temperature, top_p, callback, opaque);
    d->pending_resume_offset = 0;
    d->pending_anchor = NULL;
    return rc;
}

int qwn_decoder_prefill_thinking(QwnDecoder *d, const int *tokens, int count,
                                 QwnThinkingConfig *config) {
    if (!d || !tokens || count <= 0 || !config) return -1;
    int skip = d->pending_resume_offset;
    QwnPrefixAnchor *anc = (QwnPrefixAnchor *)d->pending_anchor;
    d->pending_resume_offset = 0;
    d->pending_anchor = NULL;
    if (skip < 0 || skip >= count || d->qwn_cuda.resident_active) skip = 0;
    if (anc && !d->qwn_cuda.resident_active &&
        anc->next_capture_pos > skip && anc->next_capture_pos < count) {
        int split = anc->next_capture_pos;
        anc->next_capture_pos = 0;
        if (qwn_decoder_prefill_thinking(d, tokens + skip, split - skip, config) != 0) return -1;
        qwn_prefix_anchor_capture(d, anc);
        return qwn_decoder_prefill_thinking(d, tokens + split, count - split, config);
    }
    if (skip > 0) {
        tokens += skip;
        count -= skip;
    }
    if (config->level == QWN_THINK_LOW) {
        fprintf(stderr, "thinking_level=low is disabled: partial-layer truncation is unsupported\n");
        return -1;
    }
    if (d->qwn_cuda.resident_active && d->qwn_cuda.resident_prefill) {
        if (d->position + count > d->cfg.max_ctx) return -1;
        uint32_t max_layers = (uint32_t)d->cfg.layers;
        QwnCudaTelemetry telemetry;
        memset(&telemetry, 0, sizeof(telemetry));
        qwn_cuda_abi_header_init(&telemetry.header, (uint32_t)sizeof(telemetry));
        if (d->qwn_cuda.resident_prefill(
                &d->qwn_cuda.context, &d->qwn_cuda.resident,
                (const int32_t *)tokens, (uint32_t)count, max_layers,
                1, d->logits, NULL, &telemetry) != QWN_CUDA_STATUS_OK)
            return -1;
        qwn_cuda_sync_telemetry(d, &telemetry);
        decoder_record_tokens(d, d->position, tokens, count);
        if (d->prefix_complete_len == d->position)
            d->prefix_complete_len = d->position + count;
        d->position += count;
        d->runtime_metrics.prefill_batch_calls++;
        d->runtime_metrics.prefill_batch_tokens += (uint64_t)count;
        d->runtime_metrics.prefill_batch_size = d->prefill_batch > 1 ? d->prefill_batch : 64;
        snprintf(d->runtime_metrics.prefill_batch_mode,
                 sizeof(d->runtime_metrics.prefill_batch_mode), "cuda-resident");
        d->runtime_metrics.final_lm_head_calls++;
        config->last_exit_layer = (int)max_layers - 1;
        config->last_confidence = qwn_thinking_compute_confidence(
            d->logits, d->cfg.vocab, config->temp_threshold);
        if (config->confidence_buffer && config->last_exit_layer >= 0 &&
            config->last_exit_layer < d->cfg.layers)
            config->confidence_buffer[config->last_exit_layer] = config->last_confidence;
        if ((int)max_layers < d->cfg.layers)
            d->runtime_metrics.layers_skipped +=
                (uint64_t)count * (uint64_t)(d->cfg.layers - (int)max_layers);
        if (d->startup_metrics.first_real_forward_ms <= 0.0 &&
            d->startup_started_seconds > 0.0)
            d->startup_metrics.first_real_forward_ms =
                (qwn_decode_wall_seconds() - d->startup_started_seconds) * 1000.0;
        return 0;
    }
    if (count == 1) {
        const float *logits = NULL;
        return qwn_decoder_forward_thinking(d, tokens[0], &logits, config);
    }
    d->runtime_metrics.prefill_batch_calls = 0;
    d->runtime_metrics.prefill_batch_tokens = 0;
    if (d->prefill_batch < 2) {
        snprintf(d->runtime_metrics.prefill_batch_mode,
                 sizeof(d->runtime_metrics.prefill_batch_mode), "off");
        for (int i = 0; i < count; i++) {
            const float *logits = NULL;
            if (qwn_decoder_forward_thinking(d, tokens[i], &logits, config) != 0)
                return -1;
        }
        return 0;
    }
    const char *reason = NULL;
    if (d->use_turboquant_paper) {
        /* The paper cache's per-token reference attention is already the
         * bottleneck; the batch path is measurably slower (11.7 s vs 8.8 s
         * for 24 tokens), so keep it on the per-token path. */
        reason = "paper-kv";
    } else if (d->use_q8_kv || d->use_turboquant) {
        if (d->qwn_cuda.available) reason = "quantized-kv-cuda";
        else if ((d->use_q8_kv && !d->q8_layers) ||
                 (d->use_turboquant && !d->turboquant_layers))
            reason = "quantized-kv-unavailable";
    } else if (!d->use_paged_kv) reason = "paged-kv-unavailable";
    if (!reason && (!d->pf_x || d->prefill_capacity < 2)) reason = "no-workspace";
    if (!reason && decoder_has_moe(d) && !d->pf_moe_slots) reason = "moe-workspace";
    if (!reason && d->position + count > d->cfg.max_ctx) reason = "context-limit";
    if (!reason) {
        if (!reason && d->cfg.is_qwen35) {
            int vdim = d->cfg.ssm_groups * d->cfg.ssm_state;
            if (vdim <= 0 || vdim > d->prefill_max_dim ||
                d->cfg.ssm_inner > d->prefill_max_dim ||
                d->cfg.ssm_inner * d->cfg.ssm_conv_kernel > d->prefill_max_dim * 4)
                reason = "ssm-shape";
        }
        if (!reason) {
            size_t rows = (size_t)d->prefill_capacity;
            size_t vocab = (size_t)d->cfg.vocab;
            if (!d->lm_head_weight || vocab < 1 ||
                rows > SIZE_MAX / (vocab * sizeof(float))) {
                reason = "thinking-workspace";
            } else if (!d->pf_logits) {
                d->pf_logits = (float *)alloc64(rows * vocab * sizeof(float));
                if (!d->pf_logits) reason = "thinking-workspace";
            }
        }
    }
    if (reason) {
        if (strcmp(d->runtime_metrics.prefill_batch_mode, reason) != 0) {
            snprintf(d->runtime_metrics.prefill_batch_mode,
                     sizeof(d->runtime_metrics.prefill_batch_mode), "%s", reason);
            fprintf(stderr, "[prefill] thinking batch disabled (%s); per-token prefill stays active.\n",
                    reason);
        }
        for (int i = 0; i < count; i++) {
            const float *logits = NULL;
            if (qwn_decoder_forward_thinking(d, tokens[i], &logits, config) != 0)
                return -1;
        }
        return 0;
    }
    int chunk = d->prefill_batch;
    if (chunk > d->prefill_capacity) chunk = d->prefill_capacity;
    const int start = d->position;
    for (int off = 0; off < count; off += chunk) {
        int n = count - off;
        if (n > chunk) n = chunk;
        if (prefill_chunk(d, tokens + off, n, start + off, config) != 0)
            return -1;
        d->runtime_metrics.prefill_batch_calls++;
        d->runtime_metrics.prefill_batch_tokens += (uint64_t)n;
    }
    snprintf(d->runtime_metrics.prefill_batch_mode,
             sizeof(d->runtime_metrics.prefill_batch_mode), "q8-chunk-think");
    d->runtime_metrics.prefill_batch_size = chunk;
    if (d->startup_metrics.first_real_forward_ms <= 0.0 &&
        d->startup_started_seconds > 0.0)
        d->startup_metrics.first_real_forward_ms =
            (qwn_decode_wall_seconds() - d->startup_started_seconds) * 1000.0;
    return 0;
}

int qwn_decoder_generate(QwnDecoder *d,const int *prompt,int prompt_count,
                         int max_new_tokens,float temperature,float top_p,
                         void(*callback)(const char*,int,void*),void *opaque){
    const float *logits=NULL;int token=-1;
    double request_started = qwn_decode_wall_seconds();
    double prefill_started = request_started;
    memset(&d->generation_metrics, 0, sizeof(d->generation_metrics));
    d->generation_metrics.prompt_tokens = prompt_count;
    if (d->qwn_cuda.resident_active && d->qwn_cuda.resident_prefill &&
        d->qwn_cuda.resident_forward_greedy && temperature <= 0.0f &&
        prompt_count > 0) {
        QwnCudaTelemetry telemetry;
        memset(&telemetry, 0, sizeof(telemetry));
        qwn_cuda_abi_header_init(&telemetry.header, (uint32_t)sizeof(telemetry));
        if (d->position + prompt_count > d->cfg.max_ctx) return -1;
        if (d->qwn_cuda.resident_prefill(
                &d->qwn_cuda.context, &d->qwn_cuda.resident,
                (const int32_t *)prompt, (uint32_t)prompt_count,
                (uint32_t)d->cfg.layers, 0, NULL, &token, &telemetry) != QWN_CUDA_STATUS_OK)
            return -1;
        d->position += prompt_count;
        d->runtime_metrics.prefill_batch_calls++;
        d->runtime_metrics.prefill_batch_tokens += (uint64_t)prompt_count;
        snprintf(d->runtime_metrics.prefill_batch_mode,
                 sizeof(d->runtime_metrics.prefill_batch_mode), "cuda-resident");
        d->runtime_metrics.final_lm_head_calls++;
        double decode_started = qwn_decode_wall_seconds();
        d->generation_metrics.prefill_ms = (decode_started - prefill_started) * 1000.0;
        int generated = 0;
        double first_token_at = 0.0;
        for (int step = 0; step < max_new_tokens; step++) {
            if (qwn_is_stop_token(&d->cfg, token)) break;
            if (first_token_at == 0.0) first_token_at = qwn_decode_wall_seconds();
            if (callback) {
                char text[512];
                int n = tok_decode(&d->tokenizer, &token, 1, text, sizeof(text) - 1);
                if (n > 0) callback(text, n, opaque);
            }
            generated++;
            if (d->position >= d->cfg.max_ctx) break;
            if (d->qwn_cuda.resident_forward_greedy(
                    &d->qwn_cuda.context, &d->qwn_cuda.resident,
                    (int32_t)token, (uint32_t)d->cfg.layers, -1, -1,
                    1.0f, 1.0f, &token, NULL, NULL, &telemetry) != QWN_CUDA_STATUS_OK)
                return -1;
            d->position++;
            d->runtime_metrics.final_lm_head_calls++;
        }
        qwn_cuda_sync_telemetry(d, &telemetry);
        double finished = qwn_decode_wall_seconds();
        d->generation_metrics.generated_tokens = generated;
        d->generation_metrics.first_token_ms = first_token_at > 0.0 ?
            (first_token_at - request_started) * 1000.0 : 0.0;
        d->generation_metrics.decode_wall_ms = generated > 0 ?
            (finished - decode_started) * 1000.0 : 0.0;
        if (d->startup_metrics.first_real_forward_ms <= 0.0 &&
            d->startup_started_seconds > 0.0)
            d->startup_metrics.first_real_forward_ms =
                (qwn_decode_wall_seconds() - d->startup_started_seconds) * 1000.0;
        qwn_decoder_refresh_runtime_metrics(d);
        return generated;
    }
    if(qwn_decoder_prefill(d,prompt,prompt_count)!=0)return -1;
    logits = d->logits;
    double decode_started = qwn_decode_wall_seconds();
    d->generation_metrics.prefill_ms = (decode_started - prefill_started) * 1000.0;
    int generated=0;
    double first_token_at = 0.0;
    for(int step=0;step<max_new_tokens;step++){
        double sampling_started = qwn_decode_wall_seconds();
        token=sample_token(logits,d->cfg.vocab,temperature,top_p,&d->rng_state);
        d->generation_metrics.sampling_ms +=
            (qwn_decode_wall_seconds() - sampling_started) * 1000.0;
        if(qwn_is_stop_token(&d->cfg, token))break;
        if (first_token_at == 0.0) first_token_at = qwn_decode_wall_seconds();
        if(callback) {
            char text[512];
            int n = tok_decode(&d->tokenizer, &token, 1, text, sizeof(text)-1);
            if(n > 0) callback(text, n, opaque);
        }
        generated++;
        if(qwn_decoder_forward(d,token,&logits)!=0)return -1;
    }
    double finished = qwn_decode_wall_seconds();
    d->generation_metrics.generated_tokens = generated;
    d->generation_metrics.first_token_ms = first_token_at > 0.0 ?
        (first_token_at - request_started) * 1000.0 : 0.0;
    d->generation_metrics.decode_wall_ms = generated > 0 ?
        (finished - decode_started) * 1000.0 : 0.0;
    qwn_decoder_refresh_runtime_metrics(d);
    return generated;
}
