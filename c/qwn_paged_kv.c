#include "qwn_paged_kv.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _WIN32
#include <malloc.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(_OPENMP)
#include <omp.h>
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && defined(__F16C__) && (defined(__clang__) || defined(__GNUC__))
#define QWN_PKV_AVX512_COMPILED 1
#else
#define QWN_PKV_AVX512_COMPILED 0
#endif

static float half_to_float(uint16_t h) {
    uint32_t sign = (h >> 15) & 1, exp = (h >> 10) & 31, mant = h & 1023, bits;
    if (exp == 0) bits = sign << 31;
    else if (exp == 31) bits = (sign << 31) | 0x7f800000u | (mant << 13);
    else bits = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
    float f; memcpy(&f, &bits, 4); return f;
}

static uint16_t float_to_half(float f) {
    uint32_t b; memcpy(&b, &f, 4);
    uint32_t sign = b >> 31, exp = (b >> 23) & 255, mant = b & 0x7fffff;
    if (exp == 255) return (uint16_t)((sign << 15) | 0x7c00 | !!mant);
    int e = (int)exp - 127 + 15;
    if (e <= 0) return (uint16_t)(sign << 15);
    if (e >= 31) return (uint16_t)((sign << 15) | 0x7c00);
    return (uint16_t)((sign << 15) | ((uint32_t)e << 10) | (mant >> 13));
}

static void *kv_page_alloc(size_t bytes) {
#ifdef _WIN32
    return _aligned_malloc(bytes, QWN_KV_PAGE_BYTES);
#else
    void *ptr = NULL;
    return posix_memalign(&ptr, QWN_KV_PAGE_BYTES, bytes) == 0 ? ptr : NULL;
#endif
}

int qwn_kv_pool_init(QwnKVBlockPool *pool, int total_blocks, int layers, int kv_heads, int head_dim) {
    if (!pool || total_blocks < 1 || layers < 1 || kv_heads < 1 || head_dim < 1) return -1;
    memset(pool, 0, sizeof(*pool));
    pool->total_blocks = total_blocks;
    pool->layers = layers;
    pool->kv_heads = kv_heads;
    pool->head_dim = head_dim;

    if ((size_t)layers > SIZE_MAX / (size_t)kv_heads ||
        (size_t)layers * (size_t)kv_heads > SIZE_MAX / QWN_PAGE_BLOCK_SIZE ||
        (size_t)layers * (size_t)kv_heads * QWN_PAGE_BLOCK_SIZE >
            SIZE_MAX / (size_t)head_dim) return -1;
    size_t elems_per_block = (size_t)layers * kv_heads * QWN_PAGE_BLOCK_SIZE * head_dim;
    if (elems_per_block > SIZE_MAX / (size_t)total_blocks) {
        return -1;
    }
    size_t total_elems = (size_t)total_blocks * elems_per_block;
    if (total_elems > SIZE_MAX / sizeof(uint16_t) ||
        (size_t)total_blocks > SIZE_MAX / sizeof(int)) return -1;
    pool->block_bytes = elems_per_block * sizeof(uint16_t);

    pool->key_data = (uint16_t *)kv_page_alloc(total_elems * sizeof(uint16_t));
    pool->val_data = (uint16_t *)kv_page_alloc(total_elems * sizeof(uint16_t));
    pool->free_stack = (int *)malloc((size_t)total_blocks * sizeof(int));

    if (!pool->key_data || !pool->val_data || !pool->free_stack) {
        qwn_kv_pool_free(pool);
        return -1;
    }
    memset(pool->key_data, 0, total_elems * sizeof(uint16_t));
    memset(pool->val_data, 0, total_elems * sizeof(uint16_t));

    /* Initialize free stack with all block indices */
    for (int i = 0; i < total_blocks; i++) {
        pool->free_stack[i] = total_blocks - 1 - i;
    }
    pool->free_top = total_blocks;
    return 0;
}

void qwn_kv_pool_free(QwnKVBlockPool *pool) {
    if (!pool) return;
#ifdef _WIN32
    _aligned_free(pool->key_data);
    _aligned_free(pool->val_data);
#else
    free(pool->key_data);
    free(pool->val_data);
#endif
    free(pool->free_stack);
    free(pool->flash_part_m);
    free(pool->flash_part_l);
    free(pool->flash_part_o);
    free(pool->flash_qs);
    memset(pool, 0, sizeof(*pool));
}

int qwn_kv_pool_alloc_block(QwnKVBlockPool *pool) {
    if (!pool || pool->free_top <= 0) return -1;
    return pool->free_stack[--pool->free_top];
}

void qwn_kv_pool_free_block(QwnKVBlockPool *pool, int block_id) {
    if (!pool || block_id < 0 || block_id >= pool->total_blocks || pool->free_top >= pool->total_blocks) return;
    pool->free_stack[pool->free_top++] = block_id;
}

int qwn_block_table_init(QwnBlockTable *bt, int req_id, int initial_capacity) {
    if (!bt) return -1;
    memset(bt, 0, sizeof(*bt));
    bt->req_id = req_id;
    bt->block_capacity = initial_capacity > 4 ? initial_capacity : 4;
    bt->block_ids = (int *)malloc((size_t)bt->block_capacity * sizeof(int));
    if (!bt->block_ids) return -1;
    return 0;
}

int qwn_block_table_append_token(QwnKVBlockPool *pool, QwnBlockTable *bt) {
    if (!pool || !bt) return -1;
    int cur_tokens = bt->num_tokens;
    int required_blocks = (cur_tokens + 1 + QWN_PAGE_BLOCK_SIZE - 1) / QWN_PAGE_BLOCK_SIZE;

    if (required_blocks > bt->block_count) {
        int new_block = qwn_kv_pool_alloc_block(pool);
        if (new_block < 0) return -1; /* Out of physical KV blocks */

        if (bt->block_count >= bt->block_capacity) {
            int new_cap = bt->block_capacity * 2;
            int *new_arr = (int *)realloc(bt->block_ids, (size_t)new_cap * sizeof(int));
            if (!new_arr) {
                qwn_kv_pool_free_block(pool, new_block);
                return -1;
            }
            bt->block_ids = new_arr;
            bt->block_capacity = new_cap;
        }
        bt->block_ids[bt->block_count++] = new_block;
    }
    bt->num_tokens++;
    return 0;
}

void qwn_block_table_free(QwnKVBlockPool *pool, QwnBlockTable *bt) {
    if (!bt) return;
    if (pool && bt->block_ids) {
        for (int i = 0; i < bt->block_count; i++) {
            qwn_kv_pool_free_block(pool, bt->block_ids[i]);
        }
    }
    free(bt->block_ids);
    memset(bt, 0, sizeof(*bt));
}

int qwn_paged_kv_write(QwnKVBlockPool *pool, const QwnBlockTable *bt, int layer,
                       int token_pos, const float *k, const float *v) {
    if (!pool || !bt || !k || !v || layer < 0 || layer >= pool->layers ||
        token_pos < 0 || token_pos >= bt->num_tokens) return -1;
    int block_idx = token_pos / QWN_PAGE_BLOCK_SIZE;
    int offset_in_block = token_pos % QWN_PAGE_BLOCK_SIZE;

    if (!bt->block_ids || block_idx >= bt->block_count ||
        bt->block_ids[block_idx] < 0 ||
        bt->block_ids[block_idx] >= pool->total_blocks) return -1;
    int phys_block = bt->block_ids[block_idx];

    int HD = pool->head_dim;
    int HK = pool->kv_heads;
    size_t block_stride = (size_t)pool->layers * HK * QWN_PAGE_BLOCK_SIZE * HD;
    size_t layer_offset = (size_t)layer * HK * QWN_PAGE_BLOCK_SIZE * HD;
    size_t base = (size_t)phys_block * block_stride + layer_offset;

    for (int kh = 0; kh < HK; kh++) {
        size_t head_offset = base + (size_t)kh * QWN_PAGE_BLOCK_SIZE * HD + (size_t)offset_in_block * HD;
        const float *k_head = k + kh * HD;
        const float *v_head = v + kh * HD;
        uint16_t *k_dst = pool->key_data + head_offset;
        uint16_t *v_dst = pool->val_data + head_offset;

#if defined(__AVX2__) && defined(__F16C__)
        int j = 0;
        for (; j <= HD - 8; j += 8) {
            __m256 kf = _mm256_loadu_ps(k_head + j);
            __m256 vf = _mm256_loadu_ps(v_head + j);
            __m128i kh16 = _mm256_cvtps_ph(kf, _MM_FROUND_TO_NEAREST_INT);
            __m128i vh16 = _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
            _mm_storeu_si128((__m128i *)(k_dst + j), kh16);
            _mm_storeu_si128((__m128i *)(v_dst + j), vh16);
        }
        for (; j < HD; j++) {
            k_dst[j] = float_to_half(k_head[j]);
            v_dst[j] = float_to_half(v_head[j]);
        }
#else
        for (int j = 0; j < HD; j++) {
            k_dst[j] = float_to_half(k_head[j]);
            v_dst[j] = float_to_half(v_head[j]);
        }
#endif
    }
    return 0;
}

static void softmax_inplace(float *x, int n) {
    if (n <= 0) return;
    float max_val = x[0];
    for (int i = 1; i < n; i++) if (x[i] > max_val) max_val = x[i];
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        x[i] = expf(x[i] - max_val);
        sum += (double)x[i];
    }
    float inv = (float)(1.0 / (sum > 0.0 ? sum : 1.0));
    for (int i = 0; i < n; i++) x[i] *= inv;
}

static int valid_block_table(const QwnKVBlockPool *pool, const QwnBlockTable *bt) {
    if (!pool || !bt || !bt->block_ids || bt->num_tokens < 0 ||
        bt->block_count < 0 || bt->block_count > bt->block_capacity) return 0;
    int required = (int)(((size_t)bt->num_tokens + QWN_PAGE_BLOCK_SIZE - 1) /
                         QWN_PAGE_BLOCK_SIZE);
    if (required > bt->block_count) return 0;
    for (int i = 0; i < required; i++) {
        if (bt->block_ids[i] < 0 || bt->block_ids[i] >= pool->total_blocks) return 0;
    }
    return 1;
}

void qwn_paged_attention_head(const QwnKVBlockPool *pool, const QwnBlockTable *bt,
                              int layer, int head_idx, int kv_head_idx,
                              const float *q_head, float *scores_scratch,
                              float *out_ctx_head) {
    (void)head_idx;
    if (!valid_block_table(pool, bt) || !q_head || !scores_scratch || !out_ctx_head ||
        layer < 0 || layer >= pool->layers || kv_head_idx < 0 ||
        kv_head_idx >= pool->kv_heads || bt->num_tokens <= 0) return;
    int num_tokens = bt->num_tokens;
    int HD = pool->head_dim;
    int HK = pool->kv_heads;
    float scale = 1.0f / sqrtf((float)HD);
    size_t block_stride = (size_t)pool->layers * HK * QWN_PAGE_BLOCK_SIZE * HD;
    size_t layer_offset = (size_t)layer * HK * QWN_PAGE_BLOCK_SIZE * HD;

    /* Step 1: Compute Q * K dot products across all paged blocks */
    for (int t = 0; t < num_tokens; t++) {
        int b_idx = t / QWN_PAGE_BLOCK_SIZE;
        int t_offset = t % QWN_PAGE_BLOCK_SIZE;
        int phys_block = bt->block_ids[b_idx];
        size_t base = (size_t)phys_block * block_stride + layer_offset +
                      (size_t)kv_head_idx * QWN_PAGE_BLOCK_SIZE * HD + (size_t)t_offset * HD;
        const uint16_t *kc = pool->key_data + base;
        float dot = 0.0f;

#if defined(__AVX2__) && defined(__F16C__)
        __m256 acc = _mm256_setzero_ps();
        int j = 0;
        for (; j <= HD - 8; j += 8) {
            __m128i h8 = _mm_loadu_si128((const __m128i *)(kc + j));
            __m256 kf = _mm256_cvtph_ps(h8);
            __m256 qf = _mm256_loadu_ps(q_head + j);
            acc = _mm256_fmadd_ps(qf, kf, acc);
        }
        float tmp[8]; _mm256_storeu_ps(tmp, acc);
        dot = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
        for (; j < HD; j++) dot += q_head[j] * half_to_float(kc[j]);
#else
        for (int j = 0; j < HD; j++) dot += q_head[j] * half_to_float(kc[j]);
#endif
        scores_scratch[t] = dot * scale;
    }

    /* Step 2: Softmax over sequence */
    softmax_inplace(scores_scratch, num_tokens);

    /* Step 3: Compute weighted sum of V across paged blocks */
    memset(out_ctx_head, 0, (size_t)HD * sizeof(float));
    for (int t = 0; t < num_tokens; t++) {
        float sc = scores_scratch[t];
        int b_idx = t / QWN_PAGE_BLOCK_SIZE;
        int t_offset = t % QWN_PAGE_BLOCK_SIZE;
        int phys_block = bt->block_ids[b_idx];
        size_t base = (size_t)phys_block * block_stride + layer_offset +
                      (size_t)kv_head_idx * QWN_PAGE_BLOCK_SIZE * HD + (size_t)t_offset * HD;
        const uint16_t *vc = pool->val_data + base;

#if defined(__AVX2__) && defined(__F16C__)
        __m256 sv = _mm256_set1_ps(sc);
        int j = 0;
        for (; j <= HD - 8; j += 8) {
            __m128i h8 = _mm_loadu_si128((const __m128i *)(vc + j));
            __m256 vf = _mm256_cvtph_ps(h8);
            __m256 ov = _mm256_loadu_ps(out_ctx_head + j);
            ov = _mm256_fmadd_ps(sv, vf, ov);
            _mm256_storeu_ps(out_ctx_head + j, ov);
        }
        for (; j < HD; j++) out_ctx_head[j] += sc * half_to_float(vc[j]);
#else
        for (int j = 0; j < HD; j++) out_ctx_head[j] += sc * half_to_float(vc[j]);
#endif
    }
}

void qwn_paged_attention_gather_head(const QwnKVBlockPool *pool, const QwnBlockTable *bt,
                                     int layer, int head_idx, int kv_head_idx,
                                     const float *q_head, uint16_t *k_gather_scratch,
                                     uint16_t *v_gather_scratch, float *scores_scratch,
                                     float *out_ctx_head) {
    (void)head_idx;
    if (!valid_block_table(pool, bt) || !q_head || !k_gather_scratch || !v_gather_scratch ||
        !scores_scratch || !out_ctx_head || layer < 0 || layer >= pool->layers ||
        kv_head_idx < 0 || kv_head_idx >= pool->kv_heads || bt->num_tokens <= 0) return;
    int num_tokens = bt->num_tokens;
    int HD = pool->head_dim;
    int HK = pool->kv_heads;
    float scale = 1.0f / sqrtf((float)HD);
    size_t block_stride = (size_t)pool->layers * HK * QWN_PAGE_BLOCK_SIZE * HD;
    size_t layer_offset = (size_t)layer * HK * QWN_PAGE_BLOCK_SIZE * HD;

    /* Step 1: Sequential Cache Gather with Hardware Prefetching */
    int num_blocks = (num_tokens + QWN_PAGE_BLOCK_SIZE - 1) / QWN_PAGE_BLOCK_SIZE;
    for (int b = 0; b < num_blocks; b++) {
        int phys_block = bt->block_ids[b];
        size_t src_base = (size_t)phys_block * block_stride + layer_offset +
                          (size_t)kv_head_idx * QWN_PAGE_BLOCK_SIZE * HD;
        int tokens_in_block = (b == num_blocks - 1) ? (num_tokens - b * QWN_PAGE_BLOCK_SIZE) : QWN_PAGE_BLOCK_SIZE;
        size_t copy_elems = (size_t)tokens_in_block * HD;

        /* Hardware L1 Prefetch for next block */
        if (b + 1 < num_blocks) {
            int next_phys = bt->block_ids[b + 1];
            size_t next_base = (size_t)next_phys * block_stride + layer_offset;
#if defined(__AVX2__)
            _mm_prefetch((const char *)(pool->key_data + next_base), _MM_HINT_T0);
            _mm_prefetch((const char *)(pool->val_data + next_base), _MM_HINT_T0);
#endif
        }

        memcpy(k_gather_scratch + (size_t)b * QWN_PAGE_BLOCK_SIZE * HD, pool->key_data + src_base, copy_elems * sizeof(uint16_t));
        memcpy(v_gather_scratch + (size_t)b * QWN_PAGE_BLOCK_SIZE * HD, pool->val_data + src_base, copy_elems * sizeof(uint16_t));
    }

    /* Step 2: High-throughput contiguous L1 vector dot-products */
    for (int t = 0; t < num_tokens; t++) {
        const uint16_t *kc = k_gather_scratch + (size_t)t * HD;
        float dot = 0.0f;
#if defined(__AVX2__) && defined(__F16C__)
        __m256 acc = _mm256_setzero_ps();
        int j = 0;
        for (; j <= HD - 8; j += 8) {
            __m128i h8 = _mm_loadu_si128((const __m128i *)(kc + j));
            __m256 kf = _mm256_cvtph_ps(h8);
            __m256 qf = _mm256_loadu_ps(q_head + j);
            acc = _mm256_fmadd_ps(qf, kf, acc);
        }
        float tmp[8]; _mm256_storeu_ps(tmp, acc);
        dot = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
        for (; j < HD; j++) dot += q_head[j] * half_to_float(kc[j]);
#else
        for (int j = 0; j < HD; j++) dot += q_head[j] * half_to_float(kc[j]);
#endif
        scores_scratch[t] = dot * scale;
    }

    softmax_inplace(scores_scratch, num_tokens);

    /* Step 3: Contiguous accumulation into output context */
    memset(out_ctx_head, 0, (size_t)HD * sizeof(float));
    for (int t = 0; t < num_tokens; t++) {
        float sc = scores_scratch[t];
        const uint16_t *vc = v_gather_scratch + (size_t)t * HD;
#if defined(__AVX2__) && defined(__F16C__)
        __m256 sv = _mm256_set1_ps(sc);
        int j = 0;
        for (; j <= HD - 8; j += 8) {
            __m128i h8 = _mm_loadu_si128((const __m128i *)(vc + j));
            __m256 vf = _mm256_cvtph_ps(h8);
            __m256 ov = _mm256_loadu_ps(out_ctx_head + j);
            ov = _mm256_fmadd_ps(sv, vf, ov);
            _mm256_storeu_ps(out_ctx_head + j, ov);
        }
        for (; j < HD; j++) out_ctx_head[j] += sc * half_to_float(vc[j]);
#else
        for (int j = 0; j < HD; j++) out_ctx_head[j] += sc * half_to_float(vc[j]);
#endif
    }
}

enum { QWN_FLASH_MAX_G = 16, QWN_FLASH_MAX_HD = 512, QWN_FLASH_CH_BLOCKS = 32 };

#if defined(__AVX2__) && defined(__F16C__)
static inline float hsum_ps_avx2_pkv(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
    return _mm_cvtss_f32(sum);
}
#endif

#if QWN_PKV_AVX512_COMPILED
__attribute__((target("avx512f,f16c,fma")))
static inline float hsum_ps_avx512_pkv(__m512 v) {
    __m256 lo = _mm512_castps512_ps256(v);
    __m256 hi = _mm256_castsi256_ps(
        _mm512_extracti64x4_epi64(_mm512_castps_si512(v), 1));
    return hsum_ps_avx2_pkv(_mm256_add_ps(lo, hi));
}

__attribute__((target("avx512f,f16c,fma")))
static void flash_gqa_block_avx512(const uint16_t *k_blk, const uint16_t *v_blk,
                                   int nt, int HD, int G,
                                   const float *qs, float *m, float *l, float *O) {
    float scores[QWN_FLASH_MAX_G * QWN_PAGE_BLOCK_SIZE];
    float probs[QWN_FLASH_MAX_G * QWN_PAGE_BLOCK_SIZE];
    for (int t = 0; t < nt; t++) {
        const uint16_t *kc = k_blk + (size_t)t * HD;
        for (int g = 0; g < G; g++) {
            const float *qg = qs + (size_t)g * HD;
            __m512 acc = _mm512_setzero_ps();
            int j = 0;
            for (; j + 16 <= HD; j += 16) {
                __m512 kf = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(kc + j)));
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(qg + j), kf, acc);
            }
            float dot = hsum_ps_avx512_pkv(acc);
            for (; j + 8 <= HD; j += 8) {
                __m256 kf = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kc + j)));
                dot += hsum_ps_avx2_pkv(_mm256_mul_ps(_mm256_loadu_ps(qg + j), kf));
            }
            for (; j < HD; j++) dot += qg[j] * half_to_float(kc[j]);
            scores[g * QWN_PAGE_BLOCK_SIZE + t] = dot;
        }
    }
    for (int g = 0; g < G; g++) {
        const float *sr = scores + g * QWN_PAGE_BLOCK_SIZE;
        float *pr = probs + g * QWN_PAGE_BLOCK_SIZE;
        float bmax = sr[0];
        for (int t = 1; t < nt; t++) if (sr[t] > bmax) bmax = sr[t];
        float mn = (m[g] > bmax) ? m[g] : bmax;
        float alpha = (l[g] > 0.0f) ? expf(m[g] - mn) : 0.0f;
        float bsum = 0.0f;
        for (int t = 0; t < nt; t++) {
            float e = expf(sr[t] - mn);
            pr[t] = e;
            bsum += e;
        }
        float *og = O + (size_t)g * HD;
        if (l[g] > 0.0f && alpha != 1.0f) {
            const __m512 va = _mm512_set1_ps(alpha);
            int j = 0;
            for (; j + 16 <= HD; j += 16)
                _mm512_storeu_ps(og + j, _mm512_mul_ps(_mm512_loadu_ps(og + j), va));
            for (; j < HD; j++) og[j] *= alpha;
        }
        l[g] = l[g] * alpha + bsum;
        m[g] = mn;
    }
    for (int t = 0; t < nt; t++) {
        const uint16_t *vc = v_blk + (size_t)t * HD;
        int j = 0;
        for (; j + 16 <= HD; j += 16) {
            const __m512 vf = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(vc + j)));
            for (int g = 0; g < G; g++) {
                const __m512 pv = _mm512_set1_ps(probs[g * QWN_PAGE_BLOCK_SIZE + t]);
                float *og = O + (size_t)g * HD + j;
                _mm512_storeu_ps(og, _mm512_fmadd_ps(pv, vf, _mm512_loadu_ps(og)));
            }
        }
        for (; j < HD; j++) {
            const float vf = half_to_float(vc[j]);
            for (int g = 0; g < G; g++)
                O[(size_t)g * HD + j] += probs[g * QWN_PAGE_BLOCK_SIZE + t] * vf;
        }
    }
}
#endif

static void flash_gqa_block_fallback(const uint16_t *k_blk, const uint16_t *v_blk,
                                     int nt, int HD, int G,
                                     const float *qs, float *m, float *l, float *O) {
    float scores[QWN_FLASH_MAX_G * QWN_PAGE_BLOCK_SIZE];
    float probs[QWN_FLASH_MAX_G * QWN_PAGE_BLOCK_SIZE];
    for (int t = 0; t < nt; t++) {
        const uint16_t *kc = k_blk + (size_t)t * HD;
        for (int g = 0; g < G; g++) {
            const float *qg = qs + (size_t)g * HD;
            float dot = 0.0f;
#if defined(__AVX2__) && defined(__F16C__)
            __m256 acc = _mm256_setzero_ps();
            int j = 0;
            for (; j + 8 <= HD; j += 8) {
                __m256 kf = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kc + j)));
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(qg + j), kf, acc);
            }
            dot = hsum_ps_avx2_pkv(acc);
            for (; j < HD; j++) dot += qg[j] * half_to_float(kc[j]);
#else
            for (int j = 0; j < HD; j++) dot += qg[j] * half_to_float(kc[j]);
#endif
            scores[g * QWN_PAGE_BLOCK_SIZE + t] = dot;
        }
    }
    for (int g = 0; g < G; g++) {
        const float *sr = scores + g * QWN_PAGE_BLOCK_SIZE;
        float *pr = probs + g * QWN_PAGE_BLOCK_SIZE;
        float bmax = sr[0];
        for (int t = 1; t < nt; t++) if (sr[t] > bmax) bmax = sr[t];
        float mn = (m[g] > bmax) ? m[g] : bmax;
        float alpha = (l[g] > 0.0f) ? expf(m[g] - mn) : 0.0f;
        float bsum = 0.0f;
        for (int t = 0; t < nt; t++) {
            float e = expf(sr[t] - mn);
            pr[t] = e;
            bsum += e;
        }
        float *og = O + (size_t)g * HD;
        if (l[g] > 0.0f && alpha != 1.0f) {
#if defined(__AVX2__)
            const __m256 va = _mm256_set1_ps(alpha);
            int j = 0;
            for (; j + 8 <= HD; j += 8)
                _mm256_storeu_ps(og + j, _mm256_mul_ps(_mm256_loadu_ps(og + j), va));
            for (; j < HD; j++) og[j] *= alpha;
#else
            for (int j = 0; j < HD; j++) og[j] *= alpha;
#endif
        }
        l[g] = l[g] * alpha + bsum;
        m[g] = mn;
    }
    for (int t = 0; t < nt; t++) {
        const uint16_t *vc = v_blk + (size_t)t * HD;
#if defined(__AVX2__) && defined(__F16C__)
        int j = 0;
        for (; j + 8 <= HD; j += 8) {
            const __m256 vf = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vc + j)));
            for (int g = 0; g < G; g++) {
                const __m256 pv = _mm256_set1_ps(probs[g * QWN_PAGE_BLOCK_SIZE + t]);
                float *og = O + (size_t)g * HD + j;
                _mm256_storeu_ps(og, _mm256_fmadd_ps(pv, vf, _mm256_loadu_ps(og)));
            }
        }
        for (; j < HD; j++) {
            const float vf = half_to_float(vc[j]);
            for (int g = 0; g < G; g++)
                O[(size_t)g * HD + j] += probs[g * QWN_PAGE_BLOCK_SIZE + t] * vf;
        }
#else
        for (int j = 0; j < HD; j++) {
            const float vf = half_to_float(vc[j]);
            for (int g = 0; g < G; g++)
                O[(size_t)g * HD + j] += probs[g * QWN_PAGE_BLOCK_SIZE + t] * vf;
        }
#endif
    }
}

static void flash_gqa_range(const QwnKVBlockPool *pool, const QwnBlockTable *bt,
                            int layer, int kv_head_idx, int G, int b_start, int b_end,
                            const float *qs, float *m, float *l, float *O, int use_avx512) {
    const int HD = pool->head_dim;
    const int HK = pool->kv_heads;
    const int num_tokens = bt->num_tokens;
    const size_t block_stride = (size_t)pool->layers * HK * QWN_PAGE_BLOCK_SIZE * HD;
    const size_t kv_off = (size_t)layer * HK * QWN_PAGE_BLOCK_SIZE * HD +
                          (size_t)kv_head_idx * QWN_PAGE_BLOCK_SIZE * HD;
    for (int g = 0; g < G; g++) { m[g] = -INFINITY; l[g] = 0.0f; }
    memset(O, 0, (size_t)G * (size_t)HD * sizeof(float));

    for (int b = b_start; b < b_end; b++) {
        int phys = bt->block_ids[b];
        int rem = num_tokens - b * QWN_PAGE_BLOCK_SIZE;
        int nt = rem < QWN_PAGE_BLOCK_SIZE ? rem : QWN_PAGE_BLOCK_SIZE;
        size_t base = (size_t)phys * block_stride + kv_off;
        if (b + 1 < b_end) {
#if defined(__AVX2__)
            int nphys = bt->block_ids[b + 1];
            size_t nbase = (size_t)nphys * block_stride + kv_off;
            size_t nbytes = (size_t)QWN_PAGE_BLOCK_SIZE * HD * sizeof(uint16_t);
            const char *kp = (const char *)(pool->key_data + nbase);
            const char *vp = (const char *)(pool->val_data + nbase);
            for (size_t o = 0; o < nbytes && o < 4096; o += 64) {
                _mm_prefetch(kp + o, _MM_HINT_T0);
                _mm_prefetch(vp + o, _MM_HINT_T0);
            }
#endif
        }
#if QWN_PKV_AVX512_COMPILED
        if (use_avx512)
            flash_gqa_block_avx512(pool->key_data + base, pool->val_data + base,
                                   nt, HD, G, qs, m, l, O);
        else
#endif
            flash_gqa_block_fallback(pool->key_data + base, pool->val_data + base,
                                     nt, HD, G, qs, m, l, O);
    }
    (void)use_avx512;
}

static void flash_gqa_merge(int G, int HD, float *m, float *l, float *O,
                            const float *m2, const float *l2, const float *O2) {
    for (int g = 0; g < G; g++) {
        if (l2[g] <= 0.0f) continue;
        float *og = O + (size_t)g * HD;
        const float *o2g = O2 + (size_t)g * HD;
        if (l[g] <= 0.0f) {
            m[g] = m2[g]; l[g] = l2[g];
            memcpy(og, o2g, (size_t)HD * sizeof(float));
            continue;
        }
        float mn = (m[g] > m2[g]) ? m[g] : m2[g];
        float a = expf(m[g] - mn);
        float b = expf(m2[g] - mn);
        for (int j = 0; j < HD; j++) og[j] = og[j] * a + o2g[j] * b;
        l[g] = l[g] * a + l2[g] * b;
        m[g] = mn;
    }
}

void qwn_paged_attention_flash_gqa(const QwnKVBlockPool *pool, const QwnBlockTable *bt,
                                   int layer, int kv_head_idx, int group_size,
                                   const float *q_group, float *out_ctx_group,
                                   int use_avx512) {
    if (!valid_block_table(pool, bt) || !q_group || !out_ctx_group ||
        layer < 0 || layer >= pool->layers || kv_head_idx < 0 ||
        kv_head_idx >= pool->kv_heads || group_size <= 0 ||
        group_size > QWN_FLASH_MAX_G || pool->head_dim > QWN_FLASH_MAX_HD ||
        bt->num_tokens <= 0)
        return;
    const int HD = pool->head_dim;
    const float scale = 1.0f / sqrtf((float)HD);
    float qs[QWN_FLASH_MAX_G * QWN_FLASH_MAX_HD];
    for (int i = 0; i < group_size * HD; i++) qs[i] = q_group[i] * scale;

    float m[QWN_FLASH_MAX_G], l[QWN_FLASH_MAX_G];
    const int num_blocks = (bt->num_tokens + QWN_PAGE_BLOCK_SIZE - 1) / QWN_PAGE_BLOCK_SIZE;
    flash_gqa_range(pool, bt, layer, kv_head_idx, group_size, 0, num_blocks,
                    qs, m, l, out_ctx_group, use_avx512);
    for (int g = 0; g < group_size; g++) {
        float inv = (l[g] > 0.0f) ? (1.0f / l[g]) : 0.0f;
        float *og = out_ctx_group + (size_t)g * HD;
        for (int j = 0; j < HD; j++) og[j] *= inv;
    }
}

static int flash_ensure_scratch(QwnKVBlockPool *pool, int total_tasks, int G, int n_heads, int HD) {
    int need_tasks = total_tasks * G;
    int need_heads = n_heads * HD;
    if (need_tasks > pool->flash_scratch_tasks) {
        size_t o_elems = (size_t)need_tasks * (size_t)HD;
        float *pm = (float *)realloc(pool->flash_part_m, (size_t)need_tasks * sizeof(float));
        if (!pm) return -1;
        pool->flash_part_m = pm;
        float *pl = (float *)realloc(pool->flash_part_l, (size_t)need_tasks * sizeof(float));
        if (!pl) return -1;
        pool->flash_part_l = pl;
        float *po = (float *)realloc(pool->flash_part_o, o_elems * sizeof(float));
        if (!po) return -1;
        pool->flash_part_o = po;
        pool->flash_scratch_tasks = need_tasks;
    }
    if (need_heads > pool->flash_scratch_heads) {
        float *pq = (float *)realloc(pool->flash_qs, (size_t)need_heads * sizeof(float));
        if (!pq) return -1;
        pool->flash_qs = pq;
        pool->flash_scratch_heads = need_heads;
    }
    return 0;
}

void qwn_paged_attention_flash_all(QwnKVBlockPool *pool, const QwnBlockTable *bt,
                                   int layer, int n_heads, int n_kv_heads,
                                   const float *q_all, float *out_ctx_all,
                                   int use_avx512) {
    if (!valid_block_table(pool, bt) || !q_all || !out_ctx_all ||
        layer < 0 || layer >= pool->layers || n_kv_heads <= 0 ||
        n_kv_heads != pool->kv_heads || n_heads <= 0 ||
        (n_heads % n_kv_heads) != 0 || bt->num_tokens <= 0)
        return;
    const int G = n_heads / n_kv_heads;
    const int HD = pool->head_dim;
    if (G > QWN_FLASH_MAX_G || HD > QWN_FLASH_MAX_HD) {
        for (int h = 0; h < n_heads; h++) {
            int kh = (h * n_kv_heads) / n_heads;
            float tmp_scores[1];
            (void)tmp_scores;
            float *sb = (float *)malloc((size_t)bt->num_tokens * sizeof(float));
            if (sb) {
                qwn_paged_attention_head(pool, bt, layer, h, kh,
                                         q_all + (size_t)h * HD, sb,
                                         out_ctx_all + (size_t)h * HD);
                free(sb);
            }
        }
        return;
    }

    const int num_blocks = (bt->num_tokens + QWN_PAGE_BLOCK_SIZE - 1) / QWN_PAGE_BLOCK_SIZE;
    int ch_blocks = QWN_FLASH_CH_BLOCKS;
    if (num_blocks >= 8) {
        while (ch_blocks > 4 && (n_kv_heads <= 4 || (HD >= 128 && n_kv_heads < 16)) &&
               n_kv_heads * ((num_blocks + ch_blocks - 1) / ch_blocks) < 16) {
            ch_blocks >>= 1;
        }
        while (n_kv_heads * ((num_blocks + ch_blocks - 1) / ch_blocks) > 256 && ch_blocks < 128) {
            ch_blocks <<= 1;
        }
    }
    const int n_chunks = (num_blocks + ch_blocks - 1) / ch_blocks;
    const float scale = 1.0f / sqrtf((float)HD);

    if (n_chunks <= 1 || n_kv_heads * n_chunks > 256) {
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if(n_kv_heads > 1 && bt->num_tokens >= 64)
#endif
        for (int kh = 0; kh < n_kv_heads; kh++) {
            const int h0 = kh * G;
            qwn_paged_attention_flash_gqa(pool, bt, layer, kh, G,
                                          q_all + (size_t)h0 * HD,
                                          out_ctx_all + (size_t)h0 * HD,
                                          use_avx512);
        }
        return;
    }

    /* Long/narrow-HK context: fan out across (kv_head x ch_blocks chunks) using
     * pool-resident scratch (zero hot-path heap allocs), then merge softmax stats. */
    const int total_tasks = n_kv_heads * n_chunks;
    if (flash_ensure_scratch(pool, total_tasks, G, n_heads, HD) != 0) {
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if(n_kv_heads > 1)
#endif
        for (int kh = 0; kh < n_kv_heads; kh++) {
            const int h0 = kh * G;
            qwn_paged_attention_flash_gqa(pool, bt, layer, kh, G,
                                          q_all + (size_t)h0 * HD,
                                          out_ctx_all + (size_t)h0 * HD,
                                          use_avx512);
        }
        return;
    }
    float *part_m = pool->flash_part_m;
    float *part_l = pool->flash_part_l;
    float *part_O = pool->flash_part_o;
    float *qs_all = pool->flash_qs;
    for (int i = 0; i < n_heads * HD; i++) qs_all[i] = q_all[i] * scale;

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int task = 0; task < total_tasks; task++) {
        int kh = task / n_chunks;
        int ch = task % n_chunks;
        int b0 = ch * ch_blocks;
        int b1 = b0 + ch_blocks;
        if (b1 > num_blocks) b1 = num_blocks;
        flash_gqa_range(pool, bt, layer, kh, G, b0, b1,
                        qs_all + (size_t)kh * G * HD,
                        part_m + (size_t)task * G,
                        part_l + (size_t)task * G,
                        part_O + (size_t)task * G * HD,
                        use_avx512);
    }

    for (int kh = 0; kh < n_kv_heads; kh++) {
        const size_t base0 = (size_t)kh * n_chunks;
        float m_acc[QWN_FLASH_MAX_G], l_acc[QWN_FLASH_MAX_G];
        memcpy(m_acc, part_m + base0 * G, (size_t)G * sizeof(float));
        memcpy(l_acc, part_l + base0 * G, (size_t)G * sizeof(float));
        float *out_g = out_ctx_all + (size_t)kh * G * HD;
        memcpy(out_g, part_O + base0 * G * HD, (size_t)G * HD * sizeof(float));
        for (int ch = 1; ch < n_chunks; ch++) {
            size_t t_idx = base0 + (size_t)ch;
            flash_gqa_merge(G, HD, m_acc, l_acc, out_g,
                            part_m + t_idx * G,
                            part_l + t_idx * G,
                            part_O + t_idx * G * HD);
        }
        for (int g = 0; g < G; g++) {
            float inv = (l_acc[g] > 0.0f) ? (1.0f / l_acc[g]) : 0.0f;
            float *og = out_g + (size_t)g * HD;
            for (int j = 0; j < HD; j++) og[j] *= inv;
        }
    }
}

void qwn_scheduler_init(QwnChunkedScheduler *sched, int max_chunk_tokens) {
    if (!sched) return;
    sched->max_chunk_tokens = max_chunk_tokens > 0 ? max_chunk_tokens : 512;
    sched->active_requests = 0;
}

int qwn_scheduler_next_chunk(const QwnChunkedScheduler *sched, const QwnBlockTable *bt) {
    if (!sched || !bt) return 0;
    if (bt->prefill_remaining <= 0) return 1; /* Decode step: 1 token */
    int chunk = bt->prefill_remaining;
    if (chunk > sched->max_chunk_tokens) chunk = sched->max_chunk_tokens;
    return chunk;
}
