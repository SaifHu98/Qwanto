#ifndef QWN_PAGED_KV_H
#define QWN_PAGED_KV_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QWN_PAGE_BLOCK_SIZE 16  /* Tokens per physical block page */
#define QWN_KV_PAGE_BYTES 16384 /* Allocation/page alignment, not token capacity */

typedef struct {
    uint16_t *key_data;    /* [block_capacity, layers, kv_heads, block_size, head_dim] */
    uint16_t *val_data;    /* [block_capacity, layers, kv_heads, block_size, head_dim] */
    int *free_stack;       /* Stack of available physical block IDs */
    int free_top;
    int total_blocks;
    int layers;
    int kv_heads;
    int head_dim;
    size_t block_bytes;    /* Bytes per physical block across all layers */
    float *flash_part_m;
    float *flash_part_l;
    float *flash_part_o;
    float *flash_qs;
    int flash_scratch_tasks;
    int flash_scratch_heads;
} QwnKVBlockPool;

typedef struct {
    int req_id;
    int num_tokens;
    int max_tokens;
    int *block_ids;        /* Array of physical block indices */
    int block_count;
    int block_capacity;
    int prefill_remaining; /* Unprocessed prompt tokens for chunked prefill */
    int prefill_offset;    /* Current offset in prompt */
} QwnBlockTable;

typedef struct {
    int max_chunk_tokens;  /* Default e.g. 512 tokens per prefill tick */
    int active_requests;
} QwnChunkedScheduler;

/* Initialize global physical block pool */
int qwn_kv_pool_init(QwnKVBlockPool *pool, int total_blocks, int layers, int kv_heads, int head_dim);

/* Free physical block pool */
void qwn_kv_pool_free(QwnKVBlockPool *pool);

/* Allocate physical block from pool */
int qwn_kv_pool_alloc_block(QwnKVBlockPool *pool);

/* Return physical block to pool */
void qwn_kv_pool_free_block(QwnKVBlockPool *pool, int block_id);

/* Initialize per-request block table */
int qwn_block_table_init(QwnBlockTable *bt, int req_id, int initial_capacity);

/* Append token to request's paged KV cache, allocating new physical block if needed */
int qwn_block_table_append_token(QwnKVBlockPool *pool, QwnBlockTable *bt);

/* Free request block table and return all physical blocks to pool */
void qwn_block_table_free(QwnKVBlockPool *pool, QwnBlockTable *bt);

/* Write new K and V embeddings for a given layer at the current sequence position */
int qwn_paged_kv_write(QwnKVBlockPool *pool, const QwnBlockTable *bt, int layer,
                       int token_pos, const float *k, const float *v);

/* Compute PagedAttention context vector for a single attention head with Gather Scratchpad */
void qwn_paged_attention_head(const QwnKVBlockPool *pool, const QwnBlockTable *bt,
                              int layer, int head_idx, int kv_head_idx,
                              const float *q_head, float *scores_scratch,
                              float *out_ctx_head);

/* High-efficiency L1/L2 Cache Gathered PagedAttention */
void qwn_paged_attention_gather_head(const QwnKVBlockPool *pool, const QwnBlockTable *bt,
                                     int layer, int head_idx, int kv_head_idx,
                                     const float *q_head, uint16_t *k_gather_scratch,
                                     uint16_t *v_gather_scratch, float *scores_scratch,
                                     float *out_ctx_head);

/* Grouped-query streaming online-softmax Flash-Attention over paged KV blocks.
 * Reads each physical K/V block once for all `group_size` query heads sharing
 * `kv_head_idx`, eliminating gather copies and score-array materialization. */
void qwn_paged_attention_flash_gqa(const QwnKVBlockPool *pool, const QwnBlockTable *bt,
                                   int layer, int kv_head_idx, int group_size,
                                   const float *q_group, float *out_ctx_group,
                                   int use_avx512);

/* Layer-wide GQA Flash-Attention with canonical chunk splitting on long contexts. */
void qwn_paged_attention_flash_all(QwnKVBlockPool *pool, const QwnBlockTable *bt,
                                   int layer, int n_heads, int n_kv_heads,
                                   const float *q_all, float *out_ctx_all,
                                   int use_avx512);

/* Initialize chunked prefill scheduler */
void qwn_scheduler_init(QwnChunkedScheduler *sched, int max_chunk_tokens);

/* Calculate next prefill slice size for a request to prevent decode jitter */
int qwn_scheduler_next_chunk(const QwnChunkedScheduler *sched, const QwnBlockTable *bt);

#ifdef __cplusplus
}
#endif

#endif /* QWN_PAGED_KV_H */
