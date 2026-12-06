#ifndef QWANTO_KERNELS_H
#define QWANTO_KERNELS_H

#include <stddef.h>
#include <stdint.h>
#include "qwanto_native.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    void   *allocation;
    int8_t *q8;              /* 64-byte aligned [max_tokens, padded_k] */
    float  *token_scales;    /* 64-byte aligned [max_tokens] */
    float  *row_f32;         /* 64-byte aligned [padded_k] */
    int32_t *activation_sums; /* [max_tokens, ceil(padded_k / 32)] */
    int     activation_sum_blocks;
    int     activation_sum_enabled;
    size_t  bytes;
    int     max_tokens;
    int     padded_k;
    /* Observability for the exact HyperVSQ-2 hot path. These counters are
     * updated outside the inner GEMV loop and never affect its arithmetic. */
    uint64_t hypervsq2_matmul_calls;
    uint64_t hypervsq2_worker_participations;
    int      hypervsq2_last_active_threads;
    int      hypervsq2_max_active_threads;
    char     hypervsq2_kernel[32];
    char     hypervsq2_dispatch_reason[256];
    uint64_t activation_sum_precompute_calls;
    uint64_t activation_sum_reuse_count;
    uint64_t activation_sum_recompute_count;
    uint64_t hypervsq2_logical_weight_bytes;
    uint64_t hypervsq2_logical_flops;
    double hypervsq2_kernel_ms;
    int hypervsq2_reductions_per_row;
    char hypervsq2_reduction_mode[32];
    int hypervsq2_delayed_reduction_enabled;
    uint64_t hypervsq2_delayed_reduction_invocation_count;
    uint64_t hypervsq2_row_block_invocation_count;
    int hypervsq2_row_block;
    uint64_t logical_tensor_visits;
    uint64_t logical_repeated_tensor_accesses;
    uint64_t logical_tensors_skipped;
    uint64_t logical_embedding_bytes;
    uint64_t logical_attention_bytes;
    uint64_t logical_ffn_bytes;
    uint64_t logical_lm_head_bytes;
    uint64_t logical_other_weight_bytes;
    uint64_t logical_kv_bytes;
    uint64_t logical_activation_bytes;
    uint64_t logical_temporary_bytes;
} QwnScratch;

enum {
    QWN_LOGICAL_EMBEDDING = 1,
    QWN_LOGICAL_ATTENTION = 2,
    QWN_LOGICAL_FFN = 3,
    QWN_LOGICAL_LM_HEAD = 4,
    QWN_LOGICAL_OTHER = 5,
};

void qwn_scratch_record_tensor_access(QwnScratch *scratch, int category,
                                      uint64_t bytes, int repeated);

/* Allocate once per session. No malloc/free occurs in the token hot path. */
int  qwn_scratch_init(QwnScratch *s, int max_tokens, int max_k);
void qwn_scratch_destroy(QwnScratch *s);

/* y[M,N] = x[M,K] @ W[N,K]^T.
 * W uses Q4_0 blocks (f16 scale + 32 int4 values).
 * x is quantized per token to Q8 into the persistent scratch arena.
 * Logical K may have a tail; the stored row is padded to ceil(K/32)*32 and
 * the tail is zeroed. Tensor payload start must be >=64-byte aligned. */
int qwn_matmul_q4_0_f32(const QwnModel *m,
                        const QwnTensorDesc *weights,
                        const float *x, int M, int K, int N,
                        QwnScratch *scratch,
                        float *y);

/* Generic matrix dispatch for Q4_0/F32/F16/BF16 weights. */
int qwn_matmul_f32(const QwnModel *m, const QwnTensorDesc *weights,
                   const float *x, int M, int K, int N,
                   QwnScratch *scratch, float *y);

/* Q8_0 dequantizing GEMV. Keeps weights in int8 and activations in fp32, so
 * the existing Q8_0 numerics are preserved; block-aligned K uses the
 * row-blocked kernel, other K keeps the per-element scalar path. */
int qwn_matmul_q8_0_f32(const QwnModel *m, const QwnTensorDesc *weights,
                        const float *x, int M, int K, int N,
                        QwnScratch *scratch, float *y);

/* Selected Q8_0 GEMV implementation: "avx2" (default), "scalar", or the
 * opt-in "vnni".  VNNI is never selected by auto/AVX2 fallback; request it with
 * `--kernel vnni` (or QWN_FORCE_VNNI) and use `--kernel avx2` to revert.
 *
 * VNNI tolerance contract (block-aligned K): Q8_0 weight int8 values and their
 * fp16 block scales are exact.  The fp32 activation row is quantized to signed
 * int8 with one symmetric scale per 32 values: s_b = max|x_b|/127, so
 * |x_i - s_b*q_i| <= s_b/2.  The int32 VNNI dot removes the +128 weight bias
 * exactly before scaling.  Therefore, against the AVX2 fp32-activation path:
 *
 *   |y_vnni - y_avx2| <= 1/254 * sum_b(w_scale_b * amax_b * sum_i |w_bi|)
 *                        + fp32 accumulation epsilon
 *
 * because s_b/2 = amax_b/254.  The input-L1-normalised error is therefore at
 * most 0.394% plus rounding.  This is
 * an error contract, not a top-k guarantee: top-k agreement is asserted only
 * for the checked fixtures and must be re-established before changing the
 * default.  K > 16384 (blocked) falls back to AVX2; a non-block K uses the
 * existing tail path. */
const char *qwn_q8_0_kernel_name(void);

/* Batched Q8_0 / Q4_0 and fused grouped-projection helpers:
 * - Batch helpers stream each weight chunk once across multiple tokens (prefill
 *   and batched speculative verification).
 * - Grouped projection fuses 2-4 projections sharing the same input vector (e.g.
 *   gate+up, Q+K+V, DeltaNet QKV+gate+alpha+beta) into a single OpenMP parallel
 *   region and single activation quantization pass. */
int qwn_matmul_q8_0_f32_batch(const QwnModel *m, const QwnTensorDesc *weights,
                              const float *x, int M, int K, int N,
                              QwnScratch *scratch, float *y);
int qwn_matmul_q4_0_f32_batch(const QwnModel *m, const QwnTensorDesc *weights,
                              const float *x, int M, int K, int N,
                              QwnScratch *scratch, float *y);
int qwn_matmul_group_f32(const QwnModel *m, int count,
                         const QwnTensorDesc *const *weights, const int *Ns,
                         const float *x, int M, int K,
                         QwnScratch *scratch, float *const *ys);

/* HyperVSQ-2 GEMV kernels */
typedef struct {
    int has_avx2;
    int has_f16c;
    int has_fma;
    int has_vnni;       /* AVX-VNNI or AVX512-VNNI */
    int has_avx512f;
    int forced_mode;    /* 0=auto, 1=scalar, 2=avx2, 3=vnni */
    int has_avx512bw;
    int has_avx512vl;
    int has_avx512_vnni;
} QwnCpuFeatures;

const QwnCpuFeatures *qwn_get_cpu_features(void);
int qwn_cpu_avx2_kernel_compiled(void);
int qwn_cpu_vnni_kernel_compiled(void);
const char *qwn_cpu_kernel_name(void);
int qwn_select_cpu_kernel(const char *kernel, char *error, size_t error_size);

/* Scalar Golden Reference for HyperVSQ-2 GEMV */
void qwn_gemv_hypervsq2_scalar(const uint8_t *raw_blocks, const int8_t *q8,
                              const int32_t *activation_sums,
                              float x_scale, int K, int N,
                              size_t row_bytes, float *out);

/* AVX2 Accelerated HyperVSQ-2 GEMV */
void qwn_gemv_hypervsq2_avx2(const uint8_t *raw_blocks, const int8_t *q8,
                            const int32_t *activation_sums,
                            float x_scale, int K, int N,
                            size_t row_bytes, float *out);

/* AVX-VNNI Accelerated HyperVSQ-2 GEMV */
void qwn_gemv_hypervsq2_vnni(const uint8_t *raw_blocks, const int8_t *q8,
                            const int32_t *activation_sums,
                            float x_scale, int K, int N,
                            size_t row_bytes, float *out);

/* Development-gated VNNI candidate. It applies each octant's scale before
 * accumulating vector lanes, then performs one final horizontal reduction per
 * row. The 74-byte layout and per-octant offset semantics are unchanged. */
void qwn_gemv_hypervsq2_vnni_delayed(const uint8_t *raw_blocks, const int8_t *q8,
                                     const int32_t *activation_sums,
                                     float x_scale, int K, int N,
                                     size_t row_bytes, float *out);

/* Development-only multi-row candidate for the exact 74-byte layout. It
 * shares the activation vector load across 2/4/8 output rows while retaining
 * each row and octant's scale/offset semantics. Unsupported tails fall back
 * to the validated delayed kernel. */
void qwn_gemv_hypervsq2_vnni_delayed_rows(const uint8_t *raw_blocks, const int8_t *q8,
                                          const int32_t *activation_sums,
                                          float x_scale, int K, int N,
                                          size_t row_bytes, float *out,
                                          int row_block);

/* Prepare the same symmetric int8 activation representation used by the
 * validated CPU HyperVSQ-2 path. CUDA consumes this representation so a GPU
 * result is compared against the actual decoder semantics, not an unrelated
 * FP32-weight/FP32-activation product. */
int qwn_prepare_cuda_activation(const float *x, int K, QwnScratch *scratch,
                                const int8_t **q8, float *x_scale);

/* Development/evidence hooks for the 32-code unpack comparison. They do not
 * alter the production dispatcher; the current shift/mask implementation is
 * the only one used by the validated GEMV path. */
void qwn_hypervsq2_unpack_shift_mask(const uint8_t *packed, uint8_t unpacked[32]);
void qwn_hypervsq2_unpack_lut(const uint8_t *packed, uint8_t unpacked[32]);

/* Full matrix multiplication for HyperVSQ-2 */
int qwn_matmul_hypervsq2_f32(const QwnModel *m,
                             const QwnTensorDesc *weights,
                             const float *x, int M, int K, int N,
                             QwnScratch *scratch,
                             float *y);

/* Decode one tensor row to float32 (embedding lookup / tied LM head). */
int qwn_row_f32(const QwnModel *m, const QwnTensorDesc *tensor,
                int row, float *out, int width);

/* Hardware rate probe (`--probe` / `PROBE rates`): measures host DRAM Q4_0 and
 * Q8_0 GEMV bandwidth across candidate OpenMP thread counts without loading
 * a full model file. */
typedef struct {
    char isa_name[32];
    char q8_kernel_name[32];
    int physical_cores;
    int optimal_threads;
    double best_q4_0_gb_s;
    double best_q8_0_gb_s;
    double single_thread_q4_0_gb_s;
    double peak_tok_per_sec_est_7b_q4;
    double peak_tok_per_sec_est_27b_q4;
    double probe_duration_ms;
    int tested_threads[8];
    double q4_gb_s_by_thread[8];
    double q8_gb_s_by_thread[8];
    int tested_count;
} QwnHardwareProbe;

int qwn_run_hardware_probe(int max_threads, QwnHardwareProbe *out);

#ifdef __cplusplus
}
#endif

#endif
