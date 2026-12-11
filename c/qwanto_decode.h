#ifndef QWANTO_DECODE_H
#define QWANTO_DECODE_H

#include "qwanto_native.h"
#include "qwanto_kernels.h"
#include "qwn_paged_kv.h"
#include "tok.h"
#include "qwanto_thinking.h"
#include "qwn_runtime_config.h"
#include "cuda/qwn_cuda_abi.h"
#ifdef COLI_CUDA
#include "backend_cuda.h"
#endif

typedef struct {
    int hidden, intermediate, layers, heads, kv_heads, head_dim;
    int q_head_dim, k_head_dim, v_head_dim;
    int rope_dim; /* rotated width per head; 0/absent means head_dim */
    int vocab, max_ctx, bos_id, eos_id;
    float rms_eps, rope_theta;
    int tie_embeddings;
    int is_qwen35;
    int total_layers, mtp_layers, mtp_layer_start;
    int n_routed_experts, num_experts_per_tok, norm_topk_prob;
    int ssm_inner, ssm_state, ssm_groups, ssm_dt_rank, ssm_conv_kernel;
    int stop_ids[16];
    int n_stop_ids;
} QwnConfig;

static inline int qwn_is_stop_token(const QwnConfig *c, int token) {
    if (!c || token < 0) return 0;
    if (token == c->eos_id && c->eos_id >= 0) return 1;
    for (int i = 0; i < c->n_stop_ids; i++) {
        if (c->stop_ids[i] == token) return 1;
    }
    return 0;
}

#define QWN_MOE_MAX_EXPERTS 256
#define QWN_MOE_MAX_TOPK 8

typedef struct {
    const QwnTensorDesc *gate_proj, *up_proj, *down_proj;
} QwnMoeExpert;

/* Per-layer tensor descriptor cache — resolved once at load, zero lookup cost at runtime.
 * Per-layer output dimensions (q_out, kv_out) are derived from the actual
 * tensor shapes so models with variable head_dim per layer
 * (Qwen3.5 hybrid attention/SSM, some GQA variants) load and run
 * correctly.  ``head_dim`` in QwnConfig is treated as a fallback when
 * per-layer dims are unavailable.
 */
typedef struct {
    const QwnTensorDesc *q_proj, *k_proj, *v_proj, *o_proj;
    const QwnTensorDesc *q_bias, *k_bias, *v_bias, *o_bias;
    const QwnTensorDesc *q_norm, *k_norm;
    const QwnTensorDesc *input_norm, *post_norm;
    const QwnTensorDesc *gate_proj, *up_proj, *down_proj;
    /* Qwen NextN/MTP stem and shared output head.  These descriptors are
     * resolved at load time; their names are never constructed while decoding. */
    const QwnTensorDesc *mtp_eh_proj, *mtp_enorm, *mtp_hnorm;
    const QwnTensorDesc *mtp_shared_head_norm, *mtp_embed, *mtp_head;
    const QwnTensorDesc *ssm_qkv, *ssm_gate;
    const QwnTensorDesc *ssm_alpha, *ssm_beta, *ssm_a, *ssm_dt;
    const QwnTensorDesc *ssm_conv1d, *ssm_norm, *ssm_out;
    int q_out;            /* = shape[1] of q_proj, 0 if no q_proj */
    int q_proj_out;       /* raw q projection width (Qwen3.5 includes Q+gate) */
    int q_gate_out;       /* gate width paired with q_out, normally q_out */
    int k_out;            /* = shape[1] of k_proj, 0 if no k_proj */
    int v_out;            /* = shape[1] of v_proj, 0 if no v_proj */
    int q_head_dim;
    int k_head_dim;
    int v_head_dim;
    int ffn_in;           /* = shape[0] of up_proj, 0 if missing */
    int ffn_out;          /* = shape[1] of gate_proj / up_proj, 0 if missing */
    int ffn_down_out;     /* = shape[1] of down_proj, 0 if missing */
    int is_moe;           /* 1 if this layer has routed experts */
    const QwnTensorDesc *moe_router;
    QwnMoeExpert moe_experts[QWN_MOE_MAX_EXPERTS];
    int moe_expert_count, moe_topk, moe_intermediate, moe_norm_topk;
    int is_ssm;           /* 1 if this layer is SSM (skip attention entirely) */
    /* Pre-decoded F32 auxiliary vectors cached once at load time. */
    float *input_norm_f32, *post_norm_f32;
    float *q_norm_f32, *k_norm_f32;
    float *q_bias_f32, *k_bias_f32, *v_bias_f32, *o_bias_f32;
    float *ssm_a_f32, *ssm_dt_f32, *ssm_norm_f32, *ssm_conv_f32;
} QwnLayerTensors;

#include "qwanto_turboquant.h"

typedef struct {
    void *handle;
    QwnCudaAbiQueryFn query;
    QwnCudaCapabilityQueryFn get_capabilities;
    QwnCudaEnumerateDevicesFn enumerate_devices;
    QwnCudaContextCreateFn context_create;
    QwnCudaContextDestroyFn context_destroy;
    QwnCudaTensorUploadFn upload_tensor;
    QwnCudaTensorReleaseFn release_tensor;
    QwnCudaKvCreateFn kv_cache_create;
    QwnCudaKvDestroyFn kv_cache_destroy;
    QwnCudaKvAppendFn kv_cache_append;
    QwnCudaKvAttentionFn kv_cache_attention;
    QwnCudaKvResetFn kv_cache_reset;
    QwnCudaGemvFn gemv_hypervsq2;
    QwnCudaGemmFn gemm_hypervsq2;
    QwnCudaGemvFn gemv_q8_0;
    QwnCudaGemvFn gemv_q4_0;
    QwnCudaGemvFn gemv_f32;
    QwnCudaSynchronizeFn synchronize;
    QwnCudaTelemetryFn get_telemetry;
    QwnCudaLastErrorFn last_error;
    QwnCudaResidentCreateFn resident_create;
    QwnCudaResidentDestroyFn resident_destroy;
    QwnCudaResidentResetFn resident_reset;
    QwnCudaResidentPrefillFn resident_prefill;
    QwnCudaResidentForwardFn resident_forward;
    QwnCudaResidentForwardGreedyFn resident_forward_greedy;
    QwnCudaResidentCheckpointSaveFn resident_checkpoint_save;
    QwnCudaResidentCheckpointRestoreFn resident_checkpoint_restore;
    QwnCudaResidentVerifyGreedyFn resident_verify_greedy;
    QwnCudaAbiInfo capabilities;
    QwnCudaContextHandle context;
    QwnCudaResidentHandle resident;
    int resident_active;
    struct {
        const QwnTensorDesc *desc;
        QwnCudaTensorHandle tensor;
    } weights[QWN_CUDA_MAX_RESIDENT_TENSORS];
    uint32_t weight_count;
    QwnCudaKvCacheHandle kv_caches[QWN_CUDA_MAX_RESIDENT_KV_CACHES];
    uint32_t kv_cache_count;
    int available;
} QwnCudaRuntime;

typedef struct {
    uint64_t cuda_matmul_count;
    uint64_t cuda_f32_gemv_count;
    uint64_t cuda_f32_router_gemv_count;
    uint64_t cpu_fallback_count;
    uint64_t cuda_upload_bytes;
    size_t cuda_resident_bytes;
    int cuda_device;
    uint64_t gpu_kernel_launch_count;
    uint64_t gpu_projection_count;
    uint64_t gpu_upload_count;
    uint64_t unsupported_projection_count;
    double gpu_kernel_ms;
    double gpu_transfer_ms;
    double gpu_sync_ms;
    char cuda_kernel_type[32];
    char cuda_backend_reason[128];
    int requested_cpu_threads;
    int active_cpu_threads;
    int openmp_runtime_loaded;
    uint64_t hypervsq2_matmul_count;
    uint64_t hypervsq2_worker_participations;
    int hypervsq2_last_active_threads;
    int hypervsq2_max_active_threads;
    uint64_t final_lm_head_calls;
    uint64_t intermediate_lm_head_calls;
    double final_lm_head_ms;
    double intermediate_lm_head_ms;
    uint64_t early_exit_decisions;
    uint64_t layers_skipped;
    uint64_t tokens_saved;
    uint64_t hypervsq2_logical_weight_bytes;
    uint64_t hypervsq2_logical_flops;
    uint64_t hypervsq2_delayed_reduction_invocation_count;
    uint64_t hypervsq2_row_block_invocation_count;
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
    int kv_cache_active;
    uint64_t kv_cache_append_count;
    uint64_t kv_cache_attention_reads;
    char kv_cache_kernel[32];
    char kv_cache_algorithm[32];
    char kv_cache_mode_actual[32];
    uint64_t kv_cache_allocated_bytes;
    uint64_t kv_cache_kernel_count;
    uint64_t kv_cache_upload_bytes;
    double kv_cache_kernel_ms;
    double kv_cache_transfer_ms;
    uint64_t kv_cache_cpu_fallback_count;
    double hypervsq2_kernel_ms;
    int hypervsq2_reductions_per_row;
    char hypervsq2_reduction_mode[32];
    uint64_t swiglu_calls;
    uint64_t swiglu_elements;
    double swiglu_ms;
    uint64_t prefill_batch_calls;
    uint64_t prefill_batch_tokens;
    uint64_t moe_grouped_calls;
    uint64_t moe_grouped_tokens;
    uint64_t moe_grouped_experts;
    /* FNV-1a of the selected expert ids across grouped-MoE calls.  Used to
     * verify that an approximate kernel preserves routing top-k. */
    uint64_t moe_topk_hash;
    int prefill_batch_size;
    char prefill_batch_mode[32];
    char dispatch_reason[256];
    char backend[16];
    char kernel[32];
    char cuda_dll_hash[65];
} QwnRuntimeMetrics;

typedef struct {
    int prompt_tokens;
    int generated_tokens;
    double prefill_ms;
    double first_token_ms;
    double decode_wall_ms;
    double sampling_ms;
} QwnGenerationMetrics;

typedef struct {
    double model_load_ms;
    double file_open_ms;
    double mmap_ms;
    double metadata_parse_ms;
    double tokenizer_init_ms;
    double kv_cache_alloc_ms;
    double advisory_preload_ms;
    double first_tensor_touch_ms;
    double first_real_forward_ms;
} QwnStartupMetrics;

int qwn_sha256_file_hex(const char *path, char output[65]);
int qwn_register_verified_model(const char *path, const char *expected_sha256,
                                const char **error);

typedef struct QwnDecoder {
    QwnModel model;
    char model_path[1024];
    char model_sha256[65];
    QwnConfig cfg;
    Tok tokenizer;
    QwnScratch scratch;
    void *arena;
    size_t arena_bytes;
    uint16_t *key_cache;
    uint16_t *value_cache;
    void *kv_allocation;
    float *x, *xb, *q, *k, *v, *att, *ctx, *gate, *up, *hidden, *logits;
    float *moe_router, *moe_out, *moe_input;
    float *norm_weights;
    /* Chunked-prefill workspace (CPU, paged FP16 KV). Allocated once at open;
     * the per-token decode path never touches it. */
    float *pf_x, *pf_xb, *pf_proj, *pf_proj2, *pf_ctx, *pf_swiglu;
    float *pf_k, *pf_v, *pf_norm, *pf_conv;
    /* Grouped-MoE slots: [token][top-k][hidden], allocated only for MoE models. */
    float *pf_moe_slots;
    /* Lazy: prefill_capacity * vocab floats, used for thinking checkpoints. */
    float *pf_logits;
    int prefill_batch, prefill_capacity, prefill_max_dim;
    float *ssm_states;
    float *ssm_conv_states;
    size_t ssm_state_layer_stride;
    size_t ssm_conv_layer_stride;
    float *mtp_last_hidden;
    float *mtp_state_hidden;
    float *mtp_concat;
    uint16_t *mtp_key_cache;
    uint16_t *mtp_value_cache;
    void *mtp_kv_allocation;
    int mtp_position;
    int mtp_chain_active;
    int position;
    QwnLayerTensors *layer_cache; /* resolved at load time */
    const QwnTensorDesc *embed_weight;
    const QwnTensorDesc *lm_head_weight;
    const QwnTensorDesc *final_norm_weight;
    float *final_norm_f32;
    QwnResidencyPlan residency;
    QwnPlacement *residency_items;
    uint64_t prefetch_calls;
    QwnCudaRuntime qwn_cuda;
    QwnKVBlockPool paged_kv;
    QwnBlockTable paged_table;
    uint16_t *kv_gather_key;
    uint16_t *kv_gather_value;
    size_t kv_gather_stride;
    int use_paged_kv;
    TurboQuantCache *turboquant_layers;
    int use_turboquant;
    QwnTurboQuantPaperCache *turboquant_paper_layers;
    int use_turboquant_paper;
    QwnQ8Cache *q8_layers;
    int use_q8_kv;
    int use_cuda_q8_kv;
    float *rope_cos_cache;
    float *rope_sin_cache;
    int rope_cache_ctx;
    int rope_cache_half;
    uint64_t rng_state;
    QwnRuntimeConfig runtime_config;
    QwnRuntimeMetrics runtime_metrics;
    QwnGenerationMetrics generation_metrics;
    QwnStartupMetrics startup_metrics;
    double startup_started_seconds;
    int *token_history;
    int token_history_cap;
    int prefix_complete_len;
    int pending_resume_offset;
    void *pending_anchor;
    void *prefetch_worker;
#ifdef COLI_CUDA
    int cuda_devices[COLI_CUDA_MAX_DEVICES];
    int cuda_device_count;
    int cuda_enabled;
    size_t cuda_resident_bytes[COLI_CUDA_MAX_DEVICES];
    size_t cuda_budget_bytes[COLI_CUDA_MAX_DEVICES];
    struct { const QwnTensorDesc *desc; ColiCudaTensor *tensor; int device; } cuda_weights[128];
    int cuda_weight_count;
#endif
} QwnDecoder;

int qwn_decoder_open(QwnDecoder *d, const char *path, int ctx_size,
                     const char **error);
int qwn_decoder_open_with_config(QwnDecoder *d, const char *path,
                                 const QwnRuntimeConfig *config,
                                 const char **error);
const QwnRuntimeMetrics *qwn_decoder_metrics(const QwnDecoder *d);
void qwn_decoder_refresh_runtime_metrics(QwnDecoder *d);
const QwnGenerationMetrics *qwn_decoder_generation_metrics(const QwnDecoder *d);
const QwnStartupMetrics *qwn_decoder_startup_metrics(const QwnDecoder *d);
void qwn_decoder_close(QwnDecoder *d);
void qwn_decoder_reset(QwnDecoder *d);

/* Consume one token and return logits predicting the next token. */
int qwn_decoder_forward(QwnDecoder *d, int token, const float **logits);

/* Process a prompt, in chunked batches when the active configuration allows
 * it. Returns the logits for the last prompt token. */
int qwn_decoder_prefill(QwnDecoder *d, const int *tokens, int count);

/* Thinking-aware prompt ingestion: batches projections but applies the
 * per-token confidence/early-exit decision at each checkpoint layer. */
int qwn_decoder_prefill_thinking(QwnDecoder *d, const int *tokens, int count,
                                 QwnThinkingConfig *config);

/* Execute one native Qwen NextN/MTP draft step.  The preceding base-model
 * forward supplies the trunk hidden state; this function has an independent
 * MTP KV cache and never mutates the base-model KV cache or position. */
int qwn_decoder_mtp_forward(QwnDecoder *d, int token, const float **logits);
/* Continue a speculative MTP chain from the preceding MTP hidden state. */
int qwn_decoder_mtp_forward_chain(QwnDecoder *d, int token, const float **logits);
int qwn_decoder_has_native_mtp(const QwnDecoder *d);

/* Forward with configurable thinking depth and early exit */
int qwn_decoder_forward_thinking(QwnDecoder *d, int token, const float **logits,
                                QwnThinkingConfig *config);

/* Greedy / sampled decode. callback receives each decoded byte chunk. */
int qwn_decoder_generate(QwnDecoder *d, const int *prompt, int prompt_count,
                         int max_new_tokens, float temperature, float top_p,
                         void (*callback)(const char *, int, void *), void *opaque);

/* Lightweight transactional checkpoint and batched multi-token verification for
 * speculative / prompt-lookup decoding. Non-SSM models roll back in O(1);
 * hybrid DeltaNet models store per-step recurrence inputs for zero-matmul replay. */
typedef struct {
    int position;
    int paged_num_tokens;
    float *ssm_states;
    float *ssm_conv_states;
    size_t ssm_state_bytes;
    size_t ssm_conv_bytes;
    int is_valid;
} QwnDecoderCheckpoint;

int qwn_decoder_checkpoint_init(const QwnDecoder *d, QwnDecoderCheckpoint *cp);
void qwn_decoder_checkpoint_free(QwnDecoderCheckpoint *cp);
void qwn_decoder_checkpoint_save(const QwnDecoder *d, QwnDecoderCheckpoint *cp);
void *qwn_decoder_ssm_replay_alloc(const QwnDecoder *d, int max_steps);
void qwn_decoder_ssm_replay_free(void *replay);
int qwn_decoder_checkpoint_restore_prefix(QwnDecoder *d,
                                          const QwnDecoderCheckpoint *cp,
                                          const void *ssm_replay,
                                          int keep_tokens);
int qwn_decoder_verify_batch(QwnDecoder *d, const int *tokens, int count,
                             float *logits_out, void *ssm_replay);

typedef struct {
    QwnDecoderCheckpoint cp;
    int *tokens;
    int token_count;
    int cap;
    int next_capture_pos;
} QwnPrefixAnchor;

int qwn_prefix_anchor_init(const QwnDecoder *d, QwnPrefixAnchor *anchor);
void qwn_prefix_anchor_free(QwnPrefixAnchor *anchor);
void qwn_prefix_anchor_capture(const QwnDecoder *d, QwnPrefixAnchor *anchor);
int qwn_decoder_prepare_prefix_resume(QwnDecoder *d,
                                      const int *prompt, int prompt_count,
                                      QwnPrefixAnchor *anchor,
                                      int *out_reused_tokens);
int qwn_decoder_generate_resumed(QwnDecoder *d, const int *prompt, int prompt_count,
                                 int resume_reused,
                                 int max_new_tokens, float temperature, float top_p,
                                 QwnPrefixAnchor *anchor,
                                 void (*callback)(const char *, int, void *), void *opaque);

/* Monotonic wall-clock helper shared with thinking and speculative modules. */
double qwn_decode_wall_seconds(void);

#endif
