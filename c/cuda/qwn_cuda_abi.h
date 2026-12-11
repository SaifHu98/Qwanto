#ifndef QWN_CUDA_ABI_H
#define QWN_CUDA_ABI_H

/*
 * Versioned C ABI between qwnrun and qwn_cuda.dll.
 *
 * This header intentionally contains no CUDA runtime types.  The host can
 * validate and load the DLL without linking against cudart, while the CUDA
 * implementation can use the same fixed-width contract.  Every public
 * structure begins with QwnCudaAbiHeader so newer implementations can append
 * fields without making older qwnrun builds read past the advertised size.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(QWN_CUDA_BUILDING_DLL)
#define QWN_CUDA_ABI_API __declspec(dllexport)
#else
#define QWN_CUDA_ABI_API
#endif

#define QWN_CUDA_ABI_VERSION 1u
#define QWN_CUDA_ABI_NAME "qwn_cuda_hypervsq2"
#define QWN_CUDA_HYPERVSQ2_BLOCK_BYTES 74u
#define QWN_CUDA_HYPERVSQ2_BLOCK_ELEMENTS 256u
/* Granite's routed MoE touches 24 layers x 8 experts x 3 projections plus
 * attention/head tensors in the first token; 512 slots filled before the
 * router path completed.  The resident set is still bounded by the CUDA
 * memory budget, not by this array size. */
#define QWN_CUDA_MAX_RESIDENT_TENSORS 4096u
#define QWN_CUDA_MAX_RESIDENT_KV_CACHES 128u

typedef struct {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t reserved[4];
} QwnCudaAbiHeader;

static inline void qwn_cuda_abi_header_init(QwnCudaAbiHeader *header,
                                             uint32_t struct_size) {
    if (!header) return;
    header->struct_size = struct_size;
    header->abi_version = QWN_CUDA_ABI_VERSION;
    header->reserved[0] = 0;
    header->reserved[1] = 0;
    header->reserved[2] = 0;
    header->reserved[3] = 0;
}

enum {
    QWN_CUDA_CAP_HYPERVSQ2_GEMV = 1ull << 0,
    QWN_CUDA_CAP_HYPERVSQ2_GEMM = 1ull << 1,
    QWN_CUDA_CAP_RESIDENT_WEIGHTS = 1ull << 2,
    QWN_CUDA_CAP_TELEMETRY = 1ull << 3,
    QWN_CUDA_CAP_DEVICE_ENUMERATION = 1ull << 4,
    QWN_CUDA_CAP_Q8_KV = 1ull << 5,
    QWN_CUDA_CAP_Q8_0_GEMV = 1ull << 6,
    QWN_CUDA_CAP_Q4_0_GEMV = 1ull << 7,
    QWN_CUDA_CAP_F32_GEMV = 1ull << 8,
    QWN_CUDA_CAP_RESIDENT_FORWARD = 1ull << 9,
    QWN_CUDA_CAP_CUDA_GRAPH = 1ull << 10,
    QWN_CUDA_CAP_RESIDENT_MOE = 1ull << 11
};

typedef enum {
    QWN_CUDA_STATUS_OK = 0,
    QWN_CUDA_STATUS_INVALID_ARGUMENT = -1,
    QWN_CUDA_STATUS_ABI_MISMATCH = -2,
    QWN_CUDA_STATUS_UNAVAILABLE = -3,
    QWN_CUDA_STATUS_OUT_OF_MEMORY = -4,
    QWN_CUDA_STATUS_UNSUPPORTED = -5,
    QWN_CUDA_STATUS_RUNTIME_ERROR = -6
} QwnCudaStatus;

typedef enum {
    QWN_CUDA_TENSOR_HYPERVSQ2_74 = 1,
    QWN_CUDA_TENSOR_Q8_0_34 = 2,
    QWN_CUDA_TENSOR_Q4_0_18 = 3,
    /* Row-major float32 weights, four bytes per element.  Used for tensors
     * such as the MoE router, which the CPU intentionally keeps in fp32. */
    QWN_CUDA_TENSOR_F32_4 = 4,
    /* Additive dense element dtypes used only for embedding lookups. */
    QWN_CUDA_TENSOR_F16_2 = 5,
    QWN_CUDA_TENSOR_BF16_2 = 6
} QwnCudaTensorDType;

typedef enum {
    QWN_CUDA_INPUT_Q8 = 1,
    /* ``input_q8`` then points at a row-major float32 activation buffer of
     * ``batch * input_stride`` elements.  Q8_0 weights are dequantized against
     * fp32 activations so the GPU result matches the CPU Q8_0 kernel, which
     * deliberately keeps activations in fp32. */
    QWN_CUDA_INPUT_F32 = 2
} QwnCudaInputMode;

typedef struct {
    QwnCudaAbiHeader header;
    uint64_t capability_bits;
    uint32_t max_devices;
    uint32_t max_resident_tensors;
    uint32_t hypervsq2_block_bytes;
    uint32_t hypervsq2_block_elements;
    char abi_name[32];
} QwnCudaAbiInfo;

typedef struct {
    QwnCudaAbiHeader header;
    int32_t device_id;
    int32_t compute_major;
    int32_t compute_minor;
    uint64_t total_vram_bytes;
    uint64_t free_vram_bytes;
    char name[128];
    char driver[64];
} QwnCudaDeviceInfo;

typedef struct {
    QwnCudaAbiHeader header;
    int32_t device_id;
    uint32_t flags;
    uint64_t memory_budget_bytes;
    uint64_t context_size;
} QwnCudaContextOptions;

typedef struct {
    QwnCudaAbiHeader header;
    void *opaque;
} QwnCudaContextHandle;

typedef struct {
    QwnCudaAbiHeader header;
    void *opaque;
} QwnCudaTensorHandle;

typedef struct {
    QwnCudaAbiHeader header;
    void *opaque;
} QwnCudaKvCacheHandle;

typedef struct {
    QwnCudaAbiHeader header;
    uint32_t max_tokens;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t reserved;
} QwnCudaKvCacheOptions;

typedef struct {
    QwnCudaAbiHeader header;
    QwnCudaKvCacheHandle cache;
    const float *host_key;
    const float *host_value;
    uint32_t n_channels;
    uint32_t token;
} QwnCudaKvAppendRequest;

typedef struct {
    QwnCudaAbiHeader header;
    QwnCudaKvCacheHandle cache;
    const float *host_query;
    float *host_output;
    uint32_t query_heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t position;
    float scale;
} QwnCudaKvAttentionRequest;

typedef struct {
    QwnCudaAbiHeader header;
    const void *host_data;
    uint64_t data_bytes;
    uint32_t dtype;
    uint32_t rows;
    uint32_t cols;
    uint32_t block_bytes;
} QwnCudaTensorUpload;

typedef struct {
    QwnCudaAbiHeader header;
    QwnCudaTensorHandle tensor;
    const int8_t *input_q8;
    float input_scale;
    const float *input_scales;
    float *output;
    uint32_t batch;
    uint32_t rows;
    uint32_t cols;
    uint32_t input_stride;
    uint32_t output_stride;
    uint32_t input_mode;
} QwnCudaGemmRequest;

typedef struct {
    QwnCudaAbiHeader header;
    uint64_t gpu_matmul_count;
    uint64_t gpu_kernel_launch_count;
    uint64_t gpu_projection_count;
    uint64_t gpu_upload_count;
    uint64_t gpu_upload_bytes;
    uint64_t gpu_resident_bytes;
    uint64_t cpu_matmul_fallback_count;
    uint64_t unsupported_projection_count;
    double gpu_kernel_ms;
    double gpu_transfer_ms;
    double gpu_sync_ms;
    int32_t device_id;
    uint32_t reserved_device;
    char device_name[128];
    char kernel_type[32];
    char dll_hash[65];
    uint64_t kv_cache_kernel_count;
    uint64_t kv_cache_upload_bytes;
    uint64_t kv_cache_resident_bytes;
    double kv_cache_kernel_ms;
    double kv_cache_transfer_ms;
    char kv_cache_kernel_type[32];
} QwnCudaTelemetry;

typedef int (*QwnCudaAbiQueryFn)(QwnCudaAbiInfo *info);
typedef int (*QwnCudaCapabilityQueryFn)(QwnCudaAbiInfo *info);
typedef int (*QwnCudaEnumerateDevicesFn)(QwnCudaDeviceInfo *devices,
                                         uint32_t capacity,
                                         uint32_t *count);
typedef int (*QwnCudaContextCreateFn)(const QwnCudaContextOptions *options,
                                      QwnCudaContextHandle *context);
typedef int (*QwnCudaContextDestroyFn)(QwnCudaContextHandle *context);
typedef int (*QwnCudaTensorUploadFn)(QwnCudaContextHandle *context,
                                     const QwnCudaTensorUpload *upload,
                                     QwnCudaTensorHandle *tensor);
typedef int (*QwnCudaTensorReleaseFn)(QwnCudaContextHandle *context,
                                      QwnCudaTensorHandle *tensor);
typedef int (*QwnCudaKvCreateFn)(QwnCudaContextHandle *context,
                                  const QwnCudaKvCacheOptions *options,
                                  QwnCudaKvCacheHandle *cache);
typedef int (*QwnCudaKvDestroyFn)(QwnCudaContextHandle *context,
                                  QwnCudaKvCacheHandle *cache);
typedef int (*QwnCudaKvAppendFn)(QwnCudaContextHandle *context,
                                 const QwnCudaKvAppendRequest *request,
                                 QwnCudaTelemetry *telemetry);
typedef int (*QwnCudaKvAttentionFn)(QwnCudaContextHandle *context,
                                    const QwnCudaKvAttentionRequest *request,
                                    QwnCudaTelemetry *telemetry);
typedef int (*QwnCudaKvResetFn)(QwnCudaContextHandle *context,
                                QwnCudaKvCacheHandle *cache);
typedef int (*QwnCudaGemvFn)(QwnCudaContextHandle *context,
                             const QwnCudaGemmRequest *request,
                             QwnCudaTelemetry *telemetry);
typedef int (*QwnCudaGemmFn)(QwnCudaContextHandle *context,
                             const QwnCudaGemmRequest *request,
                             QwnCudaTelemetry *telemetry);
typedef int (*QwnCudaSynchronizeFn)(QwnCudaContextHandle *context);
typedef int (*QwnCudaTelemetryFn)(QwnCudaContextHandle *context,
                                  QwnCudaTelemetry *telemetry);
typedef int (*QwnCudaLastErrorFn)(char *buffer, uint32_t buffer_size);

QWN_CUDA_ABI_API int qwn_cuda_abi_query(QwnCudaAbiInfo *info);
QWN_CUDA_ABI_API int qwn_cuda_abi_get_capabilities(QwnCudaAbiInfo *info);
QWN_CUDA_ABI_API int qwn_cuda_abi_enumerate_devices(QwnCudaDeviceInfo *devices,
                                                     uint32_t capacity,
                                                     uint32_t *count);
QWN_CUDA_ABI_API int qwn_cuda_abi_context_create(
    const QwnCudaContextOptions *options, QwnCudaContextHandle *context);
QWN_CUDA_ABI_API int qwn_cuda_abi_context_destroy(QwnCudaContextHandle *context);
QWN_CUDA_ABI_API int qwn_cuda_abi_upload_tensor(QwnCudaContextHandle *context,
                                                const QwnCudaTensorUpload *upload,
                                                QwnCudaTensorHandle *tensor);
QWN_CUDA_ABI_API int qwn_cuda_abi_release_tensor(QwnCudaContextHandle *context,
                                                 QwnCudaTensorHandle *tensor);
QWN_CUDA_ABI_API int qwn_cuda_abi_kv_cache_create(
    QwnCudaContextHandle *context, const QwnCudaKvCacheOptions *options,
    QwnCudaKvCacheHandle *cache);
QWN_CUDA_ABI_API int qwn_cuda_abi_kv_cache_destroy(
    QwnCudaContextHandle *context, QwnCudaKvCacheHandle *cache);
QWN_CUDA_ABI_API int qwn_cuda_abi_kv_cache_append(
    QwnCudaContextHandle *context, const QwnCudaKvAppendRequest *request,
    QwnCudaTelemetry *telemetry);
QWN_CUDA_ABI_API int qwn_cuda_abi_kv_cache_attention(
    QwnCudaContextHandle *context, const QwnCudaKvAttentionRequest *request,
    QwnCudaTelemetry *telemetry);
QWN_CUDA_ABI_API int qwn_cuda_abi_kv_cache_reset(
    QwnCudaContextHandle *context, QwnCudaKvCacheHandle *cache);
QWN_CUDA_ABI_API int qwn_cuda_abi_hypervsq2_gemv(QwnCudaContextHandle *context,
                                                const QwnCudaGemmRequest *request,
                                                QwnCudaTelemetry *telemetry);
QWN_CUDA_ABI_API int qwn_cuda_abi_hypervsq2_gemm(QwnCudaContextHandle *context,
                                                const QwnCudaGemmRequest *request,
                                                QwnCudaTelemetry *telemetry);
QWN_CUDA_ABI_API int qwn_cuda_abi_q8_0_gemv(QwnCudaContextHandle *context,
                                            const QwnCudaGemmRequest *request,
                                            QwnCudaTelemetry *telemetry);
QWN_CUDA_ABI_API int qwn_cuda_abi_q4_0_gemv(QwnCudaContextHandle *context,
                                            const QwnCudaGemmRequest *request,
                                            QwnCudaTelemetry *telemetry);
QWN_CUDA_ABI_API int qwn_cuda_abi_f32_gemv(QwnCudaContextHandle *context,
                                          const QwnCudaGemmRequest *request,
                                          QwnCudaTelemetry *telemetry);
QWN_CUDA_ABI_API int qwn_cuda_abi_synchronize(QwnCudaContextHandle *context);
QWN_CUDA_ABI_API int qwn_cuda_abi_get_telemetry(QwnCudaContextHandle *context,
                                                QwnCudaTelemetry *telemetry);
QWN_CUDA_ABI_API int qwn_cuda_abi_last_error(char *buffer, uint32_t buffer_size);

/* -------------------------------------------------------------------------
 * Optional additive GPU-resident full forward / prefill API (ABI v1+).
 * Hosts query symbols dynamically via GetProcAddress/dlsym so older DLLs
 * continue to satisfy ABI v1 without change.
 * ------------------------------------------------------------------------- */
typedef struct {
    QwnCudaAbiHeader header;
    uint32_t is_ssm;
    uint32_t q_out;
    uint32_t q_proj_out;
    uint32_t q_gate_out;
    uint32_t k_out;
    uint32_t v_out;
    uint32_t o_in;
    uint32_t ffn_out;
    uint32_t rope_dim;
    const float *input_norm_f32;
    const float *post_norm_f32;
    const float *q_norm_f32;
    const float *k_norm_f32;
    const float *q_bias_f32;
    const float *k_bias_f32;
    const float *v_bias_f32;
    const float *o_bias_f32;
    QwnCudaTensorUpload q_proj;
    QwnCudaTensorUpload k_proj;
    QwnCudaTensorUpload v_proj;
    QwnCudaTensorUpload o_proj;
    QwnCudaTensorUpload gate_proj;
    QwnCudaTensorUpload up_proj;
    QwnCudaTensorUpload down_proj;
    const float *ssm_a_f32;
    const float *ssm_dt_f32;
    const float *ssm_norm_f32;
    const float *ssm_conv_f32;
    QwnCudaTensorUpload ssm_qkv;
    QwnCudaTensorUpload ssm_gate;
    QwnCudaTensorUpload ssm_alpha;
    QwnCudaTensorUpload ssm_beta;
    QwnCudaTensorUpload ssm_out;
    /* Optional additive GPU-resident MoE fields (checked via struct_size). */
    uint32_t is_moe;
    uint32_t moe_expert_count;
    uint32_t moe_topk;
    uint32_t moe_norm_topk;
    uint32_t moe_intermediate;
    uint32_t moe_reserved;
    QwnCudaTensorUpload moe_router;
    const QwnCudaTensorUpload *moe_gate_projs;
    const QwnCudaTensorUpload *moe_up_projs;
    const QwnCudaTensorUpload *moe_down_projs;
} QwnCudaResidentLayerDesc;

typedef struct {
    QwnCudaAbiHeader header;
    uint32_t hidden;
    uint32_t intermediate;
    uint32_t layers;
    uint32_t heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t vocab;
    uint32_t max_ctx;
    uint32_t max_prefill_batch;
    uint32_t rope_half;
    uint32_t ssm_inner;
    uint32_t ssm_state;
    uint32_t ssm_groups;
    uint32_t ssm_conv_kernel;
    float rms_eps;
    float rope_theta;
    uint32_t lm_head_tied;
    uint32_t layer_count;
    const QwnCudaResidentLayerDesc *layer_descs;
    QwnCudaTensorUpload embed;
    QwnCudaTensorUpload lm_head;
    const float *final_norm_f32;
    const float *rope_cos_table;
    const float *rope_sin_table;
} QwnCudaResidentModelDesc;

typedef struct {
    QwnCudaAbiHeader header;
    void *opaque;
} QwnCudaResidentHandle;

typedef int (*QwnCudaResidentCreateFn)(QwnCudaContextHandle *context,
                                       const QwnCudaResidentModelDesc *desc,
                                       QwnCudaResidentHandle *resident);
typedef int (*QwnCudaResidentDestroyFn)(QwnCudaContextHandle *context,
                                        QwnCudaResidentHandle *resident);
typedef int (*QwnCudaResidentResetFn)(QwnCudaContextHandle *context,
                                      QwnCudaResidentHandle *resident);
typedef int (*QwnCudaResidentPrefillFn)(QwnCudaContextHandle *context,
                                        QwnCudaResidentHandle *resident,
                                        const int32_t *tokens, uint32_t count,
                                        uint32_t max_layers, int32_t compute_logits,
                                        float *host_logits, int32_t *out_next_token,
                                        QwnCudaTelemetry *telemetry);
typedef int (*QwnCudaResidentForwardFn)(QwnCudaContextHandle *context,
                                        QwnCudaResidentHandle *resident,
                                        int32_t token, uint32_t max_layers,
                                        int32_t checkpoint1, int32_t checkpoint2,
                                        float think_threshold, float think_temp,
                                        float *host_logits, int32_t *out_exit_layer,
                                        float *out_confidence,
                                        QwnCudaTelemetry *telemetry);
typedef int (*QwnCudaResidentForwardGreedyFn)(QwnCudaContextHandle *context,
                                              QwnCudaResidentHandle *resident,
                                              int32_t token, uint32_t max_layers,
                                              int32_t checkpoint1, int32_t checkpoint2,
                                              float think_threshold, float think_temp,
                                              int32_t *out_next_token,
                                              int32_t *out_exit_layer,
                                              float *out_confidence,
                                              QwnCudaTelemetry *telemetry);
typedef int (*QwnCudaResidentCheckpointSaveFn)(
    QwnCudaContextHandle *context, QwnCudaResidentHandle *resident,
    uint32_t *out_position);
typedef int (*QwnCudaResidentCheckpointRestoreFn)(
    QwnCudaContextHandle *context, QwnCudaResidentHandle *resident,
    uint32_t keep_tokens);
typedef int (*QwnCudaResidentVerifyGreedyFn)(
    QwnCudaContextHandle *context, QwnCudaResidentHandle *resident,
    const int32_t *tokens, uint32_t count, uint32_t max_layers,
    int32_t record_ssm_history, int32_t *out_next_tokens,
    QwnCudaTelemetry *telemetry);

QWN_CUDA_ABI_API int qwn_cuda_abi_resident_create(
    QwnCudaContextHandle *context, const QwnCudaResidentModelDesc *desc,
    QwnCudaResidentHandle *resident);
QWN_CUDA_ABI_API int qwn_cuda_abi_resident_destroy(
    QwnCudaContextHandle *context, QwnCudaResidentHandle *resident);
QWN_CUDA_ABI_API int qwn_cuda_abi_resident_reset(
    QwnCudaContextHandle *context, QwnCudaResidentHandle *resident);
QWN_CUDA_ABI_API int qwn_cuda_abi_resident_prefill(
    QwnCudaContextHandle *context, QwnCudaResidentHandle *resident,
    const int32_t *tokens, uint32_t count, uint32_t max_layers,
    int32_t compute_logits, float *host_logits, int32_t *out_next_token,
    QwnCudaTelemetry *telemetry);
QWN_CUDA_ABI_API int qwn_cuda_abi_resident_forward(
    QwnCudaContextHandle *context, QwnCudaResidentHandle *resident,
    int32_t token, uint32_t max_layers, int32_t checkpoint1, int32_t checkpoint2,
    float think_threshold, float think_temp, float *host_logits,
    int32_t *out_exit_layer, float *out_confidence, QwnCudaTelemetry *telemetry);
QWN_CUDA_ABI_API int qwn_cuda_abi_resident_forward_greedy(
    QwnCudaContextHandle *context, QwnCudaResidentHandle *resident,
    int32_t token, uint32_t max_layers, int32_t checkpoint1, int32_t checkpoint2,
    float think_threshold, float think_temp, int32_t *out_next_token,
    int32_t *out_exit_layer, float *out_confidence, QwnCudaTelemetry *telemetry);
QWN_CUDA_ABI_API int qwn_cuda_abi_resident_checkpoint_save(
    QwnCudaContextHandle *context, QwnCudaResidentHandle *resident,
    uint32_t *out_position);
QWN_CUDA_ABI_API int qwn_cuda_abi_resident_checkpoint_restore(
    QwnCudaContextHandle *context, QwnCudaResidentHandle *resident,
    uint32_t keep_tokens);
QWN_CUDA_ABI_API int qwn_cuda_abi_resident_verify_greedy(
    QwnCudaContextHandle *context, QwnCudaResidentHandle *resident,
    const int32_t *tokens, uint32_t count, uint32_t max_layers,
    int32_t record_ssm_history, int32_t *out_next_tokens,
    QwnCudaTelemetry *telemetry);

#ifdef __cplusplus
}
#endif

#endif /* QWN_CUDA_ABI_H */
