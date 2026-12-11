#include "qwn_cuda_abi.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#define QWN_CUDA_SPEC_MAX_BATCH 16u

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <string>
#include <vector>

namespace {

struct ResidentTensor {
    void *device = nullptr;
    std::uint64_t bytes = 0;
    std::uint32_t rows = 0;
    std::uint32_t cols = 0;
    std::uint32_t dtype = 0;
    std::uint32_t block_bytes = 0;
    std::uint64_t row_bytes = 0;
};

struct ResidentKvCache {
    std::int8_t *key = nullptr;
    std::int8_t *value = nullptr;
    float *key_scales = nullptr;
    float *value_scales = nullptr;
    std::uint32_t max_tokens = 0;
    std::uint32_t kv_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t channels = 0;
    std::uint32_t scale_blocks = 0;
    std::uint32_t tokens = 0;
    std::uint64_t bytes = 0;
};

struct ResidentLayerGpu {
    std::uint32_t is_ssm = 0;
    std::uint32_t is_moe = 0;
    bool has_shared_ffn = false;
    std::uint32_t moe_expert_count = 0;
    std::uint32_t moe_topk = 0;
    std::uint32_t moe_norm_topk = 0;
    std::uint32_t moe_intermediate = 0;
    std::uint32_t q_out = 0;
    std::uint32_t q_proj_out = 0;
    std::uint32_t q_gate_out = 0;
    std::uint32_t k_out = 0;
    std::uint32_t v_out = 0;
    std::uint32_t o_in = 0;
    std::uint32_t ffn_out = 0;
    std::uint32_t rope_dim = 0;

    float *input_norm = nullptr;
    float *post_norm = nullptr;
    float *q_norm = nullptr;
    float *k_norm = nullptr;
    float *q_bias = nullptr;
    float *k_bias = nullptr;
    float *v_bias = nullptr;
    float *o_bias = nullptr;

    ResidentTensor q_proj{};
    ResidentTensor k_proj{};
    ResidentTensor v_proj{};
    ResidentTensor o_proj{};
    ResidentTensor gate_proj{};
    ResidentTensor up_proj{};
    ResidentTensor down_proj{};

    ResidentTensor moe_router{};
    void *moe_gate_slab = nullptr;
    void *moe_up_slab = nullptr;
    void *moe_down_slab = nullptr;
    std::uint32_t moe_dtype = 0;
    std::uint32_t moe_down_dtype = 0;
    std::uint64_t moe_gu_row_bytes = 0;
    std::uint64_t moe_gu_expert_bytes = 0;
    std::uint64_t moe_down_row_bytes = 0;
    std::uint64_t moe_down_expert_bytes = 0;

    std::uint16_t *kv_k_cache = nullptr;
    std::uint16_t *kv_v_cache = nullptr;
    std::uint64_t kv_bytes = 0;

    float *ssm_a = nullptr;
    float *ssm_dt = nullptr;
    float *ssm_norm = nullptr;
    float *ssm_conv = nullptr;
    ResidentTensor ssm_qkv{};
    ResidentTensor ssm_gate{};
    ResidentTensor ssm_alpha{};
    ResidentTensor ssm_beta{};
    ResidentTensor ssm_out{};
    float *ssm_state = nullptr;
    float *ssm_conv_state = nullptr;
    std::uint64_t ssm_state_bytes = 0;
    std::uint64_t ssm_conv_bytes = 0;
    /* Lazy GPU speculative checkpoint + replay history for SSM layers */
    float *ssm_state_cp = nullptr;
    float *ssm_conv_cp = nullptr;
    float *ssm_qkv_hist = nullptr;
    float *ssm_alpha_hist = nullptr;
    float *ssm_beta_hist = nullptr;
};

struct ResidentModelGpu {
    std::uint32_t hidden = 0;
    std::uint32_t intermediate = 0;
    std::uint32_t layers = 0;
    std::uint32_t heads = 0;
    std::uint32_t kv_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t vocab = 0;
    std::uint32_t max_ctx = 0;
    std::uint32_t max_prefill_batch = 64;
    std::uint32_t rope_half = 0;
    std::uint32_t ssm_inner = 0;
    std::uint32_t ssm_state = 0;
    std::uint32_t ssm_groups = 0;
    std::uint32_t ssm_conv_kernel = 0;
    std::uint32_t has_moe = 0;
    std::uint32_t max_moe_experts = 0;
    std::uint32_t max_moe_topk = 0;
    std::uint32_t max_moe_inter = 0;
    float rms_eps = 1e-6f;
    float rope_theta = 10000.0f;
    std::uint32_t lm_head_tied = 0;
    std::uint32_t position = 0;
    std::uint64_t allocated_bytes = 0;
    std::uint64_t kv_allocated_bytes = 0;
    char primary_kernel_name[32]{};

    ResidentTensor embed{};
    ResidentTensor lm_head{};
    float *final_norm = nullptr;
    float *rope_cos = nullptr;
    float *rope_sin = nullptr;
    std::vector<ResidentLayerGpu> layer_gpu;

    /* Persistent device workspace for zero-round-trip inference */
    std::uint32_t padded_k = 0;
    int32_t *d_tokens = nullptr;
    std::uint32_t *d_pos = nullptr;
    float *d_x = nullptr;
    float *d_xb = nullptr;
    float *d_hidden = nullptr;
    float *d_q = nullptr;
    float *d_gate = nullptr;
    float *d_up = nullptr;
    float *d_k = nullptr;
    float *d_v = nullptr;
    float *d_ctx = nullptr;
    std::int8_t *d_q8 = nullptr;
    float *d_q8_scale = nullptr;
    float *d_q8_blk_scales = nullptr;
    float *d_moe_logits = nullptr;
    std::int32_t *d_moe_ids = nullptr;
    float *d_moe_weights = nullptr;
    float *d_moe_hidden = nullptr;
    std::int8_t *d_moe_q8 = nullptr;
    float *d_moe_q8_blk_scales = nullptr;
    std::int32_t *d_moe_exp_offsets = nullptr;
    std::int32_t *d_moe_sorted_tok = nullptr;
    std::int32_t *d_moe_sorted_slot = nullptr;
    float *d_moe_out_tmp = nullptr;
    float *d_logits = nullptr;
    float *d_stage_val = nullptr;
    int32_t *d_stage_idx = nullptr;
    int32_t *d_token_out = nullptr;
    float *d_conf_out = nullptr;

    /* Pinned tiny scalar readback / upload buffers */
    int32_t *h_tokens_pin = nullptr;
    std::uint32_t *h_pos_pin = nullptr;
    int32_t *h_token_out_pin = nullptr;
    float *h_conf_out_pin = nullptr;

    /* CUDA Graph decode capture & kernel policy state */
    bool use_dp4a_q8 = true;
    bool use_wmma_prefill = true;
    bool use_cuda_graph = true;
    /* Lazy GPU speculative verification & rollback state */
    bool spec_cp_valid = false;
    std::uint32_t spec_cp_pos = 0;
    std::uint32_t spec_record_count = 0;
    bool spec_buffers_allocated = false;
    float *d_verify_logits = nullptr;
    float *d_verify_stage_val = nullptr;
    int32_t *d_verify_stage_idx = nullptr;
    int32_t *d_verify_tokens_out = nullptr;
    int32_t *h_verify_tokens_pin = nullptr;
    cudaGraphExec_t graph_greedy = nullptr;
    std::uint32_t graph_greedy_layers = 0;
    cudaGraphExec_t graph_logits = nullptr;
    std::uint32_t graph_logits_layers = 0;
    float *graph_logits_host_ptr = nullptr;
    std::uint64_t per_token_matmuls = 0;
    std::uint64_t per_token_launches = 0;
    std::uint64_t per_token_kv_kernels = 0;
};

struct RuntimeContext {
    int device = -1;
    std::uint64_t budget_bytes = 0;
    std::uint64_t resident_bytes = 0;
    cudaStream_t stream = nullptr;
    std::int8_t *device_input = nullptr;
    std::size_t input_capacity = 0;
    float *device_output = nullptr;
    std::size_t output_capacity = 0;
    float *device_scales = nullptr;
    std::size_t scale_capacity = 0;
    cudaEvent_t kernel_start = nullptr;
    cudaEvent_t kernel_end = nullptr;
    float *host_input = nullptr;
    std::size_t host_input_capacity = 0;
    float *host_output = nullptr;
    std::size_t host_output_capacity = 0;
    std::vector<ResidentTensor *> tensors;
    std::vector<ResidentKvCache *> kv_caches;
    std::vector<ResidentModelGpu *> models;
    float *device_kv_key = nullptr;
    float *device_kv_value = nullptr;
    float *device_kv_query = nullptr;
    float *device_kv_output = nullptr;
    std::size_t kv_float_capacity = 0;
    std::size_t kv_output_capacity = 0;
    QwnCudaTelemetry telemetry{};
};

std::mutex g_mutex;
std::string g_last_error;

void set_error(const char *message) {
    g_last_error = message ? message : "CUDA backend error";
}

void set_cuda_error(const char *operation, cudaError_t error) {
    char buffer[256];
    std::snprintf(buffer, sizeof(buffer), "%s: %s", operation,
                  cudaGetErrorString(error));
    set_error(buffer);
}

bool header_ok(const QwnCudaAbiHeader &header, std::size_t expected) {
    return header.abi_version == QWN_CUDA_ABI_VERSION &&
           header.struct_size >= expected;
}

void init_telemetry(QwnCudaTelemetry *telemetry, int device) {
    if (!telemetry) return;
    std::memset(telemetry, 0, sizeof(*telemetry));
    qwn_cuda_abi_header_init(&telemetry->header,
                             static_cast<std::uint32_t>(sizeof(*telemetry)));
    telemetry->device_id = device;
    std::snprintf(telemetry->kernel_type, sizeof(telemetry->kernel_type),
                  "hypervsq2-74-q8-reference");
    std::snprintf(telemetry->kv_cache_kernel_type,
                  sizeof(telemetry->kv_cache_kernel_type), "Unavailable");
}

RuntimeContext *context_from(const QwnCudaContextHandle *handle) {
    if (!handle || !header_ok(handle->header, sizeof(*handle)) || !handle->opaque)
        return nullptr;
    return static_cast<RuntimeContext *>(handle->opaque);
}

ResidentTensor *tensor_from(const QwnCudaTensorHandle &handle) {
    if (!header_ok(handle.header, sizeof(handle)) || !handle.opaque)
        return nullptr;
    return static_cast<ResidentTensor *>(handle.opaque);
}

ResidentKvCache *kv_from(const QwnCudaKvCacheHandle &handle) {
    if (!header_ok(handle.header, sizeof(handle)) || !handle.opaque)
        return nullptr;
    return static_cast<ResidentKvCache *>(handle.opaque);
}

ResidentModelGpu *resident_from(const QwnCudaResidentHandle *handle) {
    if (!handle || !header_ok(handle->header, sizeof(*handle)) || !handle->opaque)
        return nullptr;
    return static_cast<ResidentModelGpu *>(handle->opaque);
}

/* ---------- Device math helpers ---------- */

__device__ __forceinline__ float half_to_float_u16(std::uint16_t raw) {
    __half h;
    std::memcpy(&h, &raw, sizeof(h));
    return __half2float(h);
}

__device__ __forceinline__ float bf16_to_float_u16(std::uint16_t raw) {
    return __int_as_float(static_cast<int>(static_cast<std::uint32_t>(raw) << 16));
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}

__device__ __forceinline__ float warp_allreduce_sum_f32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

__device__ __forceinline__ float warp_allreduce_max_f32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    return v;
}

__host__ __device__ __forceinline__ std::uint32_t qwn_min_u32(std::uint32_t left,
                                                               std::uint32_t right) {
    return left < right ? left : right;
}

__device__ __forceinline__ float dev_sigmoid(float x) {
    return x >= 0.0f ? (1.0f / (1.0f + expf(-x)))
                     : (expf(x) / (1.0f + expf(x)));
}

__device__ __forceinline__ float dev_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

__device__ __forceinline__ int unpack_2bit_dp4a(std::uint8_t b) {
    const std::uint32_t x = static_cast<std::uint32_t>(b);
    const std::uint32_t p = (x & 0x03u)
                          | ((x & 0x0Cu) << 6)
                          | ((x & 0x30u) << 12)
                          | ((x & 0xC0u) << 18);
    /* Every byte is in {0..3}. Offset by 0x80 eliminates cross-byte borrow. */
    return static_cast<int>(((p ^ 0x80808080u) - 0x01010101u) ^ 0x80808080u);
}

__device__ __forceinline__ int load_int8x4(const std::int8_t *ptr) {
    if ((reinterpret_cast<std::uintptr_t>(ptr) & 3u) == 0u)
        return *reinterpret_cast<const int *>(ptr);
    return static_cast<int>(static_cast<std::uint32_t>(static_cast<std::uint8_t>(ptr[0])) |
                            (static_cast<std::uint32_t>(static_cast<std::uint8_t>(ptr[1])) << 8) |
                            (static_cast<std::uint32_t>(static_cast<std::uint8_t>(ptr[2])) << 16) |
                            (static_cast<std::uint32_t>(static_cast<std::uint8_t>(ptr[3])) << 24));
}

__device__ __forceinline__ int load_i32_2aligned(const std::uint8_t *ptr) {
    if ((reinterpret_cast<std::uintptr_t>(ptr) & 3u) == 0u)
        return __ldg(reinterpret_cast<const int *>(ptr));
    const std::uint16_t *p16 = reinterpret_cast<const std::uint16_t *>(ptr);
    const std::uint32_t lo = __ldg(p16);
    const std::uint32_t hi = __ldg(p16 + 1);
    return static_cast<int>(lo | (hi << 16));
}

/* ---------- Legacy Q8 KV kernels (ABI v1) ---------- */

__global__ void qwn_q8_quantize_token(const float *input, std::int8_t *output,
                                      float *scales, std::uint32_t channels) {
    const std::uint32_t block = blockIdx.x;
    const std::uint32_t start = block * 64u;
    if (start >= channels) return;
    const std::uint32_t valid = qwn_min_u32(64u, channels - start);
    __shared__ float max_abs[64];
    const std::uint32_t lane = threadIdx.x;
    float value = lane < valid ? input[start + lane] : 0.0f;
    max_abs[lane] = isfinite(value) ? fabsf(value) : 0.0f;
    __syncthreads();
    for (std::uint32_t stride = 32u; stride > 0; stride >>= 1) {
        if (lane < stride && max_abs[lane + stride] > max_abs[lane])
            max_abs[lane] = max_abs[lane + stride];
        __syncthreads();
    }
    const float scale = max_abs[0] > 0.0f ? max_abs[0] / 127.0f : 1.0f;
    if (lane == 0) scales[block] = scale;
    if (lane < valid) {
        float scaled = isfinite(value) ? value / scale : 0.0f;
        scaled = fminf(127.0f, fmaxf(-127.0f, scaled));
        output[start + lane] = static_cast<std::int8_t>(nearbyintf(scaled));
    }
}

__device__ float qwn_q8_value(const std::int8_t *values, const float *scales,
                              std::uint32_t token, std::uint32_t channel,
                              std::uint32_t channels) {
    return static_cast<float>(values[static_cast<std::uint64_t>(token) * channels + channel]) *
           scales[static_cast<std::uint64_t>(token) * ((channels + 63u) / 64u) + channel / 64u];
}

__global__ void qwn_q8_attention(const std::int8_t *keys, const std::int8_t *values,
                                 const float *key_scales, const float *value_scales,
                                 const float *query, float *output,
                                 std::uint32_t query_heads, std::uint32_t kv_heads,
                                 std::uint32_t head_dim, std::uint32_t channels,
                                 std::uint32_t position, float scale) {
    const std::uint32_t head = blockIdx.x;
    const std::uint32_t lane = threadIdx.x;
    if (head >= query_heads || lane >= 128u) return;
    const std::uint32_t kv_head = (head * kv_heads) / query_heads;
    const std::uint32_t offset = kv_head * head_dim;
    extern __shared__ float shared[];
    float *scores = shared;
    float *reduce = shared + position + 1u;
    const float *head_query = query + head * head_dim;
    for (std::uint32_t token = 0; token <= position; token++) {
        float dot = 0.0f;
        for (std::uint32_t channel = lane; channel < head_dim; channel += 128u)
            dot += head_query[channel] * qwn_q8_value(
                keys, key_scales, token, offset + channel, channels);
        reduce[lane] = dot;
        __syncthreads();
        for (std::uint32_t stride = 64u; stride > 0; stride >>= 1) {
            if (lane < stride) reduce[lane] += reduce[lane + stride];
            __syncthreads();
        }
        if (lane == 0) scores[token] = reduce[0] * scale;
        __syncthreads();
    }
    if (lane == 0) {
        float max_score = scores[0];
        for (std::uint32_t token = 1; token <= position; token++)
            max_score = fmaxf(max_score, scores[token]);
        float sum = 0.0f;
        for (std::uint32_t token = 0; token <= position; token++) {
            scores[token] = expf(scores[token] - max_score);
            sum += scores[token];
        }
        const float inverse = sum > 0.0f ? 1.0f / sum : 0.0f;
        float *head_output = output + head * head_dim;
        for (std::uint32_t channel = 0; channel < head_dim; channel++) {
            float result = 0.0f;
            for (std::uint32_t token = 0; token <= position; token++)
                result += scores[token] * qwn_q8_value(
                    values, value_scales, token, offset + channel, channels);
            head_output[channel] = result * inverse;
        }
    }
}

/* ---------- High-speed Vectorized Matrix Kernels ---------- */

/*
 * Fast HyperVSQ-2 GEMV with 4 warps/block, 4 threads per octant, __dp4a dot
 * products, and a single delayed warp reduction at the end of the row.
 */
__global__ void hypervsq2_gemv_q8(const std::uint8_t *weights,
                                   const std::int8_t *input,
                                   float input_scale,
                                   const float *input_scales,
                                   float *output,
                                   std::uint32_t batch,
                                   std::uint32_t rows,
                                   std::uint32_t cols,
                                   std::uint32_t input_stride,
                                   std::uint32_t output_stride,
                                   std::uint64_t row_bytes) {
    const std::uint32_t warp = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t row = blockIdx.x * 4u + warp;
    const std::uint32_t token = blockIdx.y;
    if (row >= rows || token >= batch) return;

    const std::uint8_t *row_ptr = weights + static_cast<std::uint64_t>(row) * row_bytes;
    const std::int8_t *input_ptr = input + static_cast<std::uint64_t>(token) * input_stride;
    const std::uint32_t oct = lane >> 2;
    const std::uint32_t sub = lane & 3u;
    const std::uint32_t blocks = (cols + 255u) / 256u;
    float total = 0.0f;

    for (std::uint32_t block = 0; block < blocks; block++) {
        const std::uint8_t *packed_block =
            row_ptr + static_cast<std::uint64_t>(block) * QWN_CUDA_HYPERVSQ2_BLOCK_BYTES;
        const float base = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(packed_block)));
        const float offset = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(packed_block + 2)));
        const std::uint8_t sub_byte = __ldg(packed_block + 4 + (oct >> 1));
        const int sub_value = (oct & 1u) ? (sub_byte >> 4) : (sub_byte & 15u);
        const std::uint32_t start8 = block * 256u + oct * 32u + sub * 8u;
        const std::uint8_t *oct_q = packed_block + 10 + oct * 8u + sub * 2u;

        int dot = 0;
        int asum = 0;
        if (start8 + 7u < cols) {
            const std::uint8_t b0 = __ldg(oct_q);
            const std::uint8_t b1 = __ldg(oct_q + 1);
            const int w0 = unpack_2bit_dp4a(b0);
            const int w1 = unpack_2bit_dp4a(b1);
            const int a0 = load_int8x4(input_ptr + start8);
            const int a1 = load_int8x4(input_ptr + start8 + 4u);
            dot = __dp4a(w0, a0, 0);
            dot = __dp4a(w1, a1, dot);
            asum = __dp4a(0x01010101, a0, 0);
            asum = __dp4a(0x01010101, a1, asum);
        } else if (start8 < cols) {
            const std::uint32_t cap = cols - start8;
            const std::uint16_t q16 = static_cast<std::uint16_t>(__ldg(oct_q)) |
                                      (static_cast<std::uint16_t>(__ldg(oct_q + 1)) << 8);
            for (std::uint32_t k = 0; k < cap; k++) {
                const int q = static_cast<int>((q16 >> (k * 2u)) & 3u) - 1;
                const int act = static_cast<int>(input_ptr[start8 + k]);
                dot += q * act;
                asum += act;
            }
        }
        const float eff_scale = base * (static_cast<float>(sub_value) * 0.125f);
        total += static_cast<float>(dot) * eff_scale +
                 static_cast<float>(asum) * offset;
    }
    const float scale = input_scales ? input_scales[token] : input_scale;
    float row_val = warp_sum_f32(total * scale);
    if (lane == 0u)
        output[static_cast<std::uint64_t>(token) * output_stride + row] = row_val;
}

/* Tiled batched HyperVSQ-2 GEMM: reads weights ONCE per 16-token tile */
__global__ void hypervsq2_gemm_q8_tiled(const std::uint8_t *weights,
                                         const std::int8_t *input,
                                         float input_scale,
                                         const float *input_scales,
                                         float *output,
                                         std::uint32_t batch,
                                         std::uint32_t rows,
                                         std::uint32_t cols,
                                         std::uint32_t input_stride,
                                         std::uint32_t output_stride,
                                         std::uint64_t row_bytes) {
    const std::uint32_t warp = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t row = blockIdx.x * 4u + warp;
    const std::uint32_t t0 = blockIdx.y * 16u;
    if (row >= rows || t0 >= batch) return;
    const std::uint32_t n_tok = qwn_min_u32(16u, batch - t0);

    const std::uint8_t *row_ptr = weights + static_cast<std::uint64_t>(row) * row_bytes;
    const std::uint32_t oct = lane >> 2;
    const std::uint32_t sub = lane & 3u;
    const std::uint32_t blocks = (cols + 255u) / 256u;
    float total[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                       0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (std::uint32_t block = 0; block < blocks; block++) {
        const std::uint8_t *packed_block =
            row_ptr + static_cast<std::uint64_t>(block) * QWN_CUDA_HYPERVSQ2_BLOCK_BYTES;
        const float base = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(packed_block)));
        const float offset = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(packed_block + 2)));
        const std::uint8_t sub_byte = __ldg(packed_block + 4 + (oct >> 1));
        const int sub_value = (oct & 1u) ? (sub_byte >> 4) : (sub_byte & 15u);
        const std::uint32_t start8 = block * 256u + oct * 32u + sub * 8u;
        const std::uint8_t *oct_q = packed_block + 10 + oct * 8u + sub * 2u;
        const float eff_scale = base * (static_cast<float>(sub_value) * 0.125f);

        if (start8 + 7u < cols) {
            const int w0 = unpack_2bit_dp4a(__ldg(oct_q));
            const int w1 = unpack_2bit_dp4a(__ldg(oct_q + 1));
            for (std::uint32_t k = 0; k < n_tok; k++) {
                const std::int8_t *ip = input + static_cast<std::uint64_t>(t0 + k) * input_stride + start8;
                const int a0 = load_int8x4(ip);
                const int a1 = load_int8x4(ip + 4);
                int dk = __dp4a(w0, a0, 0);
                dk = __dp4a(w1, a1, dk);
                int ak = __dp4a(0x01010101, a0, 0);
                ak = __dp4a(0x01010101, a1, ak);
                total[k] += static_cast<float>(dk) * eff_scale + static_cast<float>(ak) * offset;
            }
        } else if (start8 < cols) {
            const std::uint32_t cap = cols - start8;
            const std::uint16_t q16 = static_cast<std::uint16_t>(__ldg(oct_q)) |
                                      (static_cast<std::uint16_t>(__ldg(oct_q + 1)) << 8);
            for (std::uint32_t k = 0; k < n_tok; k++) {
                const std::int8_t *ip = input + static_cast<std::uint64_t>(t0 + k) * input_stride + start8;
                int dk = 0, ak = 0;
                for (std::uint32_t j = 0; j < cap; j++) {
                    const int q = static_cast<int>((q16 >> (j * 2u)) & 3u) - 1;
                    const int act = static_cast<int>(ip[j]);
                    dk += q * act;
                    ak += act;
                }
                total[k] += static_cast<float>(dk) * eff_scale + static_cast<float>(ak) * offset;
            }
        }
    }
    for (std::uint32_t k = 0; k < n_tok; k++) {
        const float sc = input_scales ? input_scales[t0 + k] : input_scale;
        float row_val = warp_sum_f32(total[k] * sc);
        if (lane == 0u)
            output[static_cast<std::uint64_t>(t0 + k) * output_stride + row] = row_val;
    }
}

/*
 * High-ILP Vectorized Q8_0 GEMV (fp16 scale + 32 int8 weights per block, fp32 input).
 * 4 threads per Q8_0 block -> 8 weights/lane -> 8 blocks (256 elements) per warp iter.
 */
__global__ void q8_0_gemv_f32(const std::uint8_t *weights,
                              const float *input,
                              float *output,
                              std::uint32_t batch,
                              std::uint32_t rows,
                              std::uint32_t cols,
                              std::uint32_t input_stride,
                              std::uint32_t output_stride,
                              std::uint64_t row_bytes) {
    const std::uint32_t warp = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t row = blockIdx.x * 4u + warp;
    const std::uint32_t token = blockIdx.y;
    if (row >= rows || token >= batch) return;

    const std::uint8_t *row_ptr = weights + static_cast<std::uint64_t>(row) * row_bytes;
    const float *input_ptr = input + static_cast<std::uint64_t>(token) * input_stride;
    const std::uint32_t blocks = (cols + 31u) / 32u;
    const std::uint32_t blk_in_warp = lane >> 2;
    const std::uint32_t sub = lane & 3u;
    float total = 0.0f;

    for (std::uint32_t block = blk_in_warp; block < blocks; block += 8u) {
        const std::uint32_t idx = block * 32u + sub * 8u;
        if (idx >= cols) break;
        const std::uint8_t *packed = row_ptr + static_cast<std::uint64_t>(block) * 34u;
        const float scale = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(packed)));
        if (idx + 7u < cols) {
            const int w04 = load_i32_2aligned(packed + 2u + sub * 8u);
            const int w48 = load_i32_2aligned(packed + 6u + sub * 8u);
            const float w0 = static_cast<float>(static_cast<std::int8_t>(w04 & 0xff));
            const float w1 = static_cast<float>(static_cast<std::int8_t>((w04 >> 8) & 0xff));
            const float w2 = static_cast<float>(static_cast<std::int8_t>((w04 >> 16) & 0xff));
            const float w3 = static_cast<float>(static_cast<std::int8_t>((w04 >> 24) & 0xff));
            const float w4 = static_cast<float>(static_cast<std::int8_t>(w48 & 0xff));
            const float w5 = static_cast<float>(static_cast<std::int8_t>((w48 >> 8) & 0xff));
            const float w6 = static_cast<float>(static_cast<std::int8_t>((w48 >> 16) & 0xff));
            const float w7 = static_cast<float>(static_cast<std::int8_t>((w48 >> 24) & 0xff));
            float4 xa, xb;
            if ((reinterpret_cast<std::uintptr_t>(input_ptr + idx) & 15u) == 0u) {
                xa = *reinterpret_cast<const float4 *>(input_ptr + idx);
                xb = *reinterpret_cast<const float4 *>(input_ptr + idx + 4u);
            } else {
                xa.x = __ldg(input_ptr + idx);      xa.y = __ldg(input_ptr + idx + 1u);
                xa.z = __ldg(input_ptr + idx + 2u); xa.w = __ldg(input_ptr + idx + 3u);
                xb.x = __ldg(input_ptr + idx + 4u); xb.y = __ldg(input_ptr + idx + 5u);
                xb.z = __ldg(input_ptr + idx + 6u); xb.w = __ldg(input_ptr + idx + 7u);
            }
            total += scale * ((w0 * xa.x + w1 * xa.y + w2 * xa.z + w3 * xa.w) +
                              (w4 * xb.x + w5 * xb.y + w6 * xb.z + w7 * xb.w));
        } else {
            float partial = 0.0f;
            for (std::uint32_t j = 0u; j < 8u && idx + j < cols; j++) {
                partial += static_cast<float>(static_cast<std::int8_t>(packed[2u + sub * 8u + j])) *
                           __ldg(input_ptr + idx + j);
            }
            total += scale * partial;
        }
    }
    total = warp_sum_f32(total);
    if (lane == 0u)
        output[static_cast<std::uint64_t>(token) * output_stride + row] = total;
}

__global__ void q8_0_gate_up_swiglu_f32(const std::uint8_t *gate_w,
                                        const std::uint8_t *up_w,
                                        const float *input,
                                        float *output,
                                        std::uint32_t rows,
                                        std::uint32_t cols,
                                        std::uint64_t gate_row_bytes,
                                        std::uint64_t up_row_bytes) {
    const std::uint32_t warp = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t row = blockIdx.x * 4u + warp;
    if (row >= rows) return;

    const std::uint8_t *gp = gate_w + static_cast<std::uint64_t>(row) * gate_row_bytes;
    const std::uint8_t *up = up_w + static_cast<std::uint64_t>(row) * up_row_bytes;
    const std::uint32_t blocks = (cols + 31u) / 32u;
    const std::uint32_t blk_in_warp = lane >> 2;
    const std::uint32_t sub = lane & 3u;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (std::uint32_t block = blk_in_warp; block < blocks; block += 8u) {
        const std::uint32_t idx = block * 32u + sub * 8u;
        if (idx >= cols) break;
        const std::uint8_t *pg = gp + static_cast<std::uint64_t>(block) * 34u;
        const std::uint8_t *pu = up + static_cast<std::uint64_t>(block) * 34u;
        const float sg = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(pg)));
        const float su = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(pu)));
        if (idx + 7u < cols) {
            float4 xa, xb;
            if ((reinterpret_cast<std::uintptr_t>(input + idx) & 15u) == 0u) {
                xa = *reinterpret_cast<const float4 *>(input + idx);
                xb = *reinterpret_cast<const float4 *>(input + idx + 4u);
            } else {
                xa.x = __ldg(input + idx);      xa.y = __ldg(input + idx + 1u);
                xa.z = __ldg(input + idx + 2u); xa.w = __ldg(input + idx + 3u);
                xb.x = __ldg(input + idx + 4u); xb.y = __ldg(input + idx + 5u);
                xb.z = __ldg(input + idx + 6u); xb.w = __ldg(input + idx + 7u);
            }
            const int g04 = load_i32_2aligned(pg + 2u + sub * 8u);
            const int g48 = load_i32_2aligned(pg + 6u + sub * 8u);
            const int u04 = load_i32_2aligned(pu + 2u + sub * 8u);
            const int u48 = load_i32_2aligned(pu + 6u + sub * 8u);
            acc_g += sg * (
                (static_cast<float>(static_cast<std::int8_t>(g04 & 0xff)) * xa.x +
                 static_cast<float>(static_cast<std::int8_t>((g04 >> 8) & 0xff)) * xa.y +
                 static_cast<float>(static_cast<std::int8_t>((g04 >> 16) & 0xff)) * xa.z +
                 static_cast<float>(static_cast<std::int8_t>((g04 >> 24) & 0xff)) * xa.w) +
                (static_cast<float>(static_cast<std::int8_t>(g48 & 0xff)) * xb.x +
                 static_cast<float>(static_cast<std::int8_t>((g48 >> 8) & 0xff)) * xb.y +
                 static_cast<float>(static_cast<std::int8_t>((g48 >> 16) & 0xff)) * xb.z +
                 static_cast<float>(static_cast<std::int8_t>((g48 >> 24) & 0xff)) * xb.w));
            acc_u += su * (
                (static_cast<float>(static_cast<std::int8_t>(u04 & 0xff)) * xa.x +
                 static_cast<float>(static_cast<std::int8_t>((u04 >> 8) & 0xff)) * xa.y +
                 static_cast<float>(static_cast<std::int8_t>((u04 >> 16) & 0xff)) * xa.z +
                 static_cast<float>(static_cast<std::int8_t>((u04 >> 24) & 0xff)) * xa.w) +
                (static_cast<float>(static_cast<std::int8_t>(u48 & 0xff)) * xb.x +
                 static_cast<float>(static_cast<std::int8_t>((u48 >> 8) & 0xff)) * xb.y +
                 static_cast<float>(static_cast<std::int8_t>((u48 >> 16) & 0xff)) * xb.z +
                 static_cast<float>(static_cast<std::int8_t>((u48 >> 24) & 0xff)) * xb.w));
        } else {
            float pg_s = 0.0f, pu_s = 0.0f;
            for (std::uint32_t j = 0u; j < 8u && idx + j < cols; j++) {
                const float xv = __ldg(input + idx + j);
                pg_s += static_cast<float>(static_cast<std::int8_t>(pg[2u + sub * 8u + j])) * xv;
                pu_s += static_cast<float>(static_cast<std::int8_t>(pu[2u + sub * 8u + j])) * xv;
            }
            acc_g += sg * pg_s;
            acc_u += su * pu_s;
        }
    }
    acc_g = warp_sum_f32(acc_g);
    acc_u = warp_sum_f32(acc_u);
    if (lane == 0u) {
        output[row] = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
    }
}

/* Tiled batched Q8_0 GEMM: loads each 34B block ONCE per 8-token batch tile */
__global__ void q8_0_gemm_f32_tiled(const std::uint8_t *weights,
                                    const float *input,
                                    float *output,
                                    std::uint32_t batch,
                                    std::uint32_t rows,
                                    std::uint32_t cols,
                                    std::uint32_t input_stride,
                                    std::uint32_t output_stride,
                                    std::uint64_t row_bytes) {
    const std::uint32_t warp = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t row = blockIdx.x * 4u + warp;
    const std::uint32_t t0 = blockIdx.y * 8u;
    if (row >= rows || t0 >= batch) return;
    const std::uint32_t n_tok = qwn_min_u32(8u, batch - t0);

    const std::uint8_t *row_ptr = weights + static_cast<std::uint64_t>(row) * row_bytes;
    const std::uint32_t blocks = (cols + 31u) / 32u;
    const std::uint32_t blk_in_warp = lane >> 3;
    const std::uint32_t sub = lane & 7u;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (std::uint32_t block = blk_in_warp; block < blocks; block += 4u) {
        const std::uint32_t idx = block * 32u + sub * 4u;
        if (idx >= cols) break;
        const std::uint8_t *packed = row_ptr + static_cast<std::uint64_t>(block) * 34u;
        const float scale = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(packed)));
        const std::uint16_t wlo = __ldg(reinterpret_cast<const std::uint16_t *>(packed + 2u + sub * 4u));
        const std::uint16_t whi = __ldg(reinterpret_cast<const std::uint16_t *>(packed + 4u + sub * 4u));
        const float sw0 = static_cast<float>(static_cast<std::int8_t>(wlo & 0xffu)) * scale;
        const float sw1 = static_cast<float>(static_cast<std::int8_t>(wlo >> 8)) * scale;
        const float sw2 = static_cast<float>(static_cast<std::int8_t>(whi & 0xffu)) * scale;
        const float sw3 = static_cast<float>(static_cast<std::int8_t>(whi >> 8)) * scale;
        if (idx + 3u < cols) {
            for (std::uint32_t k = 0; k < n_tok; k++) {
                const float *ip = input + static_cast<std::uint64_t>(t0 + k) * input_stride + idx;
                float4 x4;
                if ((reinterpret_cast<std::uintptr_t>(ip) & 15u) == 0u) {
                    x4 = *reinterpret_cast<const float4 *>(ip);
                } else {
                    x4.x = __ldg(ip);
                    x4.y = __ldg(ip + 1u);
                    x4.z = __ldg(ip + 2u);
                    x4.w = __ldg(ip + 3u);
                }
                acc[k] += sw0 * x4.x + sw1 * x4.y + sw2 * x4.z + sw3 * x4.w;
            }
        } else {
            for (std::uint32_t k = 0; k < n_tok; k++) {
                const float *ip = input + static_cast<std::uint64_t>(t0 + k) * input_stride + idx;
                float p = sw0 * __ldg(ip);
                if (idx + 1u < cols) p += sw1 * __ldg(ip + 1u);
                if (idx + 2u < cols) p += sw2 * __ldg(ip + 2u);
                acc[k] += p;
            }
        }
    }
    for (std::uint32_t k = 0; k < n_tok; k++) {
        float sum = warp_sum_f32(acc[k]);
        if (lane == 0u)
            output[static_cast<std::uint64_t>(t0 + k) * output_stride + row] = sum;
    }
}

/*
 * Tensor Core (WMMA FP16->FP32) Tiled Q8_0 GEMM for Prefill & Speculative Verify.
 * Reads weights ONCE per BM_TOK token tile (16x less DRAM traffic vs 4x8 scalar
 * while accumulating in exact FP32 WMMA registers without activation quantization).
 */
template <int BM_TOK, int BN_OUT, int NTHREADS>
__global__ void q8_0_gemm_wmma_f32(const std::uint8_t * __restrict__ weights,
                                   const float * __restrict__ input,
                                   float * __restrict__ output,
                                   std::uint32_t batch,
                                   std::uint32_t rows,
                                   std::uint32_t cols,
                                   std::uint32_t input_stride,
                                   std::uint32_t output_stride,
                                   std::uint64_t row_bytes) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t warp = tid >> 5;
    const std::uint32_t n0 = blockIdx.x * static_cast<std::uint32_t>(BN_OUT);
    const std::uint32_t t0 = blockIdx.y * static_cast<std::uint32_t>(BM_TOK);
    if (n0 >= rows || t0 >= batch) return;

    __shared__ union {
        struct {
            __half A[BM_TOK][40];
            __half W[BN_OUT][40];
        } in;
        float C[BM_TOK][BN_OUT];
    } sh;

    const std::uint32_t wm = (BN_OUT == 64) ? 0u : (warp >> 1);
    const std::uint32_t wn = (BN_OUT == 64) ? warp : (warp & 1u);

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc;
    nvcuda::wmma::fill_fragment(acc, 0.0f);

    const std::uint32_t nblocks = cols >> 5;
    const std::uint32_t sub = tid & 7u;
    const std::uint32_t w_row_base = tid >> 3;
    const std::uint32_t w_row_step = static_cast<std::uint32_t>(NTHREADS) >> 3;

    for (std::uint32_t k_blk = 0u; k_blk < nblocks; k_blk++) {
        const std::uint32_t k_base = k_blk << 5;
        for (std::uint32_t idx = tid * 4u;
             idx < static_cast<std::uint32_t>(BM_TOK) * 32u;
             idx += static_cast<std::uint32_t>(NTHREADS) * 4u) {
            const std::uint32_t m_loc = idx >> 5;
            const std::uint32_t k_loc = idx & 31u;
            const std::uint32_t g_tok = t0 + m_loc;
            float4 fv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (g_tok < batch) {
                const float *ip = input + static_cast<std::uint64_t>(g_tok) * input_stride + k_base + k_loc;
                if ((reinterpret_cast<std::uintptr_t>(ip) & 15u) == 0u) {
                    fv = *reinterpret_cast<const float4 *>(ip);
                } else {
                    fv.x = __ldg(ip);
                    fv.y = __ldg(ip + 1u);
                    fv.z = __ldg(ip + 2u);
                    fv.w = __ldg(ip + 3u);
                }
            }
            *reinterpret_cast<__half2 *>(&sh.in.A[m_loc][k_loc]) = __floats2half2_rn(fv.x, fv.y);
            *reinterpret_cast<__half2 *>(&sh.in.A[m_loc][k_loc + 2u]) = __floats2half2_rn(fv.z, fv.w);
        }

        for (std::uint32_t r_loc = w_row_base; r_loc < static_cast<std::uint32_t>(BN_OUT); r_loc += w_row_step) {
            const std::uint32_t g_row = n0 + r_loc;
            if (g_row < rows) {
                const std::uint8_t *bp = weights + static_cast<std::uint64_t>(g_row) * row_bytes +
                                         static_cast<std::uint64_t>(k_blk) * 34u;
                const float ws = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(bp)));
                const int w4 = load_i32_2aligned(bp + 2u + sub * 4u);
                const float f0 = static_cast<float>(static_cast<std::int8_t>(w4 & 0xff)) * ws;
                const float f1 = static_cast<float>(static_cast<std::int8_t>((w4 >> 8) & 0xff)) * ws;
                const float f2 = static_cast<float>(static_cast<std::int8_t>((w4 >> 16) & 0xff)) * ws;
                const float f3 = static_cast<float>(static_cast<std::int8_t>((w4 >> 24) & 0xff)) * ws;
                *reinterpret_cast<__half2 *>(&sh.in.W[r_loc][sub * 4u]) = __floats2half2_rn(f0, f1);
                *reinterpret_cast<__half2 *>(&sh.in.W[r_loc][sub * 4u + 2u]) = __floats2half2_rn(f2, f3);
            } else {
                const __half2 hz = __floats2half2_rn(0.0f, 0.0f);
                *reinterpret_cast<__half2 *>(&sh.in.W[r_loc][sub * 4u]) = hz;
                *reinterpret_cast<__half2 *>(&sh.in.W[r_loc][sub * 4u + 2u]) = hz;
            }
        }
        __syncthreads();

        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> af0, af1;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> bf0, bf1;
        nvcuda::wmma::load_matrix_sync(af0, &sh.in.A[wm * 16u][0], 40);
        nvcuda::wmma::load_matrix_sync(bf0, &sh.in.W[wn * 16u][0], 40);
        nvcuda::wmma::mma_sync(acc, af0, bf0, acc);
        nvcuda::wmma::load_matrix_sync(af1, &sh.in.A[wm * 16u][16], 40);
        nvcuda::wmma::load_matrix_sync(bf1, &sh.in.W[wn * 16u][16], 40);
        nvcuda::wmma::mma_sync(acc, af1, bf1, acc);
        __syncthreads();
    }

    nvcuda::wmma::store_matrix_sync(&sh.C[wm * 16u][wn * 16u], acc, BN_OUT, nvcuda::wmma::mem_row_major);
    __syncthreads();

    const std::uint32_t m_rem = qwn_min_u32(static_cast<std::uint32_t>(BM_TOK), batch - t0);
    for (std::uint32_t idx = tid; idx < m_rem * static_cast<std::uint32_t>(BN_OUT); idx += NTHREADS) {
        const std::uint32_t r_loc = idx & static_cast<std::uint32_t>(BN_OUT - 1);
        const std::uint32_t m_loc = idx / static_cast<std::uint32_t>(BN_OUT);
        const std::uint32_t g_row = n0 + r_loc;
        if (g_row < rows) {
            output[static_cast<std::uint64_t>(t0 + m_loc) * output_stride + g_row] = sh.C[m_loc][r_loc];
        }
    }
#endif
}

/*
 * High-ILP Double-K (BK=64) 64x64 WMMA Tensor Core Q8_0 GEMM for large prefill.
 * Halves __syncthreads() barriers and halves global input reads vs 64x32x32.
 */
__global__ void q8_0_gemm_wmma_bk64_64x64(const std::uint8_t * __restrict__ weights,
                                          const float * __restrict__ input,
                                          float * __restrict__ output,
                                          std::uint32_t batch,
                                          std::uint32_t rows,
                                          std::uint32_t cols,
                                          std::uint32_t input_stride,
                                          std::uint32_t output_stride,
                                          std::uint64_t row_bytes) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t warp = tid >> 5;
    const std::uint32_t n0 = blockIdx.x * 64u;
    const std::uint32_t t0 = blockIdx.y * 64u;
    if (n0 >= rows || t0 >= batch) return;

    __shared__ union {
        struct {
            __half A[64][72];
            __half W[64][72];
        } in;
        float C[64][64];
    } sh;

    const std::uint32_t wm = warp >> 1;      /* 0..3 -> 16 M rows each */
    const std::uint32_t wn_base = (warp & 1u) * 32u; /* 0 or 32 -> 2x16 N cols */

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    nvcuda::wmma::fill_fragment(acc0, 0.0f);
    nvcuda::wmma::fill_fragment(acc1, 0.0f);

    const std::uint32_t nblocks = cols >> 5;
    const std::uint32_t w_blk_tile = tid >> 1;    /* 0..127 across 64 rows x 2 K-blks */
    const std::uint32_t r_loc = w_blk_tile >> 1;  /* 0..63 */
    const std::uint32_t k_sub_blk = w_blk_tile & 1u; /* 0 or 1 within BK=64 */
    const std::uint32_t half_blk = tid & 1u;      /* 0 (elems 0..15) or 1 (16..31) */
    const std::uint32_t w_k_dst = k_sub_blk * 32u + half_blk * 16u;
    const std::uint32_t g_w_row = n0 + r_loc;

    for (std::uint32_t k_blk = 0u; k_blk < nblocks; k_blk += 2u) {
        const std::uint32_t k_base = k_blk << 5;
        /* Load A[64][64]: 256 threads x 4 float4 iterations = 4096 floats */
        for (std::uint32_t idx = tid * 4u; idx < 4096u; idx += 1024u) {
            const std::uint32_t m_loc = idx >> 6;
            const std::uint32_t k_loc = idx & 63u;
            const std::uint32_t g_tok = t0 + m_loc;
            float4 fv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (g_tok < batch) {
                const float *ip = input + static_cast<std::uint64_t>(g_tok) * input_stride + k_base + k_loc;
                if ((reinterpret_cast<std::uintptr_t>(ip) & 15u) == 0u) {
                    fv = *reinterpret_cast<const float4 *>(ip);
                } else {
                    fv.x = __ldg(ip); fv.y = __ldg(ip + 1u);
                    fv.z = __ldg(ip + 2u); fv.w = __ldg(ip + 3u);
                }
            }
            *reinterpret_cast<__half2 *>(&sh.in.A[m_loc][k_loc]) = __floats2half2_rn(fv.x, fv.y);
            *reinterpret_cast<__half2 *>(&sh.in.A[m_loc][k_loc + 2u]) = __floats2half2_rn(fv.z, fv.w);
        }

        /* Load W[64][64]: 1 pass, zero loops (16 weights per thread) */
        if (g_w_row < rows) {
            const std::uint8_t *bp = weights + static_cast<std::uint64_t>(g_w_row) * row_bytes +
                                     static_cast<std::uint64_t>(k_blk + k_sub_blk) * 34u;
            const float ws = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(bp)));
            const std::uint8_t *qp = bp + 2u + half_blk * 16u;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                const int w4 = load_i32_2aligned(qp + q * 4);
                *reinterpret_cast<__half2 *>(&sh.in.W[r_loc][w_k_dst + q * 4]) = __floats2half2_rn(
                    static_cast<float>(static_cast<std::int8_t>(w4 & 0xff)) * ws,
                    static_cast<float>(static_cast<std::int8_t>((w4 >> 8) & 0xff)) * ws);
                *reinterpret_cast<__half2 *>(&sh.in.W[r_loc][w_k_dst + q * 4 + 2]) = __floats2half2_rn(
                    static_cast<float>(static_cast<std::int8_t>((w4 >> 16) & 0xff)) * ws,
                    static_cast<float>(static_cast<std::int8_t>((w4 >> 24) & 0xff)) * ws);
            }
        } else {
            const __half2 hz = __floats2half2_rn(0.0f, 0.0f);
            #pragma unroll
            for (int q = 0; q < 8; q++)
                *reinterpret_cast<__half2 *>(&sh.in.W[r_loc][w_k_dst + q * 2]) = hz;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> af;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> bf0, bf1;
            nvcuda::wmma::load_matrix_sync(af, &sh.in.A[wm * 16u][ks], 72);
            nvcuda::wmma::load_matrix_sync(bf0, &sh.in.W[wn_base][ks], 72);
            nvcuda::wmma::mma_sync(acc0, af, bf0, acc0);
            nvcuda::wmma::load_matrix_sync(bf1, &sh.in.W[wn_base + 16u][ks], 72);
            nvcuda::wmma::mma_sync(acc1, af, bf1, acc1);
        }
        __syncthreads();
    }

    nvcuda::wmma::store_matrix_sync(&sh.C[wm * 16u][wn_base], acc0, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sh.C[wm * 16u][wn_base + 16u], acc1, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();

    const std::uint32_t m_rem = qwn_min_u32(64u, batch - t0);
    for (std::uint32_t idx = tid; idx < m_rem * 64u; idx += 256u) {
        const std::uint32_t r_loc_out = idx & 63u;
        const std::uint32_t m_loc_out = idx >> 6;
        const std::uint32_t g_row = n0 + r_loc_out;
        if (g_row < rows) {
            output[static_cast<std::uint64_t>(t0 + m_loc_out) * output_stride + g_row] = sh.C[m_loc_out][r_loc_out];
        }
    }
#endif
}

/* Fused 3-projection & 4-projection Q8_0 decode GEMV sharing the same input */
__global__ void q8_0_gemv3_f32(const std::uint8_t *w0, float *out0, std::uint32_t r0, std::uint64_t rb0,
                               const std::uint8_t *w1, float *out1, std::uint32_t r1, std::uint64_t rb1,
                               const std::uint8_t *w2, float *out2, std::uint32_t r2, std::uint64_t rb2,
                               const float *input, std::uint32_t cols) {
    const std::uint32_t warp = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t grow = blockIdx.x * 4u + warp;

    const std::uint8_t *weights = nullptr;
    float *out = nullptr;
    std::uint32_t row = 0u;
    std::uint64_t row_bytes = 0u;
    if (grow < r0) {
        weights = w0; out = out0; row = grow; row_bytes = rb0;
    } else if (grow < r0 + r1) {
        weights = w1; out = out1; row = grow - r0; row_bytes = rb1;
    } else if (grow < r0 + r1 + r2) {
        weights = w2; out = out2; row = grow - r0 - r1; row_bytes = rb2;
    } else {
        return;
    }

    const std::uint8_t *row_ptr = weights + static_cast<std::uint64_t>(row) * row_bytes;
    const std::uint32_t blocks = (cols + 31u) / 32u;
    const std::uint32_t blk_in_warp = lane >> 2;
    const std::uint32_t sub = lane & 3u;
    float total = 0.0f;

    for (std::uint32_t block = blk_in_warp; block < blocks; block += 8u) {
        const std::uint32_t idx = block * 32u + sub * 8u;
        if (idx >= cols) break;
        const std::uint8_t *packed = row_ptr + static_cast<std::uint64_t>(block) * 34u;
        const float scale = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(packed)));
        if (idx + 7u < cols) {
            const int w04 = load_i32_2aligned(packed + 2u + sub * 8u);
            const int w48 = load_i32_2aligned(packed + 6u + sub * 8u);
            float4 xa, xb;
            if ((reinterpret_cast<std::uintptr_t>(input + idx) & 15u) == 0u) {
                xa = *reinterpret_cast<const float4 *>(input + idx);
                xb = *reinterpret_cast<const float4 *>(input + idx + 4u);
            } else {
                xa.x = __ldg(input + idx);      xa.y = __ldg(input + idx + 1u);
                xa.z = __ldg(input + idx + 2u); xa.w = __ldg(input + idx + 3u);
                xb.x = __ldg(input + idx + 4u); xb.y = __ldg(input + idx + 5u);
                xb.z = __ldg(input + idx + 6u); xb.w = __ldg(input + idx + 7u);
            }
            total += scale * (
                (static_cast<float>(static_cast<std::int8_t>(w04 & 0xff)) * xa.x +
                 static_cast<float>(static_cast<std::int8_t>((w04 >> 8) & 0xff)) * xa.y +
                 static_cast<float>(static_cast<std::int8_t>((w04 >> 16) & 0xff)) * xa.z +
                 static_cast<float>(static_cast<std::int8_t>((w04 >> 24) & 0xff)) * xa.w) +
                (static_cast<float>(static_cast<std::int8_t>(w48 & 0xff)) * xb.x +
                 static_cast<float>(static_cast<std::int8_t>((w48 >> 8) & 0xff)) * xb.y +
                 static_cast<float>(static_cast<std::int8_t>((w48 >> 16) & 0xff)) * xb.z +
                 static_cast<float>(static_cast<std::int8_t>((w48 >> 24) & 0xff)) * xb.w));
        } else {
            float partial = 0.0f;
            for (std::uint32_t j = 0u; j < 8u && idx + j < cols; j++) {
                partial += static_cast<float>(static_cast<std::int8_t>(packed[2u + sub * 8u + j])) *
                           __ldg(input + idx + j);
            }
            total += scale * partial;
        }
    }
    total = warp_sum_f32(total);
    if (lane == 0u) out[row] = total;
}

__global__ void q8_0_gemv4_f32(const std::uint8_t *w0, float *out0, std::uint32_t r0, std::uint64_t rb0,
                               const std::uint8_t *w1, float *out1, std::uint32_t r1, std::uint64_t rb1,
                               const std::uint8_t *w2, float *out2, std::uint32_t r2, std::uint64_t rb2,
                               const std::uint8_t *w3, float *out3, std::uint32_t r3, std::uint64_t rb3,
                               const float *input, std::uint32_t cols) {
    const std::uint32_t warp = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t grow = blockIdx.x * 4u + warp;

    const std::uint8_t *weights = nullptr;
    float *out = nullptr;
    std::uint32_t row = 0u;
    std::uint64_t row_bytes = 0u;
    if (grow < r0) {
        weights = w0; out = out0; row = grow; row_bytes = rb0;
    } else if (grow < r0 + r1) {
        weights = w1; out = out1; row = grow - r0; row_bytes = rb1;
    } else if (grow < r0 + r1 + r2) {
        weights = w2; out = out2; row = grow - r0 - r1; row_bytes = rb2;
    } else if (grow < r0 + r1 + r2 + r3) {
        weights = w3; out = out3; row = grow - r0 - r1 - r2; row_bytes = rb3;
    } else {
        return;
    }

    const std::uint8_t *row_ptr = weights + static_cast<std::uint64_t>(row) * row_bytes;
    const std::uint32_t blocks = (cols + 31u) / 32u;
    const std::uint32_t blk_in_warp = lane >> 2;
    const std::uint32_t sub = lane & 3u;
    float total = 0.0f;

    for (std::uint32_t block = blk_in_warp; block < blocks; block += 8u) {
        const std::uint32_t idx = block * 32u + sub * 8u;
        if (idx >= cols) break;
        const std::uint8_t *packed = row_ptr + static_cast<std::uint64_t>(block) * 34u;
        const float scale = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(packed)));
        if (idx + 7u < cols) {
            const int w04 = load_i32_2aligned(packed + 2u + sub * 8u);
            const int w48 = load_i32_2aligned(packed + 6u + sub * 8u);
            float4 xa, xb;
            if ((reinterpret_cast<std::uintptr_t>(input + idx) & 15u) == 0u) {
                xa = *reinterpret_cast<const float4 *>(input + idx);
                xb = *reinterpret_cast<const float4 *>(input + idx + 4u);
            } else {
                xa.x = __ldg(input + idx);      xa.y = __ldg(input + idx + 1u);
                xa.z = __ldg(input + idx + 2u); xa.w = __ldg(input + idx + 3u);
                xb.x = __ldg(input + idx + 4u); xb.y = __ldg(input + idx + 5u);
                xb.z = __ldg(input + idx + 6u); xb.w = __ldg(input + idx + 7u);
            }
            total += scale * (
                (static_cast<float>(static_cast<std::int8_t>(w04 & 0xff)) * xa.x +
                 static_cast<float>(static_cast<std::int8_t>((w04 >> 8) & 0xff)) * xa.y +
                 static_cast<float>(static_cast<std::int8_t>((w04 >> 16) & 0xff)) * xa.z +
                 static_cast<float>(static_cast<std::int8_t>((w04 >> 24) & 0xff)) * xa.w) +
                (static_cast<float>(static_cast<std::int8_t>(w48 & 0xff)) * xb.x +
                 static_cast<float>(static_cast<std::int8_t>((w48 >> 8) & 0xff)) * xb.y +
                 static_cast<float>(static_cast<std::int8_t>((w48 >> 16) & 0xff)) * xb.z +
                 static_cast<float>(static_cast<std::int8_t>((w48 >> 24) & 0xff)) * xb.w));
        } else {
            float partial = 0.0f;
            for (std::uint32_t j = 0u; j < 8u && idx + j < cols; j++) {
                partial += static_cast<float>(static_cast<std::int8_t>(packed[2u + sub * 8u + j])) *
                           __ldg(input + idx + j);
            }
            total += scale * partial;
        }
    }
    total = warp_sum_f32(total);
    if (lane == 0u) out[row] = total;
}

/* Vectorized Q4_0 GEMV with __dp4a */
__global__ void q4_0_gemv_q8(const std::uint8_t *weights,
                             const std::int8_t *input,
                             float input_scale,
                             const float *input_scales,
                             float *output,
                             std::uint32_t batch,
                             std::uint32_t rows,
                             std::uint32_t cols,
                             std::uint32_t input_stride,
                             std::uint32_t output_stride,
                             std::uint64_t row_bytes) {
    const std::uint32_t warp = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t row = blockIdx.x * 4u + warp;
    const std::uint32_t token = blockIdx.y;
    if (row >= rows || token >= batch) return;

    const std::uint8_t *row_ptr = weights + static_cast<std::uint64_t>(row) * row_bytes;
    const std::int8_t *input_ptr = input + static_cast<std::uint64_t>(token) * input_stride;
    const std::uint32_t blocks = (cols + 31u) / 32u;
    const std::uint32_t blk_in_warp = lane >> 3;
    const std::uint32_t sub = lane & 7u;
    float total = 0.0f;

    for (std::uint32_t block = blk_in_warp; block < blocks; block += 4u) {
        const std::uint32_t idx = block * 32u + sub * 4u;
        if (idx >= cols) break;
        const std::uint8_t *packed = row_ptr + static_cast<std::uint64_t>(block) * 18u;
        const float scale = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(packed)));
        const std::uint16_t nib16 = __ldg(reinterpret_cast<const std::uint16_t *>(packed + 2u + sub * 2u));
        const int b0 = nib16 & 0xff;
        const int b1 = nib16 >> 8;
        if (idx + 3u < cols) {
            const int q0 = (b0 & 15) - 8;
            const int q1 = (b0 >> 4) - 8;
            const int q2 = (b1 & 15) - 8;
            const int q3 = (b1 >> 4) - 8;
            const int w4 = (q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) | ((q3 & 0xff) << 24);
            const int a4 = load_int8x4(input_ptr + idx);
            total += static_cast<float>(__dp4a(w4, a4, 0)) * scale;
        } else {
            int dot = ((b0 & 15) - 8) * static_cast<int>(input_ptr[idx]);
            if (idx + 1u < cols) dot += ((b0 >> 4) - 8) * static_cast<int>(input_ptr[idx + 1u]);
            if (idx + 2u < cols) dot += ((b1 & 15) - 8) * static_cast<int>(input_ptr[idx + 2u]);
            total += static_cast<float>(dot) * scale;
        }
    }
    total = warp_sum_f32(total);
    if (lane == 0u) {
        const float activation_scale = input_scales ? input_scales[token] : input_scale;
        output[static_cast<std::uint64_t>(token) * output_stride + row] = total * activation_scale;
    }
}

__global__ void k_q8_1_quantize_blocks(const float *input,
                                           std::int8_t *q8,
                                           float *blk_scales,
                                           std::uint32_t batch,
                                           std::uint32_t cols,
                                           std::uint32_t padded_k,
                                           std::uint32_t scale_stride) {
    const std::uint32_t warp = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t blk = blockIdx.x * 4u + warp;
    const std::uint32_t token = blockIdx.y;
    const std::uint32_t nblocks = (cols + 31u) >> 5;
    if (token >= batch || blk >= nblocks) return;

    const std::uint32_t col = blk * 32u + lane;
    const float v = (col < cols)
        ? input[static_cast<std::uint64_t>(token) * cols + col]
        : 0.0f;
    const float amax = warp_allreduce_max_f32(fabsf(v));
    const float scale = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    q8[static_cast<std::uint64_t>(token) * padded_k + col] = static_cast<std::int8_t>(q);
    if (lane == 0u) {
        blk_scales[static_cast<std::uint64_t>(token) * scale_stride + blk] = scale;
    }
}

__global__ void q8_0_gemv_q8_1_dp4a(const std::uint8_t *weights,
                                    const std::int8_t *q8_input,
                                    const float *blk_scales,
                                    float *output,
                                    std::uint32_t rows,
                                    std::uint32_t cols,
                                    std::uint64_t weight_row_bytes) {
    const std::uint32_t warp = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t row = blockIdx.x * 4u + warp;
    if (row >= rows) return;

    const std::uint8_t *rp = weights + static_cast<std::uint64_t>(row) * weight_row_bytes;
    const std::uint32_t full_blocks = cols >> 5;
    const std::uint32_t loop_limit = (full_blocks + 3u) & ~3u;
    const std::uint32_t sub_blk = lane >> 3;
    const std::uint32_t sub_q = lane & 7u;

    float acc = 0.0f;
    for (std::uint32_t base_blk = 0u; base_blk < loop_limit; base_blk += 4u) {
        const std::uint32_t blk = base_blk + sub_blk;
        const bool active = (blk < full_blocks);
        int d = 0;
        float ws = 0.0f, as = 0.0f;
        if (active) {
            const int a4 = *reinterpret_cast<const int *>(q8_input + blk * 32u + sub_q * 4u);
            as = __ldg(blk_scales + blk);
            const std::uint8_t *bp = rp + static_cast<std::uint64_t>(blk) * 34u;
            ws = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(bp)));
            d = __dp4a(load_i32_2aligned(bp + 2u + sub_q * 4u), a4, 0);
        }
        d += __shfl_xor_sync(0xffffffffu, d, 4);
        d += __shfl_xor_sync(0xffffffffu, d, 2);
        d += __shfl_xor_sync(0xffffffffu, d, 1);
        if (active && sub_q == 0u) {
            acc += static_cast<float>(d) * (ws * as);
        }
    }
    const std::uint32_t rem = cols & 31u;
    if (rem > 0u && lane < rem) {
        const std::uint32_t base = full_blocks * 32u;
        const float as = __ldg(blk_scales + full_blocks);
        const std::uint8_t *bp = rp + static_cast<std::uint64_t>(full_blocks) * 34u;
        const float ws = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(bp)));
        acc += static_cast<float>(static_cast<std::int8_t>(bp[2u + lane])) *
               static_cast<float>(q8_input[base + lane]) * (ws * as);
    }
    acc = warp_sum_f32(acc);
    if (lane == 0u) output[row] = acc;
}

__global__ void q8_0_gemm_q8_1_dp4a_tiled(const std::uint8_t *weights,
                                          const std::int8_t *q8_input,
                                          const float *blk_scales,
                                          float *output,
                                          std::uint32_t batch,
                                          std::uint32_t rows,
                                          std::uint32_t cols,
                                          std::uint32_t padded_k,
                                          std::uint32_t scale_stride,
                                          std::uint32_t output_stride,
                                          std::uint64_t weight_row_bytes) {
    const std::uint32_t warp = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t row = blockIdx.x * 4u + warp;
    const std::uint32_t token_base = blockIdx.y * 8u;
    if (row >= rows || token_base >= batch) return;

    const std::uint32_t tile_tokens = qwn_min_u32(8u, batch - token_base);
    const std::uint8_t *row_ptr = weights + static_cast<std::uint64_t>(row) * weight_row_bytes;
    const std::uint32_t full_blocks = cols >> 5;
    const std::uint32_t loop_limit = (full_blocks + 3u) & ~3u;
    const std::uint32_t sub_blk = lane >> 3;
    const std::uint32_t sub_q = lane & 7u;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (std::uint32_t base_blk = 0u; base_blk < loop_limit; base_blk += 4u) {
        const std::uint32_t blk = base_blk + sub_blk;
        const bool active = (blk < full_blocks);
        float ws = 0.0f;
        int w4 = 0;
        if (active) {
            const std::uint8_t *bp = row_ptr + static_cast<std::uint64_t>(blk) * 34u;
            ws = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(bp)));
            w4 = load_i32_2aligned(bp + 2u + sub_q * 4u);
        }
        for (std::uint32_t t = 0u; t < tile_tokens; t++) {
            const std::uint32_t tok = token_base + t;
            int d = 0;
            float as = 0.0f;
            if (active) {
                const std::int8_t *qp = q8_input + static_cast<std::uint64_t>(tok) * padded_k + blk * 32u + sub_q * 4u;
                as = __ldg(blk_scales + static_cast<std::uint64_t>(tok) * scale_stride + blk);
                d = __dp4a(w4, *reinterpret_cast<const int *>(qp), 0);
            }
            acc[t] += static_cast<float>(d) * (ws * as);
        }
    }
    const std::uint32_t rem = cols & 31u;
    if (rem > 0u && lane < rem) {
        const std::uint8_t *bp = row_ptr + static_cast<std::uint64_t>(full_blocks) * 34u;
        const float ws = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(bp)));
        const float wv = static_cast<float>(static_cast<std::int8_t>(bp[2u + lane])) * ws;
        const std::uint32_t base = full_blocks * 32u + lane;
        for (std::uint32_t t = 0u; t < tile_tokens; t++) {
            const std::uint32_t tok = token_base + t;
            const float as = __ldg(blk_scales + static_cast<std::uint64_t>(tok) * scale_stride + full_blocks);
            acc[t] += wv * static_cast<float>(q8_input[static_cast<std::uint64_t>(tok) * padded_k + base]) * as;
        }
    }
    for (std::uint32_t t = 0u; t < tile_tokens; t++) {
        const float s = warp_sum_f32(acc[t]);
        if (lane == 0u) output[static_cast<std::uint64_t>(token_base + t) * output_stride + row] = s;
    }
}

__global__ void q8_0_gate_up_swiglu_q8_1_dp4a(const std::uint8_t *gate_w,
                                              const std::uint8_t *up_w,
                                              const std::int8_t *q8_input,
                                              const float *blk_scales,
                                              float *output,
                                              std::uint32_t rows,
                                              std::uint32_t cols,
                                              std::uint64_t gate_row_bytes,
                                              std::uint64_t up_row_bytes) {
    const std::uint32_t warp = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t row = blockIdx.x * 4u + warp;
    if (row >= rows) return;

    const std::uint8_t *gp = gate_w + static_cast<std::uint64_t>(row) * gate_row_bytes;
    const std::uint8_t *up = up_w + static_cast<std::uint64_t>(row) * up_row_bytes;
    const std::uint32_t full_blocks = cols >> 5;
    const std::uint32_t loop_limit = (full_blocks + 3u) & ~3u;
    const std::uint32_t sub_blk = lane >> 3;
    const std::uint32_t sub_q = lane & 7u;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (std::uint32_t base_blk = 0u; base_blk < loop_limit; base_blk += 4u) {
        const std::uint32_t blk = base_blk + sub_blk;
        const bool active = (blk < full_blocks);
        int dg = 0, du = 0;
        float wsg = 0.0f, wsu = 0.0f, as = 0.0f;
        if (active) {
            const int a4 = *reinterpret_cast<const int *>(q8_input + blk * 32u + sub_q * 4u);
            as = __ldg(blk_scales + blk);
            const std::uint8_t *bg = gp + static_cast<std::uint64_t>(blk) * 34u;
            const std::uint8_t *bu = up + static_cast<std::uint64_t>(blk) * 34u;
            wsg = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(bg)));
            wsu = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(bu)));
            dg = __dp4a(load_i32_2aligned(bg + 2u + sub_q * 4u), a4, 0);
            du = __dp4a(load_i32_2aligned(bu + 2u + sub_q * 4u), a4, 0);
        }
        dg += __shfl_xor_sync(0xffffffffu, dg, 4);
        dg += __shfl_xor_sync(0xffffffffu, dg, 2);
        dg += __shfl_xor_sync(0xffffffffu, dg, 1);
        du += __shfl_xor_sync(0xffffffffu, du, 4);
        du += __shfl_xor_sync(0xffffffffu, du, 2);
        du += __shfl_xor_sync(0xffffffffu, du, 1);
        if (active && sub_q == 0u) {
            acc_g += static_cast<float>(dg) * (wsg * as);
            acc_u += static_cast<float>(du) * (wsu * as);
        }
    }
    const std::uint32_t rem = cols & 31u;
    if (rem > 0u && lane < rem) {
        const std::uint32_t base = full_blocks * 32u;
        const float as = __ldg(blk_scales + full_blocks);
        const float a = static_cast<float>(q8_input[base + lane]);
        const std::uint8_t *bg = gp + static_cast<std::uint64_t>(full_blocks) * 34u;
        const std::uint8_t *bu = up + static_cast<std::uint64_t>(full_blocks) * 34u;
        const float wsg = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(bg)));
        const float wsu = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(bu)));
        acc_g += static_cast<float>(static_cast<std::int8_t>(bg[2u + lane])) * a * (wsg * as);
        acc_u += static_cast<float>(static_cast<std::int8_t>(bu[2u + lane])) * a * (wsu * as);
    }
    acc_g = warp_sum_f32(acc_g);
    acc_u = warp_sum_f32(acc_u);
    if (lane == 0u) output[row] = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
}

__global__ void q4_0_gemm_q8_tiled(const std::uint8_t *weights,
                                   const std::int8_t *q8_input,
                                   const float *input_scales,
                                   float *output,
                                   std::uint32_t batch,
                                   std::uint32_t rows,
                                   std::uint32_t cols,
                                   std::uint32_t input_stride,
                                   std::uint32_t output_stride,
                                   std::uint64_t weight_row_bytes) {
    const std::uint32_t warp = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t row = blockIdx.x * 4u + warp;
    const std::uint32_t token_base = blockIdx.y * 8u;
    if (row >= rows || token_base >= batch) return;

    const std::uint32_t tile_tokens = qwn_min_u32(8u, batch - token_base);
    const std::uint8_t *row_ptr = weights + static_cast<std::uint64_t>(row) * weight_row_bytes;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (std::uint32_t idx = lane * 4u; idx < cols; idx += 128u) {
        const std::uint32_t blk = idx >> 5;
        const std::uint32_t sub = (idx & 31u) >> 2;
        const std::uint8_t *packed = row_ptr + static_cast<std::uint64_t>(blk) * 18u;
        const float scale = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(packed)));
        const std::uint16_t nib16 = __ldg(reinterpret_cast<const std::uint16_t *>(packed + 2u + sub * 2u));
        const int b0 = nib16 & 0xff;
        const int b1 = nib16 >> 8;
        if (idx + 3u < cols) {
            const int q0 = (b0 & 15) - 8;
            const int q1 = (b0 >> 4) - 8;
            const int q2 = (b1 & 15) - 8;
            const int q3 = (b1 >> 4) - 8;
            const int w4 = (q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) | ((q3 & 0xff) << 24);
            for (std::uint32_t t = 0u; t < tile_tokens; t++) {
                const int a4 = load_int8x4(q8_input + static_cast<std::uint64_t>(token_base + t) * input_stride + idx);
                acc[t] += static_cast<float>(__dp4a(w4, a4, 0)) * scale;
            }
        } else {
            for (std::uint32_t t = 0u; t < tile_tokens; t++) {
                const std::int8_t *ip = q8_input + static_cast<std::uint64_t>(token_base + t) * input_stride;
                int dot = ((b0 & 15) - 8) * static_cast<int>(ip[idx]);
                if (idx + 1u < cols) dot += ((b0 >> 4) - 8) * static_cast<int>(ip[idx + 1u]);
                if (idx + 2u < cols) dot += ((b1 & 15) - 8) * static_cast<int>(ip[idx + 2u]);
                acc[t] += static_cast<float>(dot) * scale;
            }
        }
    }
    for (std::uint32_t t = 0u; t < tile_tokens; t++) {
        const float s = warp_sum_f32(acc[t]);
        if (lane == 0u) output[static_cast<std::uint64_t>(token_base + t) * output_stride + row] = s * input_scales[token_base + t];
    }
}

__global__ void f32_gemv_f32(const float *weights,
                             const float *input,
                             float *output,
                             std::uint32_t batch,
                             std::uint32_t rows,
                             std::uint32_t cols,
                             std::uint32_t input_stride,
                             std::uint32_t output_stride) {
    const std::uint32_t warp = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t row = blockIdx.x * 4u + warp;
    const std::uint32_t token = blockIdx.y;
    if (row >= rows || token >= batch) return;
    const float *row_ptr = weights + static_cast<std::uint64_t>(row) * cols;
    const float *input_ptr = input + static_cast<std::uint64_t>(token) * input_stride;
    float total = 0.0f;
    std::uint32_t col = lane * 4u;
    for (; col + 3u < cols; col += 128u) {
        total += row_ptr[col] * input_ptr[col] +
                 row_ptr[col + 1u] * input_ptr[col + 1u] +
                 row_ptr[col + 2u] * input_ptr[col + 2u] +
                 row_ptr[col + 3u] * input_ptr[col + 3u];
    }
    for (std::uint32_t c = col; c < cols; c++)
        total += row_ptr[c] * input_ptr[c];
    total = warp_sum_f32(total);
    if (lane == 0u)
        output[static_cast<std::uint64_t>(token) * output_stride + row] = total;
}

/* ---------- GPU-Resident Forward & Prefill Kernels ---------- */

__global__ void k_embed_lookup(const std::uint8_t *weights, std::uint32_t dtype,
                               std::uint64_t row_bytes, std::uint32_t cols,
                               const int32_t *token_ids, std::uint32_t batch,
                               float *out) {
    const std::uint32_t b = blockIdx.y;
    if (b >= batch) return;
    const int32_t tok = token_ids[b];
    const std::uint8_t *row_ptr = weights + static_cast<std::uint64_t>(tok) * row_bytes;
    float *dst = out + static_cast<std::uint64_t>(b) * cols;

    for (std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < cols;
         c += gridDim.x * blockDim.x) {
        float val = 0.0f;
        if (dtype == QWN_CUDA_TENSOR_Q8_0_34) {
            const std::uint32_t blk = c >> 5;
            const std::uint8_t *p = row_ptr + static_cast<std::uint64_t>(blk) * 34u;
            const float sc = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(p)));
            val = static_cast<float>(static_cast<std::int8_t>(__ldg(p + 2u + (c & 31u)))) * sc;
        } else if (dtype == QWN_CUDA_TENSOR_HYPERVSQ2_74) {
            const std::uint32_t blk = c >> 8;
            const std::uint32_t loc = c & 255u;
            const std::uint32_t oct = loc >> 5;
            const std::uint8_t *p = row_ptr + static_cast<std::uint64_t>(blk) * 74u;
            const float base = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(p)));
            const float offset = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(p + 2u)));
            const std::uint8_t sb = __ldg(p + 4u + (oct >> 1));
            const int sv = (oct & 1u) ? (sb >> 4) : (sb & 15);
            const std::uint8_t qb = __ldg(p + 10u + oct * 8u + ((loc & 31u) >> 2));
            const int q = static_cast<int>((qb >> ((loc & 3u) * 2u)) & 3u) - 1;
            val = static_cast<float>(q) * (base * (static_cast<float>(sv) * 0.125f)) + offset;
        } else if (dtype == QWN_CUDA_TENSOR_Q4_0_18) {
            const std::uint32_t blk = c >> 5;
            const std::uint32_t loc = c & 31u;
            const std::uint8_t *p = row_ptr + static_cast<std::uint64_t>(blk) * 18u;
            const float sc = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(p)));
            const std::uint8_t qb = __ldg(p + 2u + (loc >> 1));
            const int q = static_cast<int>((loc & 1u) ? (qb >> 4) : (qb & 15u)) - 8;
            val = static_cast<float>(q) * sc;
        } else if (dtype == QWN_CUDA_TENSOR_F32_4) {
            val = __ldg(reinterpret_cast<const float *>(row_ptr) + c);
        } else if (dtype == QWN_CUDA_TENSOR_F16_2) {
            val = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(row_ptr) + c));
        } else if (dtype == QWN_CUDA_TENSOR_BF16_2) {
            val = bf16_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(row_ptr) + c));
        }
        dst[c] = val;
    }
}

__global__ void k_q8_quantize_rows(const float *x, std::int8_t *q8, float *scales,
                                   std::uint32_t batch, std::uint32_t cols,
                                   std::uint32_t padded_cols) {
    const std::uint32_t b = blockIdx.x;
    if (b >= batch) return;
    const float *src = x + static_cast<std::uint64_t>(b) * cols;
    std::int8_t *dst = q8 + static_cast<std::uint64_t>(b) * padded_cols;

    float mx = 0.0f;
    for (std::uint32_t i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = src[i];
        if (isfinite(v)) mx = fmaxf(mx, fabsf(v));
    }
    mx = warp_allreduce_max_f32(mx);
    __shared__ float sm[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float gmax = sm[0];
        const int nwarps = blockDim.x >> 5;
        for (int w = 1; w < nwarps; w++) gmax = fmaxf(gmax, sm[w]);
        sm[0] = gmax > 0.0f ? (gmax / 127.0f) : 1.0f;
        scales[b] = sm[0];
    }
    __syncthreads();
    const float scale = sm[0];
    const float inv = scale > 0.0f ? (1.0f / scale) : 1.0f;
    for (std::uint32_t i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = src[i] * inv;
        v = fminf(127.0f, fmaxf(-127.0f, v));
        dst[i] = static_cast<std::int8_t>(rintf(v));
    }
    for (std::uint32_t i = cols + threadIdx.x; i < padded_cols; i += blockDim.x)
        dst[i] = 0;
}

__global__ void k_rmsnorm(const float *x, const float *w, float *out,
                          std::uint32_t batch, std::uint32_t dim, float eps) {
    const std::uint32_t b = blockIdx.x;
    if (b >= batch) return;
    const float *src = x + static_cast<std::uint64_t>(b) * dim;
    float *dst = out + static_cast<std::uint64_t>(b) * dim;

    float ss = 0.0f;
    for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = src[i];
        ss += v * v;
    }
    ss = warp_allreduce_sum_f32(ss);
    __shared__ float sm[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int w = 0; w < nwarps; w++) tot += sm[w];
        sm[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x)
        dst[i] = src[i] * inv * __ldg(w + i);
}

/* Fused residual add (+ optional bias) followed immediately by RMSNorm. */
__global__ void k_vec_add_bias_rmsnorm(float * __restrict__ x,
                                       float * __restrict__ xb,
                                       const float * __restrict__ bias,
                                       const float * __restrict__ norm_w,
                                       std::uint32_t batch,
                                       std::uint32_t dim,
                                       float eps) {
    const std::uint32_t b = blockIdx.x;
    if (b >= batch) return;
    float *rx = x + static_cast<std::uint64_t>(b) * dim;
    float *rxb = xb + static_cast<std::uint64_t>(b) * dim;

    float ss = 0.0f;
    for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = rx[i] + rxb[i] + (bias ? __ldg(bias + i) : 0.0f);
        rx[i] = v;
        ss += v * v;
    }
    ss = warp_allreduce_sum_f32(ss);
    __shared__ float sm[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int w = 0; w < nwarps; w++) tot += sm[w];
        sm[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x)
        rxb[i] = rx[i] * inv * __ldg(norm_w + i);
}

__global__ void k_head_rmsnorm(float *x, const float *w, std::uint32_t batch,
                               std::uint32_t heads, std::uint32_t dim, float eps) {
    const std::uint32_t h = blockIdx.x;
    const std::uint32_t b = blockIdx.y;
    if (h >= heads || b >= batch) return;
    float *row = x + (static_cast<std::uint64_t>(b) * heads + h) * dim;

    float ss = 0.0f;
    for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = row[i];
        ss += v * v;
    }
    ss = warp_allreduce_sum_f32(ss);
    __shared__ float sm[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int w = 0; w < nwarps; w++) tot += sm[w];
        sm[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x)
        row[i] = row[i] * inv * __ldg(w + i);
}

__global__ void k_add_bias(float *x, const float *bias,
                           std::uint32_t batch, std::uint32_t dim) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t b = blockIdx.y;
    if (b >= batch || i >= dim) return;
    x[static_cast<std::uint64_t>(b) * dim + i] += __ldg(bias + i);
}

__global__ void k_add_bias_split_qgate(const float *hidden, const float *bias,
                                       float *q, float *gate,
                                       std::uint32_t batch, std::uint32_t heads,
                                       std::uint32_t hd, std::uint32_t q_proj_out,
                                       std::uint32_t has_gate) {
    const std::uint32_t q_out = heads * hd;
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t b = blockIdx.y;
    if (b >= batch || i >= q_out) return;
    const float *hrow = hidden + static_cast<std::uint64_t>(b) * q_proj_out;
    if (has_gate) {
        const std::uint32_t h = i / hd;
        const std::uint32_t d = i - h * hd;
        const std::uint32_t iq = (2u * h) * hd + d;
        const std::uint32_t ig = (2u * h + 1u) * hd + d;
        float qv = hrow[iq];
        float gv = hrow[ig];
        if (bias) { qv += __ldg(bias + iq); gv += __ldg(bias + ig); }
        q[static_cast<std::uint64_t>(b) * q_out + i] = qv;
        gate[static_cast<std::uint64_t>(b) * q_out + i] = gv;
    } else {
        float qv = hrow[i];
        if (bias) qv += __ldg(bias + i);
        q[static_cast<std::uint64_t>(b) * q_out + i] = qv;
    }
}

__global__ void k_rope_qk_batch(float *q_vec, float *k_vec,
                                const float *cos_tab, const float *sin_tab,
                                std::uint32_t start_pos, const std::uint32_t *d_pos,
                                std::uint32_t batch, std::uint32_t q_heads,
                                std::uint32_t kv_heads, std::uint32_t stride,
                                std::uint32_t rotary_dim, std::uint32_t rope_half,
                                std::uint32_t max_ctx, float theta) {
    const std::uint32_t gh = blockIdx.x;
    const std::uint32_t b = blockIdx.y;
    if (gh >= q_heads + kv_heads || b >= batch) return;
    const std::uint32_t base_pos = d_pos ? *d_pos : start_pos;
    const std::uint32_t pos = base_pos + b;
    const std::uint32_t half = rotary_dim >> 1;
    const bool is_q = (gh < q_heads);
    const std::uint32_t h = is_q ? gh : (gh - q_heads);
    const std::uint32_t heads = is_q ? q_heads : kv_heads;
    float *base_ptr = is_q ? q_vec : k_vec;
    float *row = base_ptr + (static_cast<std::uint64_t>(b) * heads + h) * stride;
    const bool use_tab = (cos_tab != nullptr && pos < max_ctx && rope_half >= half);
    for (std::uint32_t i = threadIdx.x; i < half; i += blockDim.x) {
        float c, s;
        if (use_tab) {
            c = __ldg(cos_tab + static_cast<std::uint64_t>(pos) * rope_half + i);
            s = __ldg(sin_tab + static_cast<std::uint64_t>(pos) * rope_half + i);
        } else {
            const float angle = static_cast<float>(pos) *
                powf(theta, -2.0f * static_cast<float>(i) / static_cast<float>(rotary_dim));
            sincosf(angle, &s, &c);
        }
        const float a = row[i];
        const float bb = row[i + half];
        row[i] = a * c - bb * s;
        row[i + half] = a * s + bb * c;
    }
}

__global__ void k_kv_append_fp16(const float *k, const float *v,
                                 std::uint16_t *k_cache, std::uint16_t *v_cache,
                                 std::uint32_t start_pos, const std::uint32_t *d_pos,
                                 std::uint32_t batch, std::uint32_t kv_dim) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t b = blockIdx.y;
    if (b >= batch || i >= kv_dim) return;
    const std::uint32_t base_pos = d_pos ? *d_pos : start_pos;
    const std::uint64_t src_off = static_cast<std::uint64_t>(b) * kv_dim + i;
    const std::uint64_t dst_off = static_cast<std::uint64_t>(base_pos + b) * kv_dim + i;
    __half hk = __float2half(k[src_off]);
    __half hv = __float2half(v[src_off]);
    std::uint16_t uk, uv;
    std::memcpy(&uk, &hk, 2);
    std::memcpy(&uv, &hv, 2);
    k_cache[dst_off] = uk;
    v_cache[dst_off] = uv;
}

/*
 * Flash-Decoding style causal attention over FP16 KV cache.
 * 8 warps (256 threads) per (query_head, token_in_batch).
 * O(1) shared memory wrt context length, fused attention gate at writeback.
 */
__global__ void k_attention_fp16_online(const float *q,
                                        const std::uint16_t *k_cache,
                                        const std::uint16_t *v_cache,
                                        const float *gate,
                                        float *ctx,
                                        std::uint32_t start_pos,
                                        const std::uint32_t *d_pos,
                                        std::uint32_t batch,
                                        std::uint32_t H,
                                        std::uint32_t HK,
                                        std::uint32_t hd,
                                        float scale,
                                        std::uint32_t has_gate) {
    const std::uint32_t h = blockIdx.x;
    const std::uint32_t b = blockIdx.y;
    if (h >= H || b >= batch) return;
    const std::uint32_t warp = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t pos_max = (d_pos ? *d_pos : start_pos) + b;
    const std::uint32_t kh = (HK > 0u) ? ((h * HK) / H) : 0u;
    const std::uint32_t kv_dim = HK * hd;
    const std::uint32_t kv_head_off = kh * hd;
    const float *qh = q + (static_cast<std::uint64_t>(b) * H + h) * hd;

    float q_reg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float o_reg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const std::uint32_t chunks = (hd + 31u) >> 5;
    for (std::uint32_t k = 0; k < chunks; k++) {
        const std::uint32_t d = lane + k * 32u;
        if (d < hd) q_reg[k] = __ldg(qh + d);
    }

    float m_w = -INFINITY;
    float l_w = 0.0f;
    for (std::uint32_t t = warp; t <= pos_max; t += 8u) {
        const std::uint16_t *kc = k_cache + static_cast<std::uint64_t>(t) * kv_dim + kv_head_off;
        const std::uint16_t *vc = v_cache + static_cast<std::uint64_t>(t) * kv_dim + kv_head_off;
        float dot = 0.0f;
        for (std::uint32_t k = 0; k < chunks; k++) {
            const std::uint32_t d = lane + k * 32u;
            if (d < hd) dot += q_reg[k] * half_to_float_u16(__ldg(kc + d));
        }
        dot = warp_allreduce_sum_f32(dot);
        const float score = dot * scale;
        const float m_new = fmaxf(m_w, score);
        const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        const float p = expf(score - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
        for (std::uint32_t k = 0; k < chunks; k++) {
            const std::uint32_t d = lane + k * 32u;
            if (d < hd)
                o_reg[k] = o_reg[k] * alpha + p * half_to_float_u16(__ldg(vc + d));
        }
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8 * 256];
    if (lane == 0u) {
        sm_m[warp] = m_w;
        sm_l[warp] = l_w;
    }
    for (std::uint32_t k = 0; k < chunks; k++) {
        const std::uint32_t d = lane + k * 32u;
        if (d < hd) sm_o[warp * 256u + d] = o_reg[k];
    }
    __syncthreads();

    if (threadIdx.x < hd) {
        const std::uint32_t d = threadIdx.x;
        float m_g = -INFINITY;
        for (int w = 0; w < 8; w++) {
            if (sm_l[w] > 0.0f) m_g = fmaxf(m_g, sm_m[w]);
        }
        float l_g = 0.0f;
        float acc = 0.0f;
        for (int w = 0; w < 8; w++) {
            if (sm_l[w] > 0.0f) {
                const float sw = expf(sm_m[w] - m_g);
                l_g += sm_l[w] * sw;
                acc += sm_o[w * 256u + d] * sw;
            }
        }
        float res = (l_g > 0.0f) ? (acc / l_g) : 0.0f;
        const std::uint64_t out_off = (static_cast<std::uint64_t>(b) * H + h) * hd + d;
        if (has_gate) res *= dev_sigmoid(__ldg(gate + out_off));
        ctx[out_off] = res;
    }
}

/* Gated DeltaNet Conv1D + SiLU over sequential batch chunk (one thread per channel) */
__global__ void k_gdn_conv_silu_batch(float *qkv, float *conv_state, const float *conv_w,
                                      std::uint32_t batch, std::uint32_t inner,
                                      std::uint32_t ck) {
    const std::uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= inner) return;
    const std::uint32_t hist_len = ck - 1u;
    const float *w = conv_w + static_cast<std::uint64_t>(ch) * ck;
    float *hs = conv_state + static_cast<std::uint64_t>(ch) * hist_len;
    float h[3] = {0.0f, 0.0f, 0.0f};
    for (std::uint32_t i = 0; i < hist_len; i++) h[i] = hs[i];
    const float w_cur = __ldg(w + hist_len);
    const float w0 = hist_len > 0u ? __ldg(w) : 0.0f;
    const float w1 = hist_len > 1u ? __ldg(w + 1u) : 0.0f;
    const float w2 = hist_len > 2u ? __ldg(w + 2u) : 0.0f;

    for (std::uint32_t b = 0; b < batch; b++) {
        const float x_cur = qkv[static_cast<std::uint64_t>(b) * inner + ch];
        float sum = x_cur * w_cur;
        if (hist_len == 3u) sum += h[0] * w0 + h[1] * w1 + h[2] * w2;
        else if (hist_len == 2u) sum += h[0] * w0 + h[1] * w1;
        else if (hist_len == 1u) sum += h[0] * w0;
        for (std::uint32_t i = 0; i + 1u < hist_len; i++) h[i] = h[i + 1u];
        if (hist_len > 0u) h[hist_len - 1u] = x_cur;
        qkv[static_cast<std::uint64_t>(b) * inner + ch] = sum / (1.0f + expf(-sum));
    }
    for (std::uint32_t i = 0; i < hist_len; i++) hs[i] = h[i];
}

__global__ void k_gdn_l2norm_batch(float *qkv, std::uint32_t batch,
                                   std::uint32_t inner, std::uint32_t qk,
                                   std::uint32_t q_heads, std::uint32_t sd) {
    const std::uint32_t head_id = blockIdx.x;
    const std::uint32_t b = blockIdx.y;
    if (b >= batch || head_id >= q_heads * 2u) return;
    float *base = qkv + static_cast<std::uint64_t>(b) * inner;
    float *vec = (head_id < q_heads)
        ? (base + head_id * sd)
        : (base + qk + (head_id - q_heads) * sd);

    float ss = 0.0f;
    for (std::uint32_t i = threadIdx.x; i < sd; i += blockDim.x) {
        float v = vec[i];
        ss += v * v;
    }
    ss = warp_allreduce_sum_f32(ss);
    __shared__ float sm[4];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int w = 0; w < nwarps; w++) tot += sm[w];
        sm[0] = rsqrtf(tot + 1e-12f);
    }
    __syncthreads();
    const float inv = sm[0];
    for (std::uint32_t i = threadIdx.x; i < sd; i += blockDim.x)
        vec[i] *= inv;
}

__device__ __forceinline__ float block128_sum(float v) {
    v = warp_allreduce_sum_f32(v);
    __shared__ float sm[4];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        for (int o = 2; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) sm[0] = s;
    }
    __syncthreads();
    return sm[0];
}

/*
 * Gated DeltaNet State Recurrence across a chunk of tokens.
 * Each block (h, j) owns one independent row S[h, j, 0..sd-1] in registers!
 */
__global__ void k_gdn_recurrent_batch(const float *qkv, float *state,
                                      const float *alpha_in, const float *beta_in,
                                      const float *a_vec, const float *dt_vec,
                                      float *out, std::uint32_t batch,
                                      std::uint32_t inner, std::uint32_t qk,
                                      std::uint32_t groups, std::uint32_t q_heads,
                                      std::uint32_t sd) {
    const std::uint32_t h = blockIdx.x;
    const std::uint32_t j = blockIdx.y;
    if (h >= groups || j >= sd) return;
    const std::uint32_t kh = h / (groups / q_heads);
    const std::uint32_t vdim = groups * sd;
    const float ah = __ldg(a_vec + h);
    const float dth = __ldg(dt_vec + h);
    const float inv_sqrt_sd = rsqrtf(static_cast<float>(sd));

    float *row_ptr = state + (static_cast<std::uint64_t>(h) * sd + j) * sd;
    const std::uint32_t tid = threadIdx.x;
    float s0 = (tid < sd) ? row_ptr[tid] : 0.0f;
    float s1 = (tid + 128u < sd) ? row_ptr[tid + 128u] : 0.0f;

    for (std::uint32_t b = 0; b < batch; b++) {
        const float *qkv_b = qkv + static_cast<std::uint64_t>(b) * inner;
        const float *qr = qkv_b + kh * sd;
        const float *kr = qkv_b + qk + kh * sd;
        const float vrj = __ldg(qkv_b + 2u * qk + h * sd + j);
        const float decay_arg = __ldg(alpha_in + static_cast<std::uint64_t>(b) * groups + h) + dth;
        const float decay = expf(fmaxf(-60.0f, fminf(20.0f, ah * dev_softplus(decay_arg))));
        const float beta = dev_sigmoid(__ldg(beta_in + static_cast<std::uint64_t>(b) * groups + h));

        const float k0 = (tid < sd) ? __ldg(kr + tid) : 0.0f;
        const float k1 = (tid + 128u < sd) ? __ldg(kr + tid + 128u) : 0.0f;
        const float q0 = (tid < sd) ? __ldg(qr + tid) : 0.0f;
        const float q1 = (tid + 128u < sd) ? __ldg(qr + tid + 128u) : 0.0f;

        s0 *= decay;
        s1 *= decay;
        const float dot = block128_sum(s0 * k0 + s1 * k1);
        const float delta = (vrj - dot) * beta;
        s0 += delta * k0;
        s1 += delta * k1;
        const float qdot = block128_sum(s0 * q0 + s1 * q1);
        if (tid == 0u)
            out[static_cast<std::uint64_t>(b) * vdim + h * sd + j] = qdot * inv_sqrt_sd;
    }
    if (tid < sd) row_ptr[tid] = s0;
    if (tid + 128u < sd) row_ptr[tid + 128u] = s1;
}

/* Warp-per-row GDN recurrence for sd==128: zero __syncthreads() per token! */
__global__ void k_gdn_recurrent_batch_sd128(const float * __restrict__ qkv,
                                            float * __restrict__ state,
                                            const float * __restrict__ alpha_in,
                                            const float * __restrict__ beta_in,
                                            const float * __restrict__ a_vec,
                                            const float * __restrict__ dt_vec,
                                            float * __restrict__ out,
                                            std::uint32_t batch,
                                            std::uint32_t inner, std::uint32_t qk,
                                            std::uint32_t groups, std::uint32_t q_heads) {
    const std::uint32_t warp = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t h = blockIdx.x;
    const std::uint32_t j = blockIdx.y * 4u + warp;
    if (h >= groups || j >= 128u) return;
    const std::uint32_t kh = h / (groups / q_heads);
    const std::uint32_t vdim = groups * 128u;
    const float ah = __ldg(a_vec + h);
    const float dth = __ldg(dt_vec + h);
    const float inv_sqrt_sd = rsqrtf(128.0f);

    float *row_ptr = state + (static_cast<std::uint64_t>(h) * 128u + j) * 128u;
    float s0 = row_ptr[lane];
    float s1 = row_ptr[lane + 32u];
    float s2 = row_ptr[lane + 64u];
    float s3 = row_ptr[lane + 96u];

    for (std::uint32_t b = 0; b < batch; b++) {
        const float *qkv_b = qkv + static_cast<std::uint64_t>(b) * inner;
        const float *qr = qkv_b + kh * 128u;
        const float *kr = qkv_b + qk + kh * 128u;
        const float vrj = __ldg(qkv_b + 2u * qk + h * 128u + j);
        const float decay_arg = __ldg(alpha_in + static_cast<std::uint64_t>(b) * groups + h) + dth;
        const float decay = expf(fmaxf(-60.0f, fminf(20.0f, ah * dev_softplus(decay_arg))));
        const float beta = dev_sigmoid(__ldg(beta_in + static_cast<std::uint64_t>(b) * groups + h));

        const float k0 = __ldg(kr + lane);
        const float k1 = __ldg(kr + lane + 32u);
        const float k2 = __ldg(kr + lane + 64u);
        const float k3 = __ldg(kr + lane + 96u);
        const float q0 = __ldg(qr + lane);
        const float q1 = __ldg(qr + lane + 32u);
        const float q2 = __ldg(qr + lane + 64u);
        const float q3 = __ldg(qr + lane + 96u);

        s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
        const float dot = warp_allreduce_sum_f32(s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3);
        const float delta = (vrj - dot) * beta;
        s0 += delta * k0; s1 += delta * k1; s2 += delta * k2; s3 += delta * k3;
        const float qdot = warp_allreduce_sum_f32(s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3);
        if (lane == 0u)
            out[static_cast<std::uint64_t>(b) * vdim + h * 128u + j] = qdot * inv_sqrt_sd;
    }
    row_ptr[lane] = s0;
    row_ptr[lane + 32u] = s1;
    row_ptr[lane + 64u] = s2;
    row_ptr[lane + 96u] = s3;
}

__global__ void k_gdn_norm_gate_batch(float *out, const float *gate, const float *norm_w,
                                      std::uint32_t batch, std::uint32_t groups,
                                      std::uint32_t sd, float eps) {
    const std::uint32_t h = blockIdx.x;
    const std::uint32_t b = blockIdx.y;
    if (h >= groups || b >= batch) return;
    const std::uint64_t off = (static_cast<std::uint64_t>(b) * groups + h) * sd;
    float *row = out + off;
    const float *grow = gate + off;

    float ss = 0.0f;
    for (std::uint32_t i = threadIdx.x; i < sd; i += blockDim.x) {
        float v = row[i];
        ss += v * v;
    }
    ss = warp_allreduce_sum_f32(ss);
    __shared__ float sm[4];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int w = 0; w < nwarps; w++) tot += sm[w];
        sm[0] = rsqrtf(tot / static_cast<float>(sd) + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (std::uint32_t i = threadIdx.x; i < sd; i += blockDim.x) {
        const float normed = row[i] * inv * __ldg(norm_w + i);
        const float z = __ldg(grow + i);
        row[i] = normed * (z / (1.0f + expf(-z)));
    }
}

__global__ void k_swiglu(const float *gate, const float *up, float *out,
                         std::uint32_t total_elems) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_elems) return;
    const float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

__global__ void k_vec_add_bias(float *dst, const float *src, const float *bias,
                               std::uint32_t batch, std::uint32_t dim) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t b = blockIdx.y;
    if (b >= batch || i >= dim) return;
    const std::uint64_t off = static_cast<std::uint64_t>(b) * dim + i;
    float s = src[off];
    if (bias) s += __ldg(bias + i);
    dst[off] += s;
}

__global__ void k_moe_topk_softmax(const float *scores,
                                     std::uint32_t batch,
                                     std::uint32_t expert_count,
                                     std::uint32_t topk,
                                     std::uint32_t norm_topk,
                                     std::int32_t *out_ids,
                                     float *out_weights) {
    const std::uint32_t b = blockIdx.x;
    if (b >= batch || threadIdx.x != 0u) return;
    const float *srow = scores + static_cast<std::uint64_t>(b) * expert_count;
    std::int32_t sel[16];
    float w[16];
    const std::uint32_t K = qwn_min_u32(topk, 16u);
    for (std::uint32_t k = 0u; k < K; k++) { sel[k] = -1; w[k] = -INFINITY; }
    for (std::uint32_t e = 0u; e < expert_count; e++) {
        const float sc = srow[e];
        for (std::uint32_t k = 0u; k < K; k++) {
            if (sc > w[k]) {
                for (std::uint32_t move = K - 1u; move > k; move--) {
                    sel[move] = sel[move - 1u]; w[move] = w[move - 1u];
                }
                sel[k] = static_cast<std::int32_t>(e); w[k] = sc;
                break;
            }
        }
    }
    const float peak = w[0];
    float denom = 0.0f;
    if (norm_topk) {
        for (std::uint32_t k = 0u; k < K; k++) { w[k] = expf(w[k] - peak); denom += w[k]; }
    } else {
        float all_peak = srow[0];
        for (std::uint32_t e = 1u; e < expert_count; e++) if (srow[e] > all_peak) all_peak = srow[e];
        for (std::uint32_t e = 0u; e < expert_count; e++) denom += expf(srow[e] - all_peak);
        for (std::uint32_t k = 0u; k < K; k++) w[k] = expf(w[k] - all_peak);
    }
    const float inv_d = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
    std::int32_t *id_out = out_ids + static_cast<std::uint64_t>(b) * K;
    float *w_out = out_weights + static_cast<std::uint64_t>(b) * K;
    for (std::uint32_t k = 0u; k < K; k++) { id_out[k] = sel[k]; w_out[k] = w[k] * inv_d; }
}

__global__ void k_moe_gate_up_swiglu_q8_0_q8_1_dp4a(const std::uint8_t *gate_slab,
                                                    const std::uint8_t *up_slab,
                                                    std::uint64_t expert_bytes,
                                                    std::uint64_t row_bytes,
                                                    const std::int8_t *q8_input,
                                                    const float *blk_scales,
                                                    const std::int32_t *expert_ids,
                                                    float *out_hidden,
                                                    std::uint32_t batch,
                                                    std::uint32_t topk,
                                                    std::uint32_t rows,
                                                    std::uint32_t cols,
                                                    std::uint32_t padded_k,
                                                    std::uint32_t scale_stride) {
    const std::uint32_t warp = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t row = blockIdx.x * 4u + warp;
    const std::uint32_t k = blockIdx.y;
    const std::uint32_t b = blockIdx.z;
    if (b >= batch || k >= topk || row >= rows) return;

    const std::int32_t eid = __ldg(expert_ids + static_cast<std::uint64_t>(b) * topk + k);
    if (eid < 0) return;

    const std::uint64_t w_off = static_cast<std::uint64_t>(eid) * expert_bytes +
                                static_cast<std::uint64_t>(row) * row_bytes;
    const std::uint8_t *gp = gate_slab + w_off;
    const std::uint8_t *up = up_slab + w_off;
    const std::int8_t *x_q8 = q8_input + static_cast<std::uint64_t>(b) * padded_k;
    const float *x_sc = blk_scales + static_cast<std::uint64_t>(b) * scale_stride;
    const std::uint32_t full_blocks = cols >> 5;
    const std::uint32_t loop_limit = (full_blocks + 3u) & ~3u;
    const std::uint32_t sub_blk = lane >> 3;
    const std::uint32_t sub_q = lane & 7u;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (std::uint32_t base_blk = 0u; base_blk < loop_limit; base_blk += 4u) {
        const std::uint32_t blk = base_blk + sub_blk;
        const bool active = (blk < full_blocks);
        int dg = 0, du = 0;
        float wsg = 0.0f, wsu = 0.0f, as = 0.0f;
        if (active) {
            const int a4 = *reinterpret_cast<const int *>(x_q8 + blk * 32u + sub_q * 4u);
            as = __ldg(x_sc + blk);
            const std::uint8_t *bg = gp + static_cast<std::uint64_t>(blk) * 34u;
            const std::uint8_t *bu = up + static_cast<std::uint64_t>(blk) * 34u;
            wsg = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(bg)));
            wsu = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(bu)));
            dg = __dp4a(load_i32_2aligned(bg + 2u + sub_q * 4u), a4, 0);
            du = __dp4a(load_i32_2aligned(bu + 2u + sub_q * 4u), a4, 0);
        }
        dg += __shfl_xor_sync(0xffffffffu, dg, 4); dg += __shfl_xor_sync(0xffffffffu, dg, 2); dg += __shfl_xor_sync(0xffffffffu, dg, 1);
        du += __shfl_xor_sync(0xffffffffu, du, 4); du += __shfl_xor_sync(0xffffffffu, du, 2); du += __shfl_xor_sync(0xffffffffu, du, 1);
        if (active && sub_q == 0u) {
            acc_g += static_cast<float>(dg) * (wsg * as);
            acc_u += static_cast<float>(du) * (wsu * as);
        }
    }
    acc_g = warp_sum_f32(acc_g); acc_u = warp_sum_f32(acc_u);
    if (lane == 0u) {
        out_hidden[(static_cast<std::uint64_t>(b) * topk + k) * rows + row] =
            (acc_g / (1.0f + expf(-acc_g))) * acc_u;
    }
}

__global__ void k_moe_gate_up_swiglu_q8_0_f32(const std::uint8_t *gate_slab,
                                              const std::uint8_t *up_slab,
                                              std::uint64_t expert_bytes,
                                              std::uint64_t row_bytes,
                                              const float *f32_input,
                                              const std::int32_t *expert_ids,
                                              float *out_hidden,
                                              std::uint32_t batch,
                                              std::uint32_t topk,
                                              std::uint32_t rows,
                                              std::uint32_t cols) {
    const std::uint32_t warp = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t row = blockIdx.x * 4u + warp;
    const std::uint32_t k = blockIdx.y;
    const std::uint32_t b = blockIdx.z;
    if (b >= batch || k >= topk || row >= rows) return;

    const std::int32_t eid = __ldg(expert_ids + static_cast<std::uint64_t>(b) * topk + k);
    if (eid < 0) return;

    const std::uint64_t w_off = static_cast<std::uint64_t>(eid) * expert_bytes +
                                static_cast<std::uint64_t>(row) * row_bytes;
    const std::uint8_t *gp = gate_slab + w_off;
    const std::uint8_t *up = up_slab + w_off;
    const float *xp = f32_input + static_cast<std::uint64_t>(b) * cols;
    const std::uint32_t blocks = (cols + 31u) / 32u;
    const std::uint32_t blk_in_warp = lane >> 2;
    const std::uint32_t sub = lane & 3u;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (std::uint32_t blk = blk_in_warp; blk < blocks; blk += 8u) {
        const std::uint32_t idx = blk * 32u + sub * 8u;
        if (idx >= cols) break;
        const std::uint8_t *bg = gp + static_cast<std::uint64_t>(blk) * 34u;
        const std::uint8_t *bu = up + static_cast<std::uint64_t>(blk) * 34u;
        const float wsg = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(bg)));
        const float wsu = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(bu)));
        if (idx + 7u < cols) {
            float4 xa, xb;
            if ((reinterpret_cast<std::uintptr_t>(xp + idx) & 15u) == 0u) {
                xa = *reinterpret_cast<const float4 *>(xp + idx);
                xb = *reinterpret_cast<const float4 *>(xp + idx + 4u);
            } else {
                xa.x = __ldg(xp + idx);      xa.y = __ldg(xp + idx + 1u);
                xa.z = __ldg(xp + idx + 2u); xa.w = __ldg(xp + idx + 3u);
                xb.x = __ldg(xp + idx + 4u); xb.y = __ldg(xp + idx + 5u);
                xb.z = __ldg(xp + idx + 6u); xb.w = __ldg(xp + idx + 7u);
            }
            const int g04 = load_i32_2aligned(bg + 2u + sub * 8u);
            const int g48 = load_i32_2aligned(bg + 6u + sub * 8u);
            const int u04 = load_i32_2aligned(bu + 2u + sub * 8u);
            const int u48 = load_i32_2aligned(bu + 6u + sub * 8u);
            acc_g += wsg * (
                (static_cast<float>(static_cast<std::int8_t>(g04 & 0xff)) * xa.x +
                 static_cast<float>(static_cast<std::int8_t>((g04 >> 8) & 0xff)) * xa.y +
                 static_cast<float>(static_cast<std::int8_t>((g04 >> 16) & 0xff)) * xa.z +
                 static_cast<float>(static_cast<std::int8_t>((g04 >> 24) & 0xff)) * xa.w) +
                (static_cast<float>(static_cast<std::int8_t>(g48 & 0xff)) * xb.x +
                 static_cast<float>(static_cast<std::int8_t>((g48 >> 8) & 0xff)) * xb.y +
                 static_cast<float>(static_cast<std::int8_t>((g48 >> 16) & 0xff)) * xb.z +
                 static_cast<float>(static_cast<std::int8_t>((g48 >> 24) & 0xff)) * xb.w));
            acc_u += wsu * (
                (static_cast<float>(static_cast<std::int8_t>(u04 & 0xff)) * xa.x +
                 static_cast<float>(static_cast<std::int8_t>((u04 >> 8) & 0xff)) * xa.y +
                 static_cast<float>(static_cast<std::int8_t>((u04 >> 16) & 0xff)) * xa.z +
                 static_cast<float>(static_cast<std::int8_t>((u04 >> 24) & 0xff)) * xa.w) +
                (static_cast<float>(static_cast<std::int8_t>(u48 & 0xff)) * xb.x +
                 static_cast<float>(static_cast<std::int8_t>((u48 >> 8) & 0xff)) * xb.y +
                 static_cast<float>(static_cast<std::int8_t>((u48 >> 16) & 0xff)) * xb.z +
                 static_cast<float>(static_cast<std::int8_t>((u48 >> 24) & 0xff)) * xb.w));
        } else {
            for (std::uint32_t j = 0u; j < 8u && idx + j < cols; j++) {
                const float xv = __ldg(xp + idx + j);
                acc_g += static_cast<float>(static_cast<std::int8_t>(bg[2u + sub * 8u + j])) * wsg * xv;
                acc_u += static_cast<float>(static_cast<std::int8_t>(bu[2u + sub * 8u + j])) * wsu * xv;
            }
        }
    }
    acc_g = warp_sum_f32(acc_g); acc_u = warp_sum_f32(acc_u);
    if (lane == 0u) {
        out_hidden[(static_cast<std::uint64_t>(b) * topk + k) * rows + row] =
            (acc_g / (1.0f + expf(-acc_g))) * acc_u;
    }
}

__global__ void k_moe_down_combine_q8_0_q8_1_dp4a(const std::uint8_t *down_slab,
                                                  std::uint64_t expert_bytes,
                                                  std::uint64_t row_bytes,
                                                  const std::int8_t *moe_q8,
                                                  const float *moe_blk_scales,
                                                  const std::int32_t *expert_ids,
                                                  const float *expert_weights,
                                                  float *d_x,
                                                  std::uint32_t batch,
                                                  std::uint32_t topk,
                                                  std::uint32_t rows,
                                                  std::uint32_t cols,
                                                  std::uint32_t padded_k,
                                                  std::uint32_t scale_stride) {
    const std::uint32_t warp = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t row = blockIdx.x * 4u + warp;
    const std::uint32_t b = blockIdx.y;
    if (b >= batch || row >= rows) return;

    const std::uint32_t full_blocks = cols >> 5;
    const std::uint32_t loop_limit = (full_blocks + 3u) & ~3u;
    const std::uint32_t sub_blk = lane >> 3;
    const std::uint32_t sub_q = lane & 7u;

    float total = 0.0f;
    for (std::uint32_t k = 0u; k < topk; k++) {
        const std::int32_t eid = __ldg(expert_ids + static_cast<std::uint64_t>(b) * topk + k);
        if (eid < 0) continue;
        const float wt = __ldg(expert_weights + static_cast<std::uint64_t>(b) * topk + k);
        const std::uint8_t *dp = down_slab + static_cast<std::uint64_t>(eid) * expert_bytes +
                                 static_cast<std::uint64_t>(row) * row_bytes;
        const std::int8_t *mq = moe_q8 + (static_cast<std::uint64_t>(b) * topk + k) * padded_k;
        const float *ms = moe_blk_scales + (static_cast<std::uint64_t>(b) * topk + k) * scale_stride;

        float acc = 0.0f;
        for (std::uint32_t base_blk = 0u; base_blk < loop_limit; base_blk += 4u) {
            const std::uint32_t blk = base_blk + sub_blk;
            const bool active = (blk < full_blocks);
            int d = 0;
            float ws = 0.0f, as = 0.0f;
            if (active) {
                const int a4 = *reinterpret_cast<const int *>(mq + blk * 32u + sub_q * 4u);
                as = __ldg(ms + blk);
                const std::uint8_t *bd = dp + static_cast<std::uint64_t>(blk) * 34u;
                ws = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(bd)));
                d = __dp4a(load_i32_2aligned(bd + 2u + sub_q * 4u), a4, 0);
            }
            d += __shfl_xor_sync(0xffffffffu, d, 4); d += __shfl_xor_sync(0xffffffffu, d, 2); d += __shfl_xor_sync(0xffffffffu, d, 1);
            if (active && sub_q == 0u) acc += static_cast<float>(d) * (ws * as);
        }
        total += wt * acc;
    }
    total = warp_sum_f32(total);
    if (lane == 0u) d_x[static_cast<std::uint64_t>(b) * rows + row] += total;
}

__global__ void k_moe_down_combine_q8_0_f32(const std::uint8_t *down_slab,
                                            std::uint64_t expert_bytes,
                                            std::uint64_t row_bytes,
                                            const float *moe_hidden,
                                            const std::int32_t *expert_ids,
                                            const float *expert_weights,
                                            float *d_x,
                                            std::uint32_t batch,
                                            std::uint32_t topk,
                                            std::uint32_t rows,
                                            std::uint32_t cols) {
    const std::uint32_t warp = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t row = blockIdx.x * 4u + warp;
    const std::uint32_t b = blockIdx.y;
    if (b >= batch || row >= rows) return;

    const std::uint32_t blocks = (cols + 31u) / 32u;
    const std::uint32_t blk_in_warp = lane >> 2;
    const std::uint32_t sub = lane & 3u;
    float total = 0.0f;
    for (std::uint32_t k = 0u; k < topk; k++) {
        const std::int32_t eid = __ldg(expert_ids + static_cast<std::uint64_t>(b) * topk + k);
        if (eid < 0) continue;
        const float wt = __ldg(expert_weights + static_cast<std::uint64_t>(b) * topk + k);
        const std::uint8_t *dp = down_slab + static_cast<std::uint64_t>(eid) * expert_bytes +
                                 static_cast<std::uint64_t>(row) * row_bytes;
        const float *mh = moe_hidden + (static_cast<std::uint64_t>(b) * topk + k) * cols;
        float acc = 0.0f;
        for (std::uint32_t blk = blk_in_warp; blk < blocks; blk += 8u) {
            const std::uint32_t idx = blk * 32u + sub * 8u;
            if (idx >= cols) break;
            const std::uint8_t *bd = dp + static_cast<std::uint64_t>(blk) * 34u;
            const float ws = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(bd)));
            if (idx + 7u < cols) {
                float4 xa, xb;
                if ((reinterpret_cast<std::uintptr_t>(mh + idx) & 15u) == 0u) {
                    xa = *reinterpret_cast<const float4 *>(mh + idx);
                    xb = *reinterpret_cast<const float4 *>(mh + idx + 4u);
                } else {
                    xa.x = __ldg(mh + idx);      xa.y = __ldg(mh + idx + 1u);
                    xa.z = __ldg(mh + idx + 2u); xa.w = __ldg(mh + idx + 3u);
                    xb.x = __ldg(mh + idx + 4u); xb.y = __ldg(mh + idx + 5u);
                    xb.z = __ldg(mh + idx + 6u); xb.w = __ldg(mh + idx + 7u);
                }
                const int d04 = load_i32_2aligned(bd + 2u + sub * 8u);
                const int d48 = load_i32_2aligned(bd + 6u + sub * 8u);
                acc += ws * (
                    (static_cast<float>(static_cast<std::int8_t>(d04 & 0xff)) * xa.x +
                     static_cast<float>(static_cast<std::int8_t>((d04 >> 8) & 0xff)) * xa.y +
                     static_cast<float>(static_cast<std::int8_t>((d04 >> 16) & 0xff)) * xa.z +
                     static_cast<float>(static_cast<std::int8_t>((d04 >> 24) & 0xff)) * xa.w) +
                    (static_cast<float>(static_cast<std::int8_t>(d48 & 0xff)) * xb.x +
                     static_cast<float>(static_cast<std::int8_t>((d48 >> 8) & 0xff)) * xb.y +
                     static_cast<float>(static_cast<std::int8_t>((d48 >> 16) & 0xff)) * xb.z +
                     static_cast<float>(static_cast<std::int8_t>((d48 >> 24) & 0xff)) * xb.w));
            } else {
                for (std::uint32_t j = 0u; j < 8u && idx + j < cols; j++) {
                    acc += static_cast<float>(static_cast<std::int8_t>(bd[2u + sub * 8u + j])) * ws * __ldg(mh + idx + j);
                }
            }
        }
        total += wt * acc;
    }
    total = warp_sum_f32(total);
    if (lane == 0u) d_x[static_cast<std::uint64_t>(b) * rows + row] += total;
}

/* Expert-grouped MoE prefill: 256-thread shared-memory histogram + scatter */
__global__ void k_moe_build_expert_groups(const std::int32_t * __restrict__ expert_ids,
                                          std::uint32_t batch, std::uint32_t topk,
                                          std::uint32_t num_experts,
                                          std::int32_t * __restrict__ exp_offsets,
                                          std::int32_t * __restrict__ sorted_tok,
                                          std::int32_t * __restrict__ sorted_slot) {
    __shared__ std::int32_t s_cnt[256];
    __shared__ std::int32_t s_pos[256];
    const std::uint32_t tid = threadIdx.x;
    if (tid < num_experts) s_cnt[tid] = 0;
    __syncthreads();

    const std::uint32_t total = batch * topk;
    for (std::uint32_t s = tid; s < total; s += blockDim.x) {
        const std::int32_t eid = expert_ids[s];
        if (eid >= 0 && static_cast<std::uint32_t>(eid) < num_experts)
            atomicAdd(&s_cnt[eid], 1);
    }
    __syncthreads();

    if (tid == 0u) {
        std::int32_t cur = 0;
        for (std::uint32_t e = 0u; e < num_experts; e++) {
            exp_offsets[e] = cur;
            s_pos[e] = cur;
            cur += s_cnt[e];
        }
        exp_offsets[num_experts] = cur;
    }
    __syncthreads();

    for (std::uint32_t s = tid; s < total; s += blockDim.x) {
        const std::int32_t eid = expert_ids[s];
        if (eid >= 0 && static_cast<std::uint32_t>(eid) < num_experts) {
            const std::int32_t dst = atomicAdd(&s_pos[eid], 1);
            sorted_tok[dst] = static_cast<std::int32_t>(s / topk);
            sorted_slot[dst] = static_cast<std::int32_t>(s);
        }
    }
}

__global__ void k_moe_gate_up_swiglu_grouped_f32(const std::uint8_t * __restrict__ gate_slab,
                                                  const std::uint8_t * __restrict__ up_slab,
                                                  std::uint64_t expert_bytes,
                                                  std::uint64_t row_bytes,
                                                  const float * __restrict__ f32_input,
                                                  const std::int32_t * __restrict__ exp_offsets,
                                                  const std::int32_t * __restrict__ sorted_tok,
                                                  const std::int32_t * __restrict__ sorted_slot,
                                                  float * __restrict__ out_hidden,
                                                  std::uint32_t rows, std::uint32_t cols) {
    const std::uint32_t warp = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t row = blockIdx.x * 4u + warp;
    const std::uint32_t eid = blockIdx.y;
    if (row >= rows) return;

    const std::int32_t beg = exp_offsets[eid];
    const std::int32_t end = exp_offsets[eid + 1u];
    if (beg >= end) return;

    const std::uint64_t w_off = static_cast<std::uint64_t>(eid) * expert_bytes +
                                static_cast<std::uint64_t>(row) * row_bytes;
    const std::uint8_t *gp = gate_slab + w_off;
    const std::uint8_t *up = up_slab + w_off;
    const std::uint32_t blocks = (cols + 31u) / 32u;
    const std::uint32_t blk_in_warp = lane >> 2;
    const std::uint32_t sub = lane & 3u;

    for (std::int32_t base = beg; base < end; base += 8) {
        const std::uint32_t nt = static_cast<std::uint32_t>(end - base < 8 ? (end - base) : 8);
        std::int32_t toks[8], slots[8];
        for (std::uint32_t t = 0u; t < nt; t++) {
            toks[t] = sorted_tok[base + t];
            slots[t] = sorted_slot[base + t];
        }
        float acc_g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float acc_u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (std::uint32_t blk = blk_in_warp; blk < blocks; blk += 8u) {
            const std::uint32_t idx = blk * 32u + sub * 8u;
            if (idx >= cols) break;
            const std::uint8_t *bg = gp + static_cast<std::uint64_t>(blk) * 34u;
            const std::uint8_t *bu = up + static_cast<std::uint64_t>(blk) * 34u;
            const float wsg = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(bg)));
            const float wsu = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(bu)));
            if (idx + 7u < cols) {
                const int g04 = load_i32_2aligned(bg + 2u + sub * 8u);
                const int g48 = load_i32_2aligned(bg + 6u + sub * 8u);
                const int u04 = load_i32_2aligned(bu + 2u + sub * 8u);
                const int u48 = load_i32_2aligned(bu + 6u + sub * 8u);
                const float gw0 = static_cast<float>(static_cast<std::int8_t>(g04 & 0xff)) * wsg;
                const float gw1 = static_cast<float>(static_cast<std::int8_t>((g04 >> 8) & 0xff)) * wsg;
                const float gw2 = static_cast<float>(static_cast<std::int8_t>((g04 >> 16) & 0xff)) * wsg;
                const float gw3 = static_cast<float>(static_cast<std::int8_t>((g04 >> 24) & 0xff)) * wsg;
                const float gw4 = static_cast<float>(static_cast<std::int8_t>(g48 & 0xff)) * wsg;
                const float gw5 = static_cast<float>(static_cast<std::int8_t>((g48 >> 8) & 0xff)) * wsg;
                const float gw6 = static_cast<float>(static_cast<std::int8_t>((g48 >> 16) & 0xff)) * wsg;
                const float gw7 = static_cast<float>(static_cast<std::int8_t>((g48 >> 24) & 0xff)) * wsg;
                const float uw0 = static_cast<float>(static_cast<std::int8_t>(u04 & 0xff)) * wsu;
                const float uw1 = static_cast<float>(static_cast<std::int8_t>((u04 >> 8) & 0xff)) * wsu;
                const float uw2 = static_cast<float>(static_cast<std::int8_t>((u04 >> 16) & 0xff)) * wsu;
                const float uw3 = static_cast<float>(static_cast<std::int8_t>((u04 >> 24) & 0xff)) * wsu;
                const float uw4 = static_cast<float>(static_cast<std::int8_t>(u48 & 0xff)) * wsu;
                const float uw5 = static_cast<float>(static_cast<std::int8_t>((u48 >> 8) & 0xff)) * wsu;
                const float uw6 = static_cast<float>(static_cast<std::int8_t>((u48 >> 16) & 0xff)) * wsu;
                const float uw7 = static_cast<float>(static_cast<std::int8_t>((u48 >> 24) & 0xff)) * wsu;

                for (std::uint32_t t = 0u; t < nt; t++) {
                    const float *xp = f32_input + static_cast<std::uint64_t>(toks[t]) * cols + idx;
                    float4 xa, xb;
                    if ((reinterpret_cast<std::uintptr_t>(xp) & 15u) == 0u) {
                        xa = *reinterpret_cast<const float4 *>(xp);
                        xb = *reinterpret_cast<const float4 *>(xp + 4u);
                    } else {
                        xa.x = __ldg(xp);      xa.y = __ldg(xp + 1u);
                        xa.z = __ldg(xp + 2u); xa.w = __ldg(xp + 3u);
                        xb.x = __ldg(xp + 4u); xb.y = __ldg(xp + 5u);
                        xb.z = __ldg(xp + 6u); xb.w = __ldg(xp + 7u);
                    }
                    acc_g[t] += gw0*xa.x + gw1*xa.y + gw2*xa.z + gw3*xa.w + gw4*xb.x + gw5*xb.y + gw6*xb.z + gw7*xb.w;
                    acc_u[t] += uw0*xa.x + uw1*xa.y + uw2*xa.z + uw3*xa.w + uw4*xb.x + uw5*xb.y + uw6*xb.z + uw7*xb.w;
                }
            } else {
                for (std::uint32_t t = 0u; t < nt; t++) {
                    const float *xp = f32_input + static_cast<std::uint64_t>(toks[t]) * cols + idx;
                    for (std::uint32_t j = 0u; j < 8u && idx + j < cols; j++) {
                        const float xv = __ldg(xp + j);
                        acc_g[t] += static_cast<float>(static_cast<std::int8_t>(bg[2u + sub * 8u + j])) * wsg * xv;
                        acc_u[t] += static_cast<float>(static_cast<std::int8_t>(bu[2u + sub * 8u + j])) * wsu * xv;
                    }
                }
            }
        }
        for (std::uint32_t t = 0u; t < nt; t++) {
            const float sg = warp_sum_f32(acc_g[t]);
            const float su = warp_sum_f32(acc_u[t]);
            if (lane == 0u) {
                out_hidden[static_cast<std::uint64_t>(slots[t]) * rows + row] =
                    (sg / (1.0f + expf(-sg))) * su;
            }
        }
    }
}

__global__ void k_moe_down_grouped_f32(const std::uint8_t * __restrict__ down_slab,
                                       std::uint64_t expert_bytes,
                                       std::uint64_t row_bytes,
                                       const float * __restrict__ moe_hidden,
                                       const float * __restrict__ expert_weights,
                                       const std::int32_t * __restrict__ exp_offsets,
                                       const std::int32_t * __restrict__ sorted_slot,
                                       float * __restrict__ out_tmp,
                                       std::uint32_t rows, std::uint32_t cols) {
    const std::uint32_t warp = threadIdx.x >> 5;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t row = blockIdx.x * 4u + warp;
    const std::uint32_t eid = blockIdx.y;
    if (row >= rows) return;

    const std::int32_t beg = exp_offsets[eid];
    const std::int32_t end = exp_offsets[eid + 1u];
    if (beg >= end) return;

    const std::uint8_t *dp = down_slab + static_cast<std::uint64_t>(eid) * expert_bytes +
                             static_cast<std::uint64_t>(row) * row_bytes;
    const std::uint32_t blocks = (cols + 31u) / 32u;
    const std::uint32_t blk_in_warp = lane >> 2;
    const std::uint32_t sub = lane & 3u;

    for (std::int32_t base = beg; base < end; base += 8) {
        const std::uint32_t nt = static_cast<std::uint32_t>(end - base < 8 ? (end - base) : 8);
        std::int32_t slots[8];
        float wts[8];
        for (std::uint32_t t = 0u; t < nt; t++) {
            slots[t] = sorted_slot[base + t];
            wts[t] = __ldg(expert_weights + slots[t]);
        }
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (std::uint32_t blk = blk_in_warp; blk < blocks; blk += 8u) {
            const std::uint32_t idx = blk * 32u + sub * 8u;
            if (idx >= cols) break;
            const std::uint8_t *bd = dp + static_cast<std::uint64_t>(blk) * 34u;
            const float ws = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(bd)));
            if (idx + 7u < cols) {
                const int d04 = load_i32_2aligned(bd + 2u + sub * 8u);
                const int d48 = load_i32_2aligned(bd + 6u + sub * 8u);
                const float w0 = static_cast<float>(static_cast<std::int8_t>(d04 & 0xff)) * ws;
                const float w1 = static_cast<float>(static_cast<std::int8_t>((d04 >> 8) & 0xff)) * ws;
                const float w2 = static_cast<float>(static_cast<std::int8_t>((d04 >> 16) & 0xff)) * ws;
                const float w3 = static_cast<float>(static_cast<std::int8_t>((d04 >> 24) & 0xff)) * ws;
                const float w4 = static_cast<float>(static_cast<std::int8_t>(d48 & 0xff)) * ws;
                const float w5 = static_cast<float>(static_cast<std::int8_t>((d48 >> 8) & 0xff)) * ws;
                const float w6 = static_cast<float>(static_cast<std::int8_t>((d48 >> 16) & 0xff)) * ws;
                const float w7 = static_cast<float>(static_cast<std::int8_t>((d48 >> 24) & 0xff)) * ws;
                for (std::uint32_t t = 0u; t < nt; t++) {
                    const float *mh = moe_hidden + static_cast<std::uint64_t>(slots[t]) * cols + idx;
                    float4 xa, xb;
                    if ((reinterpret_cast<std::uintptr_t>(mh) & 15u) == 0u) {
                        xa = *reinterpret_cast<const float4 *>(mh);
                        xb = *reinterpret_cast<const float4 *>(mh + 4u);
                    } else {
                        xa.x = __ldg(mh);      xa.y = __ldg(mh + 1u);
                        xa.z = __ldg(mh + 2u); xa.w = __ldg(mh + 3u);
                        xb.x = __ldg(mh + 4u); xb.y = __ldg(mh + 5u);
                        xb.z = __ldg(mh + 6u); xb.w = __ldg(mh + 7u);
                    }
                    acc[t] += w0*xa.x + w1*xa.y + w2*xa.z + w3*xa.w + w4*xb.x + w5*xb.y + w6*xb.z + w7*xb.w;
                }
            } else {
                for (std::uint32_t t = 0u; t < nt; t++) {
                    const float *mh = moe_hidden + static_cast<std::uint64_t>(slots[t]) * cols + idx;
                    for (std::uint32_t j = 0u; j < 8u && idx + j < cols; j++) {
                        acc[t] += static_cast<float>(static_cast<std::int8_t>(bd[2u + sub * 8u + j])) * ws * __ldg(mh + j);
                    }
                }
            }
        }
        for (std::uint32_t t = 0u; t < nt; t++) {
            const float sum = warp_sum_f32(acc[t]);
            if (lane == 0u) {
                out_tmp[static_cast<std::uint64_t>(slots[t]) * rows + row] = wts[t] * sum;
            }
        }
    }
}

__global__ void k_moe_reduce_slots(const float * __restrict__ out_tmp,
                                   const std::int32_t * __restrict__ expert_ids,
                                   float * __restrict__ d_x,
                                   std::uint32_t batch, std::uint32_t topk,
                                   std::uint32_t dim) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t b = blockIdx.y;
    if (b >= batch || i >= dim) return;
    float sum = 0.0f;
    for (std::uint32_t k = 0u; k < topk; k++) {
        const std::uint32_t slot = b * topk + k;
        if (expert_ids[slot] >= 0) sum += out_tmp[static_cast<std::uint64_t>(slot) * dim + i];
    }
    d_x[static_cast<std::uint64_t>(b) * dim + i] += sum;
}

__global__ void k_argmax_stage1(const float *logits, std::uint32_t vocab,
                                float *out_vals, int32_t *out_idxs) {
    float best_v = -INFINITY;
    int32_t best_i = 0;
    const std::uint32_t gtid = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t stride = gridDim.x * blockDim.x;
    for (std::uint32_t i = gtid; i < vocab; i += stride) {
        const float v = logits[i];
        if (v > best_v || (v == best_v && static_cast<int32_t>(i) < best_i)) {
            best_v = v;
            best_i = static_cast<int32_t>(i);
        }
    }
    __shared__ float sm_v[256];
    __shared__ int32_t sm_i[256];
    sm_v[threadIdx.x] = best_v;
    sm_i[threadIdx.x] = best_i;
    __syncthreads();
    for (std::uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float rv = sm_v[threadIdx.x + s];
            const int32_t ri = sm_i[threadIdx.x + s];
            const float lv = sm_v[threadIdx.x];
            const int32_t li = sm_i[threadIdx.x];
            if (rv > lv || (rv == lv && ri < li)) {
                sm_v[threadIdx.x] = rv;
                sm_i[threadIdx.x] = ri;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        out_vals[blockIdx.x] = sm_v[0];
        out_idxs[blockIdx.x] = sm_i[0];
    }
}

__global__ void k_argmax_stage2(const float *vals, const int32_t *idxs,
                                std::uint32_t count, int32_t *out_tok) {
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (std::uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
        const float v = vals[i];
        const int32_t idx = idxs[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    __shared__ float sm_v[256];
    __shared__ int32_t sm_i[256];
    sm_v[threadIdx.x] = best_v;
    sm_i[threadIdx.x] = best_i;
    __syncthreads();
    for (std::uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float rv = sm_v[threadIdx.x + s];
            const int32_t ri = sm_i[threadIdx.x + s];
            const float lv = sm_v[threadIdx.x];
            const int32_t li = sm_i[threadIdx.x];
            if (rv > lv || (rv == lv && ri < li)) {
                sm_v[threadIdx.x] = rv;
                sm_i[threadIdx.x] = ri;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) *out_tok = sm_i[0];
}

__global__ void k_argmax_stage1_batch(const float *logits, std::uint32_t vocab,
                                      float *out_vals, int32_t *out_idxs,
                                      std::uint32_t st_blocks) {
    const std::uint32_t row = blockIdx.y;
    const float *lrow = logits + static_cast<std::uint64_t>(row) * vocab;
    float best_v = -INFINITY;
    int32_t best_i = 0;
    const std::uint32_t gtid = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t stride = gridDim.x * blockDim.x;
    for (std::uint32_t i = gtid; i < vocab; i += stride) {
        const float v = lrow[i];
        if (v > best_v || (v == best_v && static_cast<int32_t>(i) < best_i)) {
            best_v = v;
            best_i = static_cast<int32_t>(i);
        }
    }
    __shared__ float sm_v[256];
    __shared__ int32_t sm_i[256];
    sm_v[threadIdx.x] = best_v;
    sm_i[threadIdx.x] = best_i;
    __syncthreads();
    for (std::uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float rv = sm_v[threadIdx.x + s];
            const int32_t ri = sm_i[threadIdx.x + s];
            const float lv = sm_v[threadIdx.x];
            const int32_t li = sm_i[threadIdx.x];
            if (rv > lv || (rv == lv && ri < li)) {
                sm_v[threadIdx.x] = rv;
                sm_i[threadIdx.x] = ri;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        const std::uint32_t out_off = row * st_blocks + blockIdx.x;
        out_vals[out_off] = sm_v[0];
        out_idxs[out_off] = sm_i[0];
    }
}

__global__ void k_argmax_stage2_batch(const float *vals, const int32_t *idxs,
                                      std::uint32_t st_blocks, int32_t *out_toks) {
    const std::uint32_t row = blockIdx.x;
    const float *vrow = vals + row * st_blocks;
    const int32_t *irow = idxs + row * st_blocks;
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (std::uint32_t i = threadIdx.x; i < st_blocks; i += blockDim.x) {
        const float v = vrow[i];
        const int32_t idx = irow[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    __shared__ float sm_v[256];
    __shared__ int32_t sm_i[256];
    sm_v[threadIdx.x] = best_v;
    sm_i[threadIdx.x] = best_i;
    __syncthreads();
    for (std::uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float rv = sm_v[threadIdx.x + s];
            const int32_t ri = sm_i[threadIdx.x + s];
            const float lv = sm_v[threadIdx.x];
            const int32_t li = sm_i[threadIdx.x];
            if (rv > lv || (rv == lv && ri < li)) {
                sm_v[threadIdx.x] = rv;
                sm_i[threadIdx.x] = ri;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) out_toks[row] = sm_i[0];
}

__global__ void k_thinking_confidence(const float *logits, std::uint32_t vocab,
                                      float temp, float *out_conf,
                                      int32_t *out_tok) {
    const float inv_t = (temp > 0.0f) ? (1.0f / temp) : 1.0f;
    float m1 = -1e30f, m2 = -1e30f;
    int32_t idx1 = 0;
    for (std::uint32_t i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = logits[i];
        if (v > m1) {
            m2 = m1;
            m1 = v;
            idx1 = static_cast<int32_t>(i);
        } else if (v > m2) {
            m2 = v;
        }
    }
    __shared__ float sm_m1[256], sm_m2[256], sm_sum[256];
    __shared__ int32_t sm_idx[256];
    sm_m1[threadIdx.x] = m1;
    sm_m2[threadIdx.x] = m2;
    sm_idx[threadIdx.x] = idx1;
    __syncthreads();
    for (std::uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float a1 = sm_m1[threadIdx.x], a2 = sm_m2[threadIdx.x];
            const int32_t i1 = sm_idx[threadIdx.x];
            const float b1 = sm_m1[threadIdx.x + s], b2 = sm_m2[threadIdx.x + s];
            const int32_t i2 = sm_idx[threadIdx.x + s];
            if (b1 > a1 || (b1 == a1 && i2 < i1)) {
                sm_m1[threadIdx.x] = b1;
                sm_idx[threadIdx.x] = i2;
                sm_m2[threadIdx.x] = fmaxf(a1, b2);
            } else {
                sm_m2[threadIdx.x] = fmaxf(a2, b1);
            }
        }
        __syncthreads();
    }
    const float max1 = sm_m1[0];
    const float max2 = sm_m2[0];
    const int32_t best = sm_idx[0];
    float local_sum = 0.0f;
    for (std::uint32_t i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float diff = (logits[i] - max1) * inv_t;
        if (diff > -16.0f) local_sum += expf(diff);
    }
    sm_sum[threadIdx.x] = local_sum;
    __syncthreads();
    for (std::uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sm_sum[threadIdx.x] += sm_sum[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        const float sum_exp = sm_sum[0];
        float conf = 0.0f;
        if (sum_exp > 0.0f) {
            const float p1 = 1.0f / sum_exp;
            const float p2 = (max2 > -1e20f) ? (expf((max2 - max1) * inv_t) / sum_exp) : 0.0f;
            conf = fminf(1.0f, fmaxf(0.0f, p1 * 0.7f + (p1 - p2) * 0.3f));
        }
        *out_conf = conf;
        if (out_tok) *out_tok = best;
    }
}

/* ---------- Host Workspace & ABI v1 Dispatchers ---------- */

int ensure_workspace(RuntimeContext *context, std::size_t input_bytes,
                     std::size_t output_values, std::uint32_t scale_tokens) {
    const std::size_t output_bytes = output_values * sizeof(float);
    if (input_bytes > context->input_capacity) {
        if (context->device_input) cudaFree(context->device_input);
        if (cudaMalloc(reinterpret_cast<void **>(&context->device_input), input_bytes) != cudaSuccess) {
            context->device_input = nullptr;
            context->input_capacity = 0;
            return QWN_CUDA_STATUS_OUT_OF_MEMORY;
        }
        context->input_capacity = input_bytes;
    }
    if (output_bytes > context->output_capacity) {
        if (context->device_output) cudaFree(context->device_output);
        if (cudaMalloc(reinterpret_cast<void **>(&context->device_output), output_bytes) != cudaSuccess) {
            context->device_output = nullptr;
            context->output_capacity = 0;
            return QWN_CUDA_STATUS_OUT_OF_MEMORY;
        }
        context->output_capacity = output_bytes;
    }
    if (scale_tokens && static_cast<std::size_t>(scale_tokens) * sizeof(float) >
                             context->scale_capacity) {
        if (context->device_scales) cudaFree(context->device_scales);
        const std::size_t bytes = static_cast<std::size_t>(scale_tokens) * sizeof(float);
        if (cudaMalloc(reinterpret_cast<void **>(&context->device_scales), bytes) != cudaSuccess) {
            context->device_scales = nullptr;
            context->scale_capacity = 0;
            return QWN_CUDA_STATUS_OUT_OF_MEMORY;
        }
        context->scale_capacity = bytes;
    }
    return QWN_CUDA_STATUS_OK;
}

int ensure_host_staging(RuntimeContext *context, std::size_t input_bytes,
                        std::size_t output_bytes) {
    if (input_bytes > context->host_input_capacity) {
        if (context->host_input) cudaFreeHost(context->host_input);
        context->host_input = nullptr;
        context->host_input_capacity = 0;
        if (cudaMallocHost(reinterpret_cast<void **>(&context->host_input),
                           input_bytes) != cudaSuccess)
            return QWN_CUDA_STATUS_OUT_OF_MEMORY;
        context->host_input_capacity = input_bytes;
    }
    if (output_bytes > context->host_output_capacity) {
        if (context->host_output) cudaFreeHost(context->host_output);
        context->host_output = nullptr;
        context->host_output_capacity = 0;
        if (cudaMallocHost(reinterpret_cast<void **>(&context->host_output),
                           output_bytes) != cudaSuccess)
            return QWN_CUDA_STATUS_OUT_OF_MEMORY;
        context->host_output_capacity = output_bytes;
    }
    return QWN_CUDA_STATUS_OK;
}

void record_projection(RuntimeContext *context, float kernel_ms,
                       double transfer_ms, const char *kernel_type,
                       QwnCudaTelemetry *telemetry) {
    context->telemetry.gpu_matmul_count++;
    context->telemetry.gpu_kernel_launch_count++;
    context->telemetry.gpu_projection_count++;
    context->telemetry.gpu_kernel_ms += kernel_ms;
    context->telemetry.gpu_transfer_ms += transfer_ms;
    context->telemetry.gpu_resident_bytes = context->resident_bytes;
    context->telemetry.device_id = context->device;
    std::snprintf(context->telemetry.kernel_type,
                  sizeof(context->telemetry.kernel_type), "%s", kernel_type);
    if (telemetry) *telemetry = context->telemetry;
}

int execute(RuntimeContext *context, const QwnCudaGemmRequest *request,
            QwnCudaTelemetry *telemetry) {
    if (!context || !request || !header_ok(request->header, sizeof(*request)) ||
        request->input_mode != QWN_CUDA_INPUT_Q8 || !request->input_q8 ||
        !request->output || request->batch == 0 || request->rows == 0 ||
        request->cols == 0) {
        set_error("invalid HyperVSQ-2 GEMV/GEMM request");
        return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    }
    ResidentTensor *tensor = tensor_from(request->tensor);
    if (!tensor || tensor->rows != request->rows || tensor->cols != request->cols) {
        set_error("tensor dimensions do not match the HyperVSQ-2 request");
        return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    }
    if (!context->kernel_start || !context->kernel_end) {
        set_error("CUDA timing events are unavailable");
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    if (cudaSetDevice(context->device) != cudaSuccess) {
        set_cuda_error("cudaSetDevice", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    const std::uint32_t input_stride = request->input_stride ? request->input_stride : request->cols;
    const std::uint32_t output_stride = request->output_stride ? request->output_stride : request->rows;
    const std::size_t input_bytes = static_cast<std::size_t>(request->batch) * input_stride;
    const std::size_t output_values = static_cast<std::size_t>(request->batch) * output_stride;
    const int status = ensure_workspace(context, input_bytes, output_values, request->batch);
    if (status != QWN_CUDA_STATUS_OK) {
        set_error("CUDA activation workspace allocation failed");
        return status;
    }
    if (ensure_host_staging(context, input_bytes, output_values * sizeof(float)) !=
        QWN_CUDA_STATUS_OK) {
        set_error("CUDA pinned staging allocation failed");
        return QWN_CUDA_STATUS_OUT_OF_MEMORY;
    }
    std::memcpy(context->host_input, request->input_q8, input_bytes);
    const std::uint64_t row_bytes =
        static_cast<std::uint64_t>((request->cols + 255u) / 256u) * QWN_CUDA_HYPERVSQ2_BLOCK_BYTES;
    const auto transfer_start = std::chrono::steady_clock::now();
    if (cudaMemcpyAsync(context->device_input, context->host_input, input_bytes,
                        cudaMemcpyHostToDevice, context->stream) != cudaSuccess) {
        set_cuda_error("activation upload", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    if (request->input_scales &&
        cudaMemcpyAsync(context->device_scales, request->input_scales,
                        static_cast<std::size_t>(request->batch) * sizeof(float),
                        cudaMemcpyHostToDevice, context->stream) != cudaSuccess) {
        set_cuda_error("activation scale upload", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    const auto transfer_end = std::chrono::steady_clock::now();
    if (cudaEventRecord(context->kernel_start, context->stream) != cudaSuccess) {
        set_cuda_error("kernel start event", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    if (request->batch > 1u) {
        const dim3 grid((request->rows + 3u) / 4u, (request->batch + 15u) / 16u, 1);
        hypervsq2_gemm_q8_tiled<<<grid, 128, 0, context->stream>>>(
            static_cast<const std::uint8_t *>(tensor->device), context->device_input,
            request->input_scale, request->input_scales ? context->device_scales : nullptr,
            context->device_output, request->batch,
            request->rows, request->cols, input_stride, output_stride, row_bytes);
    } else {
        const dim3 grid((request->rows + 3u) / 4u, request->batch, 1);
        hypervsq2_gemv_q8<<<grid, 128, 0, context->stream>>>(
            static_cast<const std::uint8_t *>(tensor->device), context->device_input,
            request->input_scale, request->input_scales ? context->device_scales : nullptr,
            context->device_output, request->batch,
            request->rows, request->cols, input_stride, output_stride, row_bytes);
    }
    if (cudaGetLastError() != cudaSuccess ||
        cudaEventRecord(context->kernel_end, context->stream) != cudaSuccess) {
        set_cuda_error("HyperVSQ-2 kernel launch", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    const auto download_start = std::chrono::steady_clock::now();
    if (cudaMemcpyAsync(context->host_output, context->device_output,
                        output_values * sizeof(float), cudaMemcpyDeviceToHost,
                        context->stream) != cudaSuccess ||
        cudaStreamSynchronize(context->stream) != cudaSuccess) {
        set_cuda_error("result download", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    std::memcpy(request->output, context->host_output, output_values * sizeof(float));
    context->telemetry.gpu_sync_ms +=
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - download_start).count();
    float kernel_ms = 0.0f;
    if (cudaEventElapsedTime(&kernel_ms, context->kernel_start, context->kernel_end) != cudaSuccess)
        kernel_ms = 0.0f;
    record_projection(context, kernel_ms,
                      std::chrono::duration<double, std::milli>(transfer_end - transfer_start).count(),
                      "hypervsq2-74-q8-reference", telemetry);
    return QWN_CUDA_STATUS_OK;
}

int execute_q8_0(RuntimeContext *context, const QwnCudaGemmRequest *request,
                 QwnCudaTelemetry *telemetry) {
    if (!context || !request || !header_ok(request->header, sizeof(*request)) ||
        request->input_mode != QWN_CUDA_INPUT_F32 || !request->input_q8 ||
        !request->output || request->batch == 0 || request->rows == 0 ||
        request->cols == 0) {
        set_error("invalid Q8_0 GEMV request");
        return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    }
    ResidentTensor *tensor = tensor_from(request->tensor);
    if (!tensor || tensor->dtype != QWN_CUDA_TENSOR_Q8_0_34 ||
        tensor->rows != request->rows || tensor->cols != request->cols) {
        set_error("tensor dimensions do not match the Q8_0 request");
        return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    }
    if (!context->kernel_start || !context->kernel_end) {
        set_error("Q8_0 timing events are unavailable");
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    if (cudaSetDevice(context->device) != cudaSuccess) {
        set_cuda_error("cudaSetDevice", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    const std::uint32_t input_stride =
        request->input_stride ? request->input_stride : request->cols;
    const std::uint32_t output_stride =
        request->output_stride ? request->output_stride : request->rows;
    const std::size_t input_bytes =
        static_cast<std::size_t>(request->batch) * input_stride * sizeof(float);
    const std::size_t output_values =
        static_cast<std::size_t>(request->batch) * output_stride;
    const int status = ensure_workspace(context, input_bytes, output_values, 0);
    if (status != QWN_CUDA_STATUS_OK) {
        set_error("CUDA Q8_0 activation workspace allocation failed");
        return status;
    }
    if (ensure_host_staging(context, input_bytes, output_values * sizeof(float)) !=
        QWN_CUDA_STATUS_OK) {
        set_error("CUDA Q8_0 pinned staging allocation failed");
        return QWN_CUDA_STATUS_OUT_OF_MEMORY;
    }
    std::memcpy(context->host_input, request->input_q8, input_bytes);
    const auto transfer_start = std::chrono::steady_clock::now();
    if (cudaMemcpyAsync(context->device_input, context->host_input, input_bytes,
                        cudaMemcpyHostToDevice, context->stream) != cudaSuccess) {
        set_cuda_error("Q8_0 activation upload", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    const auto transfer_end = std::chrono::steady_clock::now();
    if (cudaEventRecord(context->kernel_start, context->stream) != cudaSuccess) {
        set_cuda_error("Q8_0 kernel start event", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    const std::uint64_t row_bytes = static_cast<std::uint64_t>(tensor->block_bytes) *
                                    ((request->cols + 31u) / 32u);
    if (request->batch > 1u) {
        const dim3 grid((request->rows + 3u) / 4u, (request->batch + 7u) / 8u, 1);
        q8_0_gemm_f32_tiled<<<grid, 128, 0, context->stream>>>(
            static_cast<const std::uint8_t *>(tensor->device),
            reinterpret_cast<const float *>(context->device_input), context->device_output,
            request->batch, request->rows, request->cols, input_stride, output_stride,
            row_bytes);
    } else {
        const dim3 grid((request->rows + 3u) / 4u, request->batch, 1);
        q8_0_gemv_f32<<<grid, 128, 0, context->stream>>>(
            static_cast<const std::uint8_t *>(tensor->device),
            reinterpret_cast<const float *>(context->device_input), context->device_output,
            request->batch, request->rows, request->cols, input_stride, output_stride,
            row_bytes);
    }
    if (cudaGetLastError() != cudaSuccess ||
        cudaEventRecord(context->kernel_end, context->stream) != cudaSuccess) {
        set_cuda_error("Q8_0 kernel launch", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    const auto download_start = std::chrono::steady_clock::now();
    if (cudaMemcpyAsync(context->host_output, context->device_output,
                        output_values * sizeof(float), cudaMemcpyDeviceToHost,
                        context->stream) != cudaSuccess ||
        cudaStreamSynchronize(context->stream) != cudaSuccess) {
        set_cuda_error("Q8_0 result download", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    std::memcpy(request->output, context->host_output,
                output_values * sizeof(float));
    context->telemetry.gpu_sync_ms +=
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - download_start).count();
    float kernel_ms = 0.0f;
    if (cudaEventElapsedTime(&kernel_ms, context->kernel_start,
                             context->kernel_end) != cudaSuccess)
        kernel_ms = 0.0f;
    record_projection(context, kernel_ms,
                      std::chrono::duration<double, std::milli>(
                          transfer_end - transfer_start).count(),
                      "q8-0-34-warp-f32", telemetry);
    return QWN_CUDA_STATUS_OK;
}

int execute_f32(RuntimeContext *context, const QwnCudaGemmRequest *request,
                QwnCudaTelemetry *telemetry) {
    if (!context || !request || !header_ok(request->header, sizeof(*request)) ||
        request->input_mode != QWN_CUDA_INPUT_F32 || !request->input_q8 ||
        !request->output || request->batch == 0 || request->rows == 0 ||
        request->cols == 0) {
        set_error("invalid F32 GEMV request");
        return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    }
    ResidentTensor *tensor = tensor_from(request->tensor);
    if (!tensor || tensor->dtype != QWN_CUDA_TENSOR_F32_4 ||
        tensor->rows != request->rows || tensor->cols != request->cols) {
        set_error("tensor dimensions do not match the F32 request");
        return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    }
    if (!context->kernel_start || !context->kernel_end) {
        set_error("F32 timing events are unavailable");
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    if (cudaSetDevice(context->device) != cudaSuccess) {
        set_cuda_error("cudaSetDevice", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    const std::uint32_t input_stride =
        request->input_stride ? request->input_stride : request->cols;
    const std::uint32_t output_stride =
        request->output_stride ? request->output_stride : request->rows;
    const std::size_t input_bytes =
        static_cast<std::size_t>(request->batch) * input_stride * sizeof(float);
    const std::size_t output_values =
        static_cast<std::size_t>(request->batch) * output_stride;
    const int status = ensure_workspace(context, input_bytes, output_values, 0);
    if (status != QWN_CUDA_STATUS_OK) {
        set_error("CUDA F32 activation workspace allocation failed");
        return status;
    }
    if (ensure_host_staging(context, input_bytes, output_values * sizeof(float)) !=
        QWN_CUDA_STATUS_OK) {
        set_error("CUDA F32 pinned staging allocation failed");
        return QWN_CUDA_STATUS_OUT_OF_MEMORY;
    }
    std::memcpy(context->host_input, request->input_q8, input_bytes);
    const auto transfer_start = std::chrono::steady_clock::now();
    if (cudaMemcpyAsync(context->device_input, context->host_input, input_bytes,
                        cudaMemcpyHostToDevice, context->stream) != cudaSuccess) {
        set_cuda_error("F32 activation upload", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    const auto transfer_end = std::chrono::steady_clock::now();
    if (cudaEventRecord(context->kernel_start, context->stream) != cudaSuccess) {
        set_cuda_error("F32 kernel start event", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    const dim3 grid((request->rows + 3u) / 4u, request->batch, 1);
    f32_gemv_f32<<<grid, 128, 0, context->stream>>>(
        static_cast<const float *>(tensor->device),
        reinterpret_cast<const float *>(context->device_input), context->device_output,
        request->batch, request->rows, request->cols, input_stride, output_stride);
    if (cudaGetLastError() != cudaSuccess ||
        cudaEventRecord(context->kernel_end, context->stream) != cudaSuccess) {
        set_cuda_error("F32 kernel launch", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    const auto download_start = std::chrono::steady_clock::now();
    if (cudaMemcpyAsync(context->host_output, context->device_output,
                        output_values * sizeof(float), cudaMemcpyDeviceToHost,
                        context->stream) != cudaSuccess ||
        cudaStreamSynchronize(context->stream) != cudaSuccess) {
        set_cuda_error("F32 result download", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    std::memcpy(request->output, context->host_output,
                output_values * sizeof(float));
    context->telemetry.gpu_sync_ms +=
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - download_start).count();
    float kernel_ms = 0.0f;
    if (cudaEventElapsedTime(&kernel_ms, context->kernel_start,
                             context->kernel_end) != cudaSuccess)
        kernel_ms = 0.0f;
    record_projection(context, kernel_ms,
                      std::chrono::duration<double, std::milli>(
                          transfer_end - transfer_start).count(),
                      "f32-32-warp", telemetry);
    return QWN_CUDA_STATUS_OK;
}

int execute_q4_0(RuntimeContext *context, const QwnCudaGemmRequest *request,
                 QwnCudaTelemetry *telemetry) {
    if (!context || !request || !header_ok(request->header, sizeof(*request)) ||
        request->input_mode != QWN_CUDA_INPUT_Q8 || !request->input_q8 ||
        !request->output || request->batch == 0 || request->rows == 0 ||
        request->cols == 0) {
        set_error("invalid Q4_0 GEMV request");
        return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    }
    ResidentTensor *tensor = tensor_from(request->tensor);
    if (!tensor || tensor->dtype != QWN_CUDA_TENSOR_Q4_0_18 ||
        tensor->rows != request->rows || tensor->cols != request->cols) {
        set_error("tensor dimensions do not match the Q4_0 request");
        return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    }
    if (!context->kernel_start || !context->kernel_end) {
        set_error("Q4_0 timing events are unavailable");
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    if (cudaSetDevice(context->device) != cudaSuccess) {
        set_cuda_error("cudaSetDevice", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    const std::uint32_t input_stride =
        request->input_stride ? request->input_stride : request->cols;
    const std::uint32_t output_stride =
        request->output_stride ? request->output_stride : request->rows;
    const std::size_t input_bytes =
        static_cast<std::size_t>(request->batch) * input_stride;
    const std::size_t output_values =
        static_cast<std::size_t>(request->batch) * output_stride;
    const int status = ensure_workspace(context, input_bytes, output_values,
                                        request->batch);
    if (status != QWN_CUDA_STATUS_OK) {
        set_error("CUDA Q4_0 activation workspace allocation failed");
        return status;
    }
    if (ensure_host_staging(context, input_bytes, output_values * sizeof(float)) !=
        QWN_CUDA_STATUS_OK) {
        set_error("CUDA Q4_0 pinned staging allocation failed");
        return QWN_CUDA_STATUS_OUT_OF_MEMORY;
    }
    std::memcpy(context->host_input, request->input_q8, input_bytes);
    const auto transfer_start = std::chrono::steady_clock::now();
    if (cudaMemcpyAsync(context->device_input, context->host_input, input_bytes,
                        cudaMemcpyHostToDevice, context->stream) != cudaSuccess) {
        set_cuda_error("Q4_0 activation upload", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    if (request->input_scales &&
        cudaMemcpyAsync(context->device_scales, request->input_scales,
                        static_cast<std::size_t>(request->batch) * sizeof(float),
                        cudaMemcpyHostToDevice, context->stream) != cudaSuccess) {
        set_cuda_error("Q4_0 activation scale upload", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    const auto transfer_end = std::chrono::steady_clock::now();
    if (cudaEventRecord(context->kernel_start, context->stream) != cudaSuccess) {
        set_cuda_error("Q4_0 kernel start event", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    const dim3 grid((request->rows + 3u) / 4u, request->batch, 1);
    q4_0_gemv_q8<<<grid, 128, 0, context->stream>>>(
        static_cast<const std::uint8_t *>(tensor->device), context->device_input,
        request->input_scale,
        request->input_scales ? context->device_scales : nullptr,
        context->device_output, request->batch, request->rows, request->cols,
        input_stride, output_stride,
        static_cast<std::uint64_t>(tensor->block_bytes) *
            ((request->cols + 31u) / 32u));
    if (cudaGetLastError() != cudaSuccess ||
        cudaEventRecord(context->kernel_end, context->stream) != cudaSuccess) {
        set_cuda_error("Q4_0 kernel launch", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    const auto download_start = std::chrono::steady_clock::now();
    if (cudaMemcpyAsync(context->host_output, context->device_output,
                        output_values * sizeof(float), cudaMemcpyDeviceToHost,
                        context->stream) != cudaSuccess ||
        cudaStreamSynchronize(context->stream) != cudaSuccess) {
        set_cuda_error("Q4_0 result download", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    std::memcpy(request->output, context->host_output,
                output_values * sizeof(float));
    context->telemetry.gpu_sync_ms +=
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - download_start).count();
    float kernel_ms = 0.0f;
    if (cudaEventElapsedTime(&kernel_ms, context->kernel_start,
                             context->kernel_end) != cudaSuccess)
        kernel_ms = 0.0f;
    record_projection(context, kernel_ms,
                      std::chrono::duration<double, std::milli>(
                          transfer_end - transfer_start).count(),
                      "q4-0-18-warp-q8", telemetry);
    return QWN_CUDA_STATUS_OK;
}

/* ---------- GPU-Resident Pipeline Helpers ---------- */

int compute_tensor_layout(const QwnCudaTensorUpload &u, bool allow_fp16,
                          std::uint64_t &out_bytes, std::uint64_t &out_row_bytes) {
    if (!u.host_data || u.rows == 0 || u.cols == 0) return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    switch (u.dtype) {
        case QWN_CUDA_TENSOR_HYPERVSQ2_74:
            if (u.block_bytes != 74u) return QWN_CUDA_STATUS_INVALID_ARGUMENT;
            out_row_bytes = static_cast<std::uint64_t>((u.cols + 255u) / 256u) * 74u;
            break;
        case QWN_CUDA_TENSOR_Q8_0_34:
            if (u.block_bytes != 34u) return QWN_CUDA_STATUS_INVALID_ARGUMENT;
            out_row_bytes = static_cast<std::uint64_t>((u.cols + 31u) / 32u) * 34u;
            break;
        case QWN_CUDA_TENSOR_Q4_0_18:
            if (u.block_bytes != 18u) return QWN_CUDA_STATUS_INVALID_ARGUMENT;
            out_row_bytes = static_cast<std::uint64_t>((u.cols + 31u) / 32u) * 18u;
            break;
        case QWN_CUDA_TENSOR_F32_4:
            if (u.block_bytes != 4u) return QWN_CUDA_STATUS_INVALID_ARGUMENT;
            out_row_bytes = static_cast<std::uint64_t>(u.cols) * 4u;
            break;
        case QWN_CUDA_TENSOR_F16_2:
        case QWN_CUDA_TENSOR_BF16_2:
            if (!allow_fp16 || u.block_bytes != 2u) return QWN_CUDA_STATUS_UNSUPPORTED;
            out_row_bytes = static_cast<std::uint64_t>(u.cols) * 2u;
            break;
        default:
            return QWN_CUDA_STATUS_UNSUPPORTED;
    }
    out_bytes = static_cast<std::uint64_t>(u.rows) * out_row_bytes;
    return u.data_bytes < out_bytes ? QWN_CUDA_STATUS_INVALID_ARGUMENT : QWN_CUDA_STATUS_OK;
}

int upload_tensor_async(RuntimeContext *ctx, ResidentModelGpu *rm,
                        const QwnCudaTensorUpload &u, bool allow_fp16,
                        ResidentTensor &out_t) {
    std::uint64_t bytes = 0, row_bytes = 0;
    const int rc = compute_tensor_layout(u, allow_fp16, bytes, row_bytes);
    if (rc != QWN_CUDA_STATUS_OK) return rc;
    if (cudaMalloc(&out_t.device, static_cast<std::size_t>(bytes)) != cudaSuccess)
        return QWN_CUDA_STATUS_OUT_OF_MEMORY;
    if (cudaMemcpyAsync(out_t.device, u.host_data, static_cast<std::size_t>(bytes),
                        cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        cudaFree(out_t.device);
        out_t.device = nullptr;
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    out_t.bytes = bytes;
    out_t.rows = u.rows;
    out_t.cols = u.cols;
    out_t.dtype = u.dtype;
    out_t.block_bytes = u.block_bytes;
    out_t.row_bytes = row_bytes;
    rm->allocated_bytes += bytes;
    ctx->resident_bytes += bytes;
    ctx->telemetry.gpu_upload_count++;
    ctx->telemetry.gpu_upload_bytes += bytes;
    return QWN_CUDA_STATUS_OK;
}

int upload_f32_async(RuntimeContext *ctx, ResidentModelGpu *rm,
                     const float *host, std::uint32_t count, float *&out_dev) {
    if (!host || count == 0) return QWN_CUDA_STATUS_OK;
    const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(float);
    if (cudaMalloc(reinterpret_cast<void **>(&out_dev), bytes) != cudaSuccess)
        return QWN_CUDA_STATUS_OUT_OF_MEMORY;
    if (cudaMemcpyAsync(out_dev, host, bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        cudaFree(out_dev);
        out_dev = nullptr;
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    rm->allocated_bytes += bytes;
    ctx->resident_bytes += bytes;
    ctx->telemetry.gpu_upload_bytes += bytes;
    return QWN_CUDA_STATUS_OK;
}

void free_resident_model(RuntimeContext *ctx, ResidentModelGpu *rm) {
    if (!rm) return;
    if (rm->graph_greedy) cudaGraphExecDestroy(rm->graph_greedy);
    if (rm->graph_logits) cudaGraphExecDestroy(rm->graph_logits);
    if (rm->embed.device) cudaFree(rm->embed.device);
    if (!rm->lm_head_tied && rm->lm_head.device) cudaFree(rm->lm_head.device);
    if (rm->final_norm) cudaFree(rm->final_norm);
    if (rm->rope_cos) cudaFree(rm->rope_cos);
    if (rm->rope_sin) cudaFree(rm->rope_sin);
    for (ResidentLayerGpu &l : rm->layer_gpu) {
        cudaFree(l.input_norm); cudaFree(l.post_norm);
        cudaFree(l.q_norm); cudaFree(l.k_norm);
        cudaFree(l.q_bias); cudaFree(l.k_bias); cudaFree(l.v_bias); cudaFree(l.o_bias);
        cudaFree(l.q_proj.device); cudaFree(l.k_proj.device);
        cudaFree(l.v_proj.device); cudaFree(l.o_proj.device);
        cudaFree(l.gate_proj.device); cudaFree(l.up_proj.device); cudaFree(l.down_proj.device);
        cudaFree(l.moe_router.device);
        cudaFree(l.moe_gate_slab); cudaFree(l.moe_up_slab); cudaFree(l.moe_down_slab);
        cudaFree(l.kv_k_cache); cudaFree(l.kv_v_cache);
        cudaFree(l.ssm_a); cudaFree(l.ssm_dt); cudaFree(l.ssm_norm); cudaFree(l.ssm_conv);
        cudaFree(l.ssm_qkv.device); cudaFree(l.ssm_gate.device);
        cudaFree(l.ssm_alpha.device); cudaFree(l.ssm_beta.device); cudaFree(l.ssm_out.device);
        cudaFree(l.ssm_state); cudaFree(l.ssm_conv_state);
        cudaFree(l.ssm_state_cp); cudaFree(l.ssm_conv_cp);
        cudaFree(l.ssm_qkv_hist); cudaFree(l.ssm_alpha_hist); cudaFree(l.ssm_beta_hist);
    }
    cudaFree(rm->d_tokens); cudaFree(rm->d_pos);
    cudaFree(rm->d_x); cudaFree(rm->d_xb);
    cudaFree(rm->d_hidden); cudaFree(rm->d_q); cudaFree(rm->d_gate); cudaFree(rm->d_up);
    cudaFree(rm->d_k); cudaFree(rm->d_v); cudaFree(rm->d_ctx);
    cudaFree(rm->d_q8); cudaFree(rm->d_q8_scale); cudaFree(rm->d_q8_blk_scales);
    cudaFree(rm->d_moe_logits); cudaFree(rm->d_moe_ids); cudaFree(rm->d_moe_weights);
    cudaFree(rm->d_moe_hidden); cudaFree(rm->d_moe_q8); cudaFree(rm->d_moe_q8_blk_scales);
    cudaFree(rm->d_moe_exp_offsets); cudaFree(rm->d_moe_sorted_tok);
    cudaFree(rm->d_moe_sorted_slot); cudaFree(rm->d_moe_out_tmp);
    cudaFree(rm->d_logits);
    cudaFree(rm->d_verify_logits); cudaFree(rm->d_verify_stage_val);
    cudaFree(rm->d_verify_stage_idx); cudaFree(rm->d_verify_tokens_out);
    cudaFree(rm->d_stage_val); cudaFree(rm->d_stage_idx);
    cudaFree(rm->d_token_out); cudaFree(rm->d_conf_out);
    if (rm->h_verify_tokens_pin) cudaFreeHost(rm->h_verify_tokens_pin);
    if (rm->h_tokens_pin) cudaFreeHost(rm->h_tokens_pin);
    if (rm->h_pos_pin) cudaFreeHost(rm->h_pos_pin);
    if (rm->h_token_out_pin) cudaFreeHost(rm->h_token_out_pin);
    if (rm->h_conf_out_pin) cudaFreeHost(rm->h_conf_out_pin);
    if (ctx) {
        ctx->resident_bytes -= std::min(ctx->resident_bytes, rm->allocated_bytes);
        ctx->telemetry.gpu_resident_bytes = ctx->resident_bytes;
        ctx->telemetry.kv_cache_resident_bytes -=
            std::min(ctx->telemetry.kv_cache_resident_bytes, rm->kv_allocated_bytes);
    }
    delete rm;
}

static inline void ensure_q8_1_quantized_async(RuntimeContext *ctx, ResidentModelGpu *rm,
                                               const float *d_in, std::uint32_t batch,
                                               std::uint32_t in,
                                               const float **q8_src,
                                               std::uint32_t *q8_cols) {
    if (!q8_src || !q8_cols || *q8_src != d_in || *q8_cols != in) {
        const std::uint32_t nblocks = (in + 31u) >> 5;
        const std::uint32_t scale_stride = (rm->padded_k + 31u) >> 5;
        k_q8_1_quantize_blocks<<<dim3((nblocks + 3u) / 4u, batch, 1), 128, 0, ctx->stream>>>(
            d_in, rm->d_q8, rm->d_q8_blk_scales, batch, in, rm->padded_k, scale_stride);
        ctx->telemetry.gpu_kernel_launch_count++;
        if (q8_src && q8_cols) { *q8_src = d_in; *q8_cols = in; }
    }
}

void gpu_linear_async(RuntimeContext *ctx, ResidentModelGpu *rm,
                      const ResidentTensor &w, const float *d_in,
                      std::uint32_t batch, float *d_out,
                      const float **q8_src = nullptr,
                      std::uint32_t *q8_cols = nullptr) {
    const std::uint32_t in = w.cols;
    const std::uint32_t out = w.rows;
    if (w.dtype == QWN_CUDA_TENSOR_Q8_0_34) {
        if (rm->use_dp4a_q8) {
            ensure_q8_1_quantized_async(ctx, rm, d_in, batch, in, q8_src, q8_cols);
            if (batch == 1u) {
                const dim3 grid((out + 3u) / 4u, 1, 1);
                q8_0_gemv_q8_1_dp4a<<<grid, 128, 0, ctx->stream>>>(
                    static_cast<const std::uint8_t *>(w.device),
                    rm->d_q8, rm->d_q8_blk_scales, d_out, out, in, w.row_bytes);
            } else {
                const std::uint32_t scale_stride = (rm->padded_k + 31u) >> 5;
                const dim3 grid((out + 3u) / 4u, (batch + 7u) / 8u, 1);
                q8_0_gemm_q8_1_dp4a_tiled<<<grid, 128, 0, ctx->stream>>>(
                    static_cast<const std::uint8_t *>(w.device),
                    rm->d_q8, rm->d_q8_blk_scales, d_out,
                    batch, out, in, rm->padded_k, scale_stride, out, w.row_bytes);
            }
        } else {
            if (rm->use_wmma_prefill && (in & 31u) == 0u && batch >= 5u) {
                if (batch >= 33u && (in & 63u) == 0u) {
                    const dim3 grid((out + 63u) / 64u, (batch + 63u) / 64u, 1);
                    q8_0_gemm_wmma_bk64_64x64<<<grid, 256, 0, ctx->stream>>>(
                        static_cast<const std::uint8_t *>(w.device), d_in, d_out,
                        batch, out, in, in, out, w.row_bytes);
                } else if (batch >= 33u) {
                    const dim3 grid((out + 31u) / 32u, (batch + 63u) / 64u, 1);
                    q8_0_gemm_wmma_f32<64, 32, 256><<<grid, 256, 0, ctx->stream>>>(
                        static_cast<const std::uint8_t *>(w.device), d_in, d_out,
                        batch, out, in, in, out, w.row_bytes);
                } else if (batch >= 17u) {
                    const dim3 grid((out + 31u) / 32u, (batch + 31u) / 32u, 1);
                    q8_0_gemm_wmma_f32<32, 32, 128><<<grid, 128, 0, ctx->stream>>>(
                        static_cast<const std::uint8_t *>(w.device), d_in, d_out,
                        batch, out, in, in, out, w.row_bytes);
                } else {
                    const dim3 grid((out + 63u) / 64u, (batch + 15u) / 16u, 1);
                    q8_0_gemm_wmma_f32<16, 64, 128><<<grid, 128, 0, ctx->stream>>>(
                        static_cast<const std::uint8_t *>(w.device), d_in, d_out,
                        batch, out, in, in, out, w.row_bytes);
                }
            } else if (batch > 1u) {
                const dim3 grid((out + 3u) / 4u, (batch + 7u) / 8u, 1);
                q8_0_gemm_f32_tiled<<<grid, 128, 0, ctx->stream>>>(
                    static_cast<const std::uint8_t *>(w.device), d_in, d_out,
                    batch, out, in, in, out, w.row_bytes);
            } else {
                const dim3 grid((out + 3u) / 4u, 1, 1);
                q8_0_gemv_f32<<<grid, 128, 0, ctx->stream>>>(
                    static_cast<const std::uint8_t *>(w.device), d_in, d_out,
                    1u, out, in, in, out, w.row_bytes);
            }
        }
        ctx->telemetry.gpu_kernel_launch_count++;
    } else if (w.dtype == QWN_CUDA_TENSOR_HYPERVSQ2_74) {
        if (!q8_src || !q8_cols || *q8_src != d_in || *q8_cols != in) {
            k_q8_quantize_rows<<<batch, 256, 0, ctx->stream>>>(
                d_in, rm->d_q8, rm->d_q8_scale, batch, in, rm->padded_k);
            ctx->telemetry.gpu_kernel_launch_count++;
            if (q8_src && q8_cols) { *q8_src = d_in; *q8_cols = in; }
        }
        if (batch > 1u) {
            const dim3 grid((out + 3u) / 4u, (batch + 15u) / 16u, 1);
            hypervsq2_gemm_q8_tiled<<<grid, 128, 0, ctx->stream>>>(
                static_cast<const std::uint8_t *>(w.device), rm->d_q8,
                0.0f, rm->d_q8_scale, d_out, batch, out, in, rm->padded_k, out, w.row_bytes);
        } else {
            const dim3 grid((out + 3u) / 4u, 1, 1);
            hypervsq2_gemv_q8<<<grid, 128, 0, ctx->stream>>>(
                static_cast<const std::uint8_t *>(w.device), rm->d_q8,
                0.0f, rm->d_q8_scale, d_out, 1u, out, in, rm->padded_k, out, w.row_bytes);
        }
        ctx->telemetry.gpu_kernel_launch_count++;
    } else if (w.dtype == QWN_CUDA_TENSOR_Q4_0_18) {
        if (!q8_src || !q8_cols || *q8_src != d_in || *q8_cols != in) {
            k_q8_quantize_rows<<<batch, 256, 0, ctx->stream>>>(
                d_in, rm->d_q8, rm->d_q8_scale, batch, in, rm->padded_k);
            ctx->telemetry.gpu_kernel_launch_count++;
            if (q8_src && q8_cols) { *q8_src = d_in; *q8_cols = in; }
        }
        if (batch > 1u) {
            const dim3 grid((out + 3u) / 4u, (batch + 7u) / 8u, 1);
            q4_0_gemm_q8_tiled<<<grid, 128, 0, ctx->stream>>>(
                static_cast<const std::uint8_t *>(w.device), rm->d_q8,
                rm->d_q8_scale, d_out, batch, out, in, rm->padded_k, out, w.row_bytes);
        } else {
            const dim3 grid((out + 3u) / 4u, 1, 1);
            q4_0_gemv_q8<<<grid, 128, 0, ctx->stream>>>(
                static_cast<const std::uint8_t *>(w.device), rm->d_q8,
                0.0f, rm->d_q8_scale, d_out, 1u, out, in, rm->padded_k, out, w.row_bytes);
        }
        ctx->telemetry.gpu_kernel_launch_count++;
    } else if (w.dtype == QWN_CUDA_TENSOR_F32_4) {
        const dim3 grid((out + 3u) / 4u, batch, 1);
        f32_gemv_f32<<<grid, 128, 0, ctx->stream>>>(
            static_cast<const float *>(w.device), d_in, d_out, batch, out, in, in, out);
        ctx->telemetry.gpu_kernel_launch_count++;
    }
    ctx->telemetry.gpu_matmul_count++;
    ctx->telemetry.gpu_projection_count++;
}

int resident_run_layers_async(RuntimeContext *ctx, ResidentModelGpu *rm,
                              std::uint32_t batch, std::uint32_t start_pos,
                              const std::uint32_t *d_pos,
                              std::uint32_t start_layer, std::uint32_t end_layer,
                              bool record_ssm_history = false) {
    const std::uint32_t D = rm->hidden;
    const std::uint32_t H = rm->heads;
    const std::uint32_t HK = rm->kv_heads;
    const std::uint32_t stop = end_layer < rm->layers ? end_layer : rm->layers;
    bool norm_fused_in = false;

    for (std::uint32_t l = start_layer; l < stop; l++) {
        const ResidentLayerGpu &lt = rm->layer_gpu[l];
        const float *q8_src = nullptr;
        std::uint32_t q8_cols = 0u;
        if (!norm_fused_in) {
            k_rmsnorm<<<batch, 256, 0, ctx->stream>>>(
                rm->d_x, lt.input_norm, rm->d_xb, batch, D, rm->rms_eps);
            ctx->telemetry.gpu_kernel_launch_count++;
        }
        norm_fused_in = false;

        if (lt.is_ssm) {
            const std::uint32_t inner = rm->ssm_inner;
            const std::uint32_t sd = rm->ssm_state;
            const std::uint32_t groups = rm->ssm_groups;
            const std::uint32_t ck = rm->ssm_conv_kernel;
            const std::uint32_t vdim = groups * sd;
            const std::uint32_t qk = (inner - vdim) / 2u;
            const std::uint32_t q_heads = qk / sd;

            if (batch == 1u && !rm->use_dp4a_q8 &&
                lt.ssm_qkv.dtype == QWN_CUDA_TENSOR_Q8_0_34 &&
                lt.ssm_gate.dtype == QWN_CUDA_TENSOR_Q8_0_34 &&
                lt.ssm_alpha.dtype == QWN_CUDA_TENSOR_Q8_0_34 &&
                lt.ssm_beta.dtype == QWN_CUDA_TENSOR_Q8_0_34) {
                const std::uint32_t total_rows =
                    lt.ssm_qkv.rows + lt.ssm_gate.rows + lt.ssm_alpha.rows + lt.ssm_beta.rows;
                q8_0_gemv4_f32<<<(total_rows + 3u) / 4u, 128, 0, ctx->stream>>>(
                    static_cast<const std::uint8_t *>(lt.ssm_qkv.device), rm->d_xb ? rm->d_hidden : nullptr,
                    lt.ssm_qkv.rows, lt.ssm_qkv.row_bytes,
                    static_cast<const std::uint8_t *>(lt.ssm_gate.device), rm->d_gate,
                    lt.ssm_gate.rows, lt.ssm_gate.row_bytes,
                    static_cast<const std::uint8_t *>(lt.ssm_alpha.device), rm->d_k,
                    lt.ssm_alpha.rows, lt.ssm_alpha.row_bytes,
                    static_cast<const std::uint8_t *>(lt.ssm_beta.device), rm->d_v,
                    lt.ssm_beta.rows, lt.ssm_beta.row_bytes,
                    rm->d_xb, D);
                ctx->telemetry.gpu_kernel_launch_count++;
                ctx->telemetry.gpu_matmul_count += 4u;
                ctx->telemetry.gpu_projection_count += 4u;
            } else {
                gpu_linear_async(ctx, rm, lt.ssm_qkv, rm->d_xb, batch, rm->d_hidden, &q8_src, &q8_cols);
                gpu_linear_async(ctx, rm, lt.ssm_gate, rm->d_xb, batch, rm->d_gate, &q8_src, &q8_cols);
                gpu_linear_async(ctx, rm, lt.ssm_alpha, rm->d_xb, batch, rm->d_k, &q8_src, &q8_cols);
                gpu_linear_async(ctx, rm, lt.ssm_beta, rm->d_xb, batch, rm->d_v, &q8_src, &q8_cols);
            }

            if (record_ssm_history && batch <= QWN_CUDA_SPEC_MAX_BATCH &&
                lt.ssm_qkv_hist && lt.ssm_alpha_hist && lt.ssm_beta_hist) {
                cudaMemcpyAsync(lt.ssm_qkv_hist, rm->d_hidden,
                                static_cast<std::size_t>(batch) * inner * sizeof(float),
                                cudaMemcpyDeviceToDevice, ctx->stream);
                cudaMemcpyAsync(lt.ssm_alpha_hist, rm->d_k,
                                static_cast<std::size_t>(batch) * groups * sizeof(float),
                                cudaMemcpyDeviceToDevice, ctx->stream);
                cudaMemcpyAsync(lt.ssm_beta_hist, rm->d_v,
                                static_cast<std::size_t>(batch) * groups * sizeof(float),
                                cudaMemcpyDeviceToDevice, ctx->stream);
            }

            k_gdn_conv_silu_batch<<<(inner + 255u) / 256u, 256, 0, ctx->stream>>>(
                rm->d_hidden, lt.ssm_conv_state, lt.ssm_conv, batch, inner, ck);
            k_gdn_l2norm_batch<<<dim3(q_heads * 2u, batch), 128, 0, ctx->stream>>>(
                rm->d_hidden, batch, inner, qk, q_heads, sd);
            if (sd == 128u) {
                k_gdn_recurrent_batch_sd128<<<dim3(groups, 32u), 128, 0, ctx->stream>>>(
                    rm->d_hidden, lt.ssm_state, rm->d_k, rm->d_v,
                    lt.ssm_a, lt.ssm_dt, rm->d_ctx,
                    batch, inner, qk, groups, q_heads);
            } else {
                k_gdn_recurrent_batch<<<dim3(groups, sd), 128, 0, ctx->stream>>>(
                    rm->d_hidden, lt.ssm_state, rm->d_k, rm->d_v,
                    lt.ssm_a, lt.ssm_dt, rm->d_ctx,
                    batch, inner, qk, groups, q_heads, sd);
            }
            k_gdn_norm_gate_batch<<<dim3(groups, batch), 128, 0, ctx->stream>>>(
                rm->d_ctx, rm->d_gate, lt.ssm_norm, batch, groups, sd, rm->rms_eps);
            q8_src = nullptr;
            gpu_linear_async(ctx, rm, lt.ssm_out, rm->d_ctx, batch, rm->d_xb, &q8_src, &q8_cols);
            k_vec_add_bias_rmsnorm<<<batch, 256, 0, ctx->stream>>>(
                rm->d_x, rm->d_xb, lt.o_bias, lt.post_norm, batch, D, rm->rms_eps);
            ctx->telemetry.gpu_kernel_launch_count += 5u;
        } else {
            const std::uint32_t Q = lt.q_out;
            const std::uint32_t KV = lt.k_out;
            const std::uint32_t hd = (Q && H) ? (Q / H) : rm->head_dim;
            const std::uint32_t has_gate = (lt.q_gate_out == Q) ? 1u : 0u;

            if (batch == 1u && !rm->use_dp4a_q8 &&
                lt.q_proj.dtype == QWN_CUDA_TENSOR_Q8_0_34 &&
                lt.k_proj.dtype == QWN_CUDA_TENSOR_Q8_0_34 &&
                lt.v_proj.dtype == QWN_CUDA_TENSOR_Q8_0_34) {
                const std::uint32_t total_rows =
                    lt.q_proj.rows + lt.k_proj.rows + lt.v_proj.rows;
                q8_0_gemv3_f32<<<(total_rows + 3u) / 4u, 128, 0, ctx->stream>>>(
                    static_cast<const std::uint8_t *>(lt.q_proj.device), rm->d_hidden,
                    lt.q_proj.rows, lt.q_proj.row_bytes,
                    static_cast<const std::uint8_t *>(lt.k_proj.device), rm->d_k,
                    lt.k_proj.rows, lt.k_proj.row_bytes,
                    static_cast<const std::uint8_t *>(lt.v_proj.device), rm->d_v,
                    lt.v_proj.rows, lt.v_proj.row_bytes,
                    rm->d_xb, D);
                ctx->telemetry.gpu_kernel_launch_count++;
                ctx->telemetry.gpu_matmul_count += 3u;
                ctx->telemetry.gpu_projection_count += 3u;
            } else {
                gpu_linear_async(ctx, rm, lt.q_proj, rm->d_xb, batch, rm->d_hidden, &q8_src, &q8_cols);
                gpu_linear_async(ctx, rm, lt.k_proj, rm->d_xb, batch, rm->d_k, &q8_src, &q8_cols);
                gpu_linear_async(ctx, rm, lt.v_proj, rm->d_xb, batch, rm->d_v, &q8_src, &q8_cols);
            }

            k_add_bias_split_qgate<<<dim3((Q + 255u) / 256u, batch), 256, 0, ctx->stream>>>(
                rm->d_hidden, lt.q_bias, rm->d_q, rm->d_gate, batch, H, hd,
                lt.q_proj_out, has_gate);
            if (lt.k_bias) {
                k_add_bias<<<dim3((KV + 255u) / 256u, batch), 256, 0, ctx->stream>>>(
                    rm->d_k, lt.k_bias, batch, KV);
            }
            if (lt.v_bias) {
                k_add_bias<<<dim3((KV + 255u) / 256u, batch), 256, 0, ctx->stream>>>(
                    rm->d_v, lt.v_bias, batch, KV);
            }
            if (lt.q_norm) {
                k_head_rmsnorm<<<dim3(H, batch), 128, 0, ctx->stream>>>(
                    rm->d_q, lt.q_norm, batch, H, hd, rm->rms_eps);
            }
            if (lt.k_norm) {
                k_head_rmsnorm<<<dim3(HK, batch), 128, 0, ctx->stream>>>(
                    rm->d_k, lt.k_norm, batch, HK, hd, rm->rms_eps);
            }
            const std::uint32_t rope_threads = qwn_min_u32(128u, lt.rope_dim >> 1);
            if (rope_threads > 0u) {
                k_rope_qk_batch<<<dim3(H + HK, batch), rope_threads, 0, ctx->stream>>>(
                    rm->d_q, rm->d_k, rm->rope_cos, rm->rope_sin, start_pos, d_pos,
                    batch, H, HK, hd, lt.rope_dim, rm->rope_half, rm->max_ctx, rm->rope_theta);
            }
            k_kv_append_fp16<<<dim3((KV + 255u) / 256u, batch), 256, 0, ctx->stream>>>(
                rm->d_k, rm->d_v, lt.kv_k_cache, lt.kv_v_cache, start_pos, d_pos, batch, KV);
            k_attention_fp16_online<<<dim3(H, batch), 256, 0, ctx->stream>>>(
                rm->d_q, lt.kv_k_cache, lt.kv_v_cache, rm->d_gate, rm->d_ctx,
                start_pos, d_pos, batch, H, HK, hd, rsqrtf(static_cast<float>(hd)), has_gate);
            q8_src = nullptr;
            gpu_linear_async(ctx, rm, lt.o_proj, rm->d_ctx, batch, rm->d_xb, &q8_src, &q8_cols);
            k_vec_add_bias_rmsnorm<<<batch, 256, 0, ctx->stream>>>(
                rm->d_x, rm->d_xb, lt.o_bias, lt.post_norm, batch, D, rm->rms_eps);
            ctx->telemetry.kv_cache_kernel_count += 2u * batch;
            ctx->telemetry.gpu_kernel_launch_count += 5u;
        }

        q8_src = nullptr;
        q8_cols = 0u;

        if (lt.is_moe && lt.moe_expert_count > 0u) {
            const std::uint32_t K_topk = lt.moe_topk;
            const std::uint32_t MI = lt.moe_intermediate;
            const std::uint32_t scale_stride = (rm->padded_k + 31u) >> 5;
            gpu_linear_async(ctx, rm, lt.moe_router, rm->d_xb, batch, rm->d_moe_logits, &q8_src, &q8_cols);
            k_moe_topk_softmax<<<batch, 1, 0, ctx->stream>>>(
                rm->d_moe_logits, batch, lt.moe_expert_count, K_topk,
                lt.moe_norm_topk, rm->d_moe_ids, rm->d_moe_weights);
            ctx->telemetry.gpu_kernel_launch_count++;

            if (rm->use_dp4a_q8 && lt.moe_dtype == QWN_CUDA_TENSOR_Q8_0_34) {
                ensure_q8_1_quantized_async(ctx, rm, rm->d_xb, batch, D, &q8_src, &q8_cols);
                k_moe_gate_up_swiglu_q8_0_q8_1_dp4a<<<dim3((MI + 3u) / 4u, K_topk, batch), 128, 0, ctx->stream>>>(
                    static_cast<const std::uint8_t *>(lt.moe_gate_slab),
                    static_cast<const std::uint8_t *>(lt.moe_up_slab),
                    lt.moe_gu_expert_bytes, lt.moe_gu_row_bytes,
                    rm->d_q8, rm->d_q8_blk_scales, rm->d_moe_ids, rm->d_moe_hidden,
                    batch, K_topk, MI, D, rm->padded_k, scale_stride);
                const std::uint32_t mi_blocks = (MI + 31u) >> 5;
                k_q8_1_quantize_blocks<<<dim3((mi_blocks + 3u) / 4u, batch * K_topk, 1), 128, 0, ctx->stream>>>(
                    rm->d_moe_hidden, rm->d_moe_q8, rm->d_moe_q8_blk_scales,
                    batch * K_topk, MI, rm->padded_k, scale_stride);
                k_moe_down_combine_q8_0_q8_1_dp4a<<<dim3((D + 3u) / 4u, batch, 1), 128, 0, ctx->stream>>>(
                    static_cast<const std::uint8_t *>(lt.moe_down_slab),
                    lt.moe_down_expert_bytes, lt.moe_down_row_bytes,
                    rm->d_moe_q8, rm->d_moe_q8_blk_scales,
                    rm->d_moe_ids, rm->d_moe_weights, rm->d_x,
                    batch, K_topk, D, MI, rm->padded_k, scale_stride);
                ctx->telemetry.gpu_kernel_launch_count += 3u;
            } else if (batch >= 4u && lt.moe_expert_count <= 256u &&
                       lt.moe_dtype == QWN_CUDA_TENSOR_Q8_0_34 &&
                       lt.moe_down_dtype == QWN_CUDA_TENSOR_Q8_0_34 &&
                       rm->d_moe_exp_offsets && rm->d_moe_out_tmp) {
                k_moe_build_expert_groups<<<1, 256, 0, ctx->stream>>>(
                    rm->d_moe_ids, batch, K_topk, lt.moe_expert_count,
                    rm->d_moe_exp_offsets, rm->d_moe_sorted_tok, rm->d_moe_sorted_slot);
                k_moe_gate_up_swiglu_grouped_f32<<<dim3((MI + 3u) / 4u, lt.moe_expert_count, 1), 128, 0, ctx->stream>>>(
                    static_cast<const std::uint8_t *>(lt.moe_gate_slab),
                    static_cast<const std::uint8_t *>(lt.moe_up_slab),
                    lt.moe_gu_expert_bytes, lt.moe_gu_row_bytes,
                    rm->d_xb, rm->d_moe_exp_offsets, rm->d_moe_sorted_tok, rm->d_moe_sorted_slot,
                    rm->d_moe_hidden, MI, D);
                k_moe_down_grouped_f32<<<dim3((D + 3u) / 4u, lt.moe_expert_count, 1), 128, 0, ctx->stream>>>(
                    static_cast<const std::uint8_t *>(lt.moe_down_slab),
                    lt.moe_down_expert_bytes, lt.moe_down_row_bytes,
                    rm->d_moe_hidden, rm->d_moe_weights,
                    rm->d_moe_exp_offsets, rm->d_moe_sorted_slot, rm->d_moe_out_tmp,
                    D, MI);
                k_moe_reduce_slots<<<dim3((D + 255u) / 256u, batch, 1), 256, 0, ctx->stream>>>(
                    rm->d_moe_out_tmp, rm->d_moe_ids, rm->d_x, batch, K_topk, D);
                ctx->telemetry.gpu_kernel_launch_count += 4u;
            } else {
                k_moe_gate_up_swiglu_q8_0_f32<<<dim3((MI + 3u) / 4u, K_topk, batch), 128, 0, ctx->stream>>>(
                    static_cast<const std::uint8_t *>(lt.moe_gate_slab),
                    static_cast<const std::uint8_t *>(lt.moe_up_slab),
                    lt.moe_gu_expert_bytes, lt.moe_gu_row_bytes,
                    rm->d_xb, rm->d_moe_ids, rm->d_moe_hidden,
                    batch, K_topk, MI, D);
                k_moe_down_combine_q8_0_f32<<<dim3((D + 3u) / 4u, batch, 1), 128, 0, ctx->stream>>>(
                    static_cast<const std::uint8_t *>(lt.moe_down_slab),
                    lt.moe_down_expert_bytes, lt.moe_down_row_bytes,
                    rm->d_moe_hidden, rm->d_moe_ids, rm->d_moe_weights, rm->d_x,
                    batch, K_topk, D, MI);
                ctx->telemetry.gpu_kernel_launch_count += 2u;
            }
            ctx->telemetry.gpu_matmul_count += 3u * K_topk;
            ctx->telemetry.gpu_projection_count += 3u * K_topk;
        }
        if (lt.has_shared_ffn) {
            const std::uint32_t I = lt.ffn_out;
            if (batch == 1u &&
                lt.gate_proj.dtype == QWN_CUDA_TENSOR_Q8_0_34 &&
                lt.up_proj.dtype == QWN_CUDA_TENSOR_Q8_0_34 &&
                lt.gate_proj.rows == lt.up_proj.rows &&
                lt.gate_proj.cols == lt.up_proj.cols) {
                if (rm->use_dp4a_q8) {
                    ensure_q8_1_quantized_async(ctx, rm, rm->d_xb, 1u, D, &q8_src, &q8_cols);
                    q8_0_gate_up_swiglu_q8_1_dp4a<<<dim3((I + 3u) / 4u, 1, 1), 128, 0, ctx->stream>>>(
                        static_cast<const std::uint8_t *>(lt.gate_proj.device),
                        static_cast<const std::uint8_t *>(lt.up_proj.device),
                        rm->d_q8, rm->d_q8_blk_scales, rm->d_hidden,
                        I, D, lt.gate_proj.row_bytes, lt.up_proj.row_bytes);
                } else {
                    q8_0_gate_up_swiglu_f32<<<dim3((I + 3u) / 4u, 1, 1), 128, 0, ctx->stream>>>(
                        static_cast<const std::uint8_t *>(lt.gate_proj.device),
                        static_cast<const std::uint8_t *>(lt.up_proj.device),
                        rm->d_xb, rm->d_hidden,
                        I, D, lt.gate_proj.row_bytes, lt.up_proj.row_bytes);
                }
                ctx->telemetry.gpu_kernel_launch_count++;
                ctx->telemetry.gpu_matmul_count += 2u;
                ctx->telemetry.gpu_projection_count += 2u;
            } else {
                gpu_linear_async(ctx, rm, lt.gate_proj, rm->d_xb, batch, rm->d_gate, &q8_src, &q8_cols);
                gpu_linear_async(ctx, rm, lt.up_proj, rm->d_xb, batch, rm->d_up, &q8_src, &q8_cols);
                const std::uint32_t ffn_elems = batch * I;
                k_swiglu<<<(ffn_elems + 255u) / 256u, 256, 0, ctx->stream>>>(
                    rm->d_gate, rm->d_up, rm->d_hidden, ffn_elems);
                ctx->telemetry.gpu_kernel_launch_count++;
            }
            q8_src = nullptr;
            q8_cols = 0u;
            gpu_linear_async(ctx, rm, lt.down_proj, rm->d_hidden, batch, rm->d_xb, &q8_src, &q8_cols);
            if (!lt.is_moe && (l + 1u < stop)) {
                k_vec_add_bias_rmsnorm<<<batch, 256, 0, ctx->stream>>>(
                    rm->d_x, rm->d_xb, nullptr, rm->layer_gpu[l + 1u].input_norm, batch, D, rm->rms_eps);
                norm_fused_in = true;
            } else {
                k_vec_add_bias<<<dim3((D + 255u) / 256u, batch), 256, 0, ctx->stream>>>(
                    rm->d_x, rm->d_xb, nullptr, batch, D);
            }
            ctx->telemetry.gpu_kernel_launch_count++;
        }
    }
    return QWN_CUDA_STATUS_OK;
}

void sync_resident_telemetry(RuntimeContext *ctx, ResidentModelGpu *rm,
                             QwnCudaTelemetry *telemetry) {
    ctx->telemetry.device_id = ctx->device;
    ctx->telemetry.gpu_resident_bytes = ctx->resident_bytes;
    ctx->telemetry.kv_cache_resident_bytes = rm->kv_allocated_bytes;
    std::snprintf(ctx->telemetry.kernel_type, sizeof(ctx->telemetry.kernel_type),
                  "%s", rm->primary_kernel_name);
    std::snprintf(ctx->telemetry.kv_cache_kernel_type,
                  sizeof(ctx->telemetry.kv_cache_kernel_type), "fp16-cuda-resident");
    if (telemetry) *telemetry = ctx->telemetry;
}

} // namespace

/* ---------- Public ABI v1 Functions ---------- */

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_query(QwnCudaAbiInfo *info) {
    if (!info || !header_ok(info->header, sizeof(*info))) {
        set_error("invalid ABI query structure");
        return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    }
    std::memset(info, 0, sizeof(*info));
    qwn_cuda_abi_header_init(&info->header, static_cast<std::uint32_t>(sizeof(*info)));
    info->capability_bits = QWN_CUDA_CAP_HYPERVSQ2_GEMV |
                            QWN_CUDA_CAP_HYPERVSQ2_GEMM |
                            QWN_CUDA_CAP_RESIDENT_WEIGHTS |
                            QWN_CUDA_CAP_TELEMETRY |
                            QWN_CUDA_CAP_DEVICE_ENUMERATION |
                            QWN_CUDA_CAP_Q8_KV |
                            QWN_CUDA_CAP_Q8_0_GEMV |
                            QWN_CUDA_CAP_Q4_0_GEMV |
                            QWN_CUDA_CAP_F32_GEMV |
                            QWN_CUDA_CAP_RESIDENT_FORWARD |
                            QWN_CUDA_CAP_CUDA_GRAPH |
                            QWN_CUDA_CAP_RESIDENT_MOE;
    info->max_devices = 16;
    info->max_resident_tensors = QWN_CUDA_MAX_RESIDENT_TENSORS;
    info->hypervsq2_block_bytes = QWN_CUDA_HYPERVSQ2_BLOCK_BYTES;
    info->hypervsq2_block_elements = QWN_CUDA_HYPERVSQ2_BLOCK_ELEMENTS;
    std::snprintf(info->abi_name, sizeof(info->abi_name), "%s", QWN_CUDA_ABI_NAME);
    return QWN_CUDA_STATUS_OK;
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_get_capabilities(QwnCudaAbiInfo *info) {
    return qwn_cuda_abi_query(info);
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_enumerate_devices(
    QwnCudaDeviceInfo *devices, std::uint32_t capacity, std::uint32_t *count) {
    if (!count) return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    int device_count = 0;
    cudaError_t error = cudaGetDeviceCount(&device_count);
    if (error != cudaSuccess) {
        set_cuda_error("cudaGetDeviceCount", error);
        *count = 0;
        return QWN_CUDA_STATUS_UNAVAILABLE;
    }
    *count = static_cast<std::uint32_t>(device_count);
    if (!devices || capacity == 0) return QWN_CUDA_STATUS_OK;
    const std::uint32_t limit = std::min<std::uint32_t>(capacity, *count);
    int driver_version = 0;
    cudaDriverGetVersion(&driver_version);
    for (std::uint32_t i = 0; i < limit; i++) {
        std::memset(&devices[i], 0, sizeof(devices[i]));
        qwn_cuda_abi_header_init(&devices[i].header, static_cast<std::uint32_t>(sizeof(devices[i])));
        cudaDeviceProp properties{};
        if (cudaGetDeviceProperties(&properties, static_cast<int>(i)) != cudaSuccess)
            continue;
        devices[i].device_id = static_cast<int32_t>(i);
        devices[i].compute_major = properties.major;
        devices[i].compute_minor = properties.minor;
        devices[i].total_vram_bytes = properties.totalGlobalMem;
        std::size_t free_bytes = 0, total_bytes = 0;
        if (cudaSetDevice(static_cast<int>(i)) == cudaSuccess &&
            cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess)
            devices[i].free_vram_bytes = free_bytes;
        std::snprintf(devices[i].name, sizeof(devices[i].name), "%s", properties.name);
        std::snprintf(devices[i].driver, sizeof(devices[i].driver), "%d", driver_version);
    }
    return QWN_CUDA_STATUS_OK;
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_context_create(
    const QwnCudaContextOptions *options, QwnCudaContextHandle *handle) {
    if (!options || !handle || !header_ok(options->header, sizeof(*options)) ||
        !header_ok(handle->header, sizeof(*handle)) || options->device_id < 0) {
        set_error("invalid CUDA context options");
        return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    auto *context = new (std::nothrow) RuntimeContext();
    if (!context) return QWN_CUDA_STATUS_OUT_OF_MEMORY;
    context->device = options->device_id;
    context->budget_bytes = options->memory_budget_bytes;
    if (cudaSetDevice(context->device) != cudaSuccess ||
        cudaStreamCreateWithFlags(&context->stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreate(&context->kernel_start) != cudaSuccess ||
        cudaEventCreate(&context->kernel_end) != cudaSuccess) {
        if (context->kernel_start) cudaEventDestroy(context->kernel_start);
        if (context->kernel_end) cudaEventDestroy(context->kernel_end);
        if (context->stream) cudaStreamDestroy(context->stream);
        delete context;
        set_cuda_error("CUDA context creation", cudaGetLastError());
        return QWN_CUDA_STATUS_UNAVAILABLE;
    }
    init_telemetry(&context->telemetry, context->device);
    std::memset(handle, 0, sizeof(*handle));
    qwn_cuda_abi_header_init(&handle->header, static_cast<std::uint32_t>(sizeof(*handle)));
    handle->opaque = context;
    return QWN_CUDA_STATUS_OK;
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_context_destroy(QwnCudaContextHandle *handle) {
    RuntimeContext *context = context_from(handle);
    if (!context) return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(g_mutex);
    cudaSetDevice(context->device);
    for (ResidentModelGpu *rm : context->models)
        free_resident_model(nullptr, rm);
    context->models.clear();
    for (ResidentTensor *tensor : context->tensors) {
        if (tensor && tensor->device) cudaFree(tensor->device);
        delete tensor;
    }
    context->tensors.clear();
    for (ResidentKvCache *cache : context->kv_caches) {
        if (cache) {
            if (cache->key) cudaFree(cache->key);
            if (cache->value) cudaFree(cache->value);
            if (cache->key_scales) cudaFree(cache->key_scales);
            if (cache->value_scales) cudaFree(cache->value_scales);
            delete cache;
        }
    }
    context->kv_caches.clear();
    if (context->device_input) cudaFree(context->device_input);
    if (context->device_output) cudaFree(context->device_output);
    if (context->device_scales) cudaFree(context->device_scales);
    if (context->device_kv_key) cudaFree(context->device_kv_key);
    if (context->device_kv_value) cudaFree(context->device_kv_value);
    if (context->device_kv_query) cudaFree(context->device_kv_query);
    if (context->device_kv_output) cudaFree(context->device_kv_output);
    if (context->host_input) cudaFreeHost(context->host_input);
    if (context->host_output) cudaFreeHost(context->host_output);
    if (context->kernel_start) cudaEventDestroy(context->kernel_start);
    if (context->kernel_end) cudaEventDestroy(context->kernel_end);
    if (context->stream) cudaStreamDestroy(context->stream);
    delete context;
    handle->opaque = nullptr;
    return QWN_CUDA_STATUS_OK;
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_upload_tensor(
    QwnCudaContextHandle *handle, const QwnCudaTensorUpload *upload,
    QwnCudaTensorHandle *handle_out) {
    RuntimeContext *context = context_from(handle);
    if (!context || !upload || !handle_out || !header_ok(upload->header, sizeof(*upload)) ||
        !header_ok(handle_out->header, sizeof(*handle_out)) || !upload->host_data ||
        upload->rows == 0 || upload->cols == 0) {
        set_error("invalid quantized tensor upload request");
        return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    }
    std::uint64_t required = 0, row_bytes = 0;
    const int layout_rc = compute_tensor_layout(*upload, false, required, row_bytes);
    if (layout_rc != QWN_CUDA_STATUS_OK) {
        set_error("unsupported or invalid quantized tensor upload layout");
        return layout_rc;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    cudaSetDevice(context->device);
    std::size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess ||
        (context->budget_bytes && context->resident_bytes + required > context->budget_bytes) ||
        required > free_bytes) {
        set_error("quantized tensor does not fit the configured CUDA memory budget");
        return QWN_CUDA_STATUS_OUT_OF_MEMORY;
    }
    auto *tensor = new (std::nothrow) ResidentTensor();
    if (!tensor) return QWN_CUDA_STATUS_OUT_OF_MEMORY;
    tensor->bytes = required;
    tensor->rows = upload->rows;
    tensor->cols = upload->cols;
    tensor->dtype = upload->dtype;
    tensor->block_bytes = upload->block_bytes;
    tensor->row_bytes = row_bytes;
    if (cudaMalloc(&tensor->device, static_cast<std::size_t>(required)) != cudaSuccess) {
        delete tensor;
        set_cuda_error("quantized tensor allocation", cudaGetLastError());
        return QWN_CUDA_STATUS_OUT_OF_MEMORY;
    }
    if (cudaMemcpyAsync(tensor->device, upload->host_data,
                        static_cast<std::size_t>(required),
                        cudaMemcpyHostToDevice, context->stream) != cudaSuccess ||
        cudaStreamSynchronize(context->stream) != cudaSuccess) {
        if (tensor->device) cudaFree(tensor->device);
        delete tensor;
        set_cuda_error("quantized tensor upload", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    context->tensors.push_back(tensor);
    context->resident_bytes += required;
    context->telemetry.gpu_upload_count++;
    context->telemetry.gpu_upload_bytes += required;
    context->telemetry.gpu_resident_bytes = context->resident_bytes;
    std::memset(handle_out, 0, sizeof(*handle_out));
    qwn_cuda_abi_header_init(&handle_out->header, static_cast<std::uint32_t>(sizeof(*handle_out)));
    handle_out->opaque = tensor;
    return QWN_CUDA_STATUS_OK;
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_release_tensor(
    QwnCudaContextHandle *handle, QwnCudaTensorHandle *handle_out) {
    RuntimeContext *context = context_from(handle);
    ResidentTensor *tensor = handle_out ? tensor_from(*handle_out) : nullptr;
    if (!context || !tensor) return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(g_mutex);
    cudaSetDevice(context->device);
    auto it = std::find(context->tensors.begin(), context->tensors.end(), tensor);
    if (it == context->tensors.end()) return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    if (tensor->device) cudaFree(tensor->device);
    context->resident_bytes -= std::min(context->resident_bytes, tensor->bytes);
    delete tensor;
    context->tensors.erase(it);
    handle_out->opaque = nullptr;
    return QWN_CUDA_STATUS_OK;
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_kv_cache_create(
    QwnCudaContextHandle *handle, const QwnCudaKvCacheOptions *options,
    QwnCudaKvCacheHandle *handle_out) {
    RuntimeContext *context = context_from(handle);
    if (!context || !options || !handle_out ||
        !header_ok(options->header, sizeof(*options)) ||
        !header_ok(handle_out->header, sizeof(*handle_out)) ||
        options->max_tokens == 0 || options->kv_heads == 0 || options->head_dim == 0) {
        set_error("invalid Q8 KV-cache options");
        return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    cudaSetDevice(context->device);
    auto *cache = new (std::nothrow) ResidentKvCache();
    if (!cache) return QWN_CUDA_STATUS_OUT_OF_MEMORY;
    cache->max_tokens = options->max_tokens;
    cache->kv_heads = options->kv_heads;
    cache->head_dim = options->head_dim;
    cache->channels = options->kv_heads * options->head_dim;
    cache->scale_blocks = (cache->channels + 63u) / 64u;
    cache->bytes = static_cast<std::uint64_t>(cache->max_tokens) * cache->channels * 2u +
                   static_cast<std::uint64_t>(cache->max_tokens) * cache->scale_blocks *
                   sizeof(float) * 2u;
    std::size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess ||
        (context->budget_bytes && context->resident_bytes + cache->bytes > context->budget_bytes) ||
        cache->bytes > free_bytes) {
        delete cache;
        set_error("Q8 KV-cache does not fit the configured CUDA memory budget");
        return QWN_CUDA_STATUS_OUT_OF_MEMORY;
    }
    const std::size_t value_bytes = static_cast<std::size_t>(cache->max_tokens) * cache->channels;
    const std::size_t scale_bytes = static_cast<std::size_t>(cache->max_tokens) *
                                    cache->scale_blocks * sizeof(float);
    if (cudaMalloc(reinterpret_cast<void **>(&cache->key), value_bytes) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void **>(&cache->value), value_bytes) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void **>(&cache->key_scales), scale_bytes) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void **>(&cache->value_scales), scale_bytes) != cudaSuccess) {
        if (cache->key) cudaFree(cache->key);
        if (cache->value) cudaFree(cache->value);
        if (cache->key_scales) cudaFree(cache->key_scales);
        if (cache->value_scales) cudaFree(cache->value_scales);
        delete cache;
        set_cuda_error("Q8 KV-cache allocation", cudaGetLastError());
        return QWN_CUDA_STATUS_OUT_OF_MEMORY;
    }
    context->kv_caches.push_back(cache);
    context->resident_bytes += cache->bytes;
    context->telemetry.kv_cache_resident_bytes += cache->bytes;
    std::memset(handle_out, 0, sizeof(*handle_out));
    qwn_cuda_abi_header_init(&handle_out->header, static_cast<std::uint32_t>(sizeof(*handle_out)));
    handle_out->opaque = cache;
    return QWN_CUDA_STATUS_OK;
}

static int ensure_kv_workspace(RuntimeContext *context, std::size_t channels,
                               std::size_t output_values) {
    const std::size_t float_capacity = std::max(channels, output_values);
    if (float_capacity > context->kv_float_capacity) {
        if (context->device_kv_key) cudaFree(context->device_kv_key);
        if (context->device_kv_value) cudaFree(context->device_kv_value);
        if (context->device_kv_query) cudaFree(context->device_kv_query);
        const std::size_t bytes = float_capacity * sizeof(float);
        if (cudaMalloc(reinterpret_cast<void **>(&context->device_kv_key), bytes) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&context->device_kv_value), bytes) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&context->device_kv_query), bytes) != cudaSuccess) {
            if (context->device_kv_key) cudaFree(context->device_kv_key);
            if (context->device_kv_value) cudaFree(context->device_kv_value);
            if (context->device_kv_query) cudaFree(context->device_kv_query);
            context->device_kv_key = context->device_kv_value = context->device_kv_query = nullptr;
            context->kv_float_capacity = 0;
            return QWN_CUDA_STATUS_OUT_OF_MEMORY;
        }
        context->kv_float_capacity = float_capacity;
    }
    if (output_values > context->kv_output_capacity) {
        if (context->device_kv_output) cudaFree(context->device_kv_output);
        if (cudaMalloc(reinterpret_cast<void **>(&context->device_kv_output),
                       output_values * sizeof(float)) != cudaSuccess) {
            context->device_kv_output = nullptr;
            context->kv_output_capacity = 0;
            return QWN_CUDA_STATUS_OUT_OF_MEMORY;
        }
        context->kv_output_capacity = output_values;
    }
    return QWN_CUDA_STATUS_OK;
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_kv_cache_append(
    QwnCudaContextHandle *handle, const QwnCudaKvAppendRequest *request,
    QwnCudaTelemetry *telemetry) {
    RuntimeContext *context = context_from(handle);
    ResidentKvCache *cache = request ? kv_from(request->cache) : nullptr;
    if (!context || !request || !cache ||
        !header_ok(request->header, sizeof(*request)) || !request->host_key ||
        !request->host_value || request->n_channels != cache->channels ||
        request->token != cache->tokens || request->token >= cache->max_tokens) {
        set_error("invalid Q8 KV-cache append request");
        return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    cudaSetDevice(context->device);
    if (ensure_kv_workspace(context, cache->channels, 0) != QWN_CUDA_STATUS_OK)
        return QWN_CUDA_STATUS_OUT_OF_MEMORY;
    const auto start = std::chrono::steady_clock::now();
    if (cudaMemcpyAsync(context->device_kv_key, request->host_key,
                        cache->channels * sizeof(float), cudaMemcpyHostToDevice,
                        context->stream) != cudaSuccess ||
        cudaMemcpyAsync(context->device_kv_value, request->host_value,
                        cache->channels * sizeof(float), cudaMemcpyHostToDevice,
                        context->stream) != cudaSuccess) {
        set_cuda_error("Q8 KV upload", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    const dim3 grid(cache->scale_blocks, 1, 1);
    qwn_q8_quantize_token<<<grid, 64, 0, context->stream>>>(
        context->device_kv_key,
        cache->key + static_cast<std::size_t>(cache->tokens) * cache->channels,
        cache->key_scales + static_cast<std::size_t>(cache->tokens) * cache->scale_blocks,
        cache->channels);
    qwn_q8_quantize_token<<<grid, 64, 0, context->stream>>>(
        context->device_kv_value,
        cache->value + static_cast<std::size_t>(cache->tokens) * cache->channels,
        cache->value_scales + static_cast<std::size_t>(cache->tokens) * cache->scale_blocks,
        cache->channels);
    const cudaError_t launch_status = cudaGetLastError();
    const cudaError_t sync_status = cudaStreamSynchronize(context->stream);
    if (launch_status != cudaSuccess || sync_status != cudaSuccess) {
        set_cuda_error("Q8 KV quantize",
                       launch_status != cudaSuccess ? launch_status : sync_status);
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    cache->tokens++;
    context->telemetry.kv_cache_kernel_count += 2;
    context->telemetry.kv_cache_upload_bytes += static_cast<std::uint64_t>(cache->channels) *
                                                sizeof(float) * 2u;
    context->telemetry.kv_cache_transfer_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::snprintf(context->telemetry.kv_cache_kernel_type,
                  sizeof(context->telemetry.kv_cache_kernel_type), "q8-cuda-reference");
    if (telemetry) *telemetry = context->telemetry;
    return QWN_CUDA_STATUS_OK;
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_kv_cache_attention(
    QwnCudaContextHandle *handle, const QwnCudaKvAttentionRequest *request,
    QwnCudaTelemetry *telemetry) {
    RuntimeContext *context = context_from(handle);
    ResidentKvCache *cache = request ? kv_from(request->cache) : nullptr;
    if (!context || !request || !cache || !header_ok(request->header, sizeof(*request)) ||
        !request->host_query || !request->host_output || request->query_heads == 0 ||
        request->kv_heads != cache->kv_heads || request->head_dim != cache->head_dim ||
        request->position >= cache->tokens) {
        set_error("invalid Q8 KV-cache attention request");
        return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    cudaSetDevice(context->device);
    const std::size_t channels = static_cast<std::size_t>(cache->channels);
    const std::size_t output_values = static_cast<std::size_t>(request->query_heads) * cache->head_dim;
    if (ensure_kv_workspace(context, channels, output_values) != QWN_CUDA_STATUS_OK)
        return QWN_CUDA_STATUS_OUT_OF_MEMORY;
    const auto start = std::chrono::steady_clock::now();
    if (cudaMemcpyAsync(context->device_kv_query, request->host_query,
                        output_values * sizeof(float), cudaMemcpyHostToDevice,
                        context->stream) != cudaSuccess) {
        set_cuda_error("Q8 KV query upload", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    const std::size_t shared_bytes = (static_cast<std::size_t>(request->position) + 1u + 128u) * sizeof(float);
    qwn_q8_attention<<<request->query_heads, 128, shared_bytes, context->stream>>>(
        cache->key, cache->value, cache->key_scales, cache->value_scales,
        context->device_kv_query, context->device_kv_output,
        request->query_heads, request->kv_heads, request->head_dim,
        cache->channels, request->position, request->scale);
    const cudaError_t launch_status = cudaGetLastError();
    const cudaError_t copy_status = cudaMemcpyAsync(
        request->host_output, context->device_kv_output,
        output_values * sizeof(float), cudaMemcpyDeviceToHost, context->stream);
    const cudaError_t sync_status = cudaStreamSynchronize(context->stream);
    if (launch_status != cudaSuccess || copy_status != cudaSuccess ||
        sync_status != cudaSuccess) {
        const cudaError_t error = launch_status != cudaSuccess
                                      ? launch_status
                                      : (copy_status != cudaSuccess ? copy_status
                                                                    : sync_status);
        set_cuda_error("Q8 KV attention", error);
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    context->telemetry.kv_cache_kernel_count++;
    context->telemetry.kv_cache_transfer_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::snprintf(context->telemetry.kv_cache_kernel_type,
                  sizeof(context->telemetry.kv_cache_kernel_type), "q8-cuda-reference");
    if (telemetry) *telemetry = context->telemetry;
    return QWN_CUDA_STATUS_OK;
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_kv_cache_reset(
    QwnCudaContextHandle *handle, QwnCudaKvCacheHandle *handle_cache) {
    RuntimeContext *context = context_from(handle);
    ResidentKvCache *cache = handle_cache ? kv_from(*handle_cache) : nullptr;
    if (!context || !cache) return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    cache->tokens = 0;
    return QWN_CUDA_STATUS_OK;
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_kv_cache_destroy(
    QwnCudaContextHandle *handle, QwnCudaKvCacheHandle *handle_cache) {
    RuntimeContext *context = context_from(handle);
    ResidentKvCache *cache = handle_cache ? kv_from(*handle_cache) : nullptr;
    if (!context || !cache) return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = std::find(context->kv_caches.begin(), context->kv_caches.end(), cache);
    if (it == context->kv_caches.end()) return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    cudaSetDevice(context->device);
    const std::uint64_t cache_bytes = cache->bytes;
    if (cache->key) cudaFree(cache->key);
    if (cache->value) cudaFree(cache->value);
    if (cache->key_scales) cudaFree(cache->key_scales);
    if (cache->value_scales) cudaFree(cache->value_scales);
    context->resident_bytes -= std::min(context->resident_bytes, cache_bytes);
    delete cache;
    context->kv_caches.erase(it);
    handle_cache->opaque = nullptr;
    context->telemetry.kv_cache_resident_bytes -=
        std::min(context->telemetry.kv_cache_resident_bytes, cache_bytes);
    return QWN_CUDA_STATUS_OK;
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_hypervsq2_gemv(
    QwnCudaContextHandle *context, const QwnCudaGemmRequest *request,
    QwnCudaTelemetry *telemetry) {
    RuntimeContext *runtime = context_from(context);
    if (!runtime || !request || request->batch != 1)
        return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(g_mutex);
    return execute(runtime, request, telemetry);
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_hypervsq2_gemm(
    QwnCudaContextHandle *context, const QwnCudaGemmRequest *request,
    QwnCudaTelemetry *telemetry) {
    RuntimeContext *runtime = context_from(context);
    if (!runtime) return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(g_mutex);
    return execute(runtime, request, telemetry);
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_q8_0_gemv(
    QwnCudaContextHandle *context, const QwnCudaGemmRequest *request,
    QwnCudaTelemetry *telemetry) {
    RuntimeContext *runtime = context_from(context);
    if (!runtime) return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(g_mutex);
    return execute_q8_0(runtime, request, telemetry);
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_q4_0_gemv(
    QwnCudaContextHandle *context, const QwnCudaGemmRequest *request,
    QwnCudaTelemetry *telemetry) {
    RuntimeContext *runtime = context_from(context);
    if (!runtime) return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(g_mutex);
    return execute_q4_0(runtime, request, telemetry);
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_f32_gemv(
    QwnCudaContextHandle *context, const QwnCudaGemmRequest *request,
    QwnCudaTelemetry *telemetry) {
    RuntimeContext *runtime = context_from(context);
    if (!runtime) return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(g_mutex);
    return execute_f32(runtime, request, telemetry);
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_synchronize(QwnCudaContextHandle *handle) {
    RuntimeContext *context = context_from(handle);
    if (!context) return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    const cudaError_t status = cudaStreamSynchronize(context->stream);
    if (status != cudaSuccess) {
        set_cuda_error("CUDA stream synchronize", status);
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    return QWN_CUDA_STATUS_OK;
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_get_telemetry(
    QwnCudaContextHandle *handle, QwnCudaTelemetry *telemetry) {
    RuntimeContext *context = context_from(handle);
    if (!context || !telemetry || !header_ok(telemetry->header, sizeof(*telemetry)))
        return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    *telemetry = context->telemetry;
    return QWN_CUDA_STATUS_OK;
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_last_error(char *buffer,
                                                          std::uint32_t size) {
    if (!buffer || size == 0) return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    std::snprintf(buffer, size, "%s", g_last_error.empty() ? "" : g_last_error.c_str());
    return QWN_CUDA_STATUS_OK;
}

/* ---------- Optional GPU-Resident ABI v1+ Entry Points ---------- */

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_resident_create(
    QwnCudaContextHandle *handle, const QwnCudaResidentModelDesc *desc,
    QwnCudaResidentHandle *resident_out) {
    RuntimeContext *ctx = context_from(handle);
    if (!ctx || !desc || !resident_out ||
        !header_ok(desc->header, sizeof(*desc)) ||
        !header_ok(resident_out->header, sizeof(*resident_out)) ||
        desc->hidden == 0 || desc->layers == 0 || desc->vocab == 0 ||
        desc->max_ctx == 0 || desc->layer_count < desc->layers || !desc->layer_descs ||
        !desc->final_norm_f32) {
        set_error("invalid GPU-resident model descriptor");
        return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    if (cudaSetDevice(ctx->device) != cudaSuccess) {
        set_cuda_error("cudaSetDevice", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    const std::uint32_t D = desc->hidden;
    const std::uint32_t H = desc->heads;
    const std::uint32_t HK = desc->kv_heads;
    const std::uint32_t BMAX = desc->max_prefill_batch > 0 ? desc->max_prefill_batch : 64u;

    /* Pre-calculate exact VRAM required before allocating */
    std::uint64_t need_bytes = 0, b = 0, rb = 0;
    if (compute_tensor_layout(desc->embed, true, b, rb) != QWN_CUDA_STATUS_OK)
        return QWN_CUDA_STATUS_UNSUPPORTED;
    need_bytes += b;
    if (!desc->lm_head_tied) {
        if (compute_tensor_layout(desc->lm_head, false, b, rb) != QWN_CUDA_STATUS_OK)
            return QWN_CUDA_STATUS_UNSUPPORTED;
        need_bytes += b;
    }
    std::uint32_t max_q = H * desc->head_dim;
    std::uint32_t max_q_proj = max_q;
    std::uint32_t max_kv = HK * desc->head_dim;
    std::uint32_t max_i = desc->intermediate;
    std::uint32_t max_k_in = D;
    std::uint32_t any_moe = 0u;
    std::uint32_t max_moe_e = 0u;
    std::uint32_t max_moe_k = 0u;
    std::uint32_t max_moe_i = 0u;
    for (std::uint32_t l = 0; l < desc->layers; l++) {
        const QwnCudaResidentLayerDesc &ld = desc->layer_descs[l];
        if (!ld.input_norm_f32 || !ld.post_norm_f32) return QWN_CUDA_STATUS_INVALID_ARGUMENT;
        if (ld.is_ssm) {
            if (desc->ssm_state > 256u || desc->ssm_conv_kernel < 2u || desc->ssm_conv_kernel > 4u)
                return QWN_CUDA_STATUS_UNSUPPORTED;
            const QwnCudaTensorUpload *ws[5] = {&ld.ssm_qkv, &ld.ssm_gate, &ld.ssm_alpha, &ld.ssm_beta, &ld.ssm_out};
            for (const auto *w : ws) {
                if (compute_tensor_layout(*w, false, b, rb) != QWN_CUDA_STATUS_OK) return QWN_CUDA_STATUS_UNSUPPORTED;
                need_bytes += b;
                max_k_in = std::max(max_k_in, w->cols);
            }
            need_bytes += static_cast<std::uint64_t>(desc->ssm_groups) * desc->ssm_state * desc->ssm_state * sizeof(float);
            need_bytes += static_cast<std::uint64_t>(desc->ssm_inner) * (desc->ssm_conv_kernel - 1u) * sizeof(float);
        } else {
            const std::uint32_t hd = (ld.q_out && H) ? (ld.q_out / H) : desc->head_dim;
            if (hd > 256u) return QWN_CUDA_STATUS_UNSUPPORTED;
            const QwnCudaTensorUpload *ws[4] = {&ld.q_proj, &ld.k_proj, &ld.v_proj, &ld.o_proj};
            for (const auto *w : ws) {
                if (compute_tensor_layout(*w, false, b, rb) != QWN_CUDA_STATUS_OK) return QWN_CUDA_STATUS_UNSUPPORTED;
                need_bytes += b;
                max_k_in = std::max(max_k_in, w->cols);
            }
            max_q = std::max(max_q, ld.q_out);
            max_q_proj = std::max(max_q_proj, ld.q_proj_out ? ld.q_proj_out : ld.q_out);
            max_kv = std::max(max_kv, ld.k_out);
            need_bytes += static_cast<std::uint64_t>(desc->max_ctx) * ld.k_out * 2u * sizeof(std::uint16_t);
        }
        const bool has_shared = (ld.gate_proj.host_data != nullptr &&
                                 ld.up_proj.host_data != nullptr &&
                                 ld.down_proj.host_data != nullptr);
        if (has_shared) {
            const QwnCudaTensorUpload *fws[3] = {&ld.gate_proj, &ld.up_proj, &ld.down_proj};
            for (const auto *w : fws) {
                if (compute_tensor_layout(*w, false, b, rb) != QWN_CUDA_STATUS_OK) return QWN_CUDA_STATUS_UNSUPPORTED;
                need_bytes += b;
                max_k_in = std::max(max_k_in, w->cols);
            }
            max_i = std::max(max_i, ld.ffn_out);
        }
        if (ld.is_moe) {
            if (ld.moe_expert_count == 0u || ld.moe_topk == 0u || ld.moe_topk > 16u ||
                ld.moe_intermediate == 0u || !ld.moe_gate_projs || !ld.moe_up_projs ||
                !ld.moe_down_projs || !ld.moe_router.host_data) {
                return QWN_CUDA_STATUS_INVALID_ARGUMENT;
            }
            if (compute_tensor_layout(ld.moe_router, false, b, rb) != QWN_CUDA_STATUS_OK)
                return QWN_CUDA_STATUS_UNSUPPORTED;
            need_bytes += b;
            max_k_in = std::max(max_k_in, ld.moe_router.cols);
            const std::uint32_t dt0 = ld.moe_gate_projs[0].dtype;
            const std::uint32_t dtd0 = ld.moe_down_projs[0].dtype;
            if (dt0 != QWN_CUDA_TENSOR_Q8_0_34 || dtd0 != QWN_CUDA_TENSOR_Q8_0_34)
                return QWN_CUDA_STATUS_UNSUPPORTED;
            for (std::uint32_t e = 0; e < ld.moe_expert_count; e++) {
                const QwnCudaTensorUpload *ews[3] = {
                    &ld.moe_gate_projs[e], &ld.moe_up_projs[e], &ld.moe_down_projs[e]
                };
                if (ld.moe_gate_projs[e].dtype != dt0 || ld.moe_up_projs[e].dtype != dt0 ||
                    ld.moe_down_projs[e].dtype != dtd0)
                    return QWN_CUDA_STATUS_UNSUPPORTED;
                for (const auto *w : ews) {
                    if (compute_tensor_layout(*w, false, b, rb) != QWN_CUDA_STATUS_OK)
                        return QWN_CUDA_STATUS_UNSUPPORTED;
                    need_bytes += b;
                    max_k_in = std::max(max_k_in, w->cols);
                }
            }
            any_moe = 1u;
            max_moe_e = std::max(max_moe_e, ld.moe_expert_count);
            max_moe_k = std::max(max_moe_k, ld.moe_topk);
            max_moe_i = std::max(max_moe_i, ld.moe_intermediate);
        } else if (!has_shared) {
            return QWN_CUDA_STATUS_INVALID_ARGUMENT;
        }
    }
    const std::uint32_t max_hidden_w = std::max({max_i, max_q_proj, desc->ssm_inner, max_moe_i});
    const std::uint32_t vdim = desc->ssm_groups * desc->ssm_state;
    const std::uint32_t padded_k = (max_k_in + 255u) & ~255u;
    const std::uint32_t scale_stride = (padded_k + 31u) >> 5;
    const std::uint64_t moe_scratch = any_moe ? (
        static_cast<std::uint64_t>(BMAX) * (
            max_moe_e * sizeof(float) +
            max_moe_k * (sizeof(int32_t) + sizeof(float)) +
            max_moe_k * max_moe_i * sizeof(float) +
            max_moe_k * (padded_k + scale_stride * sizeof(float)))) : 0ull;
    const std::uint64_t scratch_bytes =
        static_cast<std::uint64_t>(BMAX) * sizeof(float) * (
            2u * D + max_hidden_w + max_q + std::max(max_i, max_q) + max_i +
            2u * std::max(max_kv, desc->ssm_groups) + std::max(max_q, vdim) + 4u) +
        static_cast<std::uint64_t>(BMAX) * (padded_k + scale_stride * sizeof(float)) +
        moe_scratch +
        static_cast<std::uint64_t>(desc->vocab) * sizeof(float) + (8u << 20);
    need_bytes += scratch_bytes;

    std::size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess ||
        (ctx->budget_bytes && ctx->resident_bytes + need_bytes > ctx->budget_bytes) ||
        need_bytes + (64u << 20) > free_bytes) {
        set_error("GPU-resident model+KV footprint exceeds available CUDA VRAM/budget");
        return QWN_CUDA_STATUS_OUT_OF_MEMORY;
    }

    auto *rm = new (std::nothrow) ResidentModelGpu();
    if (!rm) return QWN_CUDA_STATUS_OUT_OF_MEMORY;
    rm->hidden = D;
    rm->intermediate = max_i;
    rm->layers = desc->layers;
    rm->heads = H;
    rm->kv_heads = HK;
    rm->head_dim = desc->head_dim;
    rm->vocab = desc->vocab;
    rm->max_ctx = desc->max_ctx;
    rm->max_prefill_batch = BMAX;
    rm->rope_half = desc->rope_half;
    rm->ssm_inner = desc->ssm_inner;
    rm->ssm_state = desc->ssm_state;
    rm->ssm_groups = desc->ssm_groups;
    rm->ssm_conv_kernel = desc->ssm_conv_kernel;
    rm->rms_eps = desc->rms_eps;
    rm->rope_theta = desc->rope_theta;
    rm->lm_head_tied = desc->lm_head_tied;
    rm->padded_k = padded_k;
    rm->has_moe = any_moe;
    rm->max_moe_experts = max_moe_e;
    rm->max_moe_topk = max_moe_k;
    rm->max_moe_inter = max_moe_i;
    const char *env_dp4a = std::getenv("QWN_CUDA_DP4A");
    rm->use_dp4a_q8 = (env_dp4a && env_dp4a[0] == '1');
    const char *env_no_wmma = std::getenv("QWN_CUDA_NO_WMMA");
    rm->use_wmma_prefill = !(env_no_wmma && env_no_wmma[0] == '1');
    const char *env_no_graph = std::getenv("QWN_CUDA_NO_GRAPH");
    rm->use_cuda_graph = !(env_no_graph && env_no_graph[0] == '1');
    rm->layer_gpu.resize(desc->layers);

    const std::uint32_t lm_dt = desc->lm_head.dtype;
    if (lm_dt == QWN_CUDA_TENSOR_Q8_0_34)
        std::snprintf(rm->primary_kernel_name, sizeof(rm->primary_kernel_name), "q8-0-34-warp-f32");
    else if (lm_dt == QWN_CUDA_TENSOR_HYPERVSQ2_74)
        std::snprintf(rm->primary_kernel_name, sizeof(rm->primary_kernel_name), "hypervsq2-74-resident");
    else if (lm_dt == QWN_CUDA_TENSOR_Q4_0_18)
        std::snprintf(rm->primary_kernel_name, sizeof(rm->primary_kernel_name), "q4-0-18-resident");
    else
        std::snprintf(rm->primary_kernel_name, sizeof(rm->primary_kernel_name), "cuda-resident");

    int rc = QWN_CUDA_STATUS_OK;
    rc = upload_tensor_async(ctx, rm, desc->embed, true, rm->embed);
    if (rc == QWN_CUDA_STATUS_OK) {
        if (desc->lm_head_tied) rm->lm_head = rm->embed;
        else rc = upload_tensor_async(ctx, rm, desc->lm_head, false, rm->lm_head);
    }
    if (rc == QWN_CUDA_STATUS_OK)
        rc = upload_f32_async(ctx, rm, desc->final_norm_f32, D, rm->final_norm);
    if (rc == QWN_CUDA_STATUS_OK && desc->rope_cos_table && desc->rope_sin_table && desc->rope_half > 0u) {
        const std::uint32_t rope_elems = desc->max_ctx * desc->rope_half;
        rc = upload_f32_async(ctx, rm, desc->rope_cos_table, rope_elems, rm->rope_cos);
        if (rc == QWN_CUDA_STATUS_OK)
            rc = upload_f32_async(ctx, rm, desc->rope_sin_table, rope_elems, rm->rope_sin);
    }

    for (std::uint32_t l = 0; l < desc->layers && rc == QWN_CUDA_STATUS_OK; l++) {
        const QwnCudaResidentLayerDesc &src = desc->layer_descs[l];
        ResidentLayerGpu &dst = rm->layer_gpu[l];
        dst.is_ssm = src.is_ssm;
        dst.is_moe = src.is_moe;
        dst.has_shared_ffn = (src.gate_proj.host_data != nullptr &&
                              src.up_proj.host_data != nullptr &&
                              src.down_proj.host_data != nullptr);
        dst.q_out = src.q_out;
        dst.q_proj_out = src.q_proj_out ? src.q_proj_out : src.q_out;
        dst.q_gate_out = src.q_gate_out;
        dst.k_out = src.k_out;
        dst.v_out = src.v_out;
        dst.o_in = src.o_in;
        dst.ffn_out = src.ffn_out;
        dst.rope_dim = src.rope_dim;

        rc = upload_f32_async(ctx, rm, src.input_norm_f32, D, dst.input_norm);
        if (rc == QWN_CUDA_STATUS_OK) rc = upload_f32_async(ctx, rm, src.post_norm_f32, D, dst.post_norm);
        if (rc == QWN_CUDA_STATUS_OK && src.o_bias_f32) rc = upload_f32_async(ctx, rm, src.o_bias_f32, D, dst.o_bias);
        if (dst.has_shared_ffn) {
            if (rc == QWN_CUDA_STATUS_OK) rc = upload_tensor_async(ctx, rm, src.gate_proj, false, dst.gate_proj);
            if (rc == QWN_CUDA_STATUS_OK) rc = upload_tensor_async(ctx, rm, src.up_proj, false, dst.up_proj);
            if (rc == QWN_CUDA_STATUS_OK) rc = upload_tensor_async(ctx, rm, src.down_proj, false, dst.down_proj);
        }
        if (src.is_moe && rc == QWN_CUDA_STATUS_OK) {
            dst.moe_expert_count = src.moe_expert_count;
            dst.moe_topk = src.moe_topk;
            dst.moe_norm_topk = src.moe_norm_topk;
            dst.moe_intermediate = src.moe_intermediate;
            dst.moe_dtype = src.moe_gate_projs[0].dtype;
            dst.moe_down_dtype = src.moe_down_projs[0].dtype;
            rc = upload_tensor_async(ctx, rm, src.moe_router, false, dst.moe_router);
            if (rc == QWN_CUDA_STATUS_OK) {
                std::uint64_t gb = 0, grb = 0, ub = 0, urb = 0, db = 0, drb = 0;
                compute_tensor_layout(src.moe_gate_projs[0], false, gb, grb);
                compute_tensor_layout(src.moe_up_projs[0], false, ub, urb);
                compute_tensor_layout(src.moe_down_projs[0], false, db, drb);
                dst.moe_gu_row_bytes = grb;
                dst.moe_gu_expert_bytes = gb;
                dst.moe_down_row_bytes = drb;
                dst.moe_down_expert_bytes = db;
                const std::uint64_t tot_g = gb * src.moe_expert_count;
                const std::uint64_t tot_u = ub * src.moe_expert_count;
                const std::uint64_t tot_d = db * src.moe_expert_count;
                if (cudaMalloc(&dst.moe_gate_slab, static_cast<std::size_t>(tot_g)) != cudaSuccess ||
                    cudaMalloc(&dst.moe_up_slab, static_cast<std::size_t>(tot_u)) != cudaSuccess ||
                    cudaMalloc(&dst.moe_down_slab, static_cast<std::size_t>(tot_d)) != cudaSuccess) {
                    rc = QWN_CUDA_STATUS_OUT_OF_MEMORY;
                } else {
                    for (std::uint32_t e = 0; e < src.moe_expert_count && rc == QWN_CUDA_STATUS_OK; e++) {
                        if (cudaMemcpyAsync(static_cast<std::uint8_t *>(dst.moe_gate_slab) + e * gb,
                                            src.moe_gate_projs[e].host_data, static_cast<std::size_t>(gb),
                                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
                            cudaMemcpyAsync(static_cast<std::uint8_t *>(dst.moe_up_slab) + e * ub,
                                            src.moe_up_projs[e].host_data, static_cast<std::size_t>(ub),
                                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
                            cudaMemcpyAsync(static_cast<std::uint8_t *>(dst.moe_down_slab) + e * db,
                                            src.moe_down_projs[e].host_data, static_cast<std::size_t>(db),
                                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
                            rc = QWN_CUDA_STATUS_RUNTIME_ERROR;
                        }
                    }
                    if (rc == QWN_CUDA_STATUS_OK) {
                        const std::uint64_t slab_bytes = tot_g + tot_u + tot_d;
                        rm->allocated_bytes += slab_bytes;
                        ctx->resident_bytes += slab_bytes;
                        ctx->telemetry.gpu_upload_count += 3u * src.moe_expert_count;
                        ctx->telemetry.gpu_upload_bytes += slab_bytes;
                    }
                }
            }
        }

        if (src.is_ssm) {
            if (rc == QWN_CUDA_STATUS_OK) rc = upload_f32_async(ctx, rm, src.ssm_a_f32, desc->ssm_groups, dst.ssm_a);
            if (rc == QWN_CUDA_STATUS_OK) rc = upload_f32_async(ctx, rm, src.ssm_dt_f32, desc->ssm_groups, dst.ssm_dt);
            if (rc == QWN_CUDA_STATUS_OK) rc = upload_f32_async(ctx, rm, src.ssm_norm_f32, desc->ssm_state, dst.ssm_norm);
            if (rc == QWN_CUDA_STATUS_OK) rc = upload_f32_async(ctx, rm, src.ssm_conv_f32, desc->ssm_inner * desc->ssm_conv_kernel, dst.ssm_conv);
            if (rc == QWN_CUDA_STATUS_OK) rc = upload_tensor_async(ctx, rm, src.ssm_qkv, false, dst.ssm_qkv);
            if (rc == QWN_CUDA_STATUS_OK) rc = upload_tensor_async(ctx, rm, src.ssm_gate, false, dst.ssm_gate);
            if (rc == QWN_CUDA_STATUS_OK) rc = upload_tensor_async(ctx, rm, src.ssm_alpha, false, dst.ssm_alpha);
            if (rc == QWN_CUDA_STATUS_OK) rc = upload_tensor_async(ctx, rm, src.ssm_beta, false, dst.ssm_beta);
            if (rc == QWN_CUDA_STATUS_OK) rc = upload_tensor_async(ctx, rm, src.ssm_out, false, dst.ssm_out);
            if (rc == QWN_CUDA_STATUS_OK) {
                dst.ssm_state_bytes = static_cast<std::uint64_t>(desc->ssm_groups) * desc->ssm_state * desc->ssm_state * sizeof(float);
                dst.ssm_conv_bytes = static_cast<std::uint64_t>(desc->ssm_inner) * (desc->ssm_conv_kernel - 1u) * sizeof(float);
                if (cudaMalloc(reinterpret_cast<void **>(&dst.ssm_state), static_cast<std::size_t>(dst.ssm_state_bytes)) != cudaSuccess ||
                    cudaMalloc(reinterpret_cast<void **>(&dst.ssm_conv_state), static_cast<std::size_t>(dst.ssm_conv_bytes)) != cudaSuccess ||
                    cudaMemsetAsync(dst.ssm_state, 0, static_cast<std::size_t>(dst.ssm_state_bytes), ctx->stream) != cudaSuccess ||
                    cudaMemsetAsync(dst.ssm_conv_state, 0, static_cast<std::size_t>(dst.ssm_conv_bytes), ctx->stream) != cudaSuccess)
                    rc = QWN_CUDA_STATUS_OUT_OF_MEMORY;
                else {
                    rm->allocated_bytes += dst.ssm_state_bytes + dst.ssm_conv_bytes;
                    ctx->resident_bytes += dst.ssm_state_bytes + dst.ssm_conv_bytes;
                }
            }
        } else {
            const std::uint32_t hd = (src.q_out && H) ? (src.q_out / H) : desc->head_dim;
            if (rc == QWN_CUDA_STATUS_OK && src.q_norm_f32) rc = upload_f32_async(ctx, rm, src.q_norm_f32, hd, dst.q_norm);
            if (rc == QWN_CUDA_STATUS_OK && src.k_norm_f32) rc = upload_f32_async(ctx, rm, src.k_norm_f32, hd, dst.k_norm);
            if (rc == QWN_CUDA_STATUS_OK && src.q_bias_f32) rc = upload_f32_async(ctx, rm, src.q_bias_f32, dst.q_proj_out, dst.q_bias);
            if (rc == QWN_CUDA_STATUS_OK && src.k_bias_f32) rc = upload_f32_async(ctx, rm, src.k_bias_f32, src.k_out, dst.k_bias);
            if (rc == QWN_CUDA_STATUS_OK && src.v_bias_f32) rc = upload_f32_async(ctx, rm, src.v_bias_f32, src.v_out, dst.v_bias);
            if (rc == QWN_CUDA_STATUS_OK) rc = upload_tensor_async(ctx, rm, src.q_proj, false, dst.q_proj);
            if (rc == QWN_CUDA_STATUS_OK) rc = upload_tensor_async(ctx, rm, src.k_proj, false, dst.k_proj);
            if (rc == QWN_CUDA_STATUS_OK) rc = upload_tensor_async(ctx, rm, src.v_proj, false, dst.v_proj);
            if (rc == QWN_CUDA_STATUS_OK) rc = upload_tensor_async(ctx, rm, src.o_proj, false, dst.o_proj);
            if (rc == QWN_CUDA_STATUS_OK) {
                dst.kv_bytes = static_cast<std::uint64_t>(desc->max_ctx) * src.k_out * sizeof(std::uint16_t);
                if (cudaMalloc(reinterpret_cast<void **>(&dst.kv_k_cache), static_cast<std::size_t>(dst.kv_bytes)) != cudaSuccess ||
                    cudaMalloc(reinterpret_cast<void **>(&dst.kv_v_cache), static_cast<std::size_t>(dst.kv_bytes)) != cudaSuccess)
                    rc = QWN_CUDA_STATUS_OUT_OF_MEMORY;
                else {
                    rm->allocated_bytes += dst.kv_bytes * 2u;
                    rm->kv_allocated_bytes += dst.kv_bytes * 2u;
                    ctx->resident_bytes += dst.kv_bytes * 2u;
                    ctx->telemetry.kv_cache_resident_bytes += dst.kv_bytes * 2u;
                }
            }
        }
    }

    /* Allocate device activation scratch + tiny pinned scalar readbacks */
    const std::uint32_t max_stage_blocks = 256u;
    if (rc == QWN_CUDA_STATUS_OK) {
        if (cudaMalloc(reinterpret_cast<void **>(&rm->d_tokens), static_cast<std::size_t>(BMAX) * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_pos), sizeof(std::uint32_t)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_x), static_cast<std::size_t>(BMAX) * D * sizeof(float)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_xb), static_cast<std::size_t>(BMAX) * D * sizeof(float)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_hidden), static_cast<std::size_t>(BMAX) * max_hidden_w * sizeof(float)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_q), static_cast<std::size_t>(BMAX) * std::max(1u, max_q) * sizeof(float)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_gate), static_cast<std::size_t>(BMAX) * std::max({1u, max_i, max_q, vdim}) * sizeof(float)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_up), static_cast<std::size_t>(BMAX) * std::max(1u, max_i) * sizeof(float)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_k), static_cast<std::size_t>(BMAX) * std::max({1u, max_kv, desc->ssm_groups}) * sizeof(float)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_v), static_cast<std::size_t>(BMAX) * std::max({1u, max_kv, desc->ssm_groups}) * sizeof(float)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_ctx), static_cast<std::size_t>(BMAX) * std::max({1u, max_q, vdim}) * sizeof(float)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_q8), static_cast<std::size_t>(BMAX) * padded_k) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_q8_scale), static_cast<std::size_t>(BMAX) * sizeof(float)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_q8_blk_scales), static_cast<std::size_t>(BMAX) * scale_stride * sizeof(float)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_logits), static_cast<std::size_t>(desc->vocab) * sizeof(float)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_stage_val), max_stage_blocks * sizeof(float)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_stage_idx), max_stage_blocks * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_token_out), sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_conf_out), sizeof(float)) != cudaSuccess ||
            cudaMallocHost(reinterpret_cast<void **>(&rm->h_tokens_pin), static_cast<std::size_t>(BMAX) * sizeof(int32_t)) != cudaSuccess ||
            cudaMallocHost(reinterpret_cast<void **>(&rm->h_pos_pin), sizeof(std::uint32_t)) != cudaSuccess ||
            cudaMallocHost(reinterpret_cast<void **>(&rm->h_token_out_pin), sizeof(int32_t)) != cudaSuccess ||
            cudaMallocHost(reinterpret_cast<void **>(&rm->h_conf_out_pin), sizeof(float)) != cudaSuccess)
            rc = QWN_CUDA_STATUS_OUT_OF_MEMORY;
        if (rc == QWN_CUDA_STATUS_OK && any_moe) {
            if (cudaMalloc(reinterpret_cast<void **>(&rm->d_moe_logits), static_cast<std::size_t>(BMAX) * max_moe_e * sizeof(float)) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void **>(&rm->d_moe_ids), static_cast<std::size_t>(BMAX) * max_moe_k * sizeof(std::int32_t)) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void **>(&rm->d_moe_weights), static_cast<std::size_t>(BMAX) * max_moe_k * sizeof(float)) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void **>(&rm->d_moe_hidden), static_cast<std::size_t>(BMAX) * max_moe_k * max_moe_i * sizeof(float)) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void **>(&rm->d_moe_q8), static_cast<std::size_t>(BMAX) * max_moe_k * padded_k) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void **>(&rm->d_moe_q8_blk_scales), static_cast<std::size_t>(BMAX) * max_moe_k * scale_stride * sizeof(float)) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void **>(&rm->d_moe_exp_offsets), (static_cast<std::size_t>(max_moe_e) + 1u) * sizeof(std::int32_t)) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void **>(&rm->d_moe_sorted_tok), static_cast<std::size_t>(BMAX) * max_moe_k * sizeof(std::int32_t)) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void **>(&rm->d_moe_sorted_slot), static_cast<std::size_t>(BMAX) * max_moe_k * sizeof(std::int32_t)) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void **>(&rm->d_moe_out_tmp), static_cast<std::size_t>(BMAX) * max_moe_k * D * sizeof(float)) != cudaSuccess)
                rc = QWN_CUDA_STATUS_OUT_OF_MEMORY;
        }
    }

    if (rc == QWN_CUDA_STATUS_OK && cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        set_cuda_error("GPU-resident weight upload sync", cudaGetLastError());
        rc = QWN_CUDA_STATUS_RUNTIME_ERROR;
    }

    if (rc != QWN_CUDA_STATUS_OK) {
        free_resident_model(ctx, rm);
        if (g_last_error.empty()) set_error("GPU-resident initialization failed");
        return rc;
    }
    ctx->models.push_back(rm);
    sync_resident_telemetry(ctx, rm, nullptr);
    std::memset(resident_out, 0, sizeof(*resident_out));
    qwn_cuda_abi_header_init(&resident_out->header, static_cast<std::uint32_t>(sizeof(*resident_out)));
    resident_out->opaque = rm;
    return QWN_CUDA_STATUS_OK;
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_resident_destroy(
    QwnCudaContextHandle *handle, QwnCudaResidentHandle *resident) {
    RuntimeContext *ctx = context_from(handle);
    ResidentModelGpu *rm = resident_from(resident);
    if (!ctx || !rm) return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(g_mutex);
    cudaSetDevice(ctx->device);
    auto it = std::find(ctx->models.begin(), ctx->models.end(), rm);
    if (it != ctx->models.end()) ctx->models.erase(it);
    free_resident_model(ctx, rm);
    resident->opaque = nullptr;
    return QWN_CUDA_STATUS_OK;
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_resident_reset(
    QwnCudaContextHandle *handle, QwnCudaResidentHandle *resident) {
    RuntimeContext *ctx = context_from(handle);
    ResidentModelGpu *rm = resident_from(resident);
    if (!ctx || !rm) return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(g_mutex);
    cudaSetDevice(ctx->device);
    rm->position = 0u;
    for (ResidentLayerGpu &l : rm->layer_gpu) {
        if (l.is_ssm) {
            if (l.ssm_state && l.ssm_state_bytes)
                cudaMemsetAsync(l.ssm_state, 0, static_cast<std::size_t>(l.ssm_state_bytes), ctx->stream);
            if (l.ssm_conv_state && l.ssm_conv_bytes)
                cudaMemsetAsync(l.ssm_conv_state, 0, static_cast<std::size_t>(l.ssm_conv_bytes), ctx->stream);
        }
    }
    return cudaStreamSynchronize(ctx->stream) == cudaSuccess ? QWN_CUDA_STATUS_OK
                                                           : QWN_CUDA_STATUS_RUNTIME_ERROR;
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_resident_prefill(
    QwnCudaContextHandle *handle, QwnCudaResidentHandle *resident,
    const int32_t *tokens, std::uint32_t count, std::uint32_t max_layers,
    std::int32_t compute_logits, float *host_logits, std::int32_t *out_next_token,
    QwnCudaTelemetry *telemetry) {
    RuntimeContext *ctx = context_from(handle);
    ResidentModelGpu *rm = resident_from(resident);
    if (!ctx || !rm || !tokens || count == 0u ||
        rm->position + count > rm->max_ctx) {
        set_error("invalid GPU-resident prefill call");
        return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    if (cudaSetDevice(ctx->device) != cudaSuccess) return QWN_CUDA_STATUS_RUNTIME_ERROR;
    const std::uint32_t D = rm->hidden;
    const std::uint32_t chunk_cap = rm->max_prefill_batch;
    int32_t *d_all_tokens = nullptr;
    if (count > chunk_cap) {
        const std::size_t all_bytes = static_cast<std::size_t>(count) * sizeof(int32_t);
        if (cudaMalloc(reinterpret_cast<void **>(&d_all_tokens), all_bytes) != cudaSuccess ||
            cudaMemcpy(d_all_tokens, tokens, all_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            if (d_all_tokens) cudaFree(d_all_tokens);
            set_cuda_error("prefill bulk token upload", cudaGetLastError());
            return QWN_CUDA_STATUS_RUNTIME_ERROR;
        }
    }

    for (std::uint32_t off = 0u; off < count; off += chunk_cap) {
        const std::uint32_t n = qwn_min_u32(chunk_cap, count - off);
        const int32_t *chunk_dev_tokens = rm->d_tokens;
        if (d_all_tokens) {
            chunk_dev_tokens = d_all_tokens + off;
        } else {
            std::memcpy(rm->h_tokens_pin, tokens + off, static_cast<std::size_t>(n) * sizeof(int32_t));
            if (cudaMemcpyAsync(rm->d_tokens, rm->h_tokens_pin,
                                static_cast<std::size_t>(n) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
                set_cuda_error("prefill token upload", cudaGetLastError());
                return QWN_CUDA_STATUS_RUNTIME_ERROR;
            }
        }
        k_embed_lookup<<<dim3((D + 255u) / 256u, n), 256, 0, ctx->stream>>>(
            static_cast<const std::uint8_t *>(rm->embed.device), rm->embed.dtype,
            rm->embed.row_bytes, D, chunk_dev_tokens, n, rm->d_x);
        ctx->telemetry.gpu_kernel_launch_count++;

        resident_run_layers_async(ctx, rm, n, rm->position, nullptr, 0u, max_layers);
        rm->position += n;

        const bool is_last_chunk = (off + n == count);
        if (is_last_chunk && (compute_logits || out_next_token)) {
            const float *last_x = rm->d_x + static_cast<std::uint64_t>(n - 1u) * D;
            k_rmsnorm<<<1, 256, 0, ctx->stream>>>(
                last_x, rm->final_norm, rm->d_xb, 1u, D, rm->rms_eps);
            gpu_linear_async(ctx, rm, rm->lm_head, rm->d_xb, 1u, rm->d_logits);
            ctx->telemetry.gpu_kernel_launch_count++;
            if (out_next_token) {
                const std::uint32_t st_blocks = qwn_min_u32(256u, (rm->vocab + 255u) / 256u);
                k_argmax_stage1<<<st_blocks, 256, 0, ctx->stream>>>(
                    rm->d_logits, rm->vocab, rm->d_stage_val, rm->d_stage_idx);
                k_argmax_stage2<<<1, 256, 0, ctx->stream>>>(
                    rm->d_stage_val, rm->d_stage_idx, st_blocks, rm->d_token_out);
                ctx->telemetry.gpu_kernel_launch_count += 2u;
                cudaMemcpyAsync(rm->h_token_out_pin, rm->d_token_out,
                                sizeof(int32_t), cudaMemcpyDeviceToHost, ctx->stream);
            }
            if (compute_logits && host_logits) {
                const std::size_t out_bytes = static_cast<std::size_t>(rm->vocab) * sizeof(float);
                if (ensure_host_staging(ctx, 0, out_bytes) == QWN_CUDA_STATUS_OK) {
                    cudaMemcpyAsync(ctx->host_output, rm->d_logits, out_bytes,
                                    cudaMemcpyDeviceToHost, ctx->stream);
                } else {
                    cudaMemcpyAsync(host_logits, rm->d_logits, out_bytes,
                                    cudaMemcpyDeviceToHost, ctx->stream);
                }
            }
        }
    }
    if (cudaGetLastError() != cudaSuccess ||
        cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        if (d_all_tokens) cudaFree(d_all_tokens);
        set_cuda_error("GPU-resident prefill sync", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    if (d_all_tokens) cudaFree(d_all_tokens);
    if (out_next_token) *out_next_token = *rm->h_token_out_pin;
    if (compute_logits && host_logits && ctx->host_output_capacity >=
        static_cast<std::size_t>(rm->vocab) * sizeof(float)) {
        std::memcpy(host_logits, ctx->host_output,
                    static_cast<std::size_t>(rm->vocab) * sizeof(float));
    }
    sync_resident_telemetry(ctx, rm, telemetry);
    return QWN_CUDA_STATUS_OK;
}

static int resident_step_common(RuntimeContext *ctx, ResidentModelGpu *rm,
                                int32_t token, std::uint32_t max_layers,
                                int32_t checkpoint1, int32_t checkpoint2,
                                float think_threshold, float think_temp,
                                bool want_logits, float *host_logits,
                                std::int32_t *out_next_token,
                                std::int32_t *out_exit_layer,
                                float *out_confidence,
                                QwnCudaTelemetry *telemetry) {
    if (cudaSetDevice(ctx->device) != cudaSuccess) return QWN_CUDA_STATUS_RUNTIME_ERROR;
    const std::uint32_t D = rm->hidden;
    const std::uint32_t run_layers = max_layers < rm->layers ? max_layers : rm->layers;
    const std::uint32_t pos = rm->position;

    const bool fast_graph_eligible =
        rm->use_cuda_graph &&
        checkpoint1 < 0 && checkpoint2 < 0 && !out_confidence &&
        run_layers > 0u &&
        (!want_logits || (host_logits != nullptr &&
                          ensure_host_staging(ctx, 0, static_cast<std::size_t>(rm->vocab) * sizeof(float)) == QWN_CUDA_STATUS_OK));

    if (fast_graph_eligible) {
        *rm->h_tokens_pin = token;
        *rm->h_pos_pin = pos;
        cudaGraphExec_t &cached_exec = want_logits ? rm->graph_logits : rm->graph_greedy;
        std::uint32_t &cached_layers = want_logits ? rm->graph_logits_layers : rm->graph_greedy_layers;
        if (cached_exec && (cached_layers != run_layers ||
            (want_logits && rm->graph_logits_host_ptr != ctx->host_output))) {
            cudaGraphExecDestroy(cached_exec);
            cached_exec = nullptr;
            cached_layers = 0u;
        }
        if (!cached_exec) {
            const std::uint64_t m0 = ctx->telemetry.gpu_matmul_count;
            const std::uint64_t l0 = ctx->telemetry.gpu_kernel_launch_count;
            const std::uint64_t k0 = ctx->telemetry.kv_cache_kernel_count;
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                cudaMemcpyAsync(rm->d_tokens, rm->h_tokens_pin, sizeof(int32_t),
                                cudaMemcpyHostToDevice, ctx->stream);
                cudaMemcpyAsync(rm->d_pos, rm->h_pos_pin, sizeof(std::uint32_t),
                                cudaMemcpyHostToDevice, ctx->stream);
                k_embed_lookup<<<dim3((D + 255u) / 256u, 1), 256, 0, ctx->stream>>>(
                    static_cast<const std::uint8_t *>(rm->embed.device), rm->embed.dtype,
                    rm->embed.row_bytes, D, rm->d_tokens, 1u, rm->d_x);
                ctx->telemetry.gpu_kernel_launch_count++;
                resident_run_layers_async(ctx, rm, 1u, 0u, rm->d_pos, 0u, run_layers);
                k_rmsnorm<<<1, 256, 0, ctx->stream>>>(rm->d_x, rm->final_norm, rm->d_xb, 1u, D, rm->rms_eps);
                gpu_linear_async(ctx, rm, rm->lm_head, rm->d_xb, 1u, rm->d_logits);
                ctx->telemetry.gpu_kernel_launch_count++;
                if (out_next_token) {
                    const std::uint32_t st_blocks = qwn_min_u32(256u, (rm->vocab + 255u) / 256u);
                    k_argmax_stage1<<<st_blocks, 256, 0, ctx->stream>>>(
                        rm->d_logits, rm->vocab, rm->d_stage_val, rm->d_stage_idx);
                    k_argmax_stage2<<<1, 256, 0, ctx->stream>>>(
                        rm->d_stage_val, rm->d_stage_idx, st_blocks, rm->d_token_out);
                    cudaMemcpyAsync(rm->h_token_out_pin, rm->d_token_out, sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, ctx->stream);
                    ctx->telemetry.gpu_kernel_launch_count += 2u;
                }
                if (want_logits) {
                    cudaMemcpyAsync(ctx->host_output, rm->d_logits,
                                    static_cast<std::size_t>(rm->vocab) * sizeof(float),
                                    cudaMemcpyDeviceToHost, ctx->stream);
                }
                if (cudaStreamEndCapture(ctx->stream, &graph) == cudaSuccess && graph != nullptr) {
                    if (cudaGraphInstantiate(&cached_exec, graph, 0) == cudaSuccess) {
                        cached_layers = run_layers;
                        if (want_logits) rm->graph_logits_host_ptr = ctx->host_output;
                        rm->per_token_matmuls = ctx->telemetry.gpu_matmul_count - m0;
                        rm->per_token_launches = ctx->telemetry.gpu_kernel_launch_count - l0;
                        rm->per_token_kv_kernels = ctx->telemetry.kv_cache_kernel_count - k0;
                    }
                    cudaGraphDestroy(graph);
                }
            }
            if (!cached_exec) {
                rm->use_cuda_graph = false;
                cudaGetLastError();
            } else {
                if (cudaGraphLaunch(cached_exec, ctx->stream) != cudaSuccess ||
                    cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
                    set_cuda_error("GPU-resident graph first launch sync", cudaGetLastError());
                    return QWN_CUDA_STATUS_RUNTIME_ERROR;
                }
                rm->position++;
                if (out_next_token) *out_next_token = *rm->h_token_out_pin;
                if (out_exit_layer) *out_exit_layer = static_cast<int32_t>(run_layers - 1u);
                if (want_logits && host_logits) {
                    std::memcpy(host_logits, ctx->host_output,
                                static_cast<std::size_t>(rm->vocab) * sizeof(float));
                }
                sync_resident_telemetry(ctx, rm, telemetry);
                return QWN_CUDA_STATUS_OK;
            }
        } else {
            if (cudaGraphLaunch(cached_exec, ctx->stream) != cudaSuccess ||
                cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
                set_cuda_error("GPU-resident graph launch sync", cudaGetLastError());
                return QWN_CUDA_STATUS_RUNTIME_ERROR;
            }
            ctx->telemetry.gpu_matmul_count += rm->per_token_matmuls;
            ctx->telemetry.gpu_projection_count += rm->per_token_matmuls;
            ctx->telemetry.gpu_kernel_launch_count += rm->per_token_launches;
            ctx->telemetry.kv_cache_kernel_count += rm->per_token_kv_kernels;
            rm->position++;
            if (out_next_token) *out_next_token = *rm->h_token_out_pin;
            if (out_exit_layer) *out_exit_layer = static_cast<int32_t>(run_layers - 1u);
            if (want_logits && host_logits) {
                std::memcpy(host_logits, ctx->host_output,
                            static_cast<std::size_t>(rm->vocab) * sizeof(float));
            }
            sync_resident_telemetry(ctx, rm, telemetry);
            return QWN_CUDA_STATUS_OK;
        }
    }

    *rm->h_tokens_pin = token;
    cudaMemcpyAsync(rm->d_tokens, rm->h_tokens_pin, sizeof(int32_t),
                    cudaMemcpyHostToDevice, ctx->stream);
    k_embed_lookup<<<dim3((D + 255u) / 256u, 1), 256, 0, ctx->stream>>>(
        static_cast<const std::uint8_t *>(rm->embed.device), rm->embed.dtype,
        rm->embed.row_bytes, D, rm->d_tokens, 1u, rm->d_x);
    ctx->telemetry.gpu_kernel_launch_count++;

    int32_t exit_layer = static_cast<int32_t>(run_layers - 1u);
    float last_conf = 0.0f;

    std::uint32_t cur_layer = 0u;
    const std::int32_t cps[2] = {checkpoint1, checkpoint2};
    for (int cp_i = 0; cp_i < 2; cp_i++) {
        const std::int32_t cp = cps[cp_i];
        if (cp >= 0 && static_cast<std::uint32_t>(cp) + 1u < run_layers &&
            static_cast<std::uint32_t>(cp) >= cur_layer) {
            resident_run_layers_async(ctx, rm, 1u, pos, nullptr, cur_layer, static_cast<std::uint32_t>(cp) + 1u);
            cur_layer = static_cast<std::uint32_t>(cp) + 1u;
            /* Evaluate early-exit confidence at checkpoint */
            k_rmsnorm<<<1, 256, 0, ctx->stream>>>(rm->d_x, rm->final_norm, rm->d_xb, 1u, D, rm->rms_eps);
            gpu_linear_async(ctx, rm, rm->lm_head, rm->d_xb, 1u, rm->d_logits);
            k_thinking_confidence<<<1, 256, 0, ctx->stream>>>(
                rm->d_logits, rm->vocab, think_temp, rm->d_conf_out, rm->d_token_out);
            cudaMemcpyAsync(rm->h_conf_out_pin, rm->d_conf_out, sizeof(float), cudaMemcpyDeviceToHost, ctx->stream);
            cudaMemcpyAsync(rm->h_token_out_pin, rm->d_token_out, sizeof(int32_t), cudaMemcpyDeviceToHost, ctx->stream);
            if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) return QWN_CUDA_STATUS_RUNTIME_ERROR;
            last_conf = *rm->h_conf_out_pin;
            if (last_conf >= think_threshold) {
                exit_layer = cp;
                rm->position++;
                if (want_logits && host_logits) {
                    const std::size_t out_bytes = static_cast<std::size_t>(rm->vocab) * sizeof(float);
                    if (ensure_host_staging(ctx, 0, out_bytes) == QWN_CUDA_STATUS_OK &&
                        cudaMemcpyAsync(ctx->host_output, rm->d_logits, out_bytes, cudaMemcpyDeviceToHost, ctx->stream) == cudaSuccess &&
                        cudaStreamSynchronize(ctx->stream) == cudaSuccess) {
                        std::memcpy(host_logits, ctx->host_output, out_bytes);
                    } else {
                        cudaMemcpy(host_logits, rm->d_logits, out_bytes, cudaMemcpyDeviceToHost);
                    }
                }
                if (out_next_token) *out_next_token = *rm->h_token_out_pin;
                if (out_exit_layer) *out_exit_layer = exit_layer;
                if (out_confidence) *out_confidence = last_conf;
                sync_resident_telemetry(ctx, rm, telemetry);
                return QWN_CUDA_STATUS_OK;
            }
        }
    }

    /* Common fast path: zero host sync from cur_layer through LM head + argmax */
    if (cur_layer < run_layers)
        resident_run_layers_async(ctx, rm, 1u, pos, nullptr, cur_layer, run_layers);

    k_rmsnorm<<<1, 256, 0, ctx->stream>>>(rm->d_x, rm->final_norm, rm->d_xb, 1u, D, rm->rms_eps);
    gpu_linear_async(ctx, rm, rm->lm_head, rm->d_xb, 1u, rm->d_logits);
    ctx->telemetry.gpu_kernel_launch_count++;

    if (out_next_token && !out_confidence) {
        const std::uint32_t st_blocks = qwn_min_u32(256u, (rm->vocab + 255u) / 256u);
        k_argmax_stage1<<<st_blocks, 256, 0, ctx->stream>>>(
            rm->d_logits, rm->vocab, rm->d_stage_val, rm->d_stage_idx);
        k_argmax_stage2<<<1, 256, 0, ctx->stream>>>(
            rm->d_stage_val, rm->d_stage_idx, st_blocks, rm->d_token_out);
        cudaMemcpyAsync(rm->h_token_out_pin, rm->d_token_out, sizeof(int32_t),
                        cudaMemcpyDeviceToHost, ctx->stream);
        ctx->telemetry.gpu_kernel_launch_count += 2u;
    } else if (out_confidence) {
        k_thinking_confidence<<<1, 256, 0, ctx->stream>>>(
            rm->d_logits, rm->vocab, think_temp, rm->d_conf_out, rm->d_token_out);
        cudaMemcpyAsync(rm->h_conf_out_pin, rm->d_conf_out, sizeof(float),
                        cudaMemcpyDeviceToHost, ctx->stream);
        if (out_next_token)
            cudaMemcpyAsync(rm->h_token_out_pin, rm->d_token_out, sizeof(int32_t),
                            cudaMemcpyDeviceToHost, ctx->stream);
        ctx->telemetry.gpu_kernel_launch_count++;
    }

    if (want_logits && host_logits) {
        const std::size_t out_bytes = static_cast<std::size_t>(rm->vocab) * sizeof(float);
        if (ensure_host_staging(ctx, 0, out_bytes) == QWN_CUDA_STATUS_OK)
            cudaMemcpyAsync(ctx->host_output, rm->d_logits, out_bytes, cudaMemcpyDeviceToHost, ctx->stream);
        else
            cudaMemcpyAsync(host_logits, rm->d_logits, out_bytes, cudaMemcpyDeviceToHost, ctx->stream);
    }

    if (cudaGetLastError() != cudaSuccess ||
        cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        set_cuda_error("GPU-resident forward sync", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    rm->position++;
    if (out_next_token) *out_next_token = *rm->h_token_out_pin;
    if (out_confidence) *out_confidence = *rm->h_conf_out_pin;
    if (out_exit_layer) *out_exit_layer = exit_layer;
    if (want_logits && host_logits &&
        ctx->host_output_capacity >= static_cast<std::size_t>(rm->vocab) * sizeof(float)) {
        std::memcpy(host_logits, ctx->host_output,
                    static_cast<std::size_t>(rm->vocab) * sizeof(float));
    }
    sync_resident_telemetry(ctx, rm, telemetry);
    return QWN_CUDA_STATUS_OK;
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_resident_forward(
    QwnCudaContextHandle *handle, QwnCudaResidentHandle *resident,
    std::int32_t token, std::uint32_t max_layers,
    std::int32_t checkpoint1, std::int32_t checkpoint2,
    float think_threshold, float think_temp, float *host_logits,
    std::int32_t *out_exit_layer, float *out_confidence,
    QwnCudaTelemetry *telemetry) {
    RuntimeContext *ctx = context_from(handle);
    ResidentModelGpu *rm = resident_from(resident);
    if (!ctx || !rm || !host_logits || token < 0 ||
        static_cast<std::uint32_t>(token) >= rm->vocab || rm->position >= rm->max_ctx)
        return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(g_mutex);
    return resident_step_common(ctx, rm, token, max_layers, checkpoint1, checkpoint2,
                                think_threshold, think_temp, true, host_logits,
                                nullptr, out_exit_layer, out_confidence, telemetry);
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_resident_forward_greedy(
    QwnCudaContextHandle *handle, QwnCudaResidentHandle *resident,
    std::int32_t token, std::uint32_t max_layers,
    std::int32_t checkpoint1, std::int32_t checkpoint2,
    float think_threshold, float think_temp, std::int32_t *out_next_token,
    std::int32_t *out_exit_layer, float *out_confidence,
    QwnCudaTelemetry *telemetry) {
    RuntimeContext *ctx = context_from(handle);
    ResidentModelGpu *rm = resident_from(resident);
    if (!ctx || !rm || !out_next_token || token < 0 ||
        static_cast<std::uint32_t>(token) >= rm->vocab || rm->position >= rm->max_ctx)
        return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(g_mutex);
    return resident_step_common(ctx, rm, token, max_layers, checkpoint1, checkpoint2,
                                think_threshold, think_temp, false, nullptr,
                                out_next_token, out_exit_layer, out_confidence, telemetry);
}

static int ensure_spec_buffers(ResidentModelGpu *rm) {
    if (!rm->spec_buffers_allocated) {
        const std::size_t vlog_bytes =
            static_cast<std::size_t>(QWN_CUDA_SPEC_MAX_BATCH) * rm->vocab * sizeof(float);
        const std::size_t stage_elems =
            static_cast<std::size_t>(QWN_CUDA_SPEC_MAX_BATCH) * 256u;
        if (cudaMalloc(reinterpret_cast<void **>(&rm->d_verify_logits), vlog_bytes) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_verify_stage_val), stage_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_verify_stage_idx), stage_elems * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_verify_tokens_out),
                       QWN_CUDA_SPEC_MAX_BATCH * sizeof(int32_t)) != cudaSuccess ||
            cudaMallocHost(reinterpret_cast<void **>(&rm->h_verify_tokens_pin),
                           QWN_CUDA_SPEC_MAX_BATCH * sizeof(int32_t)) != cudaSuccess) {
            return QWN_CUDA_STATUS_OUT_OF_MEMORY;
        }
        for (ResidentLayerGpu &l : rm->layer_gpu) {
            if (!l.is_ssm) continue;
            if ((l.ssm_state_bytes && cudaMalloc(reinterpret_cast<void **>(&l.ssm_state_cp),
                                                 static_cast<std::size_t>(l.ssm_state_bytes)) != cudaSuccess) ||
                (l.ssm_conv_bytes && cudaMalloc(reinterpret_cast<void **>(&l.ssm_conv_cp),
                                                static_cast<std::size_t>(l.ssm_conv_bytes)) != cudaSuccess) ||
                cudaMalloc(reinterpret_cast<void **>(&l.ssm_qkv_hist),
                           static_cast<std::size_t>(QWN_CUDA_SPEC_MAX_BATCH) * rm->ssm_inner * sizeof(float)) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void **>(&l.ssm_alpha_hist),
                           static_cast<std::size_t>(QWN_CUDA_SPEC_MAX_BATCH) * rm->ssm_groups * sizeof(float)) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void **>(&l.ssm_beta_hist),
                           static_cast<std::size_t>(QWN_CUDA_SPEC_MAX_BATCH) * rm->ssm_groups * sizeof(float)) != cudaSuccess) {
                return QWN_CUDA_STATUS_OUT_OF_MEMORY;
            }
        }
        rm->spec_buffers_allocated = true;
    }
    return QWN_CUDA_STATUS_OK;
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_resident_checkpoint_save(
    QwnCudaContextHandle *handle, QwnCudaResidentHandle *resident,
    std::uint32_t *out_position) {
    RuntimeContext *ctx = context_from(handle);
    ResidentModelGpu *rm = resident_from(resident);
    if (!ctx || !rm) return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (cudaSetDevice(ctx->device) != cudaSuccess) return QWN_CUDA_STATUS_RUNTIME_ERROR;
    int rc = ensure_spec_buffers(rm);
    if (rc != QWN_CUDA_STATUS_OK) return rc;

    rm->spec_cp_pos = rm->position;
    rm->spec_cp_valid = true;
    rm->spec_record_count = 0u;
    for (const ResidentLayerGpu &l : rm->layer_gpu) {
        if (!l.is_ssm) continue;
        if (l.ssm_state && l.ssm_state_cp && l.ssm_state_bytes) {
            cudaMemcpyAsync(l.ssm_state_cp, l.ssm_state,
                            static_cast<std::size_t>(l.ssm_state_bytes),
                            cudaMemcpyDeviceToDevice, ctx->stream);
        }
        if (l.ssm_conv_state && l.ssm_conv_cp && l.ssm_conv_bytes) {
            cudaMemcpyAsync(l.ssm_conv_cp, l.ssm_conv_state,
                            static_cast<std::size_t>(l.ssm_conv_bytes),
                            cudaMemcpyDeviceToDevice, ctx->stream);
        }
    }
    if (out_position) *out_position = rm->spec_cp_pos;
    return QWN_CUDA_STATUS_OK;
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_resident_checkpoint_restore(
    QwnCudaContextHandle *handle, QwnCudaResidentHandle *resident,
    std::uint32_t keep_tokens) {
    RuntimeContext *ctx = context_from(handle);
    ResidentModelGpu *rm = resident_from(resident);
    if (!ctx || !rm || !rm->spec_cp_valid) return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (cudaSetDevice(ctx->device) != cudaSuccess) return QWN_CUDA_STATUS_RUNTIME_ERROR;

    rm->position = rm->spec_cp_pos + keep_tokens;
    bool has_ssm = false;
    for (const ResidentLayerGpu &l : rm->layer_gpu) {
        if (l.is_ssm) { has_ssm = true; break; }
    }
    if (!has_ssm) return QWN_CUDA_STATUS_OK;

    const std::uint32_t inner = rm->ssm_inner;
    const std::uint32_t sd = rm->ssm_state;
    const std::uint32_t groups = rm->ssm_groups;
    const std::uint32_t ck = rm->ssm_conv_kernel;
    const std::uint32_t vdim = groups * sd;
    const std::uint32_t qk = (inner - vdim) / 2u;
    const std::uint32_t q_heads = qk / sd;

    for (const ResidentLayerGpu &l : rm->layer_gpu) {
        if (!l.is_ssm) continue;
        if (l.ssm_state && l.ssm_state_cp && l.ssm_state_bytes) {
            cudaMemcpyAsync(l.ssm_state, l.ssm_state_cp,
                            static_cast<std::size_t>(l.ssm_state_bytes),
                            cudaMemcpyDeviceToDevice, ctx->stream);
        }
        if (l.ssm_conv_state && l.ssm_conv_cp && l.ssm_conv_bytes) {
            cudaMemcpyAsync(l.ssm_conv_state, l.ssm_conv_cp,
                            static_cast<std::size_t>(l.ssm_conv_bytes),
                            cudaMemcpyDeviceToDevice, ctx->stream);
        }
        if (keep_tokens > 0u && keep_tokens <= rm->spec_record_count &&
            l.ssm_qkv_hist && l.ssm_alpha_hist && l.ssm_beta_hist) {
            cudaMemcpyAsync(rm->d_hidden, l.ssm_qkv_hist,
                            static_cast<std::size_t>(keep_tokens) * inner * sizeof(float),
                            cudaMemcpyDeviceToDevice, ctx->stream);
            k_gdn_conv_silu_batch<<<(inner + 255u) / 256u, 256, 0, ctx->stream>>>(
                rm->d_hidden, l.ssm_conv_state, l.ssm_conv, keep_tokens, inner, ck);
            k_gdn_l2norm_batch<<<dim3(q_heads * 2u, keep_tokens), 128, 0, ctx->stream>>>(
                rm->d_hidden, keep_tokens, inner, qk, q_heads, sd);
            k_gdn_recurrent_batch<<<dim3(groups, sd), 128, 0, ctx->stream>>>(
                rm->d_hidden, l.ssm_state, l.ssm_alpha_hist, l.ssm_beta_hist,
                l.ssm_a, l.ssm_dt, rm->d_ctx,
                keep_tokens, inner, qk, groups, q_heads, sd);
        }
    }
    return cudaStreamSynchronize(ctx->stream) == cudaSuccess ? QWN_CUDA_STATUS_OK
                                                           : QWN_CUDA_STATUS_RUNTIME_ERROR;
}

extern "C" QWN_CUDA_ABI_API int qwn_cuda_abi_resident_verify_greedy(
    QwnCudaContextHandle *handle, QwnCudaResidentHandle *resident,
    const int32_t *tokens, std::uint32_t count, std::uint32_t max_layers,
    std::int32_t record_ssm_history, std::int32_t *out_next_tokens,
    QwnCudaTelemetry *telemetry) {
    RuntimeContext *ctx = context_from(handle);
    ResidentModelGpu *rm = resident_from(resident);
    if (!ctx || !rm || !tokens || !out_next_tokens || count == 0u ||
        count > QWN_CUDA_SPEC_MAX_BATCH || count > rm->max_prefill_batch ||
        rm->position + count > rm->max_ctx) {
        return QWN_CUDA_STATUS_INVALID_ARGUMENT;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    if (cudaSetDevice(ctx->device) != cudaSuccess) return QWN_CUDA_STATUS_RUNTIME_ERROR;
    int rc = ensure_spec_buffers(rm);
    if (rc != QWN_CUDA_STATUS_OK) return rc;

    const std::uint32_t D = rm->hidden;
    const std::uint32_t run_layers = max_layers < rm->layers ? max_layers : rm->layers;
    std::memcpy(rm->h_tokens_pin, tokens, static_cast<std::size_t>(count) * sizeof(int32_t));
    if (cudaMemcpyAsync(rm->d_tokens, rm->h_tokens_pin,
                        static_cast<std::size_t>(count) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        set_cuda_error("speculative verify token upload", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    k_embed_lookup<<<dim3((D + 255u) / 256u, count), 256, 0, ctx->stream>>>(
        static_cast<const std::uint8_t *>(rm->embed.device), rm->embed.dtype,
        rm->embed.row_bytes, D, rm->d_tokens, count, rm->d_x);
    ctx->telemetry.gpu_kernel_launch_count++;

    resident_run_layers_async(ctx, rm, count, rm->position, nullptr, 0u, run_layers,
                              record_ssm_history != 0);
    rm->position += count;
    if (record_ssm_history) rm->spec_record_count = count;

    k_rmsnorm<<<count, 256, 0, ctx->stream>>>(rm->d_x, rm->final_norm, rm->d_xb, count, D, rm->rms_eps);
    gpu_linear_async(ctx, rm, rm->lm_head, rm->d_xb, count, rm->d_verify_logits);
    ctx->telemetry.gpu_kernel_launch_count++;

    const std::uint32_t st_blocks = qwn_min_u32(256u, (rm->vocab + 255u) / 256u);
    k_argmax_stage1_batch<<<dim3(st_blocks, count), 256, 0, ctx->stream>>>(
        rm->d_verify_logits, rm->vocab, rm->d_verify_stage_val, rm->d_verify_stage_idx, st_blocks);
    k_argmax_stage2_batch<<<count, 256, 0, ctx->stream>>>(
        rm->d_verify_stage_val, rm->d_verify_stage_idx, st_blocks, rm->d_verify_tokens_out);
    ctx->telemetry.gpu_kernel_launch_count += 2u;

    cudaMemcpyAsync(rm->h_verify_tokens_pin, rm->d_verify_tokens_out,
                    static_cast<std::size_t>(count) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, ctx->stream);
    if (cudaGetLastError() != cudaSuccess ||
        cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        set_cuda_error("speculative verify sync", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
    std::memcpy(out_next_tokens, rm->h_verify_tokens_pin,
                static_cast<std::size_t>(count) * sizeof(int32_t));
    sync_resident_telemetry(ctx, rm, telemetry);
    return QWN_CUDA_STATUS_OK;
}
