#include "qwn_cuda_abi.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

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

    /* CUDA Graph decode capture state */
    bool use_dp4a_q8 = true;
    bool use_cuda_graph = true;
    cudaGraphExec_t graph_greedy = nullptr;
    std::uint32_t graph_greedy_layers = 0;
    cudaGraphExec_t graph_logits = nullptr;
    std::uint32_t graph_logits_layers = 0;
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
 * Vectorized Q8_0 GEMV (fp16 scale + 32 int8 weights per block, fp32 input).
 * 8 threads per Q8_0 block (4 blocks = 128 elements per warp iteration), 4 warps/block.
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
    const std::uint32_t blk_in_warp = lane >> 3;
    const std::uint32_t sub = lane & 7u;
    float total = 0.0f;

    for (std::uint32_t block = blk_in_warp; block < blocks; block += 4u) {
        const std::uint32_t idx = block * 32u + sub * 4u;
        if (idx >= cols) break;
        const std::uint8_t *packed = row_ptr + static_cast<std::uint64_t>(block) * 34u;
        const float scale = half_to_float_u16(__ldg(reinterpret_cast<const std::uint16_t *>(packed)));
        const std::uint16_t wlo = __ldg(reinterpret_cast<const std::uint16_t *>(packed + 2u + sub * 4u));
        const std::uint16_t whi = __ldg(reinterpret_cast<const std::uint16_t *>(packed + 4u + sub * 4u));
        const float w0 = static_cast<float>(static_cast<std::int8_t>(wlo & 0xffu));
        const float w1 = static_cast<float>(static_cast<std::int8_t>(wlo >> 8));
        const float w2 = static_cast<float>(static_cast<std::int8_t>(whi & 0xffu));
        const float w3 = static_cast<float>(static_cast<std::int8_t>(whi >> 8));
        if (idx + 3u < cols) {
            float4 x4;
            if ((reinterpret_cast<std::uintptr_t>(input_ptr + idx) & 15u) == 0u) {
                x4 = *reinterpret_cast<const float4 *>(input_ptr + idx);
            } else {
                x4.x = __ldg(input_ptr + idx);
                x4.y = __ldg(input_ptr + idx + 1u);
                x4.z = __ldg(input_ptr + idx + 2u);
                x4.w = __ldg(input_ptr + idx + 3u);
            }
            total += scale * (w0 * x4.x + w1 * x4.y + w2 * x4.z + w3 * x4.w);
        } else {
            float partial = w0 * __ldg(input_ptr + idx);
            if (idx + 1u < cols) partial += w1 * __ldg(input_ptr + idx + 1u);
            if (idx + 2u < cols) partial += w2 * __ldg(input_ptr + idx + 2u);
            total += scale * partial;
        }
    }
    total = warp_sum_f32(total);
    if (lane == 0u)
        output[static_cast<std::uint64_t>(token) * output_stride + row] = total;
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

__global__ void k_rope_batch(float *vec, const float *cos_tab, const float *sin_tab,
                             std::uint32_t start_pos, std::uint32_t batch,
                             std::uint32_t heads, std::uint32_t stride,
                             std::uint32_t rotary_dim, std::uint32_t rope_half,
                             std::uint32_t max_ctx, float theta) {
    const std::uint32_t h = blockIdx.x;
    const std::uint32_t b = blockIdx.y;
    if (h >= heads || b >= batch) return;
    const std::uint32_t pos = start_pos + b;
    const std::uint32_t half = rotary_dim >> 1;
    float *row = vec + (static_cast<std::uint64_t>(b) * heads + h) * stride;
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
                                 std::uint32_t start_pos, std::uint32_t batch,
                                 std::uint32_t kv_dim) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t b = blockIdx.y;
    if (b >= batch || i >= kv_dim) return;
    const std::uint64_t src_off = static_cast<std::uint64_t>(b) * kv_dim + i;
    const std::uint64_t dst_off = static_cast<std::uint64_t>(start_pos + b) * kv_dim + i;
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
    const std::uint32_t pos_max = start_pos + b;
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
        cudaFree(l.kv_k_cache); cudaFree(l.kv_v_cache);
        cudaFree(l.ssm_a); cudaFree(l.ssm_dt); cudaFree(l.ssm_norm); cudaFree(l.ssm_conv);
        cudaFree(l.ssm_qkv.device); cudaFree(l.ssm_gate.device);
        cudaFree(l.ssm_alpha.device); cudaFree(l.ssm_beta.device); cudaFree(l.ssm_out.device);
        cudaFree(l.ssm_state); cudaFree(l.ssm_conv_state);
    }
    cudaFree(rm->d_tokens); cudaFree(rm->d_x); cudaFree(rm->d_xb);
    cudaFree(rm->d_hidden); cudaFree(rm->d_q); cudaFree(rm->d_gate); cudaFree(rm->d_up);
    cudaFree(rm->d_k); cudaFree(rm->d_v); cudaFree(rm->d_ctx);
    cudaFree(rm->d_q8); cudaFree(rm->d_q8_scale); cudaFree(rm->d_logits);
    cudaFree(rm->d_stage_val); cudaFree(rm->d_stage_idx);
    cudaFree(rm->d_token_out); cudaFree(rm->d_conf_out);
    if (rm->h_tokens_pin) cudaFreeHost(rm->h_tokens_pin);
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

void gpu_linear_async(RuntimeContext *ctx, ResidentModelGpu *rm,
                      const ResidentTensor &w, const float *d_in,
                      std::uint32_t batch, float *d_out,
                      const float **q8_src = nullptr,
                      std::uint32_t *q8_cols = nullptr) {
    const std::uint32_t in = w.cols;
    const std::uint32_t out = w.rows;
    if (w.dtype == QWN_CUDA_TENSOR_Q8_0_34) {
        if (batch > 1u) {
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
        const dim3 grid((out + 3u) / 4u, batch, 1);
        q4_0_gemv_q8<<<grid, 128, 0, ctx->stream>>>(
            static_cast<const std::uint8_t *>(w.device), rm->d_q8,
            0.0f, rm->d_q8_scale, d_out, batch, out, in, rm->padded_k, out, w.row_bytes);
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
                              std::uint32_t start_layer, std::uint32_t end_layer) {
    const std::uint32_t D = rm->hidden;
    const std::uint32_t H = rm->heads;
    const std::uint32_t HK = rm->kv_heads;
    const std::uint32_t stop = end_layer < rm->layers ? end_layer : rm->layers;

    for (std::uint32_t l = start_layer; l < stop; l++) {
        const ResidentLayerGpu &lt = rm->layer_gpu[l];
        const float *q8_src = nullptr;
        std::uint32_t q8_cols = 0u;
        k_rmsnorm<<<batch, 256, 0, ctx->stream>>>(
            rm->d_x, lt.input_norm, rm->d_xb, batch, D, rm->rms_eps);
        ctx->telemetry.gpu_kernel_launch_count++;

        if (lt.is_ssm) {
            const std::uint32_t inner = rm->ssm_inner;
            const std::uint32_t sd = rm->ssm_state;
            const std::uint32_t groups = rm->ssm_groups;
            const std::uint32_t ck = rm->ssm_conv_kernel;
            const std::uint32_t vdim = groups * sd;
            const std::uint32_t qk = (inner - vdim) / 2u;
            const std::uint32_t q_heads = qk / sd;

            gpu_linear_async(ctx, rm, lt.ssm_qkv, rm->d_xb, batch, rm->d_hidden, &q8_src, &q8_cols);
            gpu_linear_async(ctx, rm, lt.ssm_gate, rm->d_xb, batch, rm->d_gate, &q8_src, &q8_cols);
            gpu_linear_async(ctx, rm, lt.ssm_alpha, rm->d_xb, batch, rm->d_k, &q8_src, &q8_cols);
            gpu_linear_async(ctx, rm, lt.ssm_beta, rm->d_xb, batch, rm->d_v, &q8_src, &q8_cols);

            k_gdn_conv_silu_batch<<<(inner + 255u) / 256u, 256, 0, ctx->stream>>>(
                rm->d_hidden, lt.ssm_conv_state, lt.ssm_conv, batch, inner, ck);
            k_gdn_l2norm_batch<<<dim3(q_heads * 2u, batch), 128, 0, ctx->stream>>>(
                rm->d_hidden, batch, inner, qk, q_heads, sd);
            k_gdn_recurrent_batch<<<dim3(groups, sd), 128, 0, ctx->stream>>>(
                rm->d_hidden, lt.ssm_state, rm->d_k, rm->d_v,
                lt.ssm_a, lt.ssm_dt, rm->d_ctx,
                batch, inner, qk, groups, q_heads, sd);
            k_gdn_norm_gate_batch<<<dim3(groups, batch), 128, 0, ctx->stream>>>(
                rm->d_ctx, rm->d_gate, lt.ssm_norm, batch, groups, sd, rm->rms_eps);
            q8_src = nullptr;
            gpu_linear_async(ctx, rm, lt.ssm_out, rm->d_ctx, batch, rm->d_xb, &q8_src, &q8_cols);
            k_vec_add_bias<<<dim3((D + 255u) / 256u, batch), 256, 0, ctx->stream>>>(
                rm->d_x, rm->d_xb, lt.o_bias, batch, D);
            ctx->telemetry.gpu_kernel_launch_count += 5u;
        } else {
            const std::uint32_t Q = lt.q_out;
            const std::uint32_t KV = lt.k_out;
            const std::uint32_t hd = (Q && H) ? (Q / H) : rm->head_dim;
            const std::uint32_t has_gate = (lt.q_gate_out == Q) ? 1u : 0u;

            gpu_linear_async(ctx, rm, lt.q_proj, rm->d_xb, batch, rm->d_hidden, &q8_src, &q8_cols);
            gpu_linear_async(ctx, rm, lt.k_proj, rm->d_xb, batch, rm->d_k, &q8_src, &q8_cols);
            gpu_linear_async(ctx, rm, lt.v_proj, rm->d_xb, batch, rm->d_v, &q8_src, &q8_cols);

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
                k_rope_batch<<<dim3(H, batch), rope_threads, 0, ctx->stream>>>(
                    rm->d_q, rm->rope_cos, rm->rope_sin, start_pos, batch, H,
                    hd, lt.rope_dim, rm->rope_half, rm->max_ctx, rm->rope_theta);
                k_rope_batch<<<dim3(HK, batch), rope_threads, 0, ctx->stream>>>(
                    rm->d_k, rm->rope_cos, rm->rope_sin, start_pos, batch, HK,
                    hd, lt.rope_dim, rm->rope_half, rm->max_ctx, rm->rope_theta);
            }
            k_kv_append_fp16<<<dim3((KV + 255u) / 256u, batch), 256, 0, ctx->stream>>>(
                rm->d_k, rm->d_v, lt.kv_k_cache, lt.kv_v_cache, start_pos, batch, KV);
            k_attention_fp16_online<<<dim3(H, batch), 256, 0, ctx->stream>>>(
                rm->d_q, lt.kv_k_cache, lt.kv_v_cache, rm->d_gate, rm->d_ctx,
                start_pos, batch, H, HK, hd, rsqrtf(static_cast<float>(hd)), has_gate);
            q8_src = nullptr;
            gpu_linear_async(ctx, rm, lt.o_proj, rm->d_ctx, batch, rm->d_xb, &q8_src, &q8_cols);
            k_vec_add_bias<<<dim3((D + 255u) / 256u, batch), 256, 0, ctx->stream>>>(
                rm->d_x, rm->d_xb, lt.o_bias, batch, D);
            ctx->telemetry.kv_cache_kernel_count += 2u * batch;
            ctx->telemetry.gpu_kernel_launch_count += 6u;
        }

        const std::uint32_t I = lt.ffn_out;
        q8_src = nullptr;
        k_rmsnorm<<<batch, 256, 0, ctx->stream>>>(
            rm->d_x, lt.post_norm, rm->d_xb, batch, D, rm->rms_eps);
        gpu_linear_async(ctx, rm, lt.gate_proj, rm->d_xb, batch, rm->d_gate, &q8_src, &q8_cols);
        gpu_linear_async(ctx, rm, lt.up_proj, rm->d_xb, batch, rm->d_up, &q8_src, &q8_cols);
        const std::uint32_t ffn_elems = batch * I;
        k_swiglu<<<(ffn_elems + 255u) / 256u, 256, 0, ctx->stream>>>(
            rm->d_gate, rm->d_up, rm->d_hidden, ffn_elems);
        q8_src = nullptr;
        gpu_linear_async(ctx, rm, lt.down_proj, rm->d_hidden, batch, rm->d_xb, &q8_src, &q8_cols);
        k_vec_add_bias<<<dim3((D + 255u) / 256u, batch), 256, 0, ctx->stream>>>(
            rm->d_x, rm->d_xb, nullptr, batch, D);
        ctx->telemetry.gpu_kernel_launch_count += 3u;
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
                            QWN_CUDA_CAP_RESIDENT_FORWARD;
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
        const QwnCudaTensorUpload *fws[3] = {&ld.gate_proj, &ld.up_proj, &ld.down_proj};
        for (const auto *w : fws) {
            if (compute_tensor_layout(*w, false, b, rb) != QWN_CUDA_STATUS_OK) return QWN_CUDA_STATUS_UNSUPPORTED;
            need_bytes += b;
            max_k_in = std::max(max_k_in, w->cols);
        }
        max_i = std::max(max_i, ld.ffn_out);
    }
    const std::uint32_t max_hidden_w = std::max({max_i, max_q_proj, desc->ssm_inner});
    const std::uint32_t vdim = desc->ssm_groups * desc->ssm_state;
    const std::uint32_t padded_k = (max_k_in + 255u) & ~255u;
    const std::uint64_t scratch_bytes =
        static_cast<std::uint64_t>(BMAX) * sizeof(float) * (
            2u * D + max_hidden_w + max_q + std::max(max_i, max_q) + max_i +
            2u * std::max(max_kv, desc->ssm_groups) + std::max(max_q, vdim) + 4u) +
        static_cast<std::uint64_t>(BMAX) * padded_k +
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
        if (rc == QWN_CUDA_STATUS_OK) rc = upload_tensor_async(ctx, rm, src.gate_proj, false, dst.gate_proj);
        if (rc == QWN_CUDA_STATUS_OK) rc = upload_tensor_async(ctx, rm, src.up_proj, false, dst.up_proj);
        if (rc == QWN_CUDA_STATUS_OK) rc = upload_tensor_async(ctx, rm, src.down_proj, false, dst.down_proj);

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
            cudaMalloc(reinterpret_cast<void **>(&rm->d_logits), static_cast<std::size_t>(desc->vocab) * sizeof(float)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_stage_val), max_stage_blocks * sizeof(float)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_stage_idx), max_stage_blocks * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_token_out), sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&rm->d_conf_out), sizeof(float)) != cudaSuccess ||
            cudaMallocHost(reinterpret_cast<void **>(&rm->h_tokens_pin), static_cast<std::size_t>(BMAX) * sizeof(int32_t)) != cudaSuccess ||
            cudaMallocHost(reinterpret_cast<void **>(&rm->h_token_out_pin), sizeof(int32_t)) != cudaSuccess ||
            cudaMallocHost(reinterpret_cast<void **>(&rm->h_conf_out_pin), sizeof(float)) != cudaSuccess)
            rc = QWN_CUDA_STATUS_OUT_OF_MEMORY;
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

    for (std::uint32_t off = 0u; off < count; off += chunk_cap) {
        const std::uint32_t n = qwn_min_u32(chunk_cap, count - off);
        std::memcpy(rm->h_tokens_pin, tokens + off, static_cast<std::size_t>(n) * sizeof(int32_t));
        if (cudaMemcpyAsync(rm->d_tokens, rm->h_tokens_pin,
                            static_cast<std::size_t>(n) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            set_cuda_error("prefill token upload", cudaGetLastError());
            return QWN_CUDA_STATUS_RUNTIME_ERROR;
        }
        k_embed_lookup<<<dim3((D + 255u) / 256u, n), 256, 0, ctx->stream>>>(
            static_cast<const std::uint8_t *>(rm->embed.device), rm->embed.dtype,
            rm->embed.row_bytes, D, rm->d_tokens, n, rm->d_x);
        ctx->telemetry.gpu_kernel_launch_count++;

        resident_run_layers_async(ctx, rm, n, rm->position, 0u, max_layers);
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
        set_cuda_error("GPU-resident prefill sync", cudaGetLastError());
        return QWN_CUDA_STATUS_RUNTIME_ERROR;
    }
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
            resident_run_layers_async(ctx, rm, 1u, pos, cur_layer, static_cast<std::uint32_t>(cp) + 1u);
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
        resident_run_layers_async(ctx, rm, 1u, pos, cur_layer, run_layers);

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
