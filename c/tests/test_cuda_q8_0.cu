/*
 * CUDA ABI unit test for the Q8_0/Q4_0 GEMV extensions.
 *
 * Build:
 *   nvcc -O3 -std=c++17 -DQWN_CUDA_ABI_BUILDING_DLL -I. \
 *       cuda/qwn_hypervsq2_cuda_abi.cu tests/test_cuda_q8_0.cu \
 *       -lcudart -o tests/test_cuda_q8_0
 *
 * Q8_0 consumes fp32 activations (the CPU Q8_0 kernel keeps them in fp32);
 * Q4_0 consumes the decoder's symmetric int8 activation tensor with an
 * optional per-token scale. Both are compared against a double-precision
 * scalar decode of the same bytes, so a kernel bug cannot hide behind a
 * shared reference implementation.
 */
#include "../cuda/qwn_cuda_abi.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static float half_to_float(std::uint16_t raw) {
    const std::uint32_t sign = (raw >> 15) & 1u;
    const std::uint32_t exponent = (raw >> 10) & 31u;
    const std::uint32_t mantissa = raw & 1023u;
    std::uint32_t bits;
    if (exponent == 0) bits = sign << 31;
    else if (exponent == 31) bits = (sign << 31) | 0x7f800000u | (mantissa << 13);
    else bits = (sign << 31) | ((exponent + 112u) << 23) | (mantissa << 13);
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

static void init_header(QwnCudaAbiHeader *header, std::size_t size) {
    std::memset(header, 0, size);
    qwn_cuda_abi_header_init(header, static_cast<std::uint32_t>(size));
}

static double reference_q8_0(const std::vector<std::uint8_t> &weights,
                             std::size_t row_offset, const float *input,
                             std::uint32_t cols) {
    const std::uint32_t blocks = (cols + 31u) / 32u;
    double total = 0.0;
    for (std::uint32_t block = 0; block < blocks; block++) {
        const std::uint8_t *packed = weights.data() + row_offset + block * 34u;
        const double scale = half_to_float(static_cast<std::uint16_t>(
            packed[0] | (packed[1] << 8)));
        for (std::uint32_t i = 0; i < 32u; i++) {
            const std::uint32_t index = block * 32u + i;
            if (index >= cols) break;
            const int weight = static_cast<int>(
                static_cast<std::int8_t>(packed[2 + i]));
            total += static_cast<double>(weight) * input[index] * scale;
        }
    }
    return total;
}

static double reference_q4_0(const std::vector<std::uint8_t> &weights,
                             std::size_t row_offset, const std::int8_t *input,
                             std::uint32_t cols, float activation_scale) {
    const std::uint32_t blocks = (cols + 31u) / 32u;
    double total = 0.0;
    for (std::uint32_t block = 0; block < blocks; block++) {
        const std::uint8_t *packed = weights.data() + row_offset + block * 18u;
        const double scale = half_to_float(static_cast<std::uint16_t>(
            packed[0] | (packed[1] << 8)));
        for (std::uint32_t i = 0; i < 32u; i++) {
            const std::uint32_t index = block * 32u + i;
            if (index >= cols) break;
            const std::uint8_t byte = packed[2 + (i >> 1)];
            const int quantized = (((i & 1u) ? (byte >> 4) : (byte & 15u))) - 8;
            total += static_cast<double>(quantized) *
                     static_cast<double>(input[index]) * scale;
        }
    }
    return total * activation_scale;
}

static int nearly_equal(double actual, double expected) {
    const double tolerance = 2e-4 * std::fmax(1.0, std::fabs(expected));
    return std::fabs(actual - expected) <= tolerance;
}

int main() {
    QwnCudaAbiInfo info{};
    init_header(&info.header, sizeof(info));
    if (qwn_cuda_abi_query(&info) != QWN_CUDA_STATUS_OK ||
        !(info.capability_bits & QWN_CUDA_CAP_Q8_0_GEMV) ||
        !(info.capability_bits & QWN_CUDA_CAP_Q4_0_GEMV)) {
        std::fprintf(stderr, "ABI query did not advertise the Q8_0/Q4_0 GEMV caps.\n");
        return 1;
    }

    QwnCudaDeviceInfo devices[16]{};
    std::uint32_t device_count = 0;
    if (qwn_cuda_abi_enumerate_devices(devices, 16, &device_count) != QWN_CUDA_STATUS_OK ||
        device_count == 0) {
        std::fprintf(stderr, "SKIP: no CUDA device is available for the Q8_0/Q4_0 test.\n");
        return 77;
    }

    QwnCudaContextOptions options{};
    init_header(&options.header, sizeof(options));
    options.device_id = devices[0].device_id;
    QwnCudaContextHandle context{};
    init_header(&context.header, sizeof(context));
    if (qwn_cuda_abi_context_create(&options, &context) != QWN_CUDA_STATUS_OK) return 1;

    constexpr std::uint32_t rows = 3;
    constexpr std::uint32_t cols = 513;  /* exercises a partial 32-element tail */
    constexpr std::uint32_t batch = 2;

    /* ---- Q8_0 ---- */
    const std::uint32_t q8_blocks = (cols + 31u) / 32u;
    const std::size_t q8_row_bytes = static_cast<std::size_t>(q8_blocks) * 34u;
    std::vector<std::uint8_t> q8_weights(static_cast<std::size_t>(rows) * q8_row_bytes, 0);
    for (std::uint32_t row = 0; row < rows; row++) {
        for (std::uint32_t block = 0; block < q8_blocks; block++) {
            std::uint8_t *packed = q8_weights.data() + row * q8_row_bytes + block * 34u;
            const std::uint16_t scale = static_cast<std::uint16_t>(0x3800 - row * 0x400);
            std::memcpy(packed, &scale, 2);
            for (std::uint32_t i = 0; i < 32u; i++) {
                const int value = static_cast<int>((row * 37u + block * 11u + i * 7u) % 255u) - 127;
                packed[2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(value));
            }
        }
    }
    QwnCudaTensorUpload q8_upload{};
    init_header(&q8_upload.header, sizeof(q8_upload));
    q8_upload.host_data = q8_weights.data();
    q8_upload.data_bytes = q8_weights.size();
    q8_upload.dtype = QWN_CUDA_TENSOR_Q8_0_34;
    q8_upload.rows = rows;
    q8_upload.cols = cols;
    q8_upload.block_bytes = 34;
    QwnCudaTensorHandle q8_tensor{};
    init_header(&q8_tensor.header, sizeof(q8_tensor));
    if (qwn_cuda_abi_upload_tensor(&context, &q8_upload, &q8_tensor) != QWN_CUDA_STATUS_OK) {
        std::fprintf(stderr, "Q8_0 upload failed\n");
        return 1;
    }

    std::vector<float> q8_input(batch * cols);
    for (std::size_t i = 0; i < q8_input.size(); i++)
        q8_input[i] = static_cast<float>(static_cast<int>((i * 17u) % 101u) - 50) * 0.01f;
    std::vector<float> q8_output(batch * rows, 0.0f);
    QwnCudaGemmRequest q8_request{};
    init_header(&q8_request.header, sizeof(q8_request));
    q8_request.tensor = q8_tensor;
    q8_request.input_q8 = reinterpret_cast<const std::int8_t *>(q8_input.data());
    q8_request.output = q8_output.data();
    q8_request.batch = batch;
    q8_request.rows = rows;
    q8_request.cols = cols;
    q8_request.input_stride = cols;
    q8_request.output_stride = rows;
    q8_request.input_mode = QWN_CUDA_INPUT_F32;
    QwnCudaTelemetry telemetry{};
    init_header(&telemetry.header, sizeof(telemetry));
    if (qwn_cuda_abi_q8_0_gemv(&context, &q8_request, &telemetry) != QWN_CUDA_STATUS_OK ||
        telemetry.gpu_matmul_count != 1 ||
        std::strcmp(telemetry.kernel_type, "q8-0-34-warp-f32") != 0) {
        std::fprintf(stderr, "Q8_0 GEMV did not execute the expected kernel\n");
        return 1;
    }
    for (std::uint32_t token = 0; token < batch; token++) {
        for (std::uint32_t row = 0; row < rows; row++) {
            const double expected = reference_q8_0(
                q8_weights, row * q8_row_bytes, q8_input.data() + token * cols, cols);
            const double actual = q8_output[token * rows + row];
            if (!nearly_equal(actual, expected)) {
                std::fprintf(stderr, "Q8_0 row %u token %u mismatch: got %.9g expected %.9g\n",
                             row, token, actual, expected);
                return 1;
            }
        }
    }

    /* ---- Q4_0 ---- */
    const std::uint32_t q4_blocks = (cols + 31u) / 32u;
    const std::size_t q4_row_bytes = static_cast<std::size_t>(q4_blocks) * 18u;
    std::vector<std::uint8_t> q4_weights(static_cast<std::size_t>(rows) * q4_row_bytes, 0);
    for (std::uint32_t row = 0; row < rows; row++) {
        for (std::uint32_t block = 0; block < q4_blocks; block++) {
            std::uint8_t *packed = q4_weights.data() + row * q4_row_bytes + block * 18u;
            const std::uint16_t scale = static_cast<std::uint16_t>(0x3000 + row * 0x400);
            std::memcpy(packed, &scale, 2);
            for (std::uint32_t i = 0; i < 32u; i += 2) {
                const std::uint32_t low = (row + block + i * 3u) & 15u;
                const std::uint32_t high = (row * 5u + block * 3u + i) & 15u;
                packed[2 + i / 2] = static_cast<std::uint8_t>(low | (high << 4));
            }
        }
    }
    QwnCudaTensorUpload q4_upload{};
    init_header(&q4_upload.header, sizeof(q4_upload));
    q4_upload.host_data = q4_weights.data();
    q4_upload.data_bytes = q4_weights.size();
    q4_upload.dtype = QWN_CUDA_TENSOR_Q4_0_18;
    q4_upload.rows = rows;
    q4_upload.cols = cols;
    q4_upload.block_bytes = 18;
    QwnCudaTensorHandle q4_tensor{};
    init_header(&q4_tensor.header, sizeof(q4_tensor));
    if (qwn_cuda_abi_upload_tensor(&context, &q4_upload, &q4_tensor) != QWN_CUDA_STATUS_OK) {
        std::fprintf(stderr, "Q4_0 upload failed\n");
        return 1;
    }

    std::vector<std::int8_t> q4_input(batch * cols);
    for (std::size_t i = 0; i < q4_input.size(); i++)
        q4_input[i] = static_cast<std::int8_t>(static_cast<int>((i * 13u) % 127u) - 63);
    const float q4_scales[batch] = {0.03125f, 0.0078125f};
    std::vector<float> q4_output(batch * rows, 0.0f);
    QwnCudaGemmRequest q4_request{};
    init_header(&q4_request.header, sizeof(q4_request));
    q4_request.tensor = q4_tensor;
    q4_request.input_q8 = q4_input.data();
    q4_request.input_scale = q4_scales[0];
    q4_request.input_scales = q4_scales;
    q4_request.output = q4_output.data();
    q4_request.batch = batch;
    q4_request.rows = rows;
    q4_request.cols = cols;
    q4_request.input_stride = cols;
    q4_request.output_stride = rows;
    q4_request.input_mode = QWN_CUDA_INPUT_Q8;
    init_header(&telemetry.header, sizeof(telemetry));
    if (qwn_cuda_abi_q4_0_gemv(&context, &q4_request, &telemetry) != QWN_CUDA_STATUS_OK ||
        telemetry.gpu_matmul_count != 2 ||
        telemetry.gpu_upload_count != 2 ||
        std::strcmp(telemetry.kernel_type, "q4-0-18-warp-q8") != 0) {
        std::fprintf(stderr, "Q4_0 GEMV did not execute the expected kernel\n");
        return 1;
    }
    for (std::uint32_t token = 0; token < batch; token++) {
        for (std::uint32_t row = 0; row < rows; row++) {
            const double expected = reference_q4_0(
                q4_weights, row * q4_row_bytes, q4_input.data() + token * cols,
                cols, q4_scales[token]);
            const double actual = q4_output[token * rows + row];
            if (!nearly_equal(actual, expected)) {
                std::fprintf(stderr, "Q4_0 row %u token %u mismatch: got %.9g expected %.9g\n",
                             row, token, actual, expected);
                return 1;
            }
        }
    }

    if (qwn_cuda_abi_release_tensor(&context, &q8_tensor) != QWN_CUDA_STATUS_OK ||
        qwn_cuda_abi_release_tensor(&context, &q4_tensor) != QWN_CUDA_STATUS_OK ||
        qwn_cuda_abi_context_destroy(&context) != QWN_CUDA_STATUS_OK) return 1;
    std::printf("CUDA Q8_0/Q4_0 GEMV verified: Q8_0 kernel=%s, Q4_0 kernel=%s, "
                "device=%d, matmuls=%llu.\n",
                "q8-0-34-warp-f32", telemetry.kernel_type, telemetry.device_id,
                static_cast<unsigned long long>(telemetry.gpu_matmul_count));
    return 0;
}
