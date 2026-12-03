#include <cstdint>
#include <optional>

#include <torch/extension.h>
#include <c10/util/Float8_e4m3fn.h>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/dot_product.hpp>

#include "utils.h"

namespace omni_xpu::int8_ops {

namespace {

template <typename Scale, int TileRows, int Bits>
class KitchenW4A8Gemv;

// The low and high planes are stored consecutively in each packed row.
template <int Bits>
inline int unpack_code(const uint8_t* row, int64_t k, int64_t width) {
    constexpr int low_bits = Bits == 3 ? 2 : 4;
    constexpr int per_byte = 8 / low_bits;
    const int low = (row[k / per_byte] >> (low_bits * (k % per_byte))) & ((1 << low_bits) - 1);
    if constexpr (Bits == 4) return low;
    const int high = (row[width / per_byte + k / 8] >> (k % 8)) & 1;
    return low | (high << low_bits);
}

// Keep the AWQ GEMV workgroup/reduction structure, but decode onto Kitchen's
// INT8 grid before multiplying. Summation in uint32 preserves s8 GEMM's int32
// wraparound without C++ signed-overflow undefined behavior.
template <typename Scale, int TileRows, int Bits>
void launch_w4a8(
    const torch::Tensor& input, const torch::Tensor& packed,
    const torch::Tensor& relative_scale,
    const std::optional<torch::Tensor>& codebook,
    int64_t group_size, torch::Tensor& output) {
    constexpr size_t workgroup = 128;
    const int64_t rows = input.size(0);
    const int64_t width = input.size(1);
    const int64_t columns = packed.size(0);
    const int64_t groups = width / group_size;
    const int64_t row_bytes = packed.size(1);
    const auto* x = input.data_ptr<int8_t>();
    const auto* weights = reinterpret_cast<const uint8_t*>(packed.data_ptr<int8_t>());
    const auto* scales = relative_scale.data_ptr<Scale>();
    const auto* codes = codebook.has_value() ? codebook->data_ptr<float>() : nullptr;
    auto* out = output.data_ptr<int32_t>();
    auto submit = [&](sycl::handler& handler) {
        handler.parallel_for<KitchenW4A8Gemv<Scale, TileRows, Bits>>(
            sycl::nd_range<2>(
                sycl::range<2>((rows + TileRows - 1) / TileRows, columns * workgroup),
                sycl::range<2>(1, workgroup)),
            [=](sycl::nd_item<2> item) {
                const int64_t first_row = item.get_group(0) * TileRows;
                const int64_t column = item.get_group(1);
                const int64_t lane = item.get_local_id(1);
                const auto* row = weights + column * row_bytes;
                uint32_t sums[TileRows] = {};
                for (int64_t group = lane; group < groups; group += workgroup) {
                    const float scale = static_cast<float>(scales[column * groups + group]);
                    const int64_t first = group * group_size;
                    if constexpr (TileRows == 1) {
                        for (int64_t offset = 0; offset < group_size; offset += 2) {
                            const int64_t k = first + offset;
#pragma unroll
                            for (int half = 0; half < 2; ++half) {
                                const int code = unpack_code<Bits>(row, k + half, width);
                                const float value = (codes ? codes[code] : float(code - (1 << (Bits - 1)))) * scale;
                                const float rounded = sycl::rint(value);
                                const int32_t weight = sycl::isnan(rounded) ? 0 :
                                    static_cast<int32_t>(sycl::clamp(rounded, -127.0f, 127.0f));
                                sums[0] += static_cast<uint32_t>(static_cast<int32_t>(
                                    x[first_row * width + k + half]) * weight);
                            }
                        }
                    } else {
                        for (int64_t offset = 0; offset < group_size; offset += 4) {
                            const int64_t k = first + offset;
                            sycl::vec<int8_t, 4> decoded;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const int code = unpack_code<Bits>(row, k + i, width);
                                const float value = (codes ? codes[code] : float(code - (1 << (Bits - 1)))) * scale;
                                const float rounded = sycl::rint(value);
                                decoded[i] = sycl::isnan(rounded) ? 0 : static_cast<int8_t>(
                                    sycl::clamp(rounded, -127.0f, 127.0f));
                            }
#pragma unroll
                            for (int r = 0; r < TileRows; ++r) {
                                if (first_row + r < rows) {
                                    sycl::vec<int8_t, 4> activation;
                                    activation.load(0, x + (first_row + r) * width + k);
                                    // Four signed-byte products cannot overflow INT32.
                                    // Accumulate their dot modulo 2^32 as in s8 GEMM.
                                    const int32_t dot = sycl::ext::oneapi::dot_acc(activation, decoded, 0);
                                    sums[r] += static_cast<uint32_t>(dot);
                                }
                            }
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < TileRows; ++r) {
                    if (first_row + r < rows) {
                        const uint32_t sum = sycl::reduce_over_group(
                            item.get_group(), sums[r], sycl::plus<uint32_t>());
                        if (lane == 0) {
                            out[(first_row + r) * columns + column] = sycl::bit_cast<int32_t>(sum);
                        }
                    }
                }
            });
    };
    utils::submit_kernel(submit, input.device(), "kitchen_w4a8_packed_gemv");
}

template <typename Scale, int Bits>
void dispatch_w4a8(
    const torch::Tensor& input, const torch::Tensor& packed,
    const torch::Tensor& relative_scale, const std::optional<torch::Tensor>& codebook,
    int64_t group_size, torch::Tensor& output) {
    const int64_t rows = input.size(0);
    // Decode each weight once per row tile. MTP verification reuses it across
    // its rows; independent integer accumulators preserve the INT8 dot contract.
    if (rows == 1 || group_size % 4 != 0) launch_w4a8<Scale, 1, Bits>(input, packed, relative_scale, codebook, group_size, output);
    else if (rows == 2) launch_w4a8<Scale, 2, Bits>(input, packed, relative_scale, codebook, group_size, output);
    else if (rows <= 4) launch_w4a8<Scale, 4, Bits>(input, packed, relative_scale, codebook, group_size, output);
    else launch_w4a8<Scale, 8, Bits>(input, packed, relative_scale, codebook, group_size, output);
}

}  // namespace

torch::Tensor mm_w4a8(
    torch::Tensor input, torch::Tensor packed, torch::Tensor relative_scale,
    std::optional<torch::Tensor> codebook, int64_t group_size) {
    TORCH_CHECK(input.device().is_xpu() && input.scalar_type() == at::kChar &&
                    input.dim() == 2 && input.is_contiguous(),
                "W4A8 activation must be contiguous XPU INT8 [M, K]");
    const int64_t width = input.size(1);
    TORCH_CHECK(width > 0 && width % 2 == 0 && group_size >= 4 &&
                    group_size % 2 == 0 && width % group_size == 0,
                "W4A8 requires positive even K and an even group size >=4 dividing K");
    TORCH_CHECK(packed.device() == input.device() && packed.scalar_type() == at::kChar &&
                    packed.dim() == 2 && packed.is_contiguous(),
                "packed weight must be contiguous same-device INT8 [N, row_bytes]");
    const int64_t bytes = packed.size(1);
    const int bits = bytes == width / 2 ? 4 :
        (width % 64 == 0 && bytes == width / 8 * 3 ? 3 :
        (width % 64 == 0 && bytes == width / 8 * 5 ? 5 : 0));
    TORCH_CHECK(bits && (bits == 4 || group_size % 16 == 0),
                "expected 3-, 4- or 5-bit packed rows; 3/5 bits require K divisible by 64 and groups divisible by 16");
    TORCH_CHECK(bits != 3 || codebook.has_value(), "3-bit weights require an 8-entry codebook");
    TORCH_CHECK(bits != 5 || !codebook.has_value(), "5-bit weights use uniform levels without a codebook");
    const int64_t columns = packed.size(0);
    TORCH_CHECK(relative_scale.device() == input.device() && relative_scale.is_contiguous() &&
                    relative_scale.dim() == 2 &&
                    relative_scale.sizes() == at::IntArrayRef({columns, width / group_size}) &&
                    (relative_scale.scalar_type() == at::kFloat ||
                     relative_scale.scalar_type() == at::kFloat8_e4m3fn),
                "W4A8 group scales must be contiguous same-device FP32/FP8 E4M3 [N, K/G]");
    if (codebook.has_value()) {
        TORCH_CHECK(codebook->device() == input.device() &&
                        codebook->scalar_type() == at::kFloat && codebook->is_contiguous() &&
                        codebook->dim() == 1 && codebook->numel() == (1 << bits),
                    "W4A8 codebook must be contiguous same-device FP32 with one entry per code");
    }
    auto output = torch::empty({input.size(0), columns}, input.options().dtype(at::kInt));
    if (input.size(0) == 0 || columns == 0) return output;
    auto launch = [&](auto scale_tag) {
        using Scale = decltype(scale_tag);
        if (bits == 3) dispatch_w4a8<Scale, 3>(input, packed, relative_scale, codebook, group_size, output);
        else if (bits == 5) dispatch_w4a8<Scale, 5>(input, packed, relative_scale, codebook, group_size, output);
        else dispatch_w4a8<Scale, 4>(input, packed, relative_scale, codebook, group_size, output);
    };
    if (relative_scale.scalar_type() == at::kFloat) launch(float{});
    else launch(c10::Float8_e4m3fn{});
    return output;
}


}  // namespace omni_xpu::int8_ops
