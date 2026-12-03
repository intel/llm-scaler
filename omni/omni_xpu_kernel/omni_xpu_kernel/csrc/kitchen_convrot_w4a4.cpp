#if defined(OMNI_XPU_ARCH_BMG)
#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/sycl.hpp>

#include "device_utils.h"
#include "kitchen_convrot_w4a4.h"

namespace omni_xpu::kitchen {
namespace {
namespace es = sycl::ext::intel::esimd;
namespace mem = sycl::ext::intel::experimental::esimd;
using es::simd;
using Precision = es::xmx::dpas_argument_type;
using BFloat16 = sycl::ext::oneapi::bfloat16;

template <class T>
inline float row_scale(sycl::group<1> group, uint16_t peak) {
    peak = sycl::reduce_over_group(group, peak, sycl::maximum<uint16_t>());
    const float maximum = float(sycl::bit_cast<T>(peak));
    return float(T((sycl::isnan(maximum) ? maximum : sycl::fmax(maximum, float(T(1e-10f)))) / 7.0f));
}

template <class T>
inline uint8_t quantize_nibble(T value, float scale, float reciprocal) {
    // Kitchen rounds the division to the input dtype before round-to-even.
    const float input = float(value);
    // For FP16 underflow, nonzero / zero clamps to +/-7; zero / zero packs as zero.
    if (scale == 0)
        return input > 0 ? 7 : (input < 0 ? (-7 & 15) : 0);
    const float approx = input * reciprocal;
    const float rounded = float(T(sycl::fma(sycl::fma(-scale, approx, input), reciprocal, approx)));
    return sycl::isnan(rounded) ? 0 : int(sycl::clamp(sycl::rint(rounded), -7.0f, 7.0f)) & 15;
}

template <class T>
void pack_rows(sycl::queue& queue, const T* x, uint8_t* packed, float* scales, int rows, int depth) {
    constexpr int lanes = 128;
    queue.parallel_for(sycl::nd_range<1>(size_t(rows) * lanes, lanes), [=](sycl::nd_item<1> item) {
        const int row = item.get_group(0), lane = item.get_local_id(0);
        const T* input = x + int64_t(row) * depth;
        uint16_t peak = 0;
        for (int k = lane; k < depth; k += lanes) {
            // For both 16-bit floating formats, absolute codes are ordered and NaNs sort last.
            uint16_t magnitude = sycl::bit_cast<uint16_t>(input[k]) & 0x7fff;
            peak = sycl::max(peak, magnitude);
        }
        const float scale = row_scale<T>(item.get_group(), peak);
        if (lane == 0)
            scales[row] = scale;
        const float reciprocal = 1.0f / scale;
        for (int k = lane; k < depth / 2; k += lanes) {
            packed[int64_t(row) * (depth / 2) + k] = quantize_nibble(input[2 * k], scale, reciprocal) |
                (quantize_nibble(input[2 * k + 1], scale, reciprocal) << 4);
        }
    });
}

// Keep the loaded values across the row reduction for the common MOSS widths.
template <class T, int depth>
void pack_rows_cached(sycl::queue& queue, const T* x, uint8_t* packed, float* scales, int rows) {
    constexpr int lanes = 128, pairs = 4;
    constexpr int chunks = depth / (2 * pairs * lanes);
    static_assert(depth % (2 * pairs * lanes) == 0);
    using Input = sycl::vec<uint32_t, pairs>;
    using Output = sycl::vec<uint8_t, pairs>;
    queue.parallel_for(sycl::nd_range<1>(size_t(rows) * lanes, lanes), [=](sycl::nd_item<1> item) {
        const size_t row = item.get_group(0), lane = item.get_local_id(0);
        const auto* input = reinterpret_cast<const Input*>(x + row * depth);
        auto* output = reinterpret_cast<Output*>(packed + row * (depth / 2));
        Input values[chunks];
        uint16_t peak = 0;
#pragma unroll
        for (int i = 0; i < chunks; ++i) {
            values[i] = input[i * lanes + lane];
#pragma unroll
            for (int j = 0; j < pairs; ++j) {
                const uint32_t pair = values[i][j];
                peak = sycl::max(peak, uint16_t(pair & 0x7fff));
                peak = sycl::max(peak, uint16_t((pair >> 16) & 0x7fff));
            }
        }
        const float scale = row_scale<T>(item.get_group(), peak);
        if (lane == 0)
            scales[row] = scale;
        const float reciprocal = 1.0f / scale;
#pragma unroll
        for (int i = 0; i < chunks; ++i) {
            Output bytes;
#pragma unroll
            for (int j = 0; j < pairs; ++j) {
                const uint32_t pair = values[i][j];
                const auto lo = sycl::bit_cast<T>(uint16_t(pair));
                const auto hi = sycl::bit_cast<T>(uint16_t(pair >> 16));
                bytes[j] = quantize_nibble(lo, scale, reciprocal) | (quantize_nibble(hi, scale, reciprocal) << 4);
            }
            output[i * lanes + lane] = bytes;
        }
    });
}

template <class T>
void project_grouped(sycl::queue& queue, const uint32_t* act, const uint32_t* weight, const float* act_scale,
             const float* weight_scale, const T* bias, T* out, int rows, int columns, int depth) {
    constexpr int blocks_m = 4, blocks_n = 2;
    const int row_tiles = (rows + 31) / 32, col_tiles = (columns + 31) / 32;
    queue.parallel_for(
        sycl::range<2>(row_tiles, col_tiles), [=](sycl::id<2> tile) SYCL_ESIMD_KERNEL {
#pragma clang fp reassociate(off) contract(off)
            // Traverse up to eight M tiles per N tile so neighboring work items reuse weights.
            const int first = int(tile[0] / 8) * 8;
            const int count = row_tiles - first < 8 ? row_tiles - first : 8;
            const int local = int(tile[0] % 8) * col_tiles + int(tile[1]);
            const int row0 = (first + local % count) * 32, col0 = (local / count) * 32;
            simd<int, 128> accum[blocks_m][blocks_n];
#pragma unroll
            for (int i = 0; i < blocks_m; ++i) {
#pragma unroll
                for (int j = 0; j < blocks_n; ++j)
                    accum[i][j] = 0;
            }
            // 2D reads zero-fill rows beyond the surface, including the last M/N tile.
            const int pitch = depth / 2 - 1;
            for (int k = 0; k < depth / 8; k += 8) {
                simd<uint32_t, 128> weights[blocks_n];
#pragma unroll
                for (int j = 0; j < blocks_n; ++j)
                    weights[j] = mem::lsc_load_2d<uint32_t, 8, 16, 1, true>(weight, pitch, columns - 1, pitch,
                                                                            k, col0 + j * 16);
#pragma unroll
                for (int i = 0; i < blocks_m; ++i) {
                    auto activations =
                        mem::lsc_load_2d<uint32_t, 8, 8>(act, pitch, rows - 1, pitch, k, row0 + i * 8);
#pragma unroll
                    for (int j = 0; j < blocks_n; ++j)
                        accum[i][j] =
                            es::xmx::dpas<8, 8, int, int, uint32_t, uint32_t, Precision::s4, Precision::s4>(
                                accum[i][j], weights[j], activations);
                }
            }
#pragma unroll
            for (int j = 0; j < blocks_n; ++j) {
                const int col = col0 + j * 16;
                if (col >= columns)
                    continue;
                simd<float, 16> scale;
                scale.copy_from(weight_scale + col);
                simd<T, 16> addend = 0;
                if (bias)
                    addend.copy_from(bias + col);
#pragma unroll
                for (int i = 0; i < blocks_m; ++i) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        int row = row0 + i * 8 + r;
                        if (row < rows) {
                            simd<float, 16> raw = accum[i][j].template select<16, 1>(r * 16);
                            // Native vector multiplication keeps both operations in this strict FP scope;
                            // ESIMD's overloaded multiply may reassociate them across the output cast.
                            simd<float, 16> scaled(raw.data() * act_scale[row]);
                            simd<T, 16> result = simd<float, 16>(scaled.data() * scale.data());
                            if (bias)
                                result = simd<float, 16>(result) + simd<float, 16>(addend);
                            result.copy_to(out + int64_t(row) * columns + col);
                        }
                    }
                }
            }
        });
}

bool supports_input(const at::Tensor& x) {
    return x.is_xpu() && x.dim() == 2 && x.is_contiguous() &&
           (x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf) &&
           x.size(0) > 0 && x.size(0) <= (1 << 24) && x.size(1) > 0 &&
           x.size(1) % 64 == 0 && x.size(1) / 2 <= (1 << 24);
}

bool supports_weight(const at::Tensor& w, const at::Tensor& ws, const std::optional<at::Tensor>& bias,
                     at::Device device, at::ScalarType dtype, int64_t packed_depth) {
    // 2D surface height and byte pitch use 24 bits. Output accesses are 16 columns wide.
    return w.device() == device && w.dim() == 2 && w.scalar_type() == at::kChar && w.is_contiguous() &&
           w.size(1) == packed_depth && w.size(0) > 0 && w.size(0) <= (1 << 24) && w.size(0) % 16 == 0 &&
           reinterpret_cast<uintptr_t>(w.const_data_ptr()) % 64 == 0 &&
           ws.device() == device && ws.scalar_type() == at::kFloat && ws.is_contiguous() && ws.numel() == w.size(0) &&
           (!bias || (bias->device() == device && bias->scalar_type() == dtype &&
                      bias->numel() == w.size(0) && bias->is_contiguous()));
}

template <class T>
PreparedW4A4 pack_input(c10::xpu::XPUStream stream, const at::Tensor& x) {
    auto& queue = stream.queue();
    const int rows = x.size(0), depth = x.size(1);
    auto packed = at::empty({rows, depth / 2}, x.options().dtype(at::kByte));
    auto scales = at::empty({rows}, x.options().dtype(at::kFloat));
    const auto* input = static_cast<const T*>(x.const_data_ptr());
    auto* bytes = packed.data_ptr<uint8_t>();
    auto* scale = scales.data_ptr<float>();
    const bool aligned = reinterpret_cast<uintptr_t>(input) % 16 == 0;
    if (aligned && depth == 3072)
        pack_rows_cached<T, 3072>(queue, input, bytes, scale, rows);
    else if (aligned && depth == 8192)
        pack_rows_cached<T, 8192>(queue, input, bytes, scale, rows);
    else
        pack_rows(queue, input, bytes, scale, rows, depth);
    return {packed, scales, x.scalar_type(), stream.id()};
}

template <class T>
at::Tensor project_input(sycl::queue& queue, const PreparedW4A4& a, const at::Tensor& w,
                         const at::Tensor& ws, const std::optional<at::Tensor>& bias) {
    auto out = at::empty({a.packed.size(0), w.size(0)}, a.packed.options().dtype(a.dtype));
    project_grouped(queue, static_cast<const uint32_t*>(a.packed.const_data_ptr()),
            static_cast<const uint32_t*>(w.const_data_ptr()), a.scales.const_data_ptr<float>(),
            ws.const_data_ptr<float>(), bias ? static_cast<const T*>(bias->const_data_ptr()) : nullptr,
            static_cast<T*>(out.data_ptr()), a.packed.size(0), w.size(0), a.packed.size(1) * 2);
    return out;
}
} // namespace

std::optional<PreparedW4A4> try_prepare_w4a4(const at::Tensor& x) {
    if (!supports_input(x))
        return std::nullopt;
    auto stream = c10::xpu::getCurrentXPUStream(x.get_device());
    auto& queue = stream.queue();
    if (device::get_device_id(queue) != device::kArcProB70)
        return std::nullopt;
    return x.scalar_type() == at::kHalf ? pack_input<sycl::half>(stream, x) : pack_input<BFloat16>(stream, x);
}

std::optional<at::Tensor> PreparedW4A4::try_project(const at::Tensor& w, const at::Tensor& ws,
                                                    const std::optional<at::Tensor>& bias) const {
    if (!supports_weight(w, ws, bias, packed.device(), dtype, packed.size(1)))
        return std::nullopt;
    auto stream = c10::xpu::getCurrentXPUStream(packed.get_device());
    if (stream.id() != stream_id)
        return std::nullopt;
    auto& queue = stream.queue();
    return dtype == at::kHalf ? project_input<sycl::half>(queue, *this, w, ws, bias)
                              : project_input<BFloat16>(queue, *this, w, ws, bias);
}

std::optional<at::Tensor> try_convrot_w4a4_dpas(const at::Tensor& x, const at::Tensor& w,
                                                const at::Tensor& ws, const std::optional<at::Tensor>& bias) {
    if (!supports_input(x) || !supports_weight(w, ws, bias, x.device(), x.scalar_type(), x.size(1) / 2))
        return std::nullopt;
    auto stream = c10::xpu::getCurrentXPUStream(x.get_device());
    auto& queue = stream.queue();
    if (device::get_device_id(queue) != device::kArcProB70)
        return std::nullopt;
    if (x.scalar_type() == at::kHalf)
        return project_input<sycl::half>(queue, pack_input<sycl::half>(stream, x), w, ws, bias);
    return project_input<BFloat16>(queue, pack_input<BFloat16>(stream, x), w, ws, bias);
}
} // namespace omni_xpu::kitchen
#endif
