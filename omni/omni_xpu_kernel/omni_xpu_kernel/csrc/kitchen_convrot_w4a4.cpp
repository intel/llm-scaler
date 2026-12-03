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
void project_k128_panels(sycl::queue& queue, const uint32_t* act, const uint32_t* weight, const float* act_scale,
                  const float* weight_scale, const T* bias, T* out, int rows, int columns, int depth) {
    constexpr int tile_size = 32;
    const int row_tiles = (rows + tile_size - 1) / tile_size;
    const int col_tiles = (columns + tile_size - 1) / tile_size;

    constexpr int strip_tiles = 12;
    auto enqueue = [&]<int row_group, bool use_surface>() {
        queue.parallel_for(sycl::range<2>(row_tiles, col_tiles), [=](sycl::id<2> tile) SYCL_ESIMD_KERNEL {
#pragma clang fp reassociate(off) contract(off)
            int row_tile = int(tile[0]), col_tile = int(tile[1]);
            if constexpr (use_surface) {
                // Keep a strip of packed weights live across adjacent groups of rows.
                const int linear = row_tile * col_tiles + col_tile;
                const int strip = linear / (row_tiles * strip_tiles) * strip_tiles;
                const int width = col_tiles - strip < strip_tiles ? col_tiles - strip : strip_tiles;
                const int offset = linear - strip * row_tiles;
                const int group = offset / (row_group * width) * row_group;
                const int height = row_tiles - group < row_group ? row_tiles - group : row_group;
                const int local = offset - group * width;
                row_tile = group + local % height;
                col_tile = strip + local / height;
            }
            const int row = row_tile * tile_size, col = col_tile * tile_size;

            simd<int, 128> accum[4][2];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    accum[i][j] = 0;
            }

            // A dword holds eight INT4 values. A 2D message loads two adjacent K64
            // blocks for 16 rows. Out-of-surface reads zero-fill partial M, N and K tiles.
            const int pitch = depth / 2 - 1;
#pragma unroll 1
            for (int kt = 0; kt < depth / 64; kt += 2) {
                simd<uint32_t, 256> weights[2];
#pragma unroll
                for (int part = 0; part < 2; ++part) {
#pragma unroll
                    for (int j = 0; j < 2; ++j)
                        weights[j].template select<128, 1>(part * 128) =
                            mem::lsc_load_2d<uint32_t, 8, 16, 1, true>(
                                weight, pitch, columns - 1, pitch, (kt + part) * 8, col + j * 16);
                }
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    auto activations = mem::lsc_load_2d<uint32_t, 8, 16, 2>(
                        act, pitch, rows - 1, pitch, kt * 8, row + pair * 16);
#pragma unroll
                    for (int part = 0; part < 2; ++part) {
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            simd<uint32_t, 64> a = activations.template select<64, 1>((part * 2 + half) * 64);
                            const int i = pair * 2 + half;
#pragma unroll
                            for (int j = 0; j < 2; ++j) {
                                simd<uint32_t, 128> w = weights[j].template select<128, 1>(part * 128);
                                accum[i][j] = es::xmx::dpas<8, 8, int, int, uint32_t, uint32_t,
                                                            Precision::s4, Precision::s4>(accum[i][j], w, a);
                            }
                        }
                    }
                }
            }

            simd<float, tile_size> scales = 0;
            if (row + tile_size <= rows)
                scales.copy_from(act_scale + row);
            else {
#pragma unroll
                for (int r = 0; r < tile_size; ++r)
                    if (row + r < rows)
                        scales[r] = act_scale[row + r];
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int n = col + j * 16;
                if (n >= columns)
                    continue;
                simd<float, 16> ws;
                ws.copy_from(weight_scale + n);
                simd<T, 16> bias_values = 0;
                if (bias)
                    bias_values.copy_from(bias + n);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    simd<T, 128> result;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        simd<float, 16> raw = accum[i][j].template select<16, 1>(r * 16);
                        // Round to the activation dtype before bias, as in Kitchen.
                        simd<float, 16> scaled(raw.data() * float(scales[i * 8 + r]));
                        simd<T, 16> values = simd<float, 16>(scaled.data() * ws.data());
                        if (bias)
                            values = simd<float, 16>(values) + simd<float, 16>(bias_values);
                        if constexpr (use_surface)
                            result.template select<16, 1>(r * 16) = values;
                        else if (row + i * 8 + r < rows)
                            values.copy_to(out + int64_t(row + i * 8 + r) * columns + n);
                    }
                    if constexpr (use_surface)
                        mem::lsc_store_2d<uint16_t, 16, 8>(reinterpret_cast<uint16_t*>(out), columns * 2 - 1,
                            rows - 1, columns * 2 - 1, n, row + i * 8, result.template bit_cast_view<uint16_t>().read());
                }
            }
        });
    };
    // The fast path uses a 32-bit tile index and a 24-bit output byte pitch.
    if (int64_t(row_tiles) * col_tiles > INT32_MAX || columns > (1 << 23))
        enqueue.template operator()<1, false>();
    else if (columns > depth)
        enqueue.template operator()<4, true>();
    else
        enqueue.template operator()<3, true>();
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
    project_k128_panels(queue, static_cast<const uint32_t*>(a.packed.const_data_ptr()),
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
