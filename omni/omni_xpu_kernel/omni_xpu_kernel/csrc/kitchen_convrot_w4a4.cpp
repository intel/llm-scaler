#if defined(OMNI_XPU_ARCH_BMG)
#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/sycl.hpp>

#include "device_utils.h"

namespace omni_xpu::kitchen {
namespace {
namespace es = sycl::ext::intel::esimd;
namespace mem = sycl::ext::intel::experimental::esimd;
using es::simd;
using Precision = es::xmx::dpas_argument_type;
using BFloat16 = sycl::ext::oneapi::bfloat16;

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
        peak = sycl::reduce_over_group(item.get_group(), peak, sycl::maximum<uint16_t>());
        const float maximum = float(sycl::bit_cast<T>(peak));
        const float scale =
            float(T((sycl::isnan(maximum) ? maximum : sycl::fmax(maximum, float(T(1e-10f)))) / 7.0f));
        if (lane == 0)
            scales[row] = scale;
        // Reuse one reciprocal per lane; correct its quotient before rounding to the activation dtype.
        const float reciprocal = 1.0f / scale;
        auto nibble = [=](T value) {
            // Kitchen rounds the division to the input dtype before round-to-even.
            const float input = float(value);
            // For FP16 underflow, nonzero / zero clamps to +/-7; zero / zero packs as zero.
            if (scale == 0)
                return input > 0 ? 7 : (input < 0 ? (-7 & 15) : 0);
            const float approx = input * reciprocal;
            const float rounded = float(T(sycl::fma(sycl::fma(-scale, approx, input), reciprocal, approx)));
            return sycl::isnan(rounded) ? 0 : int(sycl::clamp(sycl::rint(rounded), -7.0f, 7.0f)) & 15;
        };
        for (int k = lane; k < depth / 2; k += lanes) {
            packed[int64_t(row) * (depth / 2) + k] = nibble(input[2 * k]) | (nibble(input[2 * k + 1]) << 4);
        }
    });
}

template <class T>
void project(sycl::queue& queue, const uint32_t* act, const uint32_t* weight, const float* act_scale,
             const float* weight_scale, const T* bias, T* out, int rows, int columns, int depth) {
    constexpr int blocks_m = 4, blocks_n = 2;
    queue.parallel_for(
        sycl::range<2>((rows + 31) / 32, (columns + 31) / 32), [=](sycl::id<2> tile) SYCL_ESIMD_KERNEL {
#pragma clang fp reassociate(off) contract(off)
            const int row0 = tile[0] * 32, col0 = tile[1] * 32;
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

template <class T>
at::Tensor run(sycl::queue& queue, const at::Tensor& x, const at::Tensor& w, const at::Tensor& ws,
               const std::optional<at::Tensor>& bias) {
    const int rows = x.size(0), depth = x.size(1), cols = w.size(0);
    auto packed = at::empty({rows, depth / 2}, x.options().dtype(at::kByte));
    auto scales = at::empty({rows}, x.options().dtype(at::kFloat));
    auto out = at::empty({rows, cols}, x.options());
    pack_rows(queue, static_cast<const T*>(x.const_data_ptr()), packed.data_ptr<uint8_t>(),
              scales.data_ptr<float>(), rows, depth);
    project(queue, static_cast<const uint32_t*>(packed.const_data_ptr()),
            static_cast<const uint32_t*>(w.const_data_ptr()), scales.const_data_ptr<float>(),
            ws.const_data_ptr<float>(), bias ? static_cast<const T*>(bias->const_data_ptr()) : nullptr,
            static_cast<T*>(out.data_ptr()), rows, cols, depth);
    return out;
}
} // namespace

// Return None before submitting work for layouts the existing Kitchen implementation handles.
std::optional<at::Tensor> try_convrot_w4a4_dpas(const at::Tensor& x, const at::Tensor& w,
                                                const at::Tensor& ws, const std::optional<at::Tensor>& bias) {
    if (!x.is_xpu() || x.dim() != 2 || w.dim() != 2 || w.device() != x.device() ||
        ws.device() != x.device() || !x.is_contiguous() || !w.is_contiguous() || !ws.is_contiguous() ||
        w.scalar_type() != at::kChar || ws.scalar_type() != at::kFloat || ws.numel() != w.size(0) ||
        (x.scalar_type() != at::kBFloat16 && x.scalar_type() != at::kHalf))
        return std::nullopt;
    const auto rows = x.size(0), cols = w.size(0), depth = x.size(1);
    // 2D surface height and byte pitch use 24 bits. N tiles use 16-wide scale/output accesses.
    if (rows == 0 || rows > (1 << 24) || cols == 0 || cols > (1 << 24) || cols % 16 || depth == 0 ||
        depth % 64 || depth / 2 > (1 << 24) || w.size(1) != depth / 2 ||
        reinterpret_cast<uintptr_t>(w.const_data_ptr()) % 64)
        return std::nullopt;
    if (bias && (bias->device() != x.device() || bias->scalar_type() != x.scalar_type() ||
                 bias->numel() != cols || !bias->is_contiguous()))
        return std::nullopt;
    auto& queue = c10::xpu::getCurrentXPUStream(x.get_device()).queue();
    if (device::get_device_id(queue) != device::kArcProB70)
        return std::nullopt;
    if (x.scalar_type() == at::kHalf)
        return run<sycl::half>(queue, x, w, ws, bias);
    return run<BFloat16>(queue, x, w, ws, bias);
}

} // namespace omni_xpu::kitchen
#endif
