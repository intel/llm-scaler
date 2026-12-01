#if defined(OMNI_XPU_ARCH_BMG)
#include <algorithm>
#include <limits>
#include "device_utils.h"
#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>

namespace omni_xpu::kitchen {
namespace {
namespace es = sycl::ext::intel::esimd;
namespace mem = sycl::ext::intel::experimental::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;
using es::simd;

// Non-causal NATTEN windows shift inward at boundaries and retain their size.
ESIMD_INLINE int window_start(int index, int length, int kernel) {
    return std::clamp(index - kernel / 2, 0, length - kernel);
}

class BmgNeighborhoodAttention;

void launch_na3d(sycl::queue& queue, const bf16* query, const bf16* key,
                 const bf16* value, bf16* output, int batch, int frames,
                 int height, int width, int heads, int time_window, int spatial_window, float scale) {
    constexpr int dim = 64, rows = 8, keys = 16;
    const int tw = (width + 3) / 4, tt = (frames + 1) / 2;
    const size_t jobs = size_t(batch) * tt * height * tw * heads;
    queue.parallel_for<BmgNeighborhoodAttention>(sycl::range<1>(jobs),
        [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
        size_t job = idx[0];
        const int head = job % heads;
        job /= heads;
        const int x0 = (job % tw) * 4;
        job /= tw;
        const int y = job % height;
        job /= height;
        const int t0 = (job % tt) * 2;
        const int b = job / tt;
        const size_t token_stride = size_t(heads) * dim;
        const size_t plane_stride = size_t(width) * token_stride;
        const size_t frame_stride = size_t(height) * plane_stride;
        const size_t base = size_t(b) * frames * frame_stride + head * dim;

        // Each XMX instruction processes eight queries from two frames and
        // four columns. All rows share K/V block loads for the union window.
        simd<bf16, rows * 16> q[4];
        simd<float, rows * keys> acc[4];
        simd<float, rows> maximum(-3.402823466e38f), denom(0.0f);
        simd<int, keys> lanes(0, 1);
        const int kt = std::min(frames, time_window);
        const int kh = std::min(height, spatial_window);
        const int kw = std::min(width, spatial_window);
        const int t_first = window_start(t0, frames, kt);
        const int t_last = window_start(std::min(t0 + 1, frames - 1), frames, kt) + kt;
        const int y_first = window_start(y, height, kh);
        const int x_first = window_start(x0, width, kw);
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = 0.0f;
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            const int t = std::min(t0 + r / 4, frames - 1);
            const int x = std::min(x0 + r % 4, width - 1);
            simd<bf16, dim> row(query + base + t * frame_stride + y * plane_stride + x * token_stride);
            // The eager reference materializes the scaled query in BF16.
            if (scale != 1.0f) {
                simd<float, dim> scaled = row;
                row = scaled * scale;
            }
#pragma unroll
            for (int c = 0; c < 4; ++c)
                q[c].template select<16,1>(r * 16) = row.template select<16,1>(c * 16);
        }
        for (int t = t_first; t < t_last; ++t) {
            for (int h = y_first; h < y_first + kh; ++h) {
                const size_t plane = base + t * frame_stride + h * plane_stride;
                simd<float, rows * keys> scores(0.0f);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    auto bits = mem::lsc_load_2d<uint32_t, 8, 16, 1, true>(
                        reinterpret_cast<const uint32_t*>(key + plane), dim * 2 - 1,
                        width - 1, heads * dim * 2 - 1, c * 8, x_first);
                    simd<bf16, 256> k = bits.template bit_cast_view<bf16>();
                    scores = es::xmx::dpas<8, rows, float>(scores, k, q[c]);
                }
                simd<bf16, rows * keys> prob;
#pragma unroll
                for (int r = 0; r < rows; ++r) {
                    const int left = window_start(std::min(x0 + r % 4, width - 1), width, kw);
                    const int first = window_start(std::min(t0 + r / 4, frames - 1), frames, kt);
                    auto visible = (lanes + x_first >= left) & (lanes + x_first < left + kw);
                    if (t < first || t >= first + kt) visible = 0;
                    simd<float, keys> s = scores.template select<keys,1>(r * keys);
                    s.merge(-3.402823466e38f, !visible);
                    const float m = std::max(float(maximum[r]), es::hmax<float>(s));
                    const float alpha = es::exp(float(maximum[r]) - m);
                    simd<float, keys> p = es::exp(s - m);
                    p.merge(0.0f, !visible);
                    maximum[r] = m;
                    denom[r] = denom[r] * alpha + es::reduce<float>(p, std::plus<>());
                    prob.template select<keys,1>(r * keys) = p;
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        acc[c].template select<keys,1>(r * keys) *= alpha;
                }
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    auto bits = mem::lsc_load_2d<uint16_t, 16, 16, 1, false, true>(
                        reinterpret_cast<const uint16_t*>(value + plane), dim * 2 - 1,
                        width - 1, heads * dim * 2 - 1, c * 16, x_first);
                    simd<bf16, 256> v = bits.template bit_cast_view<bf16>();
                    acc[c] = es::xmx::dpas<8, rows, float>(acc[c], v, prob);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            int t = t0 + r / 4, x = x0 + r % 4;
            if (t < frames && x < width) {
                simd<bf16, dim> out;
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    out.template select<16,1>(c * 16) =
                        acc[c].template select<16,1>(r * 16) / float(denom[r]);
                out.copy_to(output + base + t * frame_stride + y * plane_stride + x * token_stride);
            }
        }
    });
}
} // namespace

at::Tensor na3d(const at::Tensor& q, const at::Tensor& k,
                  const at::Tensor& v, int64_t time_window, int64_t spatial_window, double scale) {
    TORCH_CHECK(q.is_xpu() && q.device() == k.device() && q.device() == v.device(),
                "na3d expects Q/K/V on the same XPU");
    TORCH_CHECK(q.dim() == 6 && q.size(5) == 64 && q.sizes() == k.sizes() &&
                q.sizes() == v.sizes(), "na3d expects matching [B,T,H,W,heads,64] tensors");
    for (const auto* input : {&q, &k, &v}) {
        TORCH_CHECK(input->is_contiguous() && input->scalar_type() == at::kBFloat16 &&
                    reinterpret_cast<uintptr_t>(input->data_ptr()) % 64 == 0,
                    "na3d requires contiguous, 64-byte-aligned BF16 tensors");
    }
    TORCH_CHECK((time_window == 11 && spatial_window == 11) ||
                (time_window == 3 && (spatial_window == 5 || spatial_window == 7)),
                "unsupported na3d window");
    // 2D block loads use a 24-bit surface height and byte pitch. The
    // remaining coordinates and tile origins are signed 32-bit values.
    TORCH_CHECK(q.size(3) <= (1 << 24) && q.size(4) <= (1 << 17) &&
                q.size(0) < INT32_MAX && q.size(1) < INT32_MAX && q.size(2) < INT32_MAX,
                "na3d dimensions exceed the native address range");
    auto& queue = c10::xpu::getCurrentXPUStream(q.get_device()).queue();
    TORCH_CHECK(device::get_device_id(queue) == device::kArcProB70,
                "na3d requires an Arc Pro B70");
    auto out = at::empty_like(q);
    if (q.numel() == 0) return out;
    launch_na3d(queue, static_cast<const bf16*>(q.data_ptr()), static_cast<const bf16*>(k.data_ptr()),
                static_cast<const bf16*>(v.data_ptr()), static_cast<bf16*>(out.data_ptr()),
                q.size(0), q.size(1), q.size(2), q.size(3), q.size(4), time_window, spatial_window, static_cast<float>(scale));
    return out;
}
} // namespace omni_xpu::kitchen
#endif
