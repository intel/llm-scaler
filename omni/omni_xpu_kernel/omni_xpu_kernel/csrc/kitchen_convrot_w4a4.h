#pragma once

#include <ATen/ATen.h>
#include <c10/core/Stream.h>
#include <optional>

namespace omni_xpu::kitchen {

// Own the packed activation and row scales for projections on the caller's XPU stream.
struct PreparedW4A4 {
    at::Tensor packed, scales;
    at::ScalarType dtype;
    c10::StreamId stream_id;
    std::optional<at::Tensor> try_project(const at::Tensor& w, const at::Tensor& ws,
                                          const std::optional<at::Tensor>& bias) const;
};

std::optional<PreparedW4A4> try_prepare_w4a4(const at::Tensor& x);
std::optional<at::Tensor> try_convrot_w4a4_dpas(const at::Tensor& x, const at::Tensor& w,
                                                const at::Tensor& ws, const std::optional<at::Tensor>& bias);

} // namespace omni_xpu::kitchen
