#pragma once

#include <ATen/ATen.h>
#include <optional>

namespace omni_xpu::kitchen {

bool supports_convrot_w4a4_dpas(const at::Device& device);
std::optional<at::Tensor> try_convrot_w4a4_dpas(const at::Tensor& x, const at::Tensor& w,
                                                const at::Tensor& ws, const std::optional<at::Tensor>& bias);

} // namespace omni_xpu::kitchen
