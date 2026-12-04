import pytest
import torch

from omni_xpu_kernel import int8
from omni_xpu_kernel.int8._reference import _build_hadamard, _rotate_activation


@pytest.mark.parametrize("group_size", [4, 16, 64, 256])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_native_radix4_rotation_matches_matrix(group_size, dtype):
    if not torch.xpu.is_available():
        pytest.skip("XPU is unavailable")
    native = int8._get_native()
    x = torch.randn(5, group_size * 2, device="xpu", dtype=dtype)
    h = _build_hadamard(group_size, x.device, dtype)
    expected = _rotate_activation(x, h, group_size)
    actual = native.rotate_convrot(x, group_size)
    torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.03)


def test_native_convrot_weight_roundtrip():
    if not torch.xpu.is_available():
        pytest.skip("XPU is unavailable")
    native = int8._get_native()
    weight = torch.randn(32, 128, device="xpu", dtype=torch.bfloat16)
    q, scale = native.quantize_int8_convrot_weight(weight, 64, 0)
    restored = native.dequantize_int8_convrot_weight(q, scale, 64)
    assert q.dtype == torch.int8
    assert scale.shape == (32, 1)
    assert (restored - weight.float()).abs().mean().item() < 0.02


def test_native_convrot_cache_release_and_rebuild():
    if not torch.xpu.is_available():
        pytest.skip("XPU is unavailable")
    x = torch.randn(5, 512, device="xpu:0", dtype=torch.bfloat16)
    before = int8.rotate_convrot(x, 256)
    assert int8.clear_convrot_hadamard_cache(0) >= 1
    assert int8.clear_convrot_hadamard_cache(0) == 0
    after = int8.rotate_convrot(x, 256)
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    assert int8.clear_convrot_hadamard_cache(0) >= 1


@pytest.mark.parametrize("rows,columns,depth", [(1, 16, 64), (97, 48, 192), (129, 400, 448)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_w4a4_projection_partial_k_blocks_and_column_strips(rows, columns, depth, dtype):
    if not torch.xpu.is_available():
        pytest.skip("XPU is unavailable")
    import omni_xpu_kernel

    native = omni_xpu_kernel._load_extension().kitchen
    supports = getattr(native, "supports_convrot_w4a4_dpas", None)
    if not callable(supports) or not supports(torch.device("xpu")):
        pytest.skip("requires a matching ConvRot W4A4 DPAS companion and device")
    rng = torch.Generator().manual_seed(42)
    a = torch.randint(-7, 8, (rows, depth), generator=rng, dtype=torch.int32)
    w = torch.randint(-8, 8, (columns, depth), generator=rng, dtype=torch.int32)
    a[:, 0] = 7
    row_scale = torch.where(torch.arange(rows) % 2 == 0, 1.0, 0.5)
    activation = (a * row_scale[:, None]).to(device="xpu", dtype=dtype)
    weights = ((w[:, ::2] & 15) | ((w[:, 1::2] & 15) << 4)).to(device="xpu", dtype=torch.int8)
    weight_scale = torch.rand(columns, generator=rng)
    bias = torch.randn(columns, generator=rng).to(dtype)
    expected = (((a @ w.T).float() * row_scale[:, None]) * weight_scale).to(dtype) + bias
    result = native.try_convrot_w4a4_dpas(activation, weights, weight_scale.to("xpu"), bias.to("xpu"))
    assert result is not None
    torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)
