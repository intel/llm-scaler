"""K/V lengths that are not a multiple of 16 (sdp pads K/V with zero rows inside).

If the zero rows take part in the softmax (score 0), they take most of the weight when the real
scores are mostly negative (seen in SD3.5 Medium layers 20-23, 1024x1024, kv_len 4429: output off by
up to ~70%).

The q/k here are built so that every real score is strongly negative, which makes the bug obvious:
a padded zero row (score 0) would win the softmax almost entirely.
"""
import pytest
import torch

from test_sdp_correctness import has_xpu, torch_sdpa_reference


@pytest.mark.skipif(not has_xpu(), reason="XPU not available")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("kv_len", [77, 100, 333, 1037])
def test_sdp_kv_len_not_multiple_of_16_negative_scores(dtype, dim, kv_len):
    from omni_xpu_kernel import sdp

    torch.manual_seed(0)
    q_len, heads = 64, 4
    q = (torch.rand(1, q_len, heads, dim, device="xpu") + 0.5).to(dtype)     # all positive
    k = (-torch.rand(1, kv_len, heads, dim, device="xpu") - 0.2).to(dtype)   # all negative -> scores < 0
    v = torch.randn(1, kv_len, heads, dim, device="xpu", dtype=dtype)

    out_kernel = sdp.sdp(q, k, v)
    out_ref = torch_sdpa_reference(q, k, v)

    rtol, atol = (5e-2, 5e-2) if dtype == torch.bfloat16 else (1e-2, 1e-2)
    torch.testing.assert_close(out_kernel, out_ref, rtol=rtol, atol=atol)
