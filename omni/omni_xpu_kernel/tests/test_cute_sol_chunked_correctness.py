"""Chunk orchestration, RMS/RoPE composition, bootstrap and input ownership."""
import pytest
import torch
from test_cute_sol_producer_correctness import producer_reference,check


def norm_rope_reference(q,k,freqs,weights,rot):
    def run(x,w):
        xf=x.float();normalized=(xf*torch.rsqrt(xf.square().mean(-1,keepdim=True)+1e-6)*w.float()).to(torch.bfloat16)
        a,b=normalized[...,:rot//2].float(),normalized[...,rot//2:rot].float()
        out=normalized.clone()
        out[...,:rot//2]=(freqs[...,0,0].float()*a+freqs[...,0,1].float()*b).to(torch.bfloat16)
        out[...,rot//2:rot]=(freqs[...,1,0].float()*a+freqs[...,1,1].float()*b).to(torch.bfloat16)
        return out
    return run(q,weights[0]),run(k,weights[1])


@pytest.mark.parametrize('tokens,chunk_size',[(257,64),(577,192)])
@pytest.mark.parametrize('heads,rot',[(3,8),(3,128),(56,96)])
@pytest.mark.parametrize('bootstrap',[False,True])
@pytest.mark.parametrize('callable_input',[False,True])
def test_chunked_norm_carriers_bootstrap_and_replay(tokens,chunk_size,heads,rot,bootstrap,callable_input):
    from omni_xpu_kernel.cute.sol_attn_v2 import _prepare_chunked
    from omni_xpu_kernel import rotary
    gen=torch.Generator(device='xpu').manual_seed(17531+tokens+heads+rot)
    source=torch.randn((tokens,3*heads*128),device='xpu',dtype=torch.bfloat16,generator=gen)
    snapshot=source.clone()
    angles=torch.randn((1,tokens,1,rot//2),device='xpu',generator=gen)
    co,si=angles.cos(),angles.sin()
    freqs=torch.stack((co,-si,si,co),-1).reshape(1,tokens,1,rot//2,2,2).to(torch.bfloat16)
    weights=tuple(torch.randn(128,device='xpu',dtype=torch.bfloat16,generator=gen)*0.1+1 for _ in range(2))
    lengths=torch.arange((tokens+63)//64,device='xpu',dtype=torch.int32)*31-1
    chunks=[source[i:i+chunk_size] for i in range(0,tokens,chunk_size)]
    invocations=[]
    def factory():
        invocations.append(1)
        return iter(chunks)
    km=torch.randn((heads,128),device='xpu',generator=gen)*0.1
    vs=torch.rand((heads,128),device='xpu',generator=gen)*0.02+0.005
    c,returned_lengths,dtype=_prepare_chunked(factory if callable_input else iter(chunks),tokens,heads,freqs,weights,
        None if bootstrap else km,None if bootstrap else vs,128**-0.5,1.3,1e-6,lengths)
    assert dtype == source.dtype
    if callable_input:assert len(invocations)==(2 if bootstrap else 1)
    torch.testing.assert_close(source,snapshot,rtol=0,atol=0)
    torch.testing.assert_close(returned_lengths,lengths,rtol=0,atol=0)
    # The maintained native RMS/RoPE primitive has its own independent numerical
    # check; compare chunk carrier composition against its whole-input result.
    packed=source.clone().view(1,tokens,3,heads,128);q,k,v=packed.unbind(2)
    qr,kr=norm_rope_reference(q,k,freqs,weights,rot)
    rotary.rms_kitchen_rope_split_half_(q,k,freqs,*weights,rot_dim=rot)
    torch.testing.assert_close(q,qr,rtol=0.02,atol=0.02)
    torch.testing.assert_close(k,kr,rtol=0.02,atol=0.02)
    if bootstrap:km,vs=c[17][0],c[18][0]
    expected=producer_reference(q,k,v,km,vs,128**-0.5,1.3,lengths)
    check(c,expected)


def test_chunked_noncontiguous_rope_freqs_reuses_registered_layout_copy():
    from omni_xpu_kernel.cute import sol_attn_v2

    tokens, heads, rot = 64, 3, 8
    source = torch.randn(tokens, 3 * heads * 128, device="xpu", dtype=torch.bfloat16)
    base = torch.eye(2, device="xpu", dtype=torch.bfloat16)
    freqs = base.expand(1, tokens, 1, rot // 2, 2, 2).contiguous()
    noncontiguous = torch.stack((freqs, freqs), dim=-1)[..., 0]
    assert not noncontiguous.is_contiguous()
    weights = (torch.ones(128, device="xpu", dtype=torch.bfloat16),) * 2
    kmean = torch.zeros(heads, 128, device="xpu")
    vscale = torch.ones(heads, 128, device="xpu")

    def prepare(frequency):
        return sol_attn_v2._prepare_chunked(
            [source], tokens, heads, frequency, weights,
            kmean, vscale, 128 ** -0.5, 1.0, 1e-6, None,
        )[0]

    expected = prepare(freqs)
    first = prepare(noncontiguous)
    cached = next(iter(sol_attn_v2._ROPE_FREQ_CACHE.values()))[2]
    second = prepare(noncontiguous)
    assert next(iter(sol_attn_v2._ROPE_FREQ_CACHE.values()))[2] is cached
    for actual, wanted in zip(first, expected):
        torch.testing.assert_close(actual, wanted)
    for actual, wanted in zip(second, expected):
        torch.testing.assert_close(actual, wanted)


@pytest.mark.parametrize('kind',['short','overflow','unaligned','width','dtype','rank'])
def test_chunked_rejects_bad_coverage_and_projection(kind):
    from omni_xpu_kernel.cute.sol_attn_v2 import _prepare_chunked
    t,h=65,3
    q=torch.zeros((t,3*h*128),device='xpu',dtype=torch.bfloat16)
    freqs=torch.eye(2,device='xpu',dtype=torch.bfloat16).expand(1,t,1,48,2,2).contiguous()
    chunks=[q]
    if kind=='short':chunks=[q[:64]]
    if kind=='overflow':chunks=[q[:64],q[:64]]
    if kind=='unaligned':chunks=[q[:63],q[:2]]
    if kind=='width':chunks=[q[:,:-1]]
    if kind=='dtype':chunks=[q.float()]
    if kind=='rank':chunks=[q.unsqueeze(0).expand(2,-1,-1)]
    with pytest.raises(ValueError):
        _prepare_chunked(chunks,t,h,freqs,(torch.ones(128,device='xpu'),)*2,
            torch.zeros((h,128),device='xpu'),torch.ones((h,128),device='xpu'),128**-0.5,1.3,1e-6,None)
    assert bool((q==0).all().item())


@pytest.mark.parametrize("rot", [64, 128])
def test_interleaved_fp16_matches_split_half_after_reordering(rot):
    from omni_xpu_kernel.cute.sol_attn_v2 import sol_attn_chunked

    tokens, heads = 131, 2
    rng = torch.Generator(device="xpu").manual_seed(134)
    source = torch.randn(tokens, 3, heads, 128, generator=rng, device="xpu", dtype=torch.float16)
    angles = torch.randn(tokens, rot//2, generator=rng, device="xpu")
    cos, sin = angles.cos(), angles.sin()
    freqs = torch.stack((cos,-sin,sin,cos),dim=-1).reshape(1,tokens,1,rot//2,2,2)
    weights = tuple(torch.rand(128, generator=rng, device="xpu") for _ in range(2))
    order = torch.cat((torch.arange(0,rot,2),torch.arange(1,rot,2),torch.arange(rot,128))).to("xpu")
    baseline = source.bfloat16()
    baseline[:,:2] = baseline[:,:2].index_select(-1,order)
    def chunks(tensor):
        return tensor.reshape(tokens,-1).split(64)
    expected, km, vs = sol_attn_chunked(chunks(baseline),tokens,heads,freqs,
                                        tuple(w.index_select(0,order) for w in weights))
    result, interleaved_km, interleaved_vs = sol_attn_chunked(
        (chunk.unsqueeze(0) for chunk in chunks(source)),tokens,heads,freqs,weights,rope_split_half=False)
    assert result.dtype == torch.float16
    torch.testing.assert_close(interleaved_km.index_select(-1,order), km, rtol=.005, atol=.001)
    torch.testing.assert_close(interleaved_vs, vs, rtol=0, atol=0)
    # DPAS accumulation order can change after permuting Q/K channels.
    torch.testing.assert_close(result, expected.half(), rtol=.02, atol=.015)
