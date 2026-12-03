"""ComfyUI eligibility respects backend policy and explicit model precision."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

PATH = Path(__file__).parents[1] / 'ComfyUI-OmniXPU/adapters/quantized_matmul.py'
spec = importlib.util.spec_from_file_location('quantized_matmul_adapter_test', PATH)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


@pytest.mark.parametrize('device', ['xpu', 'cpu', 'cuda'])
@pytest.mark.parametrize('backend', ['xpu', 'eager', None])
def test_bridge_keeps_device_and_backend_policy(device, backend):
    upstream = {'int8_tensorwise', 'nvfp4', 'convrot_w4a4', 'asym_w4a8_int8'}
    calls = []
    def original(device=None):
        calls.append(device)
        return upstream
    def selected(name):
        if backend is None:
            raise RuntimeError('missing implementation')
        return backend
    registry = SimpleNamespace(is_available=lambda name: True, get_capable_backend=selected)
    bridged = adapter._wrap(original, lambda: torch.device(device), registry, RuntimeError)
    expected = upstream - {'int8_tensorwise'} if device == backend == 'xpu' else upstream
    assert bridged() == expected
    assert bridged(torch.device(device)) == expected
    assert calls == [None, torch.device(device)]
    assert 'int8_tensorwise' in upstream


@pytest.mark.parametrize('missing', adapter._INT8_OPERATIONS)
def test_partial_native_backend_keeps_emulation(missing):
    registry = SimpleNamespace(is_available=lambda name: True,
        get_capable_backend=lambda name: 'eager' if name == missing else 'xpu')
    bridged = adapter._wrap(lambda device=None: {'int8_tensorwise'},
        lambda: torch.device('xpu'), registry, RuntimeError)
    assert bridged() == {'int8_tensorwise'}


def test_disabled_native_backend_keeps_emulation():
    registry = SimpleNamespace(is_available=lambda name: False,
        get_capable_backend=lambda name: pytest.fail('disabled backend was consulted'))
    bridged = adapter._wrap(lambda device=None: {'int8_tensorwise'},
        lambda: torch.device('xpu'), registry, RuntimeError)
    assert bridged() == {'int8_tensorwise'}


@pytest.mark.parametrize('device', ['xpu', 'cpu', 'cuda'])
@pytest.mark.parametrize('backend', ['xpu', 'eager', None])
@pytest.mark.parametrize('available', [False, True])
def test_w4_bridge_requires_packed_companion_and_selected_backend(device, backend, available):
    upstream = {'asym_w4a8_int8', 'w6a8_int8', 'convrot_w4a4'}

    def selected(name):
        if name == 'w4a8_int8_linear':
            if backend is None:
                raise RuntimeError('missing W4 implementation')
            return backend
        return 'eager'

    registry = SimpleNamespace(is_available=lambda name: True, get_capable_backend=selected)
    bridged = adapter._wrap(lambda device=None: upstream, lambda: torch.device(device),
                            registry, RuntimeError, lambda: available)
    expected = upstream - {'asym_w4a8_int8'} if device == backend == 'xpu' and available else upstream
    assert bridged() == expected
    assert 'asym_w4a8_int8' in upstream


@pytest.mark.parametrize('available,backend,enabled', [
    (True, 'xpu', True), (False, 'xpu', False), (True, 'eager', False), (True, None, False),
])
def test_cr_w4a4_requires_dpas_and_selected_xpu(available, backend, enabled):
    original = {'convrot_w4a4'}
    target = torch.device('xpu:2')

    def select(name):
        if name == 'convrot_w4a4_linear' and backend is None:
            raise RuntimeError('missing implementation')
        return backend if name == 'convrot_w4a4_linear' else 'eager'

    registry = SimpleNamespace(is_available=lambda name: True, get_capable_backend=select)
    bridged = adapter._wrap(lambda device=None: original, lambda: target, registry, RuntimeError,
                            cr_w4a4_available=lambda device: available and device == target)
    assert ('convrot_w4a4' not in bridged()) == enabled
    assert bridged('xpu:0') == bridged('cpu') == original


@pytest.fixture(scope='module')
def comfy_ops():
    pytest.importorskip('comfy')
    # ComfyUI normally activates co-installed providers during prestartup,
    # before comfy.ops imports Kitchen. Reproduce that public startup boundary
    # rather than replacing the installed package with a source PYTHONPATH.
    runtime_path = PATH.parents[1] / 'runtime_bootstrap.py'
    runtime_spec = importlib.util.spec_from_file_location(
        'quantized_matmul_runtime_bootstrap_test', runtime_path)
    runtime = importlib.util.module_from_spec(runtime_spec)
    sys.modules[runtime_spec.name] = runtime
    runtime_spec.loader.exec_module(runtime)
    providers, errors = runtime.discover_providers()
    assert not errors, errors
    if providers:
        # This suite owns Kitchen integration. AIMDO allocator takeover must
        # precede Torch and is covered by the image validator and real server.
        state = runtime.bootstrap(dynamic_vram_override=False, providers_override=providers)
        assert state['providers']['comfy_kitchen.xpu']['status'] == 'active', state
    ops = importlib.import_module('comfy.ops')
    import comfy_kitchen as ck
    assert torch.xpu.is_available() and ck.list_backends()['xpu']['available']
    return ops


@pytest.fixture
def comfy_bridge(monkeypatch, comfy_ops):
    ops = comfy_ops
    original = ops.get_disabled_quant_formats
    monkeypatch.setattr(ops, 'get_disabled_quant_formats', original)
    assert adapter.apply() == (True, '')
    assert adapter.apply() == (True, 'already patched')
    assert 'int8_tensorwise' not in ops.get_disabled_quant_formats(torch.device('xpu'))
    assert ops.get_disabled_quant_formats(torch.device('cpu')) == original(torch.device('cpu'))
    return ops


@pytest.mark.parametrize('full_precision', [False, True])
def test_actual_cr_w4a4_checkpoint_precision(comfy_bridge, monkeypatch, full_precision):
    from comfy_kitchen.backends import xpu
    device = torch.device('xpu')
    if not xpu.supports_convrot_w4a4_dpas(device):
        pytest.skip('requires the B70 CR W4A4 companion')
    from comfy_kitchen.backends.xpu import convrot_w4a4 as cr
    disabled = comfy_bridge.get_disabled_quant_formats(device)
    assert 'convrot_w4a4' not in disabled
    factory = comfy_bridge.mixed_precision_ops({}, torch.bfloat16, disabled=disabled)
    layer = factory.Linear(256, 48, bias=False, device=device)
    config = {'format': 'convrot_w4a4', 'full_precision_matrix_mult': full_precision}
    layer.load_state_dict({
        'weight': torch.randint(-128, 128, (48, 128), dtype=torch.int8, device=device),
        'weight_scale': torch.rand(48, device=device),
        'comfy_quant': torch.tensor(list(json.dumps(config).encode()), dtype=torch.uint8),
    })
    assert layer._full_precision_mm is full_precision
    native = cr._CONVROT_W4A4_DPAS
    calls = []
    def observed(*args):
        out = native(*args)
        assert out is not None
        calls.append(1)
        return out
    monkeypatch.setattr(cr, '_CONVROT_W4A4_DPAS', observed)
    with torch.no_grad():
        layer(torch.randn(5, 256, dtype=torch.bfloat16, device=device))
    assert len(calls) == (0 if full_precision else 1)


def loaded_linear(ops, *, convrot, full_precision, width=256, output=96, group=256,
                  factory=None):
    from comfy_kitchen.tensor import QuantizedTensor
    weight = torch.randn((output, width), dtype=torch.bfloat16, device='xpu')
    quantized = QuantizedTensor.from_float(weight, 'TensorWiseINT8Layout',
        per_channel=convrot, convrot=convrot, convrot_groupsize=group)
    klass = factory or ops.mixed_precision_ops({}, torch.bfloat16,
        disabled=ops.get_disabled_quant_formats(torch.device('xpu')))
    model = klass.Linear(width, output, bias=False, device='xpu')
    configuration = {'format': 'int8_tensorwise', 'convrot': convrot,
        'convrot_groupsize': group, 'full_precision_matrix_mult': full_precision}
    # Only JSON metadata is decoded on CPU by ComfyUI's state-dict loader.
    # All weights, activations, references and numerical checks stay on XPU.
    encoded = torch.tensor(list(json.dumps(configuration).encode()), dtype=torch.uint8)
    model.load_state_dict({'weight': quantized._qdata,
        'weight_scale': quantized._params.scale, 'comfy_quant': encoded})
    model.requires_grad_(False)
    return model


@pytest.mark.parametrize('convrot', [False, True])
@pytest.mark.parametrize('full_precision', [False, True])
def test_actual_comfy_loader_and_native_dispatch(comfy_bridge, monkeypatch, convrot, full_precision):
    import comfy_kitchen as ck
    from omni_xpu_kernel import int8
    model = loaded_linear(comfy_bridge, convrot=convrot, full_precision=full_precision)
    assert model._full_precision_mm is full_precision
    assert model._full_precision_mm_config is full_precision
    x = torch.randn((37, 256), dtype=torch.bfloat16, device='xpu')
    weight = model.weight
    with torch.no_grad():
        if full_precision:
            expected = torch.nn.functional.linear(x, weight.dequantize())
        else:
            expected = ck.int8_linear(x, weight._qdata, weight._params.scale,
                out_dtype=x.dtype, convrot=convrot, convrot_groupsize=256)
    original = int8.int8_linear
    calls = []
    def observed(*args, **kwargs):
        calls.append(args[0].device.type)
        return original(*args, **kwargs)
    monkeypatch.setattr(int8, 'int8_linear', observed)
    with torch.no_grad():
        actual = model(x)
    assert calls == ([] if full_precision else ['xpu'])
    assert torch.equal(actual, expected)


def test_actual_weight_patch_preserves_comfy_full_precision_path(comfy_bridge, monkeypatch):
    from omni_xpu_kernel import int8
    model = loaded_linear(comfy_bridge, convrot=True, full_precision=False)
    model.weight_function = [lambda weight: weight * 1.25]
    x = torch.randn((37, 256), dtype=torch.bfloat16, device='xpu')
    monkeypatch.setattr(int8, 'int8_linear',
        lambda *args, **kwargs: pytest.fail('weight patch bypassed the ComfyUI cast path'))
    with torch.no_grad():
        expected = torch.nn.functional.linear(x, model.weight.dequantize() * 1.25)
        actual = model(x)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize('full_precision', [False, True])
@pytest.mark.parametrize('rows', [1, 3, 9])
@torch.inference_mode()
def test_actual_comfy_w4_loader_and_packed_dispatch(comfy_bridge, monkeypatch, full_precision, rows):
    import comfy_kitchen as ck
    from omni_xpu_kernel import int8

    ops = comfy_bridge
    assert 'asym_w4a8_int8' not in ops.get_disabled_quant_formats(torch.device('xpu'))
    width, output, group, rotation = 256, 96, 16, 64
    klass = ops.mixed_precision_ops({}, torch.bfloat16,
        disabled=ops.get_disabled_quant_formats(torch.device('xpu')))
    model = klass.Linear(width, output, bias=False, device='xpu')
    config = {'format': 'asym_w4a8_int8', 'group_size': group,
              'convrot_groupsize': rotation, 'full_precision_matrix_mult': full_precision}
    model.load_state_dict({
        'weight': torch.randint(-128, 128, (output, width // 2), device='xpu', dtype=torch.int8),
        'weight_s_rel': torch.full((output, width // group), 4., device='xpu').to(torch.float8_e4m3fn),
        'weight_s_channel': torch.full((output,), .0025, device='xpu'),
        'weight_codebook': torch.linspace(-7, 7, 16, device='xpu'),
        'comfy_quant': torch.tensor(list(json.dumps(config).encode()), dtype=torch.uint8),
    })
    model.requires_grad_(False)
    assert model._full_precision_mm is full_precision
    assert model._full_precision_mm_config is full_precision
    x = torch.randn((1, rows, width), dtype=torch.bfloat16, device='xpu')
    weight = model.weight
    if full_precision:
        expected = torch.nn.functional.linear(x, weight.dequantize())
    else:
        params = weight._params
        from comfy_kitchen.backends.eager.quantization import quantize_and_rotate_rowwise
        from comfy_kitchen.tensor.int8_utils import _build_hadamard

        # A missing packed companion is an error for decode. Build the reference
        # independently instead of disabling the capability to force a fallback.
        h = _build_hadamard(rotation, device=x.device, dtype=x.dtype)
        codes, scales = quantize_and_rotate_rowwise(x, h, rotation)
        packed = weight._qdata.to(torch.int32)
        indices = torch.stack((packed & 15, (packed >> 4) & 15), dim=-1).flatten(-2)
        decoded = (params.codebook[indices.long()].float()
                   * params.scale.float().repeat_interleave(group, dim=-1))
        decoded = decoded.round().clamp(-127, 127)
        # K=256 keeps every integer dot exact in FP32 for these INT8 operands.
        accumulators = codes.reshape(-1, width).float() @ decoded.t()
        expected = (accumulators * scales.reshape(-1, 1)
                    * params.s_channel.float()).to(x.dtype).reshape(1, rows, output)
    original = int8.w4a8_linear_prequantized
    calls = []

    def observed(*args, **kwargs):
        calls.append(tuple(args[0].shape))
        return original(*args, **kwargs)

    monkeypatch.setattr(int8, 'w4a8_linear_prequantized', observed)
    actual = model(x)
    assert calls == ([(1, rows, width)] if not full_precision and rows <= 8 else [])
    assert torch.equal(actual, expected)


@pytest.fixture
def shared_qkv(comfy_bridge):
    path = PATH.with_name("qwen_image21_qkv.py")
    spec = importlib.util.spec_from_file_location("qkv_integration_test", path)
    qkv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qkv)
    return comfy_bridge, qkv


def qkv_inputs(ops, width=256, group=256, weight_device="xpu"):
    layers = [loaded_linear(ops, convrot=True, full_precision=False,
                            width=width, output=output, group=group)
              for output in (96, 128, 64)]
    if weight_device != "xpu":
        for layer in layers:
            layer.to(weight_device)
    module = SimpleNamespace(**dict(zip(("to_q", "to_k", "to_v"), layers)))
    x = torch.randn((2, 5, width), dtype=torch.bfloat16, device="xpu")
    return module, x, layers


@pytest.mark.parametrize("width,group", [(128, 4), (128, 16), (128, 64),
                                       (1024, 64), (1024, 256), (1024, 1024)])
@pytest.mark.parametrize("weight_device", ["xpu", "cpu"])
@torch.inference_mode()
def test_shared_qkv_actual_comfy_projections_and_groups(shared_qkv, width, group, weight_device):
    ops, qkv = shared_qkv
    module, x, layers = qkv_inputs(ops, width, group, weight_device)
    expected = tuple(layer(x) for layer in layers)
    actual = qkv.project_qkv(module, x)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))
    assert qkv.get_stats()["shared_calls"] == 1


@pytest.mark.parametrize("kind", ["subclass", "class_patch", "helper_override"])
@torch.inference_mode()
def test_shared_qkv_preserves_real_class_overrides(shared_qkv, monkeypatch, kind):
    ops, qkv = shared_qkv
    module, x, layers = qkv_inputs(ops)
    layer = layers[1]
    name = "_forward" if kind == "helper_override" else "forward"
    original = getattr(type(layer), name)
    calls = []

    def custom(self, *args, **kwargs):
        calls.append(self)
        return original(self, *args, **kwargs) + 1

    if kind == "class_patch":
        monkeypatch.setattr(type(layer), name, custom)
    else:
        layer.__class__ = type("CustomizedLinear", (type(layer),), {name: custom})
    expected = tuple(item(x) for item in layers)
    calls.clear()
    actual = qkv.project_qkv(module, x)
    assert calls
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))
    assert qkv.get_stats()["fallback:module_contract"] == 1
    assert not qkv.get_stats().get("shared_calls")


@pytest.mark.parametrize("policy", ["override", "disable", "priority", "constraint", "mixed_constraint"])
@torch.inference_mode()
def test_shared_qkv_respects_real_backend_registry(shared_qkv, monkeypatch, policy):
    from contextlib import nullcontext
    from comfy_kitchen.registry import registry
    from omni_xpu_kernel import int8
    ops, qkv = shared_qkv
    module, x, layers = qkv_inputs(ops)
    # Snapshot mutable registry configuration and restore it through monkeypatch.
    if policy == "disable":
        monkeypatch.setattr(registry, "_disabled", registry._disabled | {"xpu"})
    elif policy == "priority":
        monkeypatch.setattr(registry, "_priority", ["eager", "xpu"])
    elif policy in ("constraint", "mixed_constraint"):
        original = registry.validate_backend_for_call

        def validate(backend, name, kwargs):
            if (backend == "xpu" and name == "int8_linear"
                    and (policy == "constraint" or kwargs["weight"].shape[0] == 128)):
                from comfy_kitchen.constraints import ValidationResult
                return ValidationResult.fail("weight", "test constraint")
            return original(backend, name, kwargs)

        monkeypatch.setattr(registry, "validate_backend_for_call", validate)
    context = registry.use_backend("eager") if policy == "override" else nullcontext()
    with context:
        expected = tuple(layer(x) for layer in layers)
        native_calls = []
        original_native = int8.int8_linear_prequantized

        def observed(*args, **kwargs):
            assert policy == "mixed_constraint", "backend choice bypassed"
            native_calls.append(args[2].shape[0])
            return original_native(*args, **kwargs)

        monkeypatch.setattr(int8, "int8_linear_prequantized", observed)
        actual = qkv.project_qkv(module, x)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))
    assert bool(qkv.get_stats().get("shared_calls")) == (policy == "mixed_constraint")
    if policy == "mixed_constraint":
        assert native_calls == [96, 64]
        assert qkv.get_stats()["fallback:backend_projection"] == 1
    elif policy == "constraint":
        assert qkv.get_stats()["fallback:backend_projection"] == 3
    else:
        assert qkv.get_stats()["fallback:backend"] == 1


@pytest.mark.parametrize("kind", ["forward", "pre"])
@torch.inference_mode()
def test_shared_qkv_preserves_global_module_hooks(shared_qkv, kind):
    ops, qkv = shared_qkv
    module, x, layers = qkv_inputs(ops)
    calls = []

    def forward_hook(layer, args, output):
        if layer in layers:
            calls.append(layer)
            return output + 1

    def pre_hook(layer, args):
        if layer in layers:
            calls.append(layer)
            return (args[0] + 1,)

    hooks = torch.nn.modules.module
    handle = (hooks.register_module_forward_hook(forward_hook) if kind == "forward"
              else hooks.register_module_forward_pre_hook(pre_hook))
    try:
        expected = tuple(layer(x) for layer in layers)
        calls.clear()
        actual = qkv.project_qkv(module, x)
    finally:
        handle.remove()
    assert calls == layers
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))
    assert qkv.get_stats()["fallback:module_contract"] == 1
    assert not qkv.get_stats().get("shared_calls")


def h3_adapter():
    spec = importlib.util.spec_from_file_location(
        'h3_text_encoder_adapter_test', PATH.with_name('h3_text_encoder.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('convrot,full_precision,group', [
    (True, False, 64), (True, False, 256),
    (True, True, 64), (False, False, 64),
])
def test_h3_fp32_boundary_and_file_precision(
    comfy_bridge, monkeypatch, convrot, full_precision, group
):
    import comfy_kitchen as ck
    from omni_xpu_kernel import int8
    factory = h3_adapter()._operations(comfy_bridge, {}, torch.bfloat16)
    model = loaded_linear(comfy_bridge, convrot=convrot,
        full_precision=full_precision, width=512, group=group, factory=factory).eval()
    x = torch.randn((1, 37, 512), device='xpu', dtype=torch.float32)
    with torch.no_grad():
        if convrot and not full_precision:
            expected = ck.int8_linear(x.bfloat16(), model.weight._qdata,
                model.weight._params.scale, out_dtype=torch.float32,
                convrot=True, convrot_groupsize=group)
        else:
            expected = torch.nn.functional.linear(x, model.weight.to(x.dtype).dequantize())
    original = int8.int8_linear
    calls, hooks = [], []
    def observe(*args, **kwargs):
        calls.append((args[0].dtype, kwargs.get('out_dtype')))
        return original(*args, **kwargs)
    monkeypatch.setattr(int8, 'int8_linear', observe)
    handle = torch.nn.modules.module.register_module_forward_hook(
        lambda module, inputs, output: hooks.append(module))
    try:
        with torch.no_grad(): actual = model(x)
    finally:
        handle.remove()
    assert torch.equal(actual, expected) and actual.dtype == torch.float32
    assert len(calls) == (1 if convrot and not full_precision else 0)
    assert hooks == [model]


def test_h3_weight_patch_and_disabled_backend_keep_dense_path(comfy_bridge, monkeypatch):
    import comfy_kitchen as ck
    from omni_xpu_kernel import int8
    factory = h3_adapter()._operations(comfy_bridge, {}, torch.bfloat16)
    model = loaded_linear(comfy_bridge, convrot=True, full_precision=False,
                          factory=factory).eval()
    x = torch.randn((7, 256), dtype=torch.float32, device='xpu')
    monkeypatch.setattr(int8, 'int8_linear',
        lambda *args, **kwargs: pytest.fail('native INT8 must be disabled here'))
    model.weight_function = [lambda weight: weight * 1.25]
    with torch.no_grad():
        expected = torch.nn.functional.linear(x, model.weight.to(x.dtype).dequantize() * 1.25)
        assert torch.equal(model(x), expected)
    model.weight_function = []
    with ck.use_backend('eager'), torch.no_grad():
        expected = torch.nn.functional.linear(x, model.weight.to(x.dtype).dequantize())
        assert torch.equal(model(x), expected)
    model = model.cpu()
    with torch.no_grad():
        for dtype in (torch.float32, torch.bfloat16):
            cpu_input = x.cpu().to(dtype)
            expected = torch.nn.functional.linear(cpu_input, model.weight.to(dtype).dequantize())
            assert torch.equal(model(cpu_input), expected)


def test_h3_gradient_input_keeps_dense_autograd(comfy_bridge, monkeypatch):
    from omni_xpu_kernel import int8
    factory = h3_adapter()._operations(comfy_bridge, {}, torch.bfloat16)
    model = loaded_linear(comfy_bridge, convrot=True, full_precision=False,
                          factory=factory).eval()
    monkeypatch.setattr(int8, 'int8_linear',
        lambda *args, **kwargs: pytest.fail('INT8 inference bypassed autograd'))
    for dtype in (torch.float32, torch.bfloat16):
        x = torch.randn((7, 256), device='xpu', dtype=dtype, requires_grad=True)
        actual = model(x)
        weight = model.weight.to(dtype).dequantize()
        expected = torch.nn.functional.linear(x, weight)
        assert torch.equal(actual, expected)
        actual.sum().backward()
        assert torch.equal(x.grad, torch.ones_like(actual) @ weight)


def test_h3_constructor_keeps_custom_operations_and_other_models(monkeypatch):
    adapter = h3_adapter()
    supported, other, custom, injected = object(), object(), object(), object()
    calls = []
    def original(self, dtype=None, model_class=supported, model_options={}):
        calls.append(model_options)
    monkeypatch.setattr(adapter, '_operations', lambda *args: injected)
    wrapped = adapter._wrap_init(original, object(), supported)
    options = {'quantization_metadata': {'layers': {}}}
    wrapped(object(), torch.bfloat16, supported, options)
    assert calls[-1]['custom_operations'] is injected
    assert 'custom_operations' not in options
    wrapped(object(), model_class=other, model_options=options)
    assert calls[-1] is options
    options = {**options, 'custom_operations': custom}
    wrapped(object(), model_options=options)
    assert calls[-1] is options


def test_h3_combined_and_input_activation_use_module_path(comfy_bridge):
    import comfy_kitchen as ck
    factory = h3_adapter()._operations(comfy_bridge, {}, torch.bfloat16)
    model = loaded_linear(comfy_bridge, convrot=True, full_precision=False,
                          factory=factory).eval()
    model._v_weight = model.weight
    combined = comfy_bridge.CombinedLinear((model, model))
    combined.prepare(torch.device('xpu'))
    assert combined._v_weight is None
    assert model._v_weight is model.weight
    del model._v_weight
    x = torch.randn((7, 512), device='xpu', dtype=torch.float32)
    activated = torch.nn.functional.silu(x[..., :256]) * x[..., 256:]
    with torch.no_grad():
        expected = ck.int8_linear(activated.bfloat16(), model.weight._qdata,
            model.weight._params.scale, out_dtype=torch.float32,
            convrot=True, convrot_groupsize=256)
        actual = comfy_bridge.linear_input_act(model, x, 'swiglu')
    assert torch.equal(actual, expected)


def test_h3_half_input_keeps_existing_qtensor_dispatch(comfy_bridge):
    import comfy_kitchen as ck
    factory = h3_adapter()._operations(comfy_bridge, {}, torch.bfloat16)
    model = loaded_linear(comfy_bridge, convrot=True, full_precision=False,
                          factory=factory).eval()
    x = torch.randn((7, 256), device='xpu', dtype=torch.bfloat16)
    with torch.no_grad():
        expected = ck.int8_linear(x, model.weight._qdata, model.weight._params.scale,
            out_dtype=x.dtype, convrot=True, convrot_groupsize=256)
        assert torch.equal(model(x), expected)


@pytest.mark.parametrize('shape', [(256,), (0, 256)])
def test_h3_vector_and_empty_keep_linear_contract(comfy_bridge, monkeypatch, shape):
    from omni_xpu_kernel import int8
    factory = h3_adapter()._operations(comfy_bridge, {}, torch.bfloat16)
    model = loaded_linear(comfy_bridge, convrot=True, full_precision=False,
                          factory=factory).eval()
    x = torch.randn(shape, device='xpu', dtype=torch.float32)
    monkeypatch.setattr(int8, 'int8_linear',
        lambda *args, **kwargs: pytest.fail('unsupported native rotation input'))
    with torch.no_grad():
        expected = torch.nn.functional.linear(x, model.weight.to(x.dtype).dequantize())
        assert torch.equal(model(x), expected)


@pytest.mark.parametrize("boundary", ["default", "hook", "full_precision", "different_group", "odd_n"])
def test_moss_shared_cr_w4a4_preserves_module_contract(comfy_bridge, monkeypatch, boundary):
    import importlib
    from comfy_kitchen.backends.xpu import convrot_w4a4 as cr

    if not callable(cr._CONVROT_W4A4_PREPARE):
        pytest.skip("requires prepared CR W4A4 inputs")
    # Load adapters under a package name, just as the Omni component loader does.
    monkeypatch.syspath_prepend(str(PATH.parents[1]))
    moss = importlib.import_module("adapters.moss_w4a4_qkv")
    disabled = comfy_bridge.get_disabled_quant_formats(torch.device("xpu"))
    factory = comfy_bridge.mixed_precision_ops({}, torch.bfloat16, disabled=disabled)
    layers = torch.nn.ModuleDict()
    for name in ("q", "k", "v"):
        n = 17 if boundary == "odd_n" and name == "k" else 48
        group = 64 if boundary == "different_group" and name == "v" else 256
        config = dict(format="convrot_w4a4", full_precision_matrix_mult=boundary == "full_precision",
                      convrot_groupsize=group)
        layer = factory.Linear(256, n, bias=False, device="xpu")
        layer.load_state_dict({
            "weight": torch.randint(-128, 128, (n, 128), device="xpu", dtype=torch.int8),
            "weight_scale": torch.rand(n, device="xpu"),
            "comfy_quant": torch.tensor(list(json.dumps(config).encode()), dtype=torch.uint8),
        })
        layers[name] = layer
    x = torch.randn(1, 33, 256, dtype=torch.bfloat16, device="xpu")
    if boundary == "hook":
        layers["k"].register_forward_pre_hook(lambda _layer, args: (args[0] * 2,))
    with torch.inference_mode():
        expected = tuple(layer(x) for layer in layers.values())
        groups = []
        prepare = cr.prepare_convrot_w4a4_input

        def observed(x, group):
            groups.append(group)
            return prepare(x, group)

        monkeypatch.setattr(cr, "prepare_convrot_w4a4_input", observed)
        actual = moss.project_qkv(layers, x)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
    if boundary in ("full_precision", "hook"):
        assert not groups
    elif boundary == "different_group":
        assert groups == [256, 64]
    else:
        assert groups == [256]


def test_moss_custom_projection_can_own_weights_outside_weight_attribute(comfy_bridge, monkeypatch):
    import importlib

    monkeypatch.syspath_prepend(str(PATH.parents[1]))
    moss = importlib.import_module("adapters.moss_w4a4_qkv")

    class Custom(torch.nn.Module):
        quant_format = "convrot_w4a4"
        layout_type = "TensorCoreConvRotW4A4Layout"

        def forward(self, x):
            return x + 1

    layers = torch.nn.ModuleDict({name: Custom() for name in ("q", "k", "v")})
    x = torch.zeros(4, 8, device="xpu")
    with torch.inference_mode():
        assert all(torch.equal(y, x + 1) for y in moss.project_qkv(layers, x))
