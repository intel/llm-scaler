"""Reuse the rotated and packed MOSS activation across unfused CR INT4 projections."""

import functools
import inspect
import textwrap

import torch

from .qwen_image21_qkv import _default_projection_methods, _uses_default_projection

_LAYOUT = "TensorCoreConvRotW4A4Layout"


def _can_share(layer, methods):
    return (getattr(layer, "quant_format", None) == "convrot_w4a4"
            and getattr(layer, "layout_type", None) == _LAYOUT
            and _uses_default_projection(layer, methods)
            and getattr(getattr(layer, "weight", None), "_layout_cls", None) == _LAYOUT
            and not layer._full_precision_mm and not getattr(layer, "comfy_force_cast_weights", False)
            and not layer.weight_function and not layer.bias_function
            and getattr(layer, "pre_quant_scale", None) is None
            and not layer._forward_hooks and not layer._forward_pre_hooks
            and type(layer).__call__ is torch.nn.Module.__call__
            and getattr(layer._call_impl, "__func__", None) is torch.nn.Module._call_impl
            and not getattr(layer, "_compiled_call_impl", None))


def project_qkv(projections, x):
    import comfy.model_management as mm
    import comfy.ops as ops
    from comfy_kitchen.backends import xpu
    from comfy_kitchen.backends.xpu.convrot_w4a4 import prepare_convrot_w4a4_input
    from comfy_kitchen.registry import registry

    layers = projections["q"], projections["k"], projections["v"]
    hooks = torch.nn.modules.module
    if (type(x) is not torch.Tensor or x.device.type != "xpu" or torch.is_grad_enabled()
            or x.requires_grad or mm.in_training or torch.compiler.is_compiling()
            or hooks._global_forward_hooks or hooks._global_forward_pre_hooks
            or not all(_can_share(layer, _default_projection_methods(ops.mixed_precision_ops))
                       for layer in layers)):
        return tuple(layer(x) for layer in layers)

    prepared = None
    prepared_group = None
    outputs = []
    for layer in layers:
        ops.run_every_op()
        # Preserve the normal weight-only forward's cast, offload lifetime and logical dtype.
        with ops.CastBiasWeightContext(
                layer, input=None, dtype=layer.weight.dtype, device=x.device, bias_dtype=x.dtype,
                offloadable=True, compute_dtype=x.dtype, want_requant=True) as (weight, bias):
            weight = weight.to(dtype=x.dtype)
            params = getattr(weight, "_params", None)
            if (getattr(weight, "_layout_cls", None) == _LAYOUT and not params.transposed
                    and params.linear_dtype == "int4" and params.quant_group_size == 64
                    and weight.shape[-1] == x.shape[-1]):
                data, scales = weight._qdata, params.scale
                args = dict(x=x, qweight=data, wscales=scales, bias=bias,
                            convrot_groupsize=params.convrot_groupsize,
                            quant_group_size=params.quant_group_size, linear_dtype=params.linear_dtype)
                if registry.get_implementation("convrot_w4a4_linear", kwargs=args) is xpu.convrot_w4a4_linear:
                    if prepared_group != params.convrot_groupsize:
                        prepared = prepare_convrot_w4a4_input(x, params.convrot_groupsize)
                        prepared_group = params.convrot_groupsize
                    if prepared is not None:
                        out = prepared.try_project(data, scales, bias)
                        if out is not None:
                            outputs.append(out.reshape(*x.shape[:-1], data.shape[0]))
                            continue
            outputs.append(layer._forward(x, weight, bias))
    return tuple(outputs)


def apply():
    try:
        import comfy.ldm.moss_image.model as moss
        import comfy.model_management as mm
        import comfy.ops as ops
        from comfy_kitchen.backends.xpu import supports_convrot_w4a4_dpas
        from comfy_kitchen.backends.xpu.convrot_w4a4 import _CONVROT_W4A4_PREPARE
    except ImportError:
        return False, "MOSS or the prepared CR INT4 input API is unavailable"
    if not callable(_CONVROT_W4A4_PREPARE) or not supports_convrot_w4a4_dpas(mm.get_torch_device()):
        return False, "prepared CR INT4 inputs are unavailable on this device"
    if ops.QUANT_ALGOS.get("convrot_w4a4", {}).get("quantize_input") is not False:
        return False, "unsupported MOSS CR INT4 weight format"
    original = moss.Block.forward
    if getattr(original, "__omnixpu_moss_w4a4__", False):
        return True, "already applied"
    call = 'self.proj["q"](y), self.proj["k"](y), self.proj["v"](y)'
    if original.__module__ != moss.__name__ or original.__closure__ or hasattr(original, "__wrapped__"):
        return False, "custom MOSS block forward"
    source = textwrap.dedent(inspect.getsource(original))
    if source.count(call) != 1:
        return False, "unsupported MOSS QKV call site"
    # Keep the original module globals so later attention patches remain visible.
    replacements = {}
    exec(compile(source.replace(call, "_omnixpu_moss_qkv(self.proj, y)"), inspect.getfile(original), "exec"),
         original.__globals__, replacements)
    original.__globals__["_omnixpu_moss_qkv"] = project_qkv
    forward = functools.update_wrapper(replacements[original.__name__], original)
    forward.__omnixpu_moss_w4a4__ = True
    moss.Block.forward = forward
    return True, ""
