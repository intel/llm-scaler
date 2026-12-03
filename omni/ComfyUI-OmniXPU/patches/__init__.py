import logging
from dataclasses import dataclass
from pathlib import Path

from .debug import debug_enabled, verbose_debug_enabled

log = logging.getLogger("ComfyUI-OmniXPU")

# Runtime component status for the diagnostics node.
_registry = []


@dataclass(frozen=True)
class Component:
    name: str
    flag: str
    kind: str
    owner: str
    module: str


# Generic XPU operators are intentionally absent: comfy_kitchen owns their
# registration, capability checks, dispatch, and eager fallback.
COMPONENTS = (
    Component(
        "aimdo_memory_compiler_adapter",
        "aimdo_memory_compiler",
        "adapter",
        "ComfyUI-OmniXPU",
        "adapters/aimdo_memory_compiler.py",
    ),
    Component(
        "quantized_matmul_adapter",
        "quantized_matmul",
        "adapter",
        "ComfyUI-OmniXPU",
        "adapters/quantized_matmul.py",
    ),
    Component(
        "moss_w4a4_qkv_adapter",
        "quantized_matmul",
        "adapter",
        "ComfyUI-OmniXPU",
        "adapters/moss_w4a4_qkv.py",
    ),
    Component(
        "sparse_attention_adapter",
        "sparse_attention",
        "adapter",
        "ComfyUI-OmniXPU",
        "adapters/sparse_attention.py",
    ),
    Component(
        "h3_te_int8_cr_adapter",
        "h3_te_int8_cr",
        "adapter",
        "ComfyUI-OmniXPU",
        "adapters/h3_text_encoder.py",
    ),
    Component(
        "attention_adapter",
        "attention",
        "adapter",
        "ComfyUI-OmniXPU",
        "adapters/attention.py",
    ),
    Component(
        "rotary_adapter",
        "rotary",
        "adapter",
        "ComfyUI-OmniXPU",
        "adapters/rotary.py",
    ),
    Component(
        "norm_adapter",
        "norm",
        "adapter",
        "ComfyUI-OmniXPU",
        "adapters/norm.py",
    ),
    Component(
        "qwen35_gdn_precision",
        "qwen35_gdn_prefill_fp32_fix",
        "compatibility_patch",
        "ComfyUI-OmniXPU",
        "adapters/qwen35_gdn.py",
    ),
    Component(
        "h3_rms_modulation_adapter",
        "h3_rms_modulation",
        "adapter",
        "ComfyUI-OmniXPU",
        "adapters/h3_rms_modulation.py",
    ),
    Component(
        "fp8_model_adapter",
        "fp8_gemm",
        "adapter",
        "ComfyUI-OmniXPU",
        "adapters/fp8_gemm.py",
    ),
    Component(
        "int8_ffn_adapter",
        "int8_ffn",
        "adapter",
        "ComfyUI-OmniXPU",
        "adapters/int8_ffn.py",
    ),
    Component(
        "dynamic_vram_boundary_trim",
        "dynamic_vram_boundary_trim",
        "adapter",
        "ComfyUI-OmniXPU",
        "adapters/dynamic_vram.py",
    ),
    Component(
        "xpu_ram_staging_adapter",
        "xpu_ram_staging",
        "adapter",
        "ComfyUI-OmniXPU",
        "adapters/xpu_ram_staging.py",
    ),
    Component(
        "lora_memory_adapter",
        "lora_memory",
        "adapter",
        "ComfyUI-OmniXPU",
        "adapters/lora_memory.py",
    ),
    Component(
        "writable_weight_adapter",
        "writable_weights",
        "adapter",
        "ComfyUI-OmniXPU",
        "adapters/writable_weights.py",
    ),
    Component(
        "qwen_image21_qkv_adapter",
        "qwen_image21_qkv",
        "adapter",
        "ComfyUI-OmniXPU",
        "adapters/qwen_image21_qkv.py",
    ),
    Component(
        "qwen_image21_cache_adapter",
        "qwen_image21_cache",
        "adapter",
        "ComfyUI-OmniXPU",
        "adapters/qwen_image21_cache.py",
    ),
    Component(
        "seedvr_ada_reshape_patch",
        "seedvr_ada_reshape",
        "compatibility_patch",
        "upstream_pending",
        "fixes/seedvr_ada.py",
    ),
    Component(
        "seedvr_capacity_adapter",
        "seedvr_capacity",
        "adapter",
        "ComfyUI-OmniXPU",
        "adapters/seedvr_capacity.py",
    ),
    Component(
        "large_video_preprocess_adapter",
        "large_video_preprocess",
        "adapter",
        "ComfyUI-OmniXPU",
        "adapters/large_video_preprocess.py",
    ),
    Component(
        "legacy_interpolate_fix",
        "interpolate_fix",
        "legacy_fix",
        "upstream_pending",
        "fixes/legacy_interpolate.py",
    ),
    Component(
        "legacy_median_fix",
        "median_fix",
        "legacy_fix",
        "upstream_pending",
        "fixes/legacy_median.py",
    ),
)


def _record(component, status, reason=""):
    _registry.append(
        {
            "name": component.name,
            "kind": component.kind,
            "owner": component.owner,
            "module": component.module,
            "status": status,
            "reason": reason,
        }
    )
    if status == "applied":
        log.info("[OmniXPU] %s: applied", component.name)
    elif status == "skipped":
        log.info("[OmniXPU] %s: skipped (%s)", component.name, reason)
    elif status == "failed":
        log.warning("[OmniXPU] %s: FAILED (%s)", component.name, reason)


def get_status():
    return list(_registry)


def get_components():
    return [
        {
            "name": component.name,
            "flag": component.flag,
            "kind": component.kind,
            "owner": component.owner,
            "module": component.module,
        }
        for component in COMPONENTS
    ]


def _load_component(plugin_dir, pkg_name, component):
    import importlib
    import sys

    relative = Path(component.module)
    parent_parts = relative.parent.parts
    for depth in range(1, len(parent_parts) + 1):
        parts = parent_parts[:depth]
        package_name = f"{pkg_name}.{'.'.join(parts)}"
        if package_name in sys.modules:
            continue
        package_dir = plugin_dir.joinpath(*parts)
        package_init = package_dir / "__init__.py"
        spec = importlib.util.spec_from_file_location(
            package_name,
            package_init,
            submodule_search_locations=[str(package_dir)],
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[package_name] = mod
        spec.loader.exec_module(mod)

    fpath = plugin_dir / relative
    mod_name = f"{pkg_name}.{'.'.join(relative.with_suffix('').parts)}"
    spec = importlib.util.spec_from_file_location(mod_name, fpath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod.apply


def apply_all_patches(cfg):
    _registry.clear()
    if verbose_debug_enabled():
        log.info("[OmniXPU] verbose debug tracing enabled (dispatch + kernel)")
    elif debug_enabled():
        log.info("[OmniXPU] debug tracing enabled (kernel only)")

    plugin_dir = Path(__file__).resolve().parent.parent
    pkg_name = __name__.rsplit(".", 1)[0]

    for component in COMPONENTS:
        if not getattr(cfg, component.flag):
            _record(component, "skipped", "disabled by env")
            continue
        try:
            apply_fn = _load_component(plugin_dir, pkg_name, component)
            ok, reason = apply_fn()
            if ok:
                _record(component, "applied")
            else:
                _record(component, "skipped", reason or "")
        except Exception as exc:
            _record(component, "failed", str(exc))
