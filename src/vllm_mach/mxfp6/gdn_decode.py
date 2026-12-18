# SPDX-License-Identifier: Apache-2.0
"""Native TP2 GDN and optional Qwen3.5-4B MXFP8 TP1 decode paths.

Persistent uses FP32 or FP16 SSM at physical M1/2/4/8. BA overlap uses M16/24/32
with FP32 or FP16 SSM, plus M33-50 for fused Dense TP2 with FP32 state.
Prefill, speculative, mixed and unsupported calls
retain the original vLLM method. Shared persistent scratch assumes vLLM's
serialized worker execution, including CUDA Graph replay.
Set VLLM_MACH_GDN_TP1=1 to test the TP1 adapter; TP2 behavior is unchanged.
"""

from __future__ import annotations

import os
from collections import Counter
from functools import partial

import torch

PERSISTENT_ROWS = (1, 2, 4, 8)
OVERLAP_ROWS = (16, 24, 32)
_STATS = Counter()
_AUX_STREAMS: dict[int, torch.cuda.Stream] = {}
_COMPILED_OP_REGISTERED = False


def _compiled_forward_out(
    x: torch.Tensor, output: torch.Tensor, layer_name: str
) -> None:
    from vllm.forward_context import get_forward_context

    layer = get_forward_context().no_compile_layers[layer_name]
    result = _forward(layer, layer._mach_gdn_original,
                      layer._mach_gdn_persistent, layer._mach_gdn_aux, x)
    output.copy_(result)


def _compiled_fake_out(
    x: torch.Tensor, output: torch.Tensor, layer_name: str
) -> None:
    return None


def _compiled_dispatch(layer_name, x):
    # The caller owns a stable graph buffer; a split op cannot hand a fresh
    # eager allocation to a downstream replay that captured a different address.
    output = torch.empty_like(x)
    torch.ops.vllm.mach_gdn_forward_out(x, output, layer_name)
    return output


def _prepare_compiled_dispatch(model):
    global _COMPILED_OP_REGISTERED
    from vllm.config import CompilationMode
    from vllm.utils.torch_utils import direct_register_custom_op

    owner = next((m for m in model.modules()
                  if getattr(m, "vllm_config", None) is not None), None)
    if owner is None:
        return False
    config = owner.vllm_config.compilation_config
    if config.mode != CompilationMode.VLLM_COMPILE:
        return False
    if not _COMPILED_OP_REGISTERED:
        direct_register_custom_op(
            op_name="mach_gdn_forward_out", op_func=_compiled_forward_out,
            mutates_args=["output"], fake_impl=_compiled_fake_out,
        )
        _COMPILED_OP_REGISTERED = True
    # Prefill state updates must execute outside captured piecewise regions,
    # just like vLLM's original GDN attention custom op.
    if "vllm::mach_gdn_forward_out" not in config.splitting_ops:
        config.splitting_ops.append("vllm::mach_gdn_forward_out")
    return True


def enabled(name: str) -> bool:
    return os.environ.get("VLLM_MACH_GDN_" + name) == "1"


def stats() -> dict:
    """Host dispatch/capture counts, not counts of CUDA Graph replays."""
    from .gdn.legacy import receipt
    return dict(_STATS, legacy=receipt())


def select_path(rows, state_dtype, metadata, *, persistent, overlap, extra_rows=()):
    if (
        metadata is None
        or metadata.spec_sequence_masks is not None
        or metadata.num_spec_decodes != 0
        or metadata.num_prefills != 0
        or metadata.num_decodes <= 0
        or metadata.num_actual_tokens != rows
        or metadata.non_spec_state_indices_tensor is None
    ):
        return None
    if (
        persistent
        and rows in PERSISTENT_ROWS
        and state_dtype in (torch.float32, torch.float16)
    ):
        return "persistent"
    if (
        overlap
        and (rows in OVERLAP_ROWS or rows in extra_rows)
        and state_dtype in (torch.float16, torch.float32)
    ):
        return "overlap"
    return None


def _layer_geometry(layer):
    """Return hidden width, local value heads and packed QKV width."""
    hidden = layer.in_proj_ba.weight.shape[1]
    heads = layer.num_v_heads // layer.tp_size
    return hidden, heads, (2 * (layer.num_k_heads // layer.tp_size) + heads) * 128


def _eligible_layer(layer):
    if type(layer).__name__ != "QwenGatedDeltaNetAttention" or layer.tp_size not in (1, 2):
        return False
    weight = getattr(layer.in_proj_ba, "weight", None)
    if weight is None or weight.ndim != 2:
        return False
    hidden, heads, qkv_dim = _layer_geometry(layer)
    return (
        layer.num_k_heads == 16
        and (layer.tp_size, hidden, layer.num_v_heads) in (
            (2, 5120, 48), (2, 2048, 32), (1, 2560, 32))
        and layer.head_k_dim == layer.head_v_dim == 128
        and not layer.gqa_interleaved_layout
        and not layer.disable_tp_for_ba_proj
        and layer.enable_fused_gdn_decode
        and layer.enable_packed_recurrent_decode
        and layer.activation in ("silu", "swish")
        and tuple(layer.in_proj_ba.weight.shape) == (2 * heads, hidden)
        and layer.in_proj_ba.weight.dtype == torch.bfloat16
        and getattr(layer.in_proj_ba, "bias", None) is None
        and tuple(layer.conv1d.weight.shape) == (qkv_dim, 1, 4)
        and layer.conv1d.weight.dtype == torch.bfloat16
        and (
            getattr(layer.conv1d, "bias", None) is None
            or layer.conv1d.bias.dtype == torch.bfloat16
        )
        and tuple(layer.A_log.shape) == (heads,)
        and tuple(layer.dt_bias.shape) == (heads,)
        and layer.A_log.dtype == torch.float32
        and layer.dt_bias.dtype == torch.bfloat16
        and layer.norm.weight.dtype in (torch.bfloat16, torch.float32)
    )


def _forward(layer, original, persistent, aux, hidden_states, quantized=None):
    from vllm.forward_context import get_forward_context

    # CUDA streams cannot be pickled into vLLM's AOT model cache. Warmup owns
    # the process-local streams; the serialized forward stores only a device id.
    if isinstance(aux, int):
        aux = _AUX_STREAMS[aux]
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    hidden, heads, qkv_dim = _layer_geometry(layer)
    rows = hidden_states.shape[0]
    if (
        hidden_states.shape != (rows, hidden)
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
    ):
        return original(hidden_states)
    raw = get_forward_context().attn_metadata
    md = raw.get(layer.prefix) if isinstance(raw, dict) else None
    if md is None or not layer.kv_cache:
        return original(hidden_states)
    conv, state = layer.kv_cache
    path = select_path(
        rows, state.dtype, md, persistent=persistent, overlap=aux is not None,
        extra_rows=getattr(layer, "_mach_gdn_extra_rows", ()),
    )
    if path is None or conv.dtype != torch.bfloat16:
        return original(hidden_states)
    conv = conv if is_conv_state_dim_first() else conv.transpose(-1, -2)
    indices = md.non_spec_state_indices_tensor[:rows]
    # Shape/stride checks stay on the host; index values remain on device.
    if (
        conv.shape[1:] != (qkv_dim, 3)
        or state.shape[1:] != (heads, 128, 128)
        or state.stride(-1) != 1
        or state.stride(-2) != 128
        or state.stride(-3) != 128 * 128
        or indices.ndim != 1
        or indices.shape[0] != rows
        or indices.dtype != torch.int32
        or indices.stride(0) != 1
    ):
        return original(hidden_states)
    core = torch.zeros(
        (rows, heads, 128), device=hidden_states.device, dtype=torch.bfloat16
    )
    if path == "persistent":
        from .gdn import persistent as kernel

        if quantized is None:
            mixed, _ = layer.in_proj_qkvz(hidden_states)
        else:
            from .ar_norm import projected

            mixed = projected(*quantized, layer.in_proj_qkvz)
        qkv, z = mixed.split([qkv_dim, heads * 128], -1)
        kernel.execute(
            hidden_states,
            layer._mach_gdn_ba,
            qkv,
            layer.conv1d.weight.view(qkv_dim, 4),
            layer._mach_gdn_bias,
            conv,
            layer.A_log,
            layer.dt_bias,
            128**-0.5,
            state,
            indices,
            core.unsqueeze(1),
        )
    else:
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
            causal_conv1d_update,
        )
        from vllm.third_party.flash_linear_attention.ops import (
            fused_recurrent_gated_delta_rule_packed_decode,
        )

        main = torch.cuda.current_stream(hidden_states.device)
        aux.wait_stream(main)
        with torch.cuda.stream(aux):
            ba, _ = layer.in_proj_ba(hidden_states)
            b, a = layer.split_ba(ba)
            b, a = b.contiguous(), a.contiguous()
        if quantized is None:
            mixed, _ = layer.in_proj_qkvz(hidden_states)
        else:
            from .ar_norm import projected

            mixed = projected(*quantized, layer.in_proj_qkvz)
        qkv, z = mixed.split([qkv_dim, heads * 128], -1)
        qkv = causal_conv1d_update(
            qkv,
            conv,
            layer.conv1d.weight.view(qkv_dim, 4),
            layer.conv1d.bias,
            layer.activation,
            conv_state_indices=indices,
            validate_data=False,
        )
        main.wait_stream(aux)
        ba.record_stream(main)
        b.record_stream(main)
        a.record_stream(main)
        from .gdn import legacy
        if not legacy.decode(layer, qkv, a, b, state, core.unsqueeze(1), indices):
            fused_recurrent_gated_delta_rule_packed_decode(
                mixed_qkv=qkv,
                a=a,
                b=b,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                scale=128**-0.5,
                initial_state=state,
                out=core.unsqueeze(1),
                ssm_state_indices=indices,
                use_qk_l2norm_in_kernel=True,
            )
    if getattr(layer, "_mach_gdn_output_fused", False):
        from .gdn_output import project as output_projection

        output = output_projection(layer, core, z)
    else:
        layer._rms_norm_gated_cuda(core, z.reshape(rows, heads, 128), core)
        output = layer.out_proj(core.flatten(-2))[0]
    key = f"{path}_m{rows}"
    if not _STATS[key]:
        from vllm.logger import init_logger

        init_logger("vllm.mach.gdn").info(
            "Mach GDN selected %s at physical M%d", path, rows
        )
    _STATS[key] += 1
    return output


@torch.inference_mode()
def prepare(model):
    """Install on eligible native MX layers and warm before graph capture."""
    persistent, overlap = enabled("PERSISTENT"), enabled("BA_OVERLAP")
    if not (persistent or overlap):
        return
    from vllm.logger import init_logger
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    from .dense import Mxfp6Sm120LinearKernel
    from .dense_mxfp8 import Mxfp8Sm120LinearKernel

    layers = []
    for layer in model.modules():
        if not _eligible_layer(layer) or hasattr(layer, "_mach_gdn_prepared"):
            continue
        scheme = getattr(layer.in_proj_qkvz, "scheme", None)
        native_tp2 = layer.tp_size == 2 and isinstance(
            getattr(scheme, "ocp_mx_linear", None), Mxfp6Sm120LinearKernel)
        native_tp1 = layer.tp_size == 1 and enabled("TP1") and isinstance(
            getattr(scheme, "kernel", None), Mxfp8Sm120LinearKernel)
        if not (native_tp2 or native_tp1):
            continue
        if layer.get_state_dtype()[1] not in (torch.float16, torch.float32):
            continue
        device = layer.in_proj_ba.weight.device
        if not device.type == "cuda" or torch.cuda.get_device_capability(device) != (
            12,
            0,
        ):
            continue
        layers.append(layer)
    if not layers:
        if any(hasattr(m, "_mach_gdn_prepared") for m in model.modules()):
            return
        init_logger("vllm.mach.gdn").warning(
            "Mach GDN requested but no eligible native MX layers found"
        )
        return
    device = layers[0].in_proj_ba.weight.device
    aux = torch.cuda.Stream(device=device) if overlap else None
    if aux is not None:
        _AUX_STREAMS[device.index] = aux
    if persistent:
        from .gdn import persistent as kernel
    from .gdn_output import prepare as prepare_output
    for layer in layers:
        prepare_output(layer)
        hidden, heads, qkv_dim = _layer_geometry(layer)
        if persistent:
            layer._mach_gdn_ba = layer.in_proj_ba.weight.T.contiguous()
            layer._mach_gdn_bias = layer.conv1d.bias
            if layer._mach_gdn_bias is None:
                layer._mach_gdn_bias = torch.zeros(
                    qkv_dim, device=device, dtype=torch.bfloat16
                )
        if aux is not None:
            aux.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(aux):
                for rows in OVERLAP_ROWS:
                    layer.in_proj_ba(
                        torch.zeros((rows, hidden), device=device, dtype=torch.bfloat16)
                    )
            torch.cuda.current_stream(device).wait_stream(aux)
    warmed = set()
    for layer in layers:
        if not persistent:
            break
        hidden, heads, qkv_dim = _layer_geometry(layer)
        state_dtype = layer.get_state_dtype()[1]
        key = (hidden, heads, qkv_dim, state_dtype)
        if key in warmed:
            continue
        warmed.add(key)
        # Hidden and packed QKV widths differ for 35B. Warm the exact kernel
        # geometry and scratch before any CUDA Graph capture.
        for rows in PERSISTENT_ROWS:
            x = torch.zeros((rows, hidden), device=device, dtype=torch.bfloat16)
            qkv = torch.zeros((rows, qkv_dim), device=device, dtype=torch.bfloat16)
            conv = torch.zeros(
                (rows + 1, 3, qkv_dim), device=device, dtype=torch.bfloat16
            ).transpose(1, 2)
            if is_conv_state_dim_first():
                conv = conv.contiguous()
            state = torch.zeros(
                (rows + 1, heads, 128, 128), device=device, dtype=state_dtype
            )
            indices = torch.arange(1, rows + 1, device=device, dtype=torch.int32)
            kernel.execute(
                x,
                layer._mach_gdn_ba,
                qkv,
                layer.conv1d.weight.view(qkv_dim, 4),
                layer._mach_gdn_bias,
                conv,
                layer.A_log,
                layer.dt_bias,
                128**-0.5,
                state,
                indices,
            )
    torch.cuda.synchronize(device)
    compiled = _prepare_compiled_dispatch(model)
    for layer in layers:
        if compiled:
            layer._mach_gdn_original = layer._forward_method
            layer._mach_gdn_persistent = persistent
            layer._mach_gdn_aux = device.index if aux is not None else None
            layer._forward_method = partial(_compiled_dispatch, layer.prefix)
        else:
            layer._forward_method = partial(
                _forward, layer, layer._forward_method, persistent,
                device.index if aux is not None else None,
            )
        layer._mach_gdn_prepared = True
    from .gdn import legacy
    for layer in layers:
        legacy.prepare(layer)
    legacy.prepare_attention(model)
    torch.cuda.synchronize(device)
    _STATS["prepared_layers"] += len(layers)
    init_logger("vllm.mach.gdn").info(
        "Mach GDN prepared %d layers: persistent=%s rows=%s, BA overlap=%s rows=%s",
        len(layers),
        persistent,
        PERSISTENT_ROWS,
        overlap,
        OVERLAP_ROWS,
    )
