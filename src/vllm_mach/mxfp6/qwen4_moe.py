# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B TP2 routed experts on SM120."""

import mxfp6
import torch


def grouped_gemm_out(
    workspace: mxfp6.Qwen35GroupedWorkspace,
    hidden: torch.Tensor,
    router_logits: torch.Tensor,
    w1: torch.Tensor,
    w1_scales: torch.Tensor,
    w2: torch.Tensor,
    w2_scales: torch.Tensor,
    *,
    renormalize: bool,
) -> None:
    """Write routed W2 output, using grouped CUTLASS W1 at 64 token rows."""
    if hidden.shape[0] != 64:
        return mxfp6.qwen35_grouped_gemm_out(
            workspace,
            hidden,
            router_logits,
            w1,
            w1_scales,
            w2,
            w2_scales,
            renormalize=renormalize,
        )

    # The indirect schedule aliases router inputs with permuted outputs.
    # Direct routing needs both. Borrow W2's idle output until SiLU completes.
    arena = workspace.routed_output.view(torch.uint8).flatten()
    quantized = arena[: hidden.numel()].view_as(hidden)
    scale_end = hidden.numel() + workspace.packed_input_scales.numel()
    packed_scales = arena[hidden.numel() : scale_end]
    routes = workspace.source_tokens.numel()
    gate_up = arena[scale_end : scale_end + routes * 512 * 2].view(torch.bfloat16)
    gate_up = gate_up.view(routes, 512)
    mxfp6.qwen35_topk_quant_route_out(
        quantized,
        workspace.input_scales,
        packed_scales,
        workspace.topk_weights,
        workspace.topk_ids,
        workspace.permuted,
        workspace.grouped_input_scales,
        workspace.expert_cursors,
        workspace.expert_offsets,
        workspace.scale_offsets,
        workspace.inverse_permutation,
        hidden,
        router_logits,
        grouped_output=gate_up,
        weight=w1,
        weight_scales=w1_scales,
        renormalize=renormalize,
    )
    mxfp6.silu_and_mul_mxfp8_grouped_out(
        workspace.activated,
        workspace.activated_scales,
        gate_up,
        workspace.expert_offsets,
        workspace.scale_offsets,
        use_pdl=True,
    )
    mxfp6.grouped_gemm_w6a8_out(
        workspace.routed_output,
        workspace.activated,
        workspace.activated_scales,
        w2,
        w2_scales,
        workspace.expert_offsets,
        workspace.scale_offsets,
        tile_n=-11,
        use_pdl=True,
    )
