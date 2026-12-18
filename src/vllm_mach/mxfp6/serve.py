# SPDX-License-Identifier: Apache-2.0
"""Launch native MXFP6 (default TP2) or dense MXFP8 (default TP1) inference."""

from __future__ import annotations

from vllm_mach.stack import BASE_PACKAGES, NATIVE_EXTENSIONS

import argparse
import json
import os
import shlex
import sys
from pathlib import Path


def _model_config(model: str | Path) -> dict:
    config_path = Path(model) / "config.json"
    return json.loads(config_path.read_text()) if config_path.is_file() else {}


def _is_qwen35_moe(model: str | Path) -> bool:
    config = _model_config(model)
    return config.get("model_type") in ("qwen3_5_moe", "qwen3_5_moe_text")


def _is_mxfp8(model: str | Path) -> bool:
    config = _model_config(model)
    return config.get("quantization_config", {}).get("format") == "mxfp8-quantized"


def _tp_size(args) -> int:
    size = getattr(args, "tensor_parallel_size", None)
    if size is None:
        return 1 if _is_mxfp8(args.model) else 2
    if size < 1:
        raise ValueError("tensor_parallel_size must be positive")
    return size


def profile_environment(args: argparse.Namespace) -> dict[str, str]:
    dense = not _is_qwen35_moe(args.model)
    tp_size = _tp_size(args)
    native_tp2 = dense and not _is_mxfp8(args.model) and tp_size == 2
    lossless = native_tp2 if args.lossless_prefill is None else args.lossless_prefill
    owner = native_tp2 if args.owner_prefill is None else args.owner_prefill
    # Explicit values prevent stale profile flags from changing this run.
    env = {
        "VLLM_PLUGINS": "mach",
        "VLLM_MACH_GDN_PERSISTENT": str(int(getattr(args, "gdn_persistent", True))),
        "VLLM_MACH_GDN_BA_OVERLAP": str(int(getattr(args, "gdn_ba_overlap", True))),
        "MXFP6_AUTOTUNE": "off",
        "VLLM_USE_BREAKABLE_CUDAGRAPH": "0",
        "VLLM_QWEN3_5_FUSED_AR_NORM": str(int(tp_size == 2 and getattr(args, "fused_ar_norm", True))),
        "VLLM_MACH_FUSED_AR_QUANT": str(int(native_tp2 and getattr(args, "fused_ar_quant", True)
                                             and getattr(args, "fused_ar_norm", True))),
        "VLLM_QWEN3_5_FP16_SSM": str(int(args.fp16_ssm)),
        "VLLM_FLASHINFER_ALLREDUCE_BACKEND": "trtllm",
        "VLLM_ALLREDUCE_USE_FLASHINFER": "0",
        "VLLM_SM120_LOSSLESS_PREFILL": str(int(lossless)),
        "VLLM_SM120_LOSSLESS_PREFILL_GRAPH": "0",
        "VLLM_SM120_LOSSLESS_PREFILL_VERIFY": str(int(args.verify_prefill)),
        "VLLM_SM120_OWNER_PREFILL": str(int(owner)),
        "VLLM_SM120_OWNER_VERIFY": str(int(args.verify_prefill)),
        "VLLM_SM120_OWNER_VERIFY_ONLY_RAGGED": "0",
        "VLLM_SM120_OWNER_MLP_LAYERS": json.dumps(list(range(0, 64, 2))),
        "VLLM_VOCAB_PARALLEL_GREEDY": "1",
        "VLLM_HYBRID_NVFP4_LM_HEAD": str(int(getattr(args, "nvfp4_lm_head", True))),
        "VLLM_HYBRID_NVFP4_LM_HEAD_BACKEND": "b12x",
        "VLLM_HYBRID_NVFP4_LM_HEAD_CANDIDATES": "128",
        "VLLM_HYBRID_NVFP4_LM_HEAD_MAX_ROWS": "32",
        "VLLM_HYBRID_NVFP4_LM_HEAD_USE_FLASHINFER_TOPK": "1",
        "VLLM_MACH_LM_HEAD_SAMPLING": str(int(getattr(args, "nvfp4_lm_head", True))),
    }
    if BASE_PACKAGES["vllm"] == "0.33.0":
        env["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    if not dense and (lossless or owner):
        raise ValueError("Qwen3.5 MoE does not support the dense-only prefill options")
    if getattr(args, "moe_high_m_compact", False):
        if dense or _is_mxfp8(args.model) or tp_size != 2:
            raise ValueError(
                "--moe-high-m-compact requires native MXFP6 Qwen3.5 MoE with TP2"
            )
        env["VLLM_MACH_MOE_HIGH_M_COMPACT"] = "1"
    return env


def update_profile_environment(environment, settings):
    """Apply native settings without retaining the removed runner selector."""
    environment.pop("VLLM_USE_V2_MODEL_RUNNER", None)
    environment.update(settings)


def native_block_size(*, tensor_parallel_size: int, native_mxfp6: bool) -> int | None:
    # Keep the native TP2 hybrid cache geometry when vLLM's default changes
    # from 16 to 64.
    if BASE_PACKAGES["vllm"] == "0.34.0" and native_mxfp6 and tensor_parallel_size == 2:
        return 16
    return None


def build_command(
    args: argparse.Namespace, extra: list[str], *, use_native_block_size: bool = True
) -> tuple[list[str], dict]:
    env = dict(os.environ)
    env.pop("VLLM_MACH_MOE_HIGH_M_COMPACT", None)
    update_profile_environment(env, profile_environment(args))
    mxfp8 = _is_mxfp8(args.model)
    moe = _is_qwen35_moe(args.model)
    tp_size = _tp_size(args)
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        str(args.model),
        "--quantization",
        "compressed-tensors" if mxfp8 else "quark",
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        str(tp_size),
        "--max-num-seqs",
        "32",
        "--max-model-len",
        "16384",
        "--max-num-batched-tokens",
        "2048" if moe else "4096",
        "--no-enable-prefix-caching",
        "--attention-backend",
        "TRITON_ATTN",
        "--generation-config",
        "vllm",
        "--limit-mm-per-prompt",
        '{"image":0,"video":0}',
    ]
    block_size = native_block_size(
        tensor_parallel_size=tp_size, native_mxfp6=use_native_block_size and not mxfp8,
    )
    if block_size is not None:
        overrides = {option.split("=", 1)[0].replace("_", "-") for option in extra}
        if not overrides.intersection({"--block-size", "--config"}):
            command += ["--block-size", str(block_size)]
    # MXFP8 and MoE use vLLM's default compilation and graph policy.
    # Retain the validated decode-only policy for dense MXFP6 TP2.
    if not moe and not mxfp8:
        config = {
            "mode": "NONE",
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 24, 32],
        }
        command += ["--compilation-config", json.dumps(config)]
    if args.fp16_ssm:
        command += ["--mamba-ssm-cache-dtype", "float16"]
    return command + extra, env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tensor-parallel-size", "-tp", type=int, default=None)
    parser.add_argument("--fp16-ssm", action="store_true")
    parser.add_argument(
        "--fused-ar-norm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fuse TP2 AllReduce, residual and RMSNorm (default on)",
    )
    parser.add_argument(
        "--fused-ar-quant",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fuse Dense decode AR/RMSNorm/MXFP8 at eligible shapes (default on)",
    )
    parser.add_argument(
        "--gdn-persistent",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="FP32/FP16 SSM persistent decode at M1/2/4/8 (default on)",
    )
    parser.add_argument(
        "--gdn-ba-overlap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Overlap BA with QKV/conv at M16/24/32 and M33-50 with Dense TP2 AR fusion (default on)",
    )
    parser.add_argument(
        "--moe-high-m-compact",
        action="store_true",
        help="Enable compact native Qwen3.5-35B-A3B MXFP6 MoE at physical M97–160",
    )
    parser.add_argument(
        "--lossless-prefill",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Lossless prefill (default on for Dense)",
    )
    parser.add_argument(
        "--owner-prefill",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Owner prefill (default on for Dense)",
    )
    parser.add_argument("--hybrid-head", "--nvfp4-lm-head", "--lm-head-sampling",
                        dest="nvfp4_lm_head", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable hybrid LM-head for greedy and eligible top-k/presence decode (default on)")
    parser.add_argument("--verify-prefill", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args, extra = parser.parse_known_args()
    try:
        command, environment = build_command(args, extra)
    except ValueError as error:
        parser.error(str(error))
    if args.dry_run:
        selected = profile_environment(args)
        print(
            json.dumps(
                {"environment": selected, "command": shlex.join(command)}, indent=2
            )
        )
        return
    from importlib import metadata

    for enabled, package, expected in (
        (
            environment["VLLM_MACH_FUSED_AR_QUANT"] == "1",
            "vllm-mach-ar-norm",
            NATIVE_EXTENSIONS["vllm-mach-ar-norm"],
        ),
        (
            environment["VLLM_SM120_OWNER_PREFILL"] == "1",
            "vllm-mach-owner-prefill",
            NATIVE_EXTENSIONS["vllm-mach-owner-prefill"],
        ),
        (
            environment["VLLM_SM120_LOSSLESS_PREFILL"] == "1",
            "vllm-mach-lossless-prefill",
            NATIVE_EXTENSIONS["vllm-mach-lossless-prefill"],
        ),
    ):
        if enabled:
            try:
                found = metadata.version(package).split("+", 1)[0]
            except metadata.PackageNotFoundError:
                parser.error(
                    f"Install {package}=={expected} before enabling this option"
                )
            if found != expected:
                parser.error(f"Requires {package}=={expected}; found {found}")

    from .install import check_versions, install_profile

    check_versions()
    result = install_profile(
        Path(metadata.distribution("vllm").locate_file("")),
        Path(metadata.distribution("flashinfer-python").locate_file("")),
    )
    if result["changed_files"]:
        parser.error("Run vllm-mach-install --apply before serving")
    os.execvpe(command[0], command, environment)


if __name__ == "__main__":
    main()
