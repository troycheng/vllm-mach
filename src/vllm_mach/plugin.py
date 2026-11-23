# SPDX-License-Identifier: Apache-2.0

"""vLLM Mach general-plugin entry point."""

import hashlib
import logging
import os
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

from .mxfp6 import register_dense_kernel
from .stack import (
    BASE_PACKAGES, CACHE_NAMESPACE, NATIVE_VERSION, SUPPORTED_VLLM,
    check_versions, resolve_vllm_release,
)

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _integration_hash() -> str:
    # vLLM's AOT lookup precedes tracing: changes to monkeypatched forwards must
    # invalidate the lookup even when their feature flags have not changed.
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.suffix in (".py", ".cu") and path.is_file():
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def register_compile_factors() -> None:
    """Keep AOT graphs separate when Mach changes model forwards at warmup."""
    from vllm import envs

    envs.environment_variables["VLLM_MACH_CODE_HASH"] = _integration_hash
    envs.environment_variables["VLLM_MACH_STACK"] = lambda: CACHE_NAMESPACE
    for name, default in {
        "VLLM_MACH_FUSED_GEMMA_NORM": "1",
        "VLLM_MACH_MXFP8_BACKEND": "native",
        "VLLM_MACH_MXFP8_FUSED_MLP": "1",
        "VLLM_MACH_MXFP8_NORM_QUANT": "0",
        "VLLM_MACH_MXFP8_PDL": "0",
        "VLLM_MACH_GDN_TP1": "0",
        "VLLM_MACH_GDN_PERSISTENT": "0",
        "VLLM_MACH_GDN_BA_OVERLAP": "0",
        # The early AOT lookup may precede the post-load MoE graph marker.
        "VLLM_MACH_MOE_HIGH_M_COMPACT": "0",
    }.items():
        # A custom vLLM build may already expose a typed getter and model-aware
        # defaults for the same flag. Preserve its runtime semantics.
        envs.environment_variables.setdefault(
            name, lambda name=name, default=default: os.environ.get(name, default)
        )


def _check_qwen35_compact_moe() -> None:
    import mxfp6
    import torch

    if callable(getattr(mxfp6, "qwen35_compact_gemm_out", None)):
        mxfp6.load_library()
        if hasattr(torch.ops.mxfp6, "qwen35_compact_gemm_out"):
            return
    raise RuntimeError(
        "--moe-high-m-compact requires the native qwen35_compact_gemm_out API "
        "and operator. Rebuild and reinstall the wheel using deploy/build-mxfp6.py."
    )


def register() -> None:
    """Register every compatible vLLM Mach backend."""

    high_m_compact = os.environ.get("VLLM_MACH_MOE_HIGH_M_COMPACT") == "1"
    selected = high_m_compact or bool(os.environ.get("VLLM_MACH_PROFILE")) or any(
        os.environ.get(name) == "1" for name in
        ("VLLM_MACH_NATIVE_MXFP8", "VLLM_MACH_LM_HEAD_SAMPLING")
    ) or "mach" in {name.strip() for name in os.environ.get("VLLM_PLUGINS", "").split(",")}
    installed_version = version("vllm")
    installed = resolve_vllm_release(installed_version)
    if installed not in SUPPORTED_VLLM:
        if selected:
            raise RuntimeError(
                f"Explicit Mach selection requires vLLM {' or '.join(SUPPORTED_VLLM)}; found {installed_version}"
            )
        logger.warning(
            "Skipping vLLM Mach plugin: requires vLLM %s; found %s. "
            "The installed vLLM runtime will continue without external Mach hooks.",
            " or ".join(SUPPORTED_VLLM), installed_version,
        )
        return
    if selected:
        check_versions(BASE_PACKAGES, lookup=version)
        if (os.environ.get("VLLM_MACH_NATIVE_MXFP8") == "1"
                and not os.environ.get("MXFP8_LIBRARY_PATH")):
            check_versions({"mxfp6-sm120": NATIVE_VERSION}, lookup=version)
    if high_m_compact:
        _check_qwen35_compact_moe()
    if os.environ.get("VLLM_MACH_LM_HEAD_SAMPLING", "0") == "1":
        from .mxfp6.sampling import install_sampling_hook

        install_sampling_hook()
    profile = os.environ.get("VLLM_MACH_PROFILE")
    if profile == "qwen35-2b-mxfp8-champion-v1":
        from .mxfp8.two_b.profile import install_worker_hook

        install_worker_hook()
        return
    if profile == "qwen35-4b-block-fp8-v1":
        from .fp8.worker import install_worker_hook

        install_worker_hook()
        return
    if profile:
        from .mxfp8.profile import NAME, install_worker_hook

        if profile != NAME:
            raise RuntimeError(f"Unknown vLLM Mach profile: {profile}")
        install_worker_hook()
        return
    registered = register_dense_kernel()
    if registered:
        from .runtime.attention import enable_native

        enable_native()
    if registered and os.environ.get("VLLM_MACH_NATIVE_MXFP8") != "1":
        register_compile_factors()
    if os.environ.get("VLLM_MACH_NATIVE_MXFP8") == "1":
        from .mxfp8.worker import install_worker_hook

        install_worker_hook()


__all__ = ["register"]
