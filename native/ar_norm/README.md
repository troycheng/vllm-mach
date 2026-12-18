# AR norm MXFP8

`vllm-mach-ar-norm` is an optional prebuilt SM120 primitive for the Qwen3.8-27B MXFP6 TP2 decode path. It registers `torch.ops.mach_norm_quant.run` and `torch.ops.mach_norm_quant.abi()`, which returns `ar-norm-mxfp8-v1`.

The SM120 kernel supports BF16 TP2 inputs with hidden size 5120. Mach uses M2/4/8/16/24/32 by default. For larger pure decode batches, `torch.ops.mach_norm_quant.max_rows()` advertises support through M50. Older v1 wheels keep the original dispatch. See [runtime dispatch](../../docs/ar-norm-mxfp8.md#installation-and-dispatch).

## Build

Build in the [pinned native MXFP6 environment](../../docs/installation.md#runtime-versions) with the selected PyTorch and FlashInfer headers. The wheel uses CUDA 13.0, C++20, `sm_120f` and fast math.

```bash
cd native/ar_norm
CUDA_HOME=/usr/local/cuda-13.0 MAX_JOBS=2 \
  python -m pip wheel --no-deps --no-build-isolation . -w dist
python -m pip install --force-reinstall --no-deps dist/vllm_mach_ar_norm-*.whl
```

The native MXFP6 installer also builds this wheel. To rebuild it alone from the repository root, use `python deploy/install.py --native-only --native-part ar_norm --cuda-home /usr/local/cuda-13.0`.

## Source and license

The fused collective header is derived from FlashInfer's Apache-2.0 all-reduce fusion implementation. It is shipped in source distributions together with the Apache-2.0 license. The retained MXFP8 norm-quantization kernel body is copied unchanged from the validated Mach source; the binding exposes the ABI and row limit and checks inputs and device capability. FlashInfer, CUTLASS, and spdlog headers are consumed from the pinned FlashInfer package at build time.
