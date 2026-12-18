# Native MXFP6 GDN decode

These options apply to Qwen3.8-27B Dense and Qwen3.5-35B-A3B MoE on two SM120 GPUs with BF16 activations and native MXFP6 QKV projections. See the [launcher settings](installation.md#configuration-and-memory).

## Recurrent state

The launcher stores recurrent state in FP32 by default. Add `--fp16-ssm` to store it in FP16. Convolution state and attention KV stay in BF16. FP16 changes rounding at every state update. Check [precision for the measured profiles](installation.md#vllm-034-qualification) when choosing a configuration.

## Decode schedule

| Default optimization | Physical token rows | Disable with |
|---|---|---|
| Persistent GDN | 1, 2, 4, 8 | `--no-gdn-persistent` |
| BA overlap | 16, 24, 32 and [Dense TP2 with AR fusion](ar-norm-mxfp8.md#installation-and-dispatch) at 33–50 with FP32 state | `--no-gdn-ba-overlap` |

Both routes support FP32 and FP16 recurrent state. Workers prepare scratch buffers and streams during warmup. Prefill, mixed batches, other geometries, speculative decoding, LoRA and split QKV follow the original path.

Persistent GDN fuses BA, convolution, gating and the recurrent update. It changes floating-point operation order. Padding slots at or below zero produce zero core output and leave both state pools unchanged. The workspace requires serialized graph replay within each worker.

BA overlap runs the native BA GEMM and contiguous a/b splits on an auxiliary stream while the main stream executes QKV and convolution. The streams join before recurrence. The norm and output projection keep their native implementations.

## Validation protocol

`tools/verify_gdn_gpu.py` tests both SD and DS convolution-state layouts at
M1/2/4/8 with FP32 and FP16 state (16 cases), four changing-input steps with slot reuse, CUDA Graph/eager equality, finite results,
nonzero initial state, null indices 0/-1 and untouched canary slots. The native
reference receives index zero for either padding convention, since its
convolution kernel only recognizes zero. Persistent graph/eager outputs and
state updates are compared bitwise; comparison to the native arithmetic uses
a relative output L2 tolerance of 0.02 and reports the actual errors.
Select `--model 27b` (default) or `--model 35b` to test the corresponding geometry.
The adapter regression tests also compare both geometries at M4/16/24/32
against the native composition, requiring bitwise equality for BA overlap.

`tests/native_mxfp6/test_gdn_decode.py` checks row/state admission and disabled,
prefill, speculative, missing-metadata and mixed-batch fallbacks. The wheel
ships the CUDA source and host support; no dependency files are overwritten
by enabling either option.

[Fixed-token M4 measurements](data/gdn-m4-fidelity.json) · [Original 27B ablations](https://github.com/troycheng/vllm-mach/blob/v0.4.0/docs/gdn-decode.md#isolated-serving-ablations) · [MoE measurements](qwen35-moe.md#performance-and-numerical-fidelity)
