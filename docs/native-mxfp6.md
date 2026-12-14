# Native MXFP6 integration

| Model | Setup | Execution |
|---|---|---|
| Qwen4-35B-A3B | [Custom runner integration](#qwen4-35b-a3b) | TP2 expert and projection hooks on `main` |
| Qwen3.8-27B | [Dense launcher](installation.md#qwen38-27b-dense) | TP2 with owner and lossless prefill |
| Qwen3.5-35B-A3B | [MoE launcher](qwen35-moe.md) | TP2 with grouped experts and tuned projections |

## Qwen4-35B-A3B

The custom `0.34.0_opt` vLLM runner loads the Qwen4-35B-A3B MXFP6 checkpoint and calls [two Mach hooks](https://github.com/troycheng/vllm-mach/commit/c635924208d61095c2e37dd155124b7f90d20e6d). Start with that runner and [mxfp6-sm120 0.3.2](https://github.com/Nekofish-L/mxfp6_sm120/releases/tag/v0.3.2) installed. The [v0.4.0 launchers](../README.md#run-a-released-profile) serve Qwen3.x models.

Install the Mach revision below in the runner environment. It shares the 0.4.0 package version with the earlier release, so reinstall the package even if that version is present.

```bash
python -m pip install --no-deps --force-reinstall \
  "vllm-mach @ git+https://github.com/troycheng/vllm-mach.git@c635924208d61095c2e37dd155124b7f90d20e6d"
export MXFP6_AUTOTUNE=off
export VLLM_MACH_MOE_PROJECTION_TUNING=1
```

For a checkpoint with quantized gated residuals (`quantize_hyper_connections=true`), also set `VLLM_QWEN4_MXFP6_GR_DECODE=1`. Launch the Qwen4 runner with TP2 on two SM120 GPUs, BF16 activations, PP1 and DP1. Leave expert parallelism, speculative decoding and LoRA off.

- **Projections.** Before CUDA Graph capture, the runner calls [`moe_projection.prepare`](../src/vllm_mach/mxfp6/moe_projection.py). Workers verify the native ABI and install [ten W6A8 configurations](../src/vllm_mach/mxfp6/profile/qwen4_moe_projection.json) across 16, 32 and 64 physical token rows, including the 10240 × 2048 projection. Look for `Mach installed 10 Qwen4-35B TP2 projection configs (native-w6a8-30-v5)` in the worker log.
- **Experts.** At 64 physical rows, [`qwen4_moe.grouped_gemm_out`](../src/vllm_mach/mxfp6/qwen4_moe.py) prepares grouped CUTLASS W1 metadata while routing activations. SiLU and MXFP8 quantization feed the existing W2 kernel using the runner's workspace. Other row counts use the standard grouped path.

Physical rows count tokens in a kernel invocation. The [serving results](performance.md#qwen4-35b-a3b) measure concurrent requests.

### Qwen4 measurements

For a 2,048-token prefill with CUDA Graphs enabled on both paths, input throughput rose from **26,292 to 40,138 tokens/s**. At batch 32 with 3,000 tokens of context, decode step time fell **44.5%**. The MoE layers accounted for 2.87 ms of the 5.76 ms saved per step.

| Decode time (ms) | Block FP8 | MXFP6 |
|---|---:|---:|
| MoE layers | 6.802 | 3.928 |
| Standalone dense GEMMs including split-K reduction | 1.099 | 0.504 |
| Tensor-parallel communication | 0.978 | 0.376 |
| **Full step including all other work** | **12.955** | **7.192** |

Full-vocabulary next-token KL measures divergence from BF16. Lower is closer. MXFP6 was closer on the Chinese multimodal samples, while block FP8 was closer on Chinese Wikipedia.

| Evaluation set | Block FP8 KL | MXFP6 KL |
|---|---:|---:|
| Chinese multimodal samples | 0.04040 | **0.01293** |
| Chinese Wikipedia, 48 articles | **0.06639** | 0.13902 |

## Numerical and execution contracts

For Qwen3.x, `vllm-mach-install` selects the [version-matched source profile](installation.md#runtime-versions), verifies file hashes and applies the shared runtime, model patches and FlashInfer IPC changes together. The launcher verifies the installed profile before starting workers. Native GEMMs come from `mxfp6-sm120`. The Dense prefill extensions ship as separate wheels in the [native image](installation.md#build-an-image).

The base path retains packed checkpoint weights and dynamically quantizes
activations to MXFP8. Manual AR/Norm fusion changes reduction/rounding order.
The launcher uses BF16 activations/KV, TP2/PP1, V2 runner, non-speculative
text-only dense inference and full decode graphs at 1/2/4/8/16/24/32 rows.

The default launcher also enables persistent GDN at physical M1/2/4/8 and
BA overlap at M16/24/32. Persistent changes arithmetic and supports FP32 or FP16 SSM storage
with FP32 accumulation. Both routes have independent opt-outs and
retain native execution for unsupported calls. See [GDN decode and recurrent state](gdn-decode.md).

FP16 SSM is opt-in because it changes state precision. Owner prefill retains
the source series' geometry checks and numerical verification mode; it chooses
communication and MLP paths by row count. Lossless codec graph capture is
implemented but disabled in the default serving profile.

The default-enabled NVFP4 hybrid head retains the checkpoint BF16 head, creates an NVFP4 copy,
selects 128 candidates, refines with BF16 weights/FP32 accumulation and exchanges
TP argmax pairs. This approximate search can miss the BF16 winner and rounding
can change near ties. It accelerates eligible greedy and bounded top-k decode.
Full logits, logprobs, unsupported processors, structured outputs and
mixed/prefill batches retain the normal path. With `--no-hybrid-head`, greedy
uses the original BF16 projection without NVFP4 search and stochastic requests
use the original sampler.

Stochastic dispatch is enabled by default for eligible unseeded top-k decode,
including optional top-p and presence-only penalties. The shared
`--hybrid-head` / `--no-hybrid-head` switch controls both greedy and stochastic
hybrid paths. `--nvfp4-lm-head` and `--lm-head-sampling` are aliases of that
same switch. Unfiltered and top-p-only sampling retain the original sampler.
See the [stochastic sampling contract and validation](lm-head-sampling.md).

## Dense producer fusion

The optional Dense TP2 producer routes prepare during MXFP6 warmup. They use
the extension's GDN norm/output and SwiGLU/down-projection operations only for
the supported BF16 CUDA decode geometry; other rows, unsupported models, and
MoE retain the existing path. `VLLM_MACH_FUSED_GDN_QUANT` and
`VLLM_MACH_FUSED_SWIGLU_QUANT` accept `auto` (default), `0`, and `1`. `auto`
selects the operation for supported geometry. Missing required native
operations are an installation/startup error; there is no silent old-library
fallback. `0` is an explicit diagnostic opt-out. See [Dense producer
fusion](dense-producer-fusion.md) for the narrow scope and current evidence.

## Validation

Use a clean runtime after [installation](installation.md):

```bash
CUDA_VISIBLE_DEVICES=0,1 MXFP6_AUTOTUNE=off python -m pytest -q
```

The tests cover staged installation, idempotency, rejection without writes,
EXL3-free plugin registration, checkpoint scale packing, changing-input graph
replay, request eligibility, full-logit preservation, FP16 admission guards,
prefill shape/workspace contracts, and optional native TP2 transport/codec
comparisons. GPU and optional-extension tests skip when prerequisites are absent.

[vLLM 0.34 precision and KV capacity](installation.md#vllm-034-qualification) · [Throughput by model](performance.md) · [FP8 and NVFP4 comparisons](performance-vllm029.md)
