# Native MXFP6 integration

| Model | Setup | Execution |
|---|---|---|
| Qwen4-35B-A3B | [Custom runner integration](#qwen4-35b-a3b) | TP2 expert and projection hooks on `main` |
| Qwen3.8-27B | [Dense launcher](installation.md#qwen38-27b-dense) | TP2 with owner and lossless prefill |
| Qwen3.5-35B-A3B | [MoE launcher](qwen35-moe.md) | TP2 with grouped experts and tuned projections |

## Qwen4-35B-A3B

Use the [Qwen4 `0.34.0_opt` runner](https://github.com/shpgy-shpgy/vllm/blob/f8cf5a28e260ea43df1e617c39771d25dd822d7c/vllm/models/qwen4_exp/nvidia/model.py) with a Qwen4 MXFP6 checkpoint and two RTX 5090s. [Build the native package](https://github.com/Nekofish-L/mxfp6_sm120/blob/5fb3b0d87bfbf323b8b6463f56814b30ec9aaf91/docs/development.md#source-build) at [`5fb3b0d`](https://github.com/Nekofish-L/mxfp6_sm120/commit/5fb3b0d87bfbf323b8b6463f56814b30ec9aaf91) for the ordered M64 kernel and the v6 ABI. Install Mach from this checkout into the runner environment.

```bash
python -m pip install --no-deps --force-reinstall .
export MXFP6_AUTOTUNE=off
export VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1
export VLLM_QWEN4_MXFP6_GR_DECODE=1  # quantize_hyper_connections=true
export VLLM_QWEN4_MXFP6_GR_PREFILL_AR=1
unset VLLM_MACH_MOE_PROJECTION_TUNING
```

Run TP2, PP1, DP1 with BF16 activations and CUDA Graphs. The tested configuration uses BF16 SSM, NVFP4 KV and an FP8 indexer, with expert parallelism, speculative decoding and LoRA disabled.

**Projections.** The Qwen4 runner and the Mach projection hook use native static dispatch with the v6 W6A8 ABI. The [ten Qwen4 overrides](../src/vllm_mach/mxfp6/profile/qwen4_moe_projection.json) apply only to v5. In automatic mode the Qwen4 runner overlaps the GDN BA and QKVZ projections for 4–64 rows. Check for `Enabled Qwen4 GDN BA/QKVZ projection overlap at 4..64 rows` in the worker log. Forcing the older Mach projection table with `VLLM_MACH_MOE_PROJECTION_TUNING=1` requires the v5 ABI.

**Experts.** At 64 physical token rows, [Mach](../src/vllm_mach/mxfp6/qwen4_moe.py) reads routed inputs by token index and fuses W1, SiLU and MXFP8 quantization. The kernel preserves grouped CUTLASS W1's four-way FP32 reduction order. Builds without the new operator keep the direct CUTLASS path. All other row counts use the standard grouped path. Physical rows can differ from the number of concurrent requests.

**Gated residuals.** The [Qwen4 runner patch](../src/vllm_mach/mxfp6/profile/v034/qwen4-gr-prequant.patch) extends the existing fused MXFP8 attention input quantization from 8 to 32 rows. It keeps the original eligibility checks, including the exclusion for parallel linear-attention projections. Apply it once when building the custom runner image. Installing the Mach wheel alone leaves the runner unchanged.

```bash
# From the Mach checkout, against a clean copy of the Qwen4 runner source
patch -d /path/to/qwen4-runner -p1 --batch --forward --fuzz=0 \
  < src/vllm_mach/mxfp6/profile/v034/qwen4-gr-prequant.patch
```

After installing the patched runner, check for `Using Qwen4 GR MXFP8 prequant for attention rows 1..32` in the worker log.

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
