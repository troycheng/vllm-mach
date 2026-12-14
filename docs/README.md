# Documentation

Start with [performance by model size](performance.md), then choose the [Qwen4 runner integration](native-mxfp6.md#qwen4-35b-a3b) or a [released Qwen3.x profile](../README.md#run-a-released-profile).

## Model setup

| Model / path | Start here | Model inputs |
|---|---|---|
| Qwen4-35B-A3B MXFP6 | [Runner integration on main](native-mxfp6.md#qwen4-35b-a3b) | Qwen4 MXFP6 checkpoint and Qwen4-enabled `0.34.0_opt` runner |
| Qwen3.5-2B MXFP8 | [Champion](mxfp8-2b-champion.md) | [Public BF16 reconstruction](mxfp8-2b-model.md) |
| Qwen3.5-based 2B NVFP4 | [Shared GDN runtime](gdn-runtime.md) | Existing compatible compressed-tensors NVFP4 checkpoint |
| Qwen3.5-4B MXFP8 | [Champion](mxfp8-champion.md) | [BF16 + released L0 asset](mxfp8-model.md) |
| Qwen3.5-4B block-FP8 | [Profile](fp8-profile.md) | Existing compatible compressed-tensors checkpoint |
| Qwen3.8-27B MXFP6 | [Installation](installation.md) | [Public MXFP6 checkpoint](https://huggingface.co/nekofish/Qwen3.8-27B-MXFP6) |
| Qwen3.5-35B-A3B MXFP6 | [MoE guide](qwen35-moe.md) | [Native conversion guide](https://github.com/Nekofish-L/mxfp6_sm120/blob/main/docs/quantize-checkpoints.md) |

## Performance and precision

- [Qwen4 TP2 results](performance.md#qwen4-35b-a3b) include output throughput and per-user decode speed at c1–c64. See also [Qwen4 profiling and KL against BF16](native-mxfp6.md#qwen4-measurements) and [Qwen3.5 deployment results](performance.md#qwen35-deployments).
- [vLLM 0.34 throughput](performance.md#vllm-034-throughput) covers the five serving profiles. [Precision and KV capacity](installation.md#vllm-034-qualification) includes the 27B Dense M4/M32 checks with 400-token attention blocks.
- [Full vLLM 0.33 concurrency curves](performance.md#vllm-0330-concurrency-curves) include per-model throughput and precision. The [measurement records](data/evidence-vllm033/README.md) document each comparison.
- [Block-FP8 validation](fp8-profile.md#precision-and-qualification): precision results and benchmark commands.

## Runtime and operators

| Area | Guides |
|---|---|
| Native integration and compatibility | [MXFP6](native-mxfp6.md), [MXFP8 installation](mxfp8-installation.md) |
| GDN and scheduling | [Shared GDN/Mamba runtime](gdn-runtime.md), [MXFP6 GDN](gdn-decode.md), [MXFP8 GDN](mxfp8-gdn.md), [FP16 SSM](gdn-decode.md#recurrent-state) |
| Fusion and prefill | [Producers](dense-producer-fusion.md), [AR/Norm/MXFP8](ar-norm-mxfp8.md), [lossless prefill](../native/lossless_prefill/README.md), [owner prefill](../native/owner_prefill/README.md) |
| MoE | [Qwen4 experts and projections](native-mxfp6.md#qwen4-35b-a3b), [Qwen3.5 projection dispatch](qwen35-moe.md#projection-dispatch) |
| Block-FP8 | [Linear](fp8-linear.md), [activation](fp8-activation.md), [attention](fp8-attention.md) |

## vLLM 0.29 archive

- [vLLM 0.29 performance](performance-vllm029.md): original FP8/NVFP4 comparisons and [normalized data](data/model-performance.json).
- [2B/4B benchmark and reproduction protocol](mxfp8-benchmark.md), [October sampling recheck](best-path-recheck-20261015.md) and [fixed-gold reproduction](performance-vllm029.md#reproduce-mxfp8-fidelity).
- [Dense optimization breakdown](dense-gains-aligned-baseline-20260920.md), [MoE breakdown](moe-gains-fp8-baseline-20260920.md) and [MXFP6 fidelity](profile-fidelity-20260917.md).

## Contributing

See [contribution requirements](../CONTRIBUTING.md) for source, correctness and performance evidence.
