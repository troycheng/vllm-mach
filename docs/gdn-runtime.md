# Shared GDN and Mamba runtime optimizations

The shared GDN runtime preserves the head dimension through gated normalization, reads row-strided mixed-decode inputs directly and reuses the output buffer. Layers share FlashInfer prefill offsets and use fused selection of aligned state blocks. Eligible SM120 prefill reads and updates the BF16 state pool directly. See the [supported runtime versions](installation.md#runtime-versions).

The execution path depends on the backend, tensor layout and state dtype. MXFP8, FP8, NVFP4 and BF16 models can use the same operations when those conditions match.

## Installation and compatibility

The [MXFP6](native-mxfp6.md), [MXFP8](mxfp8-installation.md) and [block-FP8](fp8-profile.md) installers select the shared patch for vLLM [0.33](../src/vllm_mach/runtime/common-vllm033.patch) or [0.34](../src/vllm_mach/runtime/common-vllm034.patch) alongside the model-specific changes. Install one profile per environment.

For a compatible Qwen3.5-2B NVFP4 checkpoint, use the [MXFP8 runtime installer](mxfp8-installation.md) and start the model with the standard vLLM launcher. The dedicated Mach MXFP8 launchers require MXFP8 weights.

| Optimization | Admission |
|---|---|
| Normalization layout | CUDA GDN with three-dimensional output and gate tensors |
| Mixed decode IO | SM120, TP1, BF16 inputs/state, 16 key/value heads of dimension 128, supported strides/output layout |
| Prefill metadata reuse | FlashInfer GDN prefill; other backends retain their metadata |
| Fused block selection | CUDA Mamba/GDN with aligned state caching; CPU and `all`/`none` retain existing behavior |
| Indexed BF16 prefill state | Non-speculative SM120 FlashInfer prefill, matching 16-head state layout, supported indexed-state API and SM120 kernel |

Indexed-state support requires both the FlashInfer API and an SM120 kernel. Mach checks both and preserves the packed FP32 intermediate-state path when support is absent. It does not modify FlashInfer or lower SSM precision. Other optimizations remain available.

The Qwen3.5-4B model's 32 value heads do not satisfy the TP1 mixed-decode and
indexed state-pool guards. Normalization layout, FlashInfer prefill metadata
reuse and aligned state indexing do not require the 2B geometry.

| Model/path | Applicability |
|---|---|
| Qwen3.5-2B NVFP4, MXFP8, FP8 or BF16 | All five can apply under their respective guards; BF16 state is required for the two state/IO specializations |
| Qwen3.5-4B dense | Normalization, prefill metadata and aligned state indexing can apply; the two 16-head specializations retain fallback |
| Other dense or MoE models with GDN/Mamba | Shared normalization/metadata/indexing can apply where those functions are used; specialized IO depends on actual head geometry, dtype and layout |
| Models without the relevant GDN/Mamba operations | These changes do not optimize their attention or dense/expert GEMMs |

Weight format alone neither enables nor disables these paths. FP8 KV is also
not an admission requirement. Aligned state indexing requires `align` cache
mode; `all` and `none` bypass it. A model-specific ordered/persistent GDN
adapter may replace part of the shared computation, so applicability must be
checked on the executed path rather than inferred from the model name.

## Historical 2B NVFP4 measurements

On vLLM 0.29, the indexed-state comparison used one RTX 5090, BF16 SSM, FP8 KV, a full-vocabulary head and a FlashInfer 0.6.18 build with indexed BF16 state support. Both deployments used the same NVFP4 checkpoint, 3,000 input and 1,000 output tokens, and disabled prefix caching. The table shows the mean output tokens/s across two runs in opposite order.

| Concurrency | Reference | Optimized | Mean gain | Gains in the two runs |
|---|---:|---:|---:|---:|
| 4 | 1472.44 | 1492.69 | +1.38% | +1.50% / +1.25% |
| 16 | 4618.18 | 4771.69 | +3.32% | +3.33% / +3.32% |
| 24 | 6569.53 | 6870.95 | +4.59% | +4.80% / +4.37% |
| 32 | 7787.41 | 8177.19 | +5.01% | +5.02% / +4.99% |
| 48 | 9618.28 | 10181.02 | +5.85% | +6.24% / +5.47% |
| 64 | 10732.69 | 11473.56 | +6.90% | +7.19% / +6.62% |

All 10,479 fixed-token log probabilities matched the reference at both M4 and M32. The [original benchmark](https://github.com/troycheng/vllm-mach/blob/v0.4.0/docs/gdn-runtime.md#nvfp4-validation-protocol) includes the setup, workload, and separate GDN ablation.
