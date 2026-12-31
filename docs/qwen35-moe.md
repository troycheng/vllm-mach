# Qwen3.5-35B-A3B MXFP6

Mach serves a Quark E3M2 checkpoint with dynamic per-32 E4M3 activations on two SM120 GPUs. The default configuration uses TP2, BF16 activations, FP32 recurrent state and a 2,048-token scheduling budget. The launcher uses vLLM's MoE compilation and CUDA Graph defaults. To set capacity and capture sizes, pass `--max-num-seqs` and `--cudagraph-capture-sizes`.

## Launch

Start with the [native installation guide](installation.md). The first example uses the launcher defaults. The second reproduces the FP16 FULL benchmark. Select two free GPUs and supply the same checkpoint for both.

```bash
python -m pip install --no-deps --no-build-isolation /path/to/mxfp6_sm120
python -m pip install --no-deps .
vllm-mach-install --apply
MODEL=/path/to/Qwen3.5-35B-A3B-MXFP6
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 vllm-mach-serve \
  --model "$MODEL" --host 127.0.0.1 --port 8000
```

For the FP16 FULL benchmark, set graph captures and capacity explicitly.

```bash
MODEL=/path/to/Qwen3.5-35B-A3B-MXFP6
GRAPH_CONFIG='{"mode":"VLLM_COMPILE","cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4,8,10,12,14,16,20,24,28,32,36,40,48,56,64,72,80,96,112,128,160,192,224,256,320,384,448,512,640,768,784,896,1024,1280,1536,1792,2048]}'
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 \
VLLM_HYBRID_NVFP4_LM_HEAD_CUDAGRAPH=0 vllm-mach-serve \
  --model "$MODEL" --tokenizer "$MODEL" --tensor-parallel-size 2 \
  --hybrid-head --fp16-ssm --kv-cache-memory-bytes 8589934592 \
  --kv-cache-dtype bfloat16 --max-num-seqs 64 --max-model-len 16384 \
  --max-num-batched-tokens 2048 --compilation-config "$GRAPH_CONFIG" \
  --served-model-name migration-perf --host 127.0.0.1 --port 8000
```

`VLLM_HYBRID_NVFP4_LM_HEAD_CUDAGRAPH=0` leaves the private head graph off while retaining the hybrid head. The model runner uses `FULL_AND_PIECEWISE`. The FP16 FULL worker binds the native head scale and four bounded FLA prefill graph banks after normal model graph capture. The prefill graphs replay the original six kernels for qualified layouts and metadata; other inputs use the original path. They do not change the recurrent state, KV capacity or public output ownership.

The adapter retains packed expert weights, packs checkpoint scales to the
native layout and uses the package's routed grouped GEMMs for prefill. Eligible
Qwen35 TP2 layers combine the shared expert with the routed weights for the
1–4 token fused router/expert schedule and use the indirect grouped schedule
for 5–96 tokens. Larger batches use the generic routed path by default. With AR/Norm
fusion disabled, the standard vLLM runner performs the final TP reduction;
with fusion enabled, the following norm owns it.

## Projection dispatch

[Mach](../src/vllm_mach/mxfp6/moe_projection.py) selects the projection policy for Qwen3.5-35B-A3B on SM120 before CUDA Graph capture. It requires BF16 output and TP2/PP1/DP1. Context or expert parallelism, microbatching, LoRA and speculative decoding use standard dispatch.

| Native ABI | Worker setup |
|---|---|
| `native-w6a8-30-v5` | The default image uses [37 measured configurations](../src/vllm_mach/mxfp6/profile/qwen35_moe_projection.json). |
| `native-w6a8-18-v6` | Requires a build with `set_qwen35_tp2_compat`. The policy preserves the accumulation order for projections, routing and expert GEMMs. |

`VLLM_MACH_MOE_PROJECTION_TUNING=auto` selects the policy when native autotuning is off, as in the Mach launcher. Set `0` to disable the policy or `1` to require autotuning off for eligible models. Restart workers after changing the setting. The [projection study](data/moe-projection-20260923.json) records the original paired measurements and fixed-token checks.

### Build a dedicated v6 MoE image

From the Mach checkout, build against [the ordered v6 revision](https://github.com/Nekofish-L/mxfp6_sm120/commit/5fb3b0d87bfbf323b8b6463f56814b30ec9aaf91). Both native builds report version `0.3.2`. Confirm the W6A8 ABI in the worker log.

```bash
docker buildx build --load -f deploy/Dockerfile -t vllm-mach:moe-v6 \
  --build-arg MXFP6_REVISION=5fb3b0d87bfbf323b8b6463f56814b30ec9aaf91 .
```

With the default launcher settings, the log includes `Mach enabled Qwen3.5-35B TP2 ordered projections and W2 (native-w6a8-18-v6)`. The v5 build logs `Mach installed 37 Qwen3.5-35B TP2 projection configs`. Use a separate worker for [Qwen4](native-mxfp6.md#qwen4-35b-a3b), which uses static v6 dispatch.

## Compact MoE at high token counts

Pass `--moe-high-m-compact` to opt in on native Qwen3.5-35B-A3B MXFP6 TP2.
Eligible layers use compact expert scheduling for physical M97–160, where M is
the number of rows submitted to the MoE layer, including graph padding. The
schedule preserves the vLLM router's FP32 summation order and rounds the routed
output to BF16 before adding the shared expert. It uses a separate compilation
cache. Startup requires a native wheel with `qwen35_compact_gemm_out`.

On two RTX 5090s, the installed native and Mach wheels served the same Quark E3M2 checkpoint with vLLM 0.33.0, TP2, FP32 SSM, the full BF16 head, and BF16 KV. Each c128 window used 128 warmup requests, then 256 timed requests with 3,000 input and 1,000 output tokens. Both settings used 11 GiB of KV per GPU and replayed full M128 decode graphs.

| c128 run order | Default, output tok/s | Compact, output tok/s | Change |
|---|---:|---:|---:|
| Default → compact | 4,811.15 | 4,888.94 | +1.62% |
| Compact → default | 4,817.09 | 4,916.22 | +2.06% |

The geometric mean throughput change was **+1.84%**. In the earlier c64 trial, the compact configuration averaged −0.87% across two pairs, with zero graph steps in the target range. Use the default schedule for c64.

At physical M128 and M160, all 10,479 fixed-token log probabilities and top-1 predictions per shape matched the released route. Mean absolute logprob error relative to BF16 was 0.07264 at M128 and 0.07144 at M160. All 128 M128 free-generation token sequences matched.

To use the measured precision and serving configuration, keep the graph sizes
from `GRAPH_CONFIG` above and select the compact schedule explicitly.

```bash
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 vllm-mach-serve \
  --model "$MODEL" --tokenizer "$MODEL" --tensor-parallel-size 2 \
  --moe-high-m-compact --no-hybrid-head --mamba-ssm-cache-dtype float32 \
  --kv-cache-dtype bfloat16 --kv-cache-memory-bytes 11811160064 \
  --max-model-len 16384 --max-num-seqs 256 --max-num-batched-tokens 2048 \
  --enable-chunked-prefill --compilation-config "$GRAPH_CONFIG" \
  --cudagraph-metrics --host 127.0.0.1 --port 8000
```

The compact path reports `Executing Qwen3.5-35B TP2 MXFP6 compact high-M schedule`
on each worker that executes it.

## Other MoE routes

The launcher recognizes `qwen3_5_moe` and `qwen3_5_moe_text` in the local model
configuration. Native TP2 AllReduce/residual/RMSNorm fusion supports both
`NONE` and the default `VLLM_COMPILE` execution. The compiled path uses a
functional custom op with FakeTensor support: workspace checks run on real
tensors, and the normalized output and updated residual use separate buffers.
This preserves the inputs and avoids alias-driven copies during compilation.
Compiled fusion includes the TP rank in its cache namespace so rank-specific
embedding bounds and device allocations cannot be loaded by another rank.
The routed and shared expert output stays local until the following fused norm performs the TP sum;
this preserves the small-batch expert schedules. GDN decode reuses the dense
profile's
persistent route at physical M1/2/4/8 and BA projection overlap at M16/24/32.
The adapter checks the 35B TP2 geometry (hidden 2048, 8 local key heads, 16 local
value heads, packed QKV width 4096) and warms each geometry/state dtype before
CUDA Graph capture. Prefill, mixed batches, speculative decode and unsupported
layouts retain the original vLLM path. Use `--no-gdn-persistent` and
`--no-gdn-ba-overlap` to disable the routes independently.

`--nvfp4-lm-head` enables NVFP4 candidate search followed by BF16 refinement
for eligible greedy requests (at most 32 rows). The original BF16 head remains
available for full logits, logprobs and unsupported sampling options. This is
an approximate candidate search, not a replacement of the stored BF16 head.
It adds approximately 136.4 MiB per GPU at this model's TP2 vocabulary size.
Use `--no-fused-ar-norm` to independently disable communication fusion.

The default retains FP32 recurrent state. FULL selects FP16 recurrent state with
`--fp16-ssm` and keeps the hybrid head enabled; owner/lossless prefill switches remain Dense-only. This profile targets text-only,
non-speculative TP2/PP1 inference;
dense-model benchmark numbers do not describe its performance.

Startup should report `Using native mxfp6-sm120 grouped MoE backend` and,
when weight geometry matches, `Enabled Qwen3.5-35B TP2 MXFP6 fused small-batch
router/shared-expert schedule`.

## Performance and numerical fidelity

The [vLLM 0.34 results](performance.md#vllm-034-throughput) cover the standard FP16-state profile at c32 and the compact FP32-state profile at c128. The [vLLM 0.33 curves](performance.md#qwen35-35b-a3b) cover c4 through c32. The September 28 vLLM 0.29 measurements are retained in the [historical MoE report](performance-vllm029.md#qwen35-35b-a3b).

The [vLLM 0.29 breakdown](moe-gains-fp8-baseline-20260920.md) separates graph, sampling, communication, state and head changes. The [fixed-token results](profile-fidelity-20260917.md) compare MXFP6, FP8 and NVFP4 against BF16 at M4 and M32.
