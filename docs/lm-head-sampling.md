# Stochastic LM-head sampling

Native MXFP6 and both MXFP8 launchers enable hybrid LM-head by default under
one shared `--hybrid-head` switch. This extends Mach's greedy paths with vocabulary-parallel
top-k/top-p and presence-penalty sampling operations from `vllm-shpgy` revision
`30ffd6f841c60afc346ad75578c9cc8380225ad9`. It leaves the original logits processor,
BF16 head parameter and ordinary sampler in place. No additional vLLM source
patch is required beyond the selected Mach profile's existing installer.

## Usage and admission

For native MXFP6 on the supported SM120 runtime:

```bash
vllm-mach-serve --model /models/MODEL
# Explicitly disable greedy and stochastic hybrid paths:
vllm-mach-serve --model /models/MODEL --no-hybrid-head
```

The shared switch controls compact greedy dispatch and bounded stochastic
dispatch together. `--no-hybrid-head` disables these compact paths and retains
each profile's original head/sampler. It does not change recurrent-state precision.
`--nvfp4-lm-head` and `--lm-head-sampling`, including their negative forms,
remain aliases of the same switch; when multiple aliases are supplied, the
last occurrence wins. There is no separate sampling-only production switch.

The 4B and 2B MXFP8 launchers use the same default and aliases. The 4B K2048
full-vocabulary replacement head is independent of this switch and remains
installed when compact hybrid is off. Its packed weights are also reused by
the compact paths when enabled. Native MXFP6 and 2B prepare their NVFP4 sidecar
only when the switch is enabled.
These model-specific profiles retain their existing installation/checkpoint
requirements. Enabling this flag does not widen their compatibility contract.

Use the selected Mach launcher to configure the shared switch. It derives the
profile-specific greedy-head and sampling environment settings together;
`VLLM_MACH_LM_HEAD_SAMPLING` in receipts is internal wiring, not a separate
production control. Diagnostic ablation tools may override it explicitly.
The block-FP8 launcher retains its original sampler and resets this flag to 0.
The plugin installs an idempotent V2 sampling hook, independently of the generic
compact-head flags, which remain disabled for the MXFP8 profiles.

Eligible calls are non-speculative decode batches whose active requests have
identical positive temperature, top-k and top-p. The supported mode is:

* `1 <= top_k <= 64`, optional top-p, and optional presence-only penalties.
  Local top-k scores/token IDs are gathered, globally filtered and sampled on
  TP rank 0, then the sampled IDs are broadcast. NVFP4 proposes candidates and
  BF16 weights refine them when its geometry/row guards admit the call.

Explicit request seeds, logprobs/token-score requests, logit bias, allowed-token
lists, minimum-token constraints, bad words, thinking budgets, repetition or
frequency penalties, min-p, grammar, LoRA, speculative decode, batch sharding,
prefill/mixed batches, diagnostics and heterogeneous sampling parameters retain
the previous path. Unfiltered sampling and top-p without a supported bounded
top-k always retain the previous path, even with the switch enabled.
The ordinary head/sampler remain callable with their original signatures.

## Optional NVFP4 head CUDA Graphs

Set `VLLM_HYBRID_NVFP4_LM_HEAD_CUDAGRAPH=1` before starting a supported
2B or 4B compact-head profile to capture independent head stages during
startup. The default is `0`; setting it to `0` keeps eager head execution.
This switch does not enable the hybrid head itself or broaden model admission.
The native MXFP6 startup path and the 4B K2048 full-vocabulary head are not
changed by this capture integration.

The [2B MXFP8 FP32 SSM comparison](mxfp8-2b-champion.md#head-cuda-graph) measured +4.07% HTTP throughput at c16 and +0.10% at c64 with this switch enabled.

The TP1 compact sidecar captures row counts 1 through 64, bounded by its
configured limit. Captured stages cover greedy token selection, bounded
candidate refinement for stochastic top-k, and coarse logits used before
presence penalties. Penalties and final stochastic sampling retain their
existing order and admission rules. Both compact greedy and stochastic
paths share the prepared sidecar.

Replay requires matching weights, candidate configuration, shape, device and
execution stream. Unsupported calls retain eager execution. Returned outputs
own their storage, so subsequent replays cannot overwrite them. Graphs use a
shared memory pool; startup time and persistent GPU memory increase. Capture
occurs after existing warmup and does not change the selected GEMM tactic.

## Numerical contract

Candidate search is approximate: BF16 refinement cannot recover tokens omitted
by NVFP4. Positive or negative presence penalties are applied before candidate
selection and again to the refined scores. Candidate width follows the existing
Mach rule: K128 for top-k=20 and K512 for top-k=64. Native launcher NVFP4 admits
up to 32 rows; the MXFP8 sidecars admit up to 64. Larger calls use complete local
projection before compact sampling.

The retained diagnostic full-distribution Gumbel utility preserves softmax
sampling in distribution, but is not reachable from serving dispatch.
Explicitly seeded requests deliberately use the original sampler.
The 4B MXFP8 profile's complete head remains its existing NVFP4/K2048 score
replacement path; fallback in that profile does not imply a pure BF16 projection.

## Validation

Run the regression suite on an idle CUDA device:

```bash
python -m pytest -q tests/native_mxfp6/test_sampling.py
```

`tools/compare_lm_head_sampling.py` runs baseline/new/new/baseline service
lifecycles with the unified hybrid switch off/on. Both arms keep the same
checkpoint, TP2, FP32 SSM, graph sizes, KV pool, request tokens and arrival schedule.
Turning the switch off also disables compact greedy search. The 4B K2048 full head remains enabled in both arms.
Each sampling/concurrency case has its own
warmup. Stochastic requests intentionally omit per-request seeds; the benchmark
records this in the workload contract. Timing contains no precision observer.

```bash
python tools/compare_lm_head_sampling.py --model /models/MODEL \
  --devices 0,1 --output /results/head-serving --rounds 2
```

For the dedicated MXFP8 profiles, use `--profile mxfp8-2b` or
`--profile mxfp8-4b` and one device. The comparison uses the corresponding
production launcher without changing its capacity, cache dtypes or graph
policy. The 2B comparison retains `--attention-backend TRITON_ATTN` and
`--hybrid-head` in the enabled arm. For example:

```bash
python tools/compare_lm_head_sampling.py --profile mxfp8-2b \
  --model /models/PREPARED-2B --devices 0 --concurrency 4 32 64 \
  --output /results/2b-head-serving --rounds 2
```

`tools/verify_lm_head_sampling.py` uses the frozen 256-query fidelity manifest.
At each scored decode state it evaluates both the proposed distribution and a
complete BF16 projection on the identical hidden states. The reference uses
public vLLM PyTorch top-k/top-p filtering, including cutoff ties. It reports global
candidate overlap, missing reference probability mass and total variation,
including presence penalties, at physical M4 and M32. Scheduling is paused
until each complete cohort is enqueued, and every scored call asserts its
physical row count. Generated token identity
is not a correctness metric for independent stochastic draws. Its observer is
diagnostic-only and must never be installed in a throughput service.

```bash
python tools/verify_lm_head_sampling.py --model /models/MODEL \
  --rows 4 32 --output /results/head-precision.json
```

MXFP8 diagnostics use each profile's accepted quality geometry and exact
checkpoint/runtime validation. Run each physical batch in a separate process:

```bash
python tools/verify_lm_head_sampling.py --profile mxfp8-4b \
  --model /models/PREPARED-4B --rows 32 --output /results/4b-m32.json
python tools/verify_lm_head_sampling.py --profile mxfp8-4b \
  --model /models/PREPARED-4B --rows 64 --output /results/4b-m64.json
```

Use `--profile mxfp8-2b` for the 2B equivalent. In addition to the complete
BF16 reference, `mean_baseline_total_variation` and
`max_baseline_total_variation` compare against the original serving head:
BF16 for 2B, K2048 for 4B. This separates the new sampling path's incremental
effect from the 4B baseline's existing approximation. Explicit-seed and
logprobs smoke checks compare the actual old/new outputs before installing
the diagnostic observer.

Total variation is `0.5 * sum(abs(p_new - p_reference))`, with zero meaning
identical conditional sampling probabilities. Missing reference mass measures
reference probability assigned to IDs outside the proposed compact set. Top-k
ID overlap can change at equal-score ties and is reported separately. These
are head-distribution metrics, not answer accuracy or BF16-model fidelity.

## Measurements

- [2B head graph throughput](mxfp8-2b-champion.md#head-cuda-graph) compares graph replay with eager execution.
- [Sampling measurements on vLLM 0.29](best-path-recheck-20261015.md) cover greedy, bounded top-k, top-p and unfiltered requests.
- [Head distribution checks](https://github.com/troycheng/vllm-mach/blob/v0.4.0/docs/lm-head-sampling.md#dedicated-2b4b-mxfp8-head-fidelity-2026-10-15) and [graph measurements](data/nvfp4-head-cudagraph-20261021.json) record the earlier ablations.
