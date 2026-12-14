# Sampling benchmarks on vLLM 0.29

The October 2026 comparison measured the stochastic LM-head extension against Mach `9d878ad0c35666faef3ddf1aca67b41016ccbc6e` on RTX 5090. Each text request used 3,000 input and 1,000 output tokens. See [sampling support](lm-head-sampling.md) for current dispatch rules.

## Selected configurations

| Model / weights | GPUs | Selected state / KV | Head and implementation |
|---|---:|---|---|
| Qwen3.5-2B MXFP8 | 1 / TP1 | BF16 ordered SSM / BF16 KV | TRITON_ATTN, K128 hybrid, original BF16 head retained |
| Qwen3.5-4B MXFP8 | 1 / TP1 | BF16 ordered SSM / FP8 E4M3 KV | FLASHINFER, calibrated checkpoint KV scales, K128 compact and K2048 complete head |
| Qwen3.5-4B block-FP8 | 1 / TP1 | FP32 SSM / BF16 KV | n64 + ordered + SiLU + mixed FA2, original complete BF16 head |

## Controls and workload

Four cold service runs used baseline, candidate, candidate, baseline order with identical checkpoint, GPU, KV budget, prompts and sampling parameters. The two MXFP8 profiles used the hybrid head. Block FP8 kept its full head and original sampler in both arms.

Concurrency points are c4/16/24/32/48/64. Their greedy scored counts retain
the public six-point protocol: 40/160/120/160/240/320 requests. New stochastic cases
use `max(16, 2c)` scored requests per point, so their statistical support is
reported separately from the longer small-model greedy curve.

Each point has a separate, excluded prewarm of c requests × 256 output tokens,
then an internal warmup of c requests × 128 tokens. Uniform token IDs are in
`[1000, 240000)`. Scored contract seed is `20260924`; greedy request seeds
start at `2026092400`. Stochastic requests omit per-request seeds. All ignore
EOS, disable prefix caching and use the ordinary HTTP streaming interface.

| Case | Temperature | top-k | top-p | Presence penalty |
|---|---:|---:|---:|---:|
| Greedy | 0 | disabled | 1 | 0 |
| top-k20 | 0.7 | 20 | 0.95 | 0 |
| top-k20 + presence | 0.7 | 20 | 0.95 | 1.5 |
| top-k64 | 0.7 | 64 | 0.95 | 0 |
| top-p only | 0.7 | disabled | 0.95 | 0 |
| Unfiltered | 0.7 | disabled | 1 | 0 |

## Same-process check of unchanged paths

A separate c4 check used Qwen3.8-27B MXFP6 on two RTX 5090s. Each mode ran twice per setting with 16 requests per run. Enabling the admission checks changed mean throughput by less than 0.02% in all three modes.

[Per-cohort results and workload](data/lm-head-admission-check-20261015.json)

## Results

Two lifecycle measurements per arm are required for every comparison below.
Completed points include all six modes; unpaired points remain pending.

| Profile | Completed points | Status |
|---|---:|---|
| Qwen3.5-2B MXFP8 | 144/144 | Complete |
| Qwen3.5-4B MXFP8 | 144/144 | Complete |
| Qwen3.5-4B block-FP8 | 144/144 | Complete |

### Qwen3.5-2B MXFP8

![Qwen3.5-2B MXFP8 throughput and sampling gains](assets/best-path-recheck-20261015-2b-mxfp8.svg)

| Mode | Concurrency | Baseline tokens/s | Current tokens/s | Gain | Current TTFT ms | Current TPOT ms |
|---|---:|---:|---:|---:|---:|---:|
| greedy | c4 | 1678.50 | 1691.38 | +0.77% | 98.05 | 2.269 |
| greedy | c16 | 5311.20 | 5308.74 | -0.05% | 134.85 | 2.879 |
| greedy | c24 | 6773.95 | 6984.25 | +3.10% | 177.88 | 3.253 |
| greedy | c32 | 7983.81 | 7992.40 | +0.11% | 207.42 | 3.788 |
| greedy | c48 | 9524.66 | 9541.46 | +0.18% | 263.24 | 4.752 |
| greedy | c64 | 10541.45 | 10535.21 | -0.06% | 321.33 | 5.731 |
| top20 | c4 | 1277.59 | 1558.77 | +22.01% | 98.40 | 2.469 |
| top20 | c16 | 4417.91 | 4947.95 | +12.00% | 211.31 | 3.011 |
| top20 | c24 | 5856.15 | 6521.80 | +11.37% | 276.44 | 3.384 |
| top20 | c32 | 6754.40 | 7640.72 | +13.12% | 346.66 | 3.813 |
| top20 | c48 | 8359.04 | 9318.94 | +11.48% | 486.65 | 4.617 |
| top20 | c64 | 9323.63 | 10317.03 | +10.65% | 616.88 | 5.518 |
| top20_presence | c4 | 1274.44 | 1501.58 | +17.82% | 99.27 | 2.566 |
| top20_presence | c16 | 4411.28 | 4893.68 | +10.94% | 203.12 | 3.055 |
| top20_presence | c24 | 5838.78 | 6441.64 | +10.33% | 274.30 | 3.431 |
| top20_presence | c32 | 6788.13 | 7587.78 | +11.78% | 347.38 | 3.841 |
| top20_presence | c48 | 8287.56 | 9206.84 | +11.09% | 479.35 | 4.686 |
| top20_presence | c64 | 9227.72 | 10214.58 | +10.69% | 618.41 | 5.575 |
| top64 | c4 | 1283.15 | 1557.21 | +21.36% | 101.05 | 2.469 |
| top64 | c16 | 4384.33 | 4955.00 | +13.02% | 204.82 | 3.013 |
| top64 | c24 | 5865.65 | 6528.96 | +11.31% | 277.48 | 3.379 |
| top64 | c32 | 6799.70 | 7730.38 | +13.69% | 342.22 | 3.769 |
| top64 | c48 | 8151.55 | 9251.95 | +13.50% | 477.11 | 4.664 |
| top64 | c64 | 9188.55 | 10177.88 | +10.77% | 627.28 | 5.592 |
| topp | c4 | 1292.44 | 1298.83 | +0.49% | 99.22 | 2.982 |
| topp | c16 | 4318.25 | 4317.43 | -0.02% | 205.88 | 3.486 |
| topp | c24 | 5749.07 | 5681.41 | -1.18% | 268.78 | 3.932 |
| topp | c32 | 6669.73 | 6623.48 | -0.69% | 342.30 | 4.455 |
| topp | c48 | 8113.88 | 8146.22 | +0.40% | 481.84 | 5.353 |
| topp | c64 | 8930.68 | 9096.34 | +1.85% | 633.88 | 6.320 |
| full | c4 | 1483.94 | 1483.83 | -0.01% | 101.40 | 2.596 |
| full | c16 | 4580.84 | 4581.76 | +0.02% | 202.00 | 3.277 |
| full | c24 | 6053.81 | 6058.67 | +0.08% | 274.43 | 3.665 |
| full | c32 | 7045.75 | 7060.26 | +0.21% | 338.11 | 4.164 |
| full | c48 | 8605.37 | 8609.17 | +0.04% | 465.54 | 5.058 |
| full | c64 | 9550.30 | 9512.22 | -0.40% | 614.58 | 6.038 |

Worst measured change: **-1.18%**, topp c24.
Eligible greedy and enabled bounded-sampling audits on every rank recorded
hybrid decode and zero complete-head decode calls; prefill/mixed calls are excluded.

### Qwen3.5-4B MXFP8

![Qwen3.5-4B MXFP8 throughput and sampling gains](assets/best-path-recheck-20261015-4b-mxfp8.svg)

| Mode | Concurrency | Baseline tokens/s | Current tokens/s | Gain | Current TTFT ms | Current TPOT ms |
|---|---:|---:|---:|---:|---:|---:|
| greedy | c4 | 941.92 | 940.91 | -0.11% | 173.77 | 4.080 |
| greedy | c16 | 2751.22 | 2748.79 | -0.09% | 236.25 | 5.585 |
| greedy | c24 | 3575.00 | 3583.70 | +0.24% | 345.68 | 6.342 |
| greedy | c32 | 4062.41 | 4074.83 | +0.31% | 418.81 | 7.420 |
| greedy | c48 | 4672.32 | 4689.98 | +0.38% | 531.94 | 9.677 |
| greedy | c64 | 5232.76 | 5265.18 | +0.62% | 702.53 | 11.413 |
| top20 | c4 | 827.95 | 933.74 | +12.78% | 182.80 | 4.103 |
| top20 | c16 | 2557.84 | 2720.10 | +6.34% | 411.70 | 5.452 |
| top20 | c24 | 3357.33 | 3549.55 | +5.73% | 582.44 | 6.147 |
| top20 | c32 | 3872.15 | 4038.23 | +4.29% | 738.37 | 7.139 |
| top20 | c48 | 4471.99 | 4423.70 | -1.08% | 1208.59 | 9.262 |
| top20 | c64 | 4992.04 | 5204.79 | +4.26% | 1383.52 | 10.797 |
| top20_presence | c4 | 833.67 | 931.49 | +11.73% | 186.42 | 4.110 |
| top20_presence | c16 | 2587.27 | 2683.16 | +3.71% | 435.99 | 5.510 |
| top20_presence | c24 | 3353.70 | 3499.36 | +4.34% | 589.27 | 6.237 |
| top20_presence | c32 | 3844.08 | 4024.81 | +4.70% | 719.52 | 7.185 |
| top20_presence | c48 | 4431.77 | 4632.69 | +4.53% | 1020.34 | 9.262 |
| top20_presence | c64 | 4967.13 | 5176.89 | +4.22% | 1372.72 | 10.873 |
| top64 | c4 | 835.34 | 929.27 | +11.24% | 184.10 | 4.122 |
| top64 | c16 | 2577.33 | 2708.37 | +5.08% | 413.96 | 5.475 |
| top64 | c24 | 3361.24 | 3530.17 | +5.03% | 574.25 | 6.192 |
| top64 | c32 | 3835.63 | 4033.93 | +5.17% | 725.59 | 7.160 |
| top64 | c48 | 4460.28 | 4634.86 | +3.91% | 1021.60 | 9.256 |
| top64 | c64 | 4996.24 | 5213.39 | +4.35% | 1368.23 | 10.791 |
| topp | c4 | 838.49 | 843.30 | +0.57% | 181.63 | 4.564 |
| topp | c16 | 2532.79 | 2563.71 | +1.22% | 415.24 | 5.805 |
| topp | c24 | 3324.49 | 3328.97 | +0.13% | 561.67 | 6.612 |
| topp | c32 | 3835.42 | 3829.83 | -0.15% | 718.83 | 7.586 |
| topp | c48 | 4406.94 | 4388.63 | -0.42% | 1021.72 | 9.831 |
| topp | c64 | 4945.64 | 4956.92 | +0.23% | 1357.20 | 11.429 |
| full | c4 | 924.57 | 918.07 | -0.70% | 181.91 | 4.177 |
| full | c16 | 2660.02 | 2625.52 | -1.30% | 425.15 | 5.650 |
| full | c24 | 3464.09 | 3433.36 | -0.89% | 563.82 | 6.393 |
| full | c32 | 3937.77 | 3935.18 | -0.07% | 717.91 | 7.366 |
| full | c48 | 4522.40 | 4511.23 | -0.25% | 1022.00 | 9.536 |
| full | c64 | 5053.87 | 5046.68 | -0.14% | 1343.61 | 11.217 |

Worst measured change: **-1.30%**, full c16.
Eligible greedy and enabled bounded-sampling audits on every rank recorded
hybrid decode and zero complete-head decode calls; prefill/mixed calls are excluded.

### Qwen3.5-4B block-FP8

![Qwen3.5-4B block-FP8 throughput and sampling gains](assets/best-path-recheck-20261015-4b-block-fp8.svg)

| Mode | Concurrency | Baseline tokens/s | Current tokens/s | Gain | Current TTFT ms | Current TPOT ms |
|---|---:|---:|---:|---:|---:|---:|
| greedy | c4 | 750.32 | 750.45 | +0.02% | 189.38 | 5.145 |
| greedy | c16 | 2174.84 | 2173.83 | -0.05% | 251.53 | 7.109 |
| greedy | c24 | 2705.26 | 2701.31 | -0.15% | 371.67 | 8.502 |
| greedy | c32 | 3043.40 | 3040.14 | -0.11% | 443.86 | 10.064 |
| greedy | c48 | 3391.71 | 3387.54 | -0.12% | 584.62 | 13.550 |
| greedy | c64 | 3657.40 | 3647.68 | -0.27% | 781.38 | 16.708 |
| top20 | c4 | 689.83 | 689.36 | -0.07% | 202.72 | 5.603 |
| top20 | c16 | 2102.86 | 2095.53 | -0.35% | 459.70 | 7.151 |
| top20 | c24 | 2621.63 | 2613.26 | -0.32% | 633.66 | 8.506 |
| top20 | c32 | 2959.22 | 2941.87 | -0.59% | 789.43 | 10.024 |
| top20 | c48 | 3318.06 | 3311.96 | -0.18% | 1129.40 | 13.253 |
| top20 | c64 | 3572.49 | 3564.67 | -0.22% | 1495.72 | 16.289 |
| top20_presence | c4 | 689.18 | 688.75 | -0.06% | 203.59 | 5.607 |
| top20_presence | c16 | 2106.09 | 2102.70 | -0.16% | 459.22 | 7.125 |
| top20_presence | c24 | 2613.29 | 2617.07 | +0.14% | 622.87 | 8.504 |
| top20_presence | c32 | 2932.84 | 2944.35 | +0.39% | 786.80 | 10.018 |
| top20_presence | c48 | 3306.76 | 3296.89 | -0.30% | 1137.66 | 13.311 |
| top20_presence | c64 | 3551.35 | 3543.62 | -0.22% | 1496.72 | 16.394 |
| top64 | c4 | 686.56 | 686.28 | -0.04% | 201.22 | 5.630 |
| top64 | c16 | 2106.42 | 2106.01 | -0.02% | 458.23 | 7.114 |
| top64 | c24 | 2623.55 | 2621.20 | -0.09% | 627.58 | 8.485 |
| top64 | c32 | 2946.66 | 2947.13 | +0.02% | 789.89 | 10.004 |
| top64 | c48 | 3304.26 | 3311.15 | +0.21% | 1125.34 | 13.261 |
| top64 | c64 | 3558.71 | 3565.41 | +0.19% | 1492.54 | 16.289 |
| topp | c4 | 693.49 | 691.26 | -0.32% | 197.61 | 5.592 |
| topp | c16 | 2086.55 | 2070.69 | -0.76% | 464.55 | 7.238 |
| topp | c24 | 2594.20 | 2584.85 | -0.36% | 627.76 | 8.613 |
| topp | c32 | 2928.16 | 2922.90 | -0.18% | 790.74 | 10.094 |
| topp | c48 | 3286.90 | 3275.24 | -0.35% | 1134.86 | 13.410 |
| topp | c64 | 3538.17 | 3536.09 | -0.06% | 1502.90 | 16.427 |
| full | c4 | 747.74 | 747.42 | -0.04% | 196.74 | 5.158 |
| full | c16 | 2146.13 | 2147.41 | +0.06% | 463.21 | 6.964 |
| full | c24 | 2650.42 | 2647.96 | -0.09% | 627.78 | 8.394 |
| full | c32 | 2980.46 | 2989.55 | +0.30% | 785.38 | 9.857 |
| full | c48 | 3349.37 | 3347.04 | -0.07% | 1126.66 | 13.108 |
| full | c64 | 3599.84 | 3600.69 | +0.02% | 1486.80 | 16.124 |

Worst measured change: **-0.76%**, topp c16.

### Independent 4B top-k20 c48 confirmation

The original matrix retains its measured −1.08% mean at this point; one
current trial was 4,189.18 tokens/s versus 4,658.22 in the other trial.
A separate baseline/current/current/baseline recheck uses the same
3,000/1,000 workload and flag selection. It does not replace the matrix.

| Baseline tokens/s | Current tokens/s | Gain |
|---:|---:|---:|
| 4554.02 | 4726.16 | +3.78% |

[Machine-readable trials, latency and dispatch evidence](data/best-path-recheck-20261015.json).

## Reproduction

The [original protocol and commands](https://github.com/troycheng/vllm-mach/blob/v0.4.0/docs/best-path-recheck-20261015.md#reproduction) use the vLLM 0.29 environment. For current profiles, see [head validation](lm-head-sampling.md#validation).
