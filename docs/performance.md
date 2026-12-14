# Model serving performance

RTX 5090 · 3,000 input / 1,000 output tokens · output tokens/s.

## Qwen4-35B-A3B

The [December 2026 measurements](data/serving-dec-2026.csv) compare two complete TP2 deployments on a pair of RTX 5090s. The block-FP8 baseline uses `vllm/vllm-openai:qwen4` with MTP and prefix caching disabled.

Output is aggregate throughput across requests. Decode/user is the per-user speed during decoding. Both are in tokens/s. Gains use the displayed rates.

| Concurrency | FP8 output | MXFP6 output | Output gain | FP8 decode/user | MXFP6 decode/user | Decode gain |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 205.36 | 364.00 | +77.25% | 215.36 | 377.00 | +75.06% |
| 4 | 580.13 | 937.98 | +61.68% | 150.24 | 275.68 | +83.49% |
| 8 | 910.15 | 1,521.22 | +67.14% | 115.62 | 223.76 | +93.53% |
| 16 | 1,308.66 | 2,469.46 | +88.70% | 93.58 | 170.89 | +82.61% |
| 32 | 1,813.57 | 3,507.30 | +93.39% | 68.11 | 129.16 | +89.63% |
| 64 | 2,320.77 | 4,819.40 | +107.66% | 47.10 | 92.73 | +96.88% |

[Qwen4 runner integration](native-mxfp6.md#qwen4-35b-a3b) · [Prefill, decode and KL against BF16](native-mxfp6.md#qwen4-measurements)

## Qwen3.5 deployments

The FP8 baseline uses `vllm/vllm-openai:v0.35.0`. The optimized deployment uses vLLM 0.34.0 with quantized SSM state. It includes 4B MXFP6 and Qwen3.5-27B. The [release tests](#vllm-034-throughput) use 4B MXFP8 or block FP8 and Qwen3.8-27B.

### Qwen3.5-2B · TP1 · MXFP8

| Concurrency | FP8 output | MXFP8 output | Output gain | FP8 decode/user | MXFP8 decode/user | Decode gain |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 372.66 | 545.92 | +46.49% | 382.00 | 555.54 | +45.43% |
| 4 | 1,297.16 | 1,612.94 | +24.34% | 348.05 | 472.02 | +35.62% |
| 8 | 2,289.00 | 3,293.11 | +43.87% | 315.87 | 440.55 | +39.47% |
| 16 | 3,518.73 | 4,806.24 | +36.59% | 262.60 | 375.33 | +42.93% |
| 32 | 5,195.70 | 8,142.52 | +56.72% | 201.60 | 302.23 | +49.92% |
| 64 | 6,435.63 | 10,230.43 | +58.97% | 134.21 | 200.85 | +49.65% |

### Qwen3.5-4B · TP1 · MXFP6

| Concurrency | FP8 output | MXFP6 output | Output gain | FP8 decode/user | MXFP6 decode/user | Decode gain |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 208.67 | 333.91 | +60.02% | 211.87 | 340.72 | +60.82% |
| 4 | 726.11 | 1,065.83 | +46.79% | 189.56 | 277.80 | +46.55% |
| 8 | 1,257.19 | 1,844.06 | +46.68% | 169.17 | 245.52 | +45.13% |
| 16 | 2,027.45 | 2,815.41 | +38.86% | 141.83 | 207.28 | +46.15% |
| 32 | 2,833.66 | 4,094.76 | +44.50% | 104.14 | 148.24 | +42.35% |

### Qwen3.5-27B · TP2 · MXFP6

| Concurrency | FP8 output | MXFP6 output | Output gain | FP8 decode/user | MXFP6 decode/user | Decode gain |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 84.98 | 115.44 | +35.84% | 87.26 | 118.40 | +35.69% |
| 4 | 285.62 | 406.90 | +42.46% | 75.92 | 110.08 | +44.99% |
| 8 | 495.03 | 709.33 | +43.29% | 68.58 | 99.58 | +45.20% |
| 16 | 670.26 | 1,024.99 | +52.92% | 60.13 | 82.50 | +37.20% |
| 32 | 1,136.47 | 1,637.14 | +44.05% | 45.78 | 65.75 | +43.62% |

### Qwen3.5-35B-A3B · TP2 · MXFP6

| Concurrency | FP8 output | MXFP6 output | Output gain | FP8 decode/user | MXFP6 decode/user | Decode gain |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 294.02 | 406.93 | +38.40% | 308.71 | 419.29 | +35.82% |
| 4 | 757.78 | 1,132.96 | +49.51% | 212.14 | 299.24 | +41.06% |
| 8 | 1,116.99 | 1,699.59 | +52.16% | 163.24 | 229.13 | +40.36% |
| 16 | 1,512.93 | 2,296.97 | +51.82% | 113.69 | 167.01 | +46.90% |
| 32 | 1,964.48 | 3,450.46 | +75.64% | 79.88 | 125.51 | +57.12% |

## vLLM 0.34 throughput

2B and 4B run on one GPU. The 27B and 35B models use two GPUs (TP2).

| Model / profile | SSM | Concurrency | vLLM 0.33 | vLLM 0.34 | Change |
|---|---|---:|---:|---:|---:|
| Qwen3.5-2B MXFP8 | FP32 | c16 | 5,157.45 | 5,161.78 | +0.08% |
| Qwen3.5-2B MXFP8 | FP32 | c64 | 9,840.45 | 9,865.12 | +0.25% |
| Qwen3.5-4B MXFP8 | FP32 | c16 | 2,684.51 | 2,777.18 | +3.45% |
| Qwen3.5-4B MXFP8 | FP32 | c64 | 4,796.72 | 4,933.82 | +2.86% |
| Qwen3.5-4B block-FP8 | FP32 | c32 | 3,008.32 | 3,064.28 | +1.86% |
| Qwen3.8-27B Dense MXFP6 FULL | FP16 | c32 | 1,727.78 | 1,726.29 | -0.09% |
| Qwen3.5-35B-A3B MXFP6 | FP16 | c32 | 3,362.91 | 3,354.01 | -0.26% |
| Qwen3.5-35B-A3B MXFP6 compact | FP32 | c128 | 4,902.56 | 4,915.76 | +0.27% |

[Precision and KV capacity](installation.md#vllm-034-qualification) · [Final 2B measurements](data/vllm034-2b-followup.json) · [Migration measurements](data/vllm034-qualification.json) · [27B precision with 400-token blocks](data/vllm034-dense-400-gold.json)

## vLLM 0.33.0 concurrency curves

These runs use PyTorch 2.14.0+cu130. FP32 recurrent state is the default.

| Model / profile | GPUs | Measured concurrency |
|---|---:|---|
| [Qwen3.5-2B · MXFP8](performance.md#qwen35-2b) | 1 | c4, c16, c24, c32, c48, c64 |
| [Qwen3.5-4B · MXFP8](performance.md#qwen35-4b) | 1 | c4, c16, c24, c32, c48, c64 |
| [Qwen3.5-4B · block-FP8](performance.md#qwen35-4b-block-fp8) | 1 | c4, c16, c32, c64 |
| [Qwen3.8-27B Dense · MXFP6](performance.md#qwen38-27b) | 2 | c4, c16, c24, c32 |
| [Qwen3.5-35B-A3B MoE · MXFP6](performance.md#qwen35-35b-a3b) | 2 | c4, c16, c24, c32 |

<a id="qwen35-2b"></a>

## Qwen3.5-2B · MXFP8

MXFP8 / FP32 SSM default; BF16 SSM optional / BF16 KV / headgraph ON · TP1 · November 2026

![Qwen3.5-2B throughput](assets/qwen35-2b-vllm033-throughput.svg)

| Concurrency | Community FP8 | MXFP8 FP32 (default) | MXFP8 BF16 (optional) | FP32 gain vs FP8 |
|---|---:|---:|---:|---:|
| c4 | 1240.06 | 1801.76 | 1884.69 | +45.30% |
| c16 | 3699.70 | 5070.80 | 5381.75 | +37.06% |
| c24 | 4926.73 | 6571.65 | 7018.89 | +33.39% |
| c32 | 5702.37 | 7544.90 | 8007.86 | +32.31% |
| c48 | 6732.99 | 8839.02 | 9395.60 | +31.28% |
| c64 | 7422.14 | 9721.13 | 10334.42 | +30.97% |

### Precision

![Qwen3.5-2B precision](assets/qwen35-2b-vllm033-precision.svg)

[Setup and benchmark](https://github.com/troycheng/vllm-mach/blob/main/docs/mxfp8-2b-champion.md) · [Measurements](data/evidence-vllm033/two_b_fp32_default_composite.json) · [MXFP8 BF16 (optional) measurements](data/evidence-vllm033/two_b_bf16_final.json)

<a id="qwen35-4b"></a>

## Qwen3.5-4B · MXFP8

MXFP8 FP32 SSM / FP8 KV / hybrid head · TP1 · November 2026

![Qwen3.5-4B throughput](assets/qwen35-4b-vllm033-throughput.svg)

| Concurrency | Community FP8 vLLM0.33 (BF16 KV) | MXFP8 FP32 SSM / FP8 KV | FP32 gain vs FP8 |
|---|---:|---:|---:|
| c4 | 688.28 | 956.35 | +38.95% |
| c16 | 2046.41 | 2684.51 | +31.18% |
| c24 | 2564.47 | 3384.25 | +31.97% |
| c32 | 2884.61 | 3820.60 | +32.45% |
| c48 | 3211.34 | 4297.35 | +33.82% |
| c64 | 3407.87 | 4796.72 | +40.75% |

### Precision

![Qwen3.5-4B precision](assets/qwen35-4b-vllm033-precision.svg)

[Setup and benchmark](https://github.com/troycheng/vllm-mach/blob/main/docs/mxfp8-champion.md) · [Measurements](data/evidence-vllm033/four_fp32.json)

<a id="block-fp8-migration-status"></a>

<a id="qwen35-4b-block-fp8"></a>

## Qwen3.5-4B · block-FP8

Block-FP8 / FP32 SSM / BF16 KV / full head / n64 + ordered + SiLU + FA2 · TP1 · November 2026

![Qwen3.5-4B block-FP8 throughput](assets/qwen35-4b-block-fp8-vllm033-throughput.svg)

| Concurrency | Community FP8 | Mach block-FP8 | Mach gain vs FP8 |
|---|---:|---:|---:|
| c4 | 688.28 | 764.49 | +11.07% |
| c16 | 2046.41 | 2145.32 | +4.83% |
| c32 | 2884.61 | 3008.32 | +4.29% |
| c64 | 3407.87 | 3671.65 | +7.74% |

### Precision

Fixed-gold precision against BF16, averaged across 256 queries and 10,479 tokens at M32 and M64. The comparison uses the previously qualified block-FP8 profile. Repeated current-profile runs produced identical values.

![Qwen3.5-4B block-FP8 precision](assets/qwen35-4b-block-fp8-vllm033-precision.svg)

| Decode rows | Previous qualified profile MAE | Mach MAE |
|---|---:|---:|
| M32 | 0.052977 | 0.052755 |
| M64 | 0.052362 | 0.051555 |

[Setup and benchmark](https://github.com/troycheng/vllm-mach/blob/main/docs/fp8-profile.md) · [Measurements](data/evidence-vllm033/block_fp8.json)

<a id="qwen38-27b"></a>

## Qwen3.8-27B Dense · MXFP6

MXFP6 / FP32 SSM or FP16 FULL / BF16 KV / head ON · TP2 · November 2026

![Qwen3.8-27B Dense throughput](assets/qwen38-27b-vllm033-throughput.svg)

| Concurrency | Community FP8 | Community NVFP4 | MXFP6 / FP32 SSM | MXFP6 / FP16 SSM | FP16 gain vs FP8 |
|---|---:|---:|---:|---:|---:|
| c4 | 271.47 | 366.88 | 418.37 | 427.43 | +57.45% |
| c16 | 798.18 | 1111.68 | 1121.78 | 1173.98 | +47.08% |
| c24 | 994.24 | 1363.64 | 1437.43 | 1506.69 | +51.54% |
| c32 | 1131.81 | 1531.52 | 1617.25 | 1727.78 | +52.66% |

### Precision

![Qwen3.8-27B Dense precision](assets/qwen38-27b-vllm033-precision.svg)

[Setup and benchmark](https://github.com/troycheng/vllm-mach/blob/main/docs/installation.md) · [Measurements](data/evidence-vllm033/dense_full.json) · [MXFP6 / FP32 SSM measurements](data/evidence-vllm033/dense_current.json)

<a id="qwen35-35b-a3b"></a>

## Qwen3.5-35B-A3B MoE · MXFP6

MXFP6 / FP32 SSM / BF16 KV / head ON / headgraph OFF · TP2 · November 2026

![Qwen3.5-35B-A3B MoE throughput](assets/qwen35-35b-a3b-vllm033-throughput.svg)

| Concurrency | Community FP8 | Community NVFP4 | MXFP6 / FP32 SSM | MXFP6 / FP16 SSM | FP32 gain vs FP8 |
|---|---:|---:|---:|---:|---:|
| c4 | 739.69 | 734.55 | 1196.01 | 1183.92 | +61.69% |
| c16 | 1647.34 | 1650.08 | 2474.88 | 2527.74 | +50.23% |
| c24 | 1956.68 | 1969.03 | 2901.03 | 3007.23 | +48.26% |
| c32 | 2186.13 | 2172.68 | 3257.79 | 3362.91 | +49.02% |

### Precision

![Qwen3.5-35B-A3B MoE precision](assets/qwen35-35b-a3b-vllm033-precision.svg)

[Setup and benchmark](https://github.com/troycheng/vllm-mach/blob/main/docs/qwen35-moe.md) · [Measurements](data/evidence-vllm033/moe_current.json) · [MXFP6 / FP16 SSM measurements](data/evidence-vllm033/moe_full_final.json)

## Measurement records

[Data and measurement protocol](data/evidence-vllm033/README.md) · [Normalized data](data/model-performance-vllm033.json) · [vLLM 0.29 → 0.33 comparison](data/evidence-vllm033/migration-status.json)

[Historical vLLM 0.29 FP8/NVFP4 comparisons](https://github.com/troycheng/vllm-mach/blob/main/docs/performance-vllm029.md)
