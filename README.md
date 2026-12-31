<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/vllm-mach-horizontal-dark.png">
    <img src="assets/logo/vllm-mach-horizontal-light.png" alt="vLLM Mach" width="720">
  </picture>
</p>

<p align="center">MXFP6, MXFP8 and block-FP8 inference for vLLM on NVIDIA RTX 5090</p>

<p align="center">
  <a href="https://github.com/troycheng/vllm-mach/releases"><img alt="Release" src="https://img.shields.io/github/v/release/troycheng/vllm-mach?sort=semver"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <img alt="vLLM" src="https://img.shields.io/badge/vLLM-0.33.0%20%7C%200.34.0-6C5CE7">
</p>

Mach accelerates Qwen inference on **RTX 5090 (SM120)**. It combines [native MXFP kernels](https://github.com/Nekofish-L/mxfp6_sm120) with vLLM model loading, attention, recurrent state updates and CUDA Graphs.

## Qwen4-35B-A3B on two RTX 5090s

The [Qwen4 integration](docs/native-mxfp6.md#qwen4-35b-a3b) uses a dedicated `0.34.0_opt` vLLM runner and an MXFP6 checkpoint. At 64 token rows, Mach can fuse the first expert projection, SiLU and MXFP8 quantization while preserving the original FP32 summation order.

<!-- PERFORMANCE:BEGIN -->
At 64 concurrent requests, the optimized MXFP6 deployment delivered **4,819 output tokens/s** versus **2,321** for vLLM block FP8 (**2.08×**). Per-user decode speed rose from **47.10 to 92.73 tokens/s**. Each request used 3,000 input and 1,000 output tokens.

![Qwen4-35B-A3B TP2 output throughput from 1 to 64 concurrent requests, comparing vLLM FP8 with MXFP6](docs/assets/qwen4-35b-a3b-throughput.svg)

[Throughput and per-user decode speed](docs/performance.md#qwen4-35b-a3b) · [Prefill, decode and precision](docs/native-mxfp6.md#qwen4-measurements)

## Qwen3.5 at 32 concurrent requests

Output tokens/s on RTX 5090 with 3,000 input and 1,000 output tokens per request. These deployment tests compare stock vLLM 0.35.0 FP8 with optimized vLLM 0.34.0.

| Model | GPUs | Optimized format | vLLM FP8 | Optimized | Gain |
|---|---:|---|---:|---:|---:|
| Qwen3.5-2B | 1 | MXFP8 | 5,195.70 | 8,142.52 | **+56.7%** |
| Qwen3.5-4B | 1 | MXFP6 | 2,833.66 | 4,094.76 | **+44.5%** |
| Qwen3.5-27B | 2 | MXFP6 | 1,136.47 | 1,637.14 | **+44.1%** |
| Qwen3.5-35B-A3B | 2 | MXFP6 | 1,964.48 | 3,450.46 | **+75.6%** |

[All Qwen3.5 measurements](docs/performance.md#qwen35-deployments) · [v0.4.0 benchmarks](docs/performance.md#vllm-034-throughput) · [FP8 and NVFP4 comparisons](docs/performance-vllm029.md)
<!-- PERFORMANCE:END -->

## Run a released profile

[Mach v0.5.0](https://github.com/troycheng/vllm-mach/releases/tag/v0.5.0) includes the [Qwen4 integration for the custom runner](docs/native-mxfp6.md#qwen4-35b-a3b) and five Qwen3.x profiles for vLLM 0.34.0 and 0.33.0. The Docker builds below serve Qwen3.x. Use Linux x86-64, Python 3.12, Docker Buildx and the NVIDIA container runtime. See [runtime versions](docs/installation.md#runtime-versions).

```bash
git clone --branch v0.5.0 --depth 1 https://github.com/troycheng/vllm-mach.git
cd vllm-mach
```

| Model / checkpoint | Build file | Serving command | Setup |
|---|---|---|---|
| Qwen3.5-2B MXFP8 | `deploy/Dockerfile.mxfp8` | `vllm-mach-mxfp8-2b-serve` | [Prepare and serve](docs/mxfp8-2b-champion.md) |
| Qwen3.5-4B MXFP8 | `deploy/Dockerfile.mxfp8` | `vllm-mach-mxfp8-serve` | [Prepare and serve](docs/mxfp8-champion.md) |
| Qwen3.5-4B block-FP8 | `deploy/Dockerfile.fp8` | `vllm-mach-fp8-serve` | [Existing checkpoint](docs/fp8-profile.md) |
| Qwen3.8-27B MXFP6 | `deploy/Dockerfile` | `vllm-mach-serve` | [Install and launch](docs/installation.md) |
| Qwen3.5-35B-A3B MXFP6 | `deploy/Dockerfile` | `vllm-mach-serve` | [MoE setup](docs/qwen35-moe.md) |

Build the shared MXFP8 image and run a [prepared 2B checkpoint](docs/mxfp8-2b-model.md).

```bash
docker buildx build --load --build-arg MAX_JOBS=2 \
  -f deploy/Dockerfile.mxfp8 -t vllm-mach:mxfp8-champion .
mkdir -p "$PWD/runs"
docker run --rm --gpus '"device=0"' --ipc=host -p 8000:8000 \
  --entrypoint vllm-mach-mxfp8-2b-serve \
  -e VLLM_HYBRID_NVFP4_LM_HEAD_CUDAGRAPH=1 \
  -v /absolute/path/to/prepared-2b:/model:ro -v "$PWD/runs:/runs" \
  vllm-mach:mxfp8-champion /model --run-dir /runs/serve --host 0.0.0.0 \
  --attention-backend TRITON_ATTN --ssm-dtype float32 --hybrid-head
```

The shared image defaults to 4B. The 2B entrypoint above uses Triton attention, FP32 recurrent state and the [hybrid sampling head](docs/lm-head-sampling.md). Query `/v1/models` for the model name to use with the OpenAI-compatible API.

## Documentation

- [Installation, checkpoint preparation and development](docs/README.md)
- [Throughput and precision by model](docs/performance.md) · [vLLM 0.33 concurrency curves](docs/performance.md#vllm-0330-concurrency-curves)
- [Shared GDN/Mamba runtime](docs/gdn-runtime.md) · [SSM and KV format benchmarks](docs/mxfp8-benchmark.md)
- [Block-FP8 integrations](docs/fp8-profile.md) · [Upstream linear kernel PR](https://github.com/vllm-project/vllm/pull/60385)
- [Packages and release notes](https://github.com/troycheng/vllm-mach/releases)

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md) for performance and correctness requirements. Mach is an independent project licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for third-party credits and licenses.
