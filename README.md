# RTX PRO 6000 Blackwell Lab

**English** · [Simplified Chinese](README.zh-CN.md)

Model deployment and benchmark reports from a single NVIDIA RTX PRO 6000 Blackwell workstation. Each experiment includes the model revision, hardware, launch settings, test workload, and per-request measurements.

## Experiments

| Model | Engine | Workloads | Report |
|---|---|---|---|
| Qwen4-35B-A3B, AtomicChat edit | NInfer + DFlash2 | Eight concurrent streams at 150+ decode tok/s each, single-request 1M-token retrieval, and all 250 BBH date-understanding questions | [Results and reproduction guide](experiments/qwen4-35b-a3b-ninfer/) |

With thinking off, eight clients submitted cold requests with 1,046 input tokens and 512 output tokens each. Across three waves and 24 requests, the slowest stream reached **161.3 decode tok/s** and **152.3 end-to-end tok/s**. The 1M-token retrieval test used one request. With thinking on and the same 512-token output budget, 20 of 24 requests exhausted the budget before producing visible answer text. Decode throughput in that mode includes reasoning tokens. [Per-request timings](experiments/qwen4-35b-a3b-ninfer/results/throughput.json)

## Test workstation

| Component | Configuration |
|---|---|
| GPU | **1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 96 GB**, compute capability 12.0, PCIe 5.0 ×16, 600 W power limit |
| CPU and motherboard | Intel Core Ultra 9 285K, 8 P-cores and 16 E-cores, 24 cores / 24 threads. Gigabyte Z890 UD WIFI6E. |
| Memory | 192 GB DDR5, 4 × 48 GB Corsair DIMMs running at **4,400 MT/s** |
| Storage | ZHITAI Ti600 2 TB NVMe SSD, ext4 |
| Software | Ubuntu 26.04.1 LTS, NVIDIA driver 595.112.07, CUDA 13.0 build toolchain |

[Full hardware inventory, clock settings, and GPU memory allocation](docs/hardware.md)

## Audit the results without a GPU

Run this command from the repository root with Python 3.11 or later. It uses the standard library to recompute decode rates, end-to-end rates, and the time all eight streams were generating simultaneously. It also checks the quality scores and retrieval results.

```bash
python3 experiments/qwen4-35b-a3b-ninfer/scripts/audit.py
```

Experiments live under `experiments/<model>-<engine>/`, with their own settings, scripts, and results. When comparing runs, match actual input length, output budget, thinking mode, cache hits, and concurrency.

The project code and reports use the [Apache-2.0 license](LICENSE). See [NOTICE](NOTICE) for upstream engine, model, and dataset attribution.
