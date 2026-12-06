# RTX PRO 6000 Blackwell Lab

[English](README.md) · **简体中文**

一台单卡工作站上的模型部署与实测记录。每个实验都给出模型版本、运行参数、硬件条件和可核对的原始计时，方便在其他机器上复跑。

## 实验索引

| 模型 | 引擎 | 已验证的负载 | 记录 |
|---|---|---|---|
| Qwen4-35B-A3B，AtomicChat 编辑版 | NInfer + DFlash2 | 8 路并发逐路生成 ≥150 tok/s；单请求 1M 上下文检索；BBH 日期推理 250 题 | [部署、数据与复测（英文）](experiments/qwen4-35b-a3b-ninfer/) |

**第一项实测。** 关闭思考，8 个客户端同时发出冷请求，每路实际输入 1,046 token、输出 512 token。连续三轮共 24 个请求，最慢一路生成 **161.3 tok/s**，把排队和首字等待也算进去，最慢 **152.3 tok/s**。单请求 1M 检索是独立测试。开启思考后，512-token 上限下有 20/24 个常规请求在正文出现前耗尽额度；该模式的吞吐包含思考 token。[逐路计时](experiments/qwen4-35b-a3b-ninfer/results/throughput.json)

## 实测机器

| 部件 | 配置 |
|---|---|
| GPU | **1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB**，计算能力 12.0，PCIe 5.0 ×16，功耗上限 600 W |
| CPU / 主板 | Intel Core Ultra 9 285K，8P + 16E、24 核 24 线程；技嘉 Z890 UD WIFI6E |
| 内存 | 192 GB DDR5，Corsair 4 × 48 GB，实际配置 **4,400 MT/s** |
| 存储 | 致态 ZHITAI Ti600 2 TB NVMe SSD，ext4 |
| 系统 | Ubuntu 26.04.1 LTS，NVIDIA 驱动 595.112.07，实测构建工具链 CUDA 13.0 |

[完整硬件、时钟、显存分配与采集口径（英文）](docs/hardware.md)

## 不用显卡也能复核数字

从仓库根目录执行以下命令，仅需 Python 3.11+ 标准库。脚本用每条请求的起止时刻重算生成速度、端到端速度和八路重叠时间，另核对质量计分与长文检索结果。

```bash
python3 experiments/qwen4-35b-a3b-ninfer/scripts/audit.py
```

后续实验按 `experiments/<model>-<engine>/` 收录，各自保存运行条件、脚本和结果。不同模型之间比较时，尤其要对齐实际输入长度、输出上限、思考模式、缓存命中与并发数。

项目代码和记录采用 [Apache-2.0](LICENSE)。上游引擎、模型与数据集的来源见 [NOTICE](NOTICE)。
