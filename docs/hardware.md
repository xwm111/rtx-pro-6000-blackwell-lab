# 实测工作站

本页对应 2026-12-06 的单卡 Qwen4 实验。信息采自工作站的 SMBIOS、Linux sysfs、PCI 枚举、NVIDIA 驱动和实际构建容器。

| 项目 | 实测配置 |
|---|---|
| 显卡 | 1 × NVIDIA RTX PRO 6000 Blackwell **Workstation Edition**，标称 96 GB，驱动报告 97,887 MiB；计算能力 12.0 |
| GPU 链路 | 实际协商与最大能力均为 **32.0 GT/s ×16（PCIe 5.0 ×16）** |
| 功耗 / 时钟 | 驱动默认与配置上限均为 **600 W**。测试机已有 **2,295 MHz 图形时钟锁定策略**；驱动报告的最高 SM 时钟为 3,090 MHz。运行时频率随负载与功耗调整。 |
| ECC | 测量时驱动报告 Disabled |
| CPU | 1 × Intel Core Ultra 9 285K，8 个 P 核 + 16 个 E 核，24 核 / 24 线程，L3 36 MiB，1 个 NUMA 节点 |
| 主板与固件 | Gigabyte Z890 UD WIFI6E，BIOS F20，SMBIOS 固件日期 2026-02-02 |
| 内存 | Corsair DDR5 DIMM，4 × 48 GB，共 192 GB，料号 `CMK96GX5M2B5600C40`，两条通道各两条 DIMM。SMBIOS 的 Configured Memory Speed 为 **4,400 MT/s**；Linux MemTotal 约 183.9 GiB |
| 本地存储 | ZHITAI Ti600 2TB，单块 NVMe，设备容量 2,000,398,934,016 字节；根文件系统 ext4 |
| 网络控制器 | Realtek RTL8125 2.5GbE。性能验收走本机 HTTP 回环；网络控制器速率不参与本仓库的 tok/s 计算。 |
| 操作系统 | Ubuntu 26.04.1 LTS，x86-64，Linux 7.0.0-44-generic |
| NVIDIA / CUDA | 驱动 595.112.07，`nvidia-smi` 显示驱动支持 CUDA 13.2；实测编译器为 CUDA 13.0 V13.0.88，编译目标 `sm_120a` |
| 其他构建条件 | Docker Engine 29.7.2，GCC 13.3.0，转换环境 Python 3.12、PyTorch 2.14.1+cu130 |

## Qwen4 的实际资源分配

启动配置启用视觉、DFlash2 与 8 个执行槽。NInfer 报告设备权重 **20.22 GiB**，包含已加载的模型组件；设备上下文共享池 **20 GiB**，主机上下文缓存池 **0 B**，PLE 表另占主机内存 **10.73 GiB**。一次在线采样时 `nvidia-smi` 记录推理进程约 **42.06 GiB**。显存分配会随构建、模型组件、缓存池及工作区设置变化。

核对自己的设备时，可读取以下字段。时钟策略是本机测量条件；复现实验可以先记录自己的现有策略。

```bash
nvidia-smi --query-gpu=name,compute_cap,memory.total,power.limit,driver_version,pcie.link.gen.current,pcie.link.width.current --format=csv
lscpu
lsblk -d -o NAME,MODEL,SIZE,TRAN
sudo dmidecode -t memory | grep -E '^[[:space:]]+(Size|Locator|Type|Part Number|Configured Memory Speed):'
```
