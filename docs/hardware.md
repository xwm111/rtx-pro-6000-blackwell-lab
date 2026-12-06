# Test workstation

These specifications apply to the December 6, 2026 Qwen4 experiment. The inventory comes from SMBIOS, Linux sysfs, PCI enumeration, the NVIDIA driver, and the container used to build the engine.

| Component | Measured configuration |
|---|---|
| GPU | 1 × NVIDIA RTX PRO 6000 Blackwell **Workstation Edition**. Nominal capacity 96 GB, driver-reported capacity 97,887 MiB, compute capability 12.0. |
| GPU link | Negotiated and maximum link speed and width were both **32.0 GT/s ×16 (PCIe 5.0 ×16)**. |
| Power and clocks | The default and configured power limits were both **600 W**. The workstation had a **2,295 MHz graphics-clock lock** policy. The driver reported a maximum SM clock of 3,090 MHz. Actual clocks varied with load and power. |
| ECC | The driver reported ECC disabled during measurement. |
| CPU | 1 × Intel Core Ultra 9 285K, 8 P-cores and 16 E-cores, 24 cores / 24 threads, 36 MiB L3 cache, one NUMA node. |
| Motherboard and firmware | Gigabyte Z890 UD WIFI6E, BIOS F20, SMBIOS firmware date 2026-02-02. |
| System memory | 4 × 48 GB Corsair DDR5 DIMMs, 192 GB total, part number `CMK96GX5M2B5600C40`. Two DIMMs per channel. SMBIOS reported a configured speed of **4,400 MT/s**. Linux reported about 183.9 GiB in `MemTotal`. |
| Local storage | One ZHITAI Ti600 2 TB NVMe SSD, 2,000,398,934,016 device bytes, ext4 root filesystem. |
| Network | Realtek RTL8125 2.5GbE controller. The performance client used local HTTP loopback. |
| OS | Ubuntu 26.04.1 LTS, x86-64, Linux 7.0.0-44-generic. |
| NVIDIA and CUDA | Driver 595.112.07. `nvidia-smi` reported CUDA 13.2 driver support. The measured engine was compiled with CUDA 13.0 V13.0.88 for `sm_120a`. |
| Build and conversion | Docker Engine 29.7.2, GCC 13.3.0, Python 3.12, PyTorch 2.14.1+cu130. |

## Qwen4 memory allocation

The server enabled vision, DFlash2, and eight execution slots. NInfer reported **20.22 GiB** of device weights for the loaded components and a **20 GiB** device context pool shared across all slots. The host context pool was **0 B**. The PLE table occupied **10.73 GiB** of system RAM. A live `nvidia-smi` sample showed approximately **42.06 GiB** of GPU memory in use by the inference process. These figures depend on the build, loaded components, context pool, and workspace settings.

To record the same hardware fields on another machine, run the commands below and note its existing clock policy.

```bash
nvidia-smi --query-gpu=name,compute_cap,memory.total,power.limit,driver_version,pcie.link.gen.current,pcie.link.width.current --format=csv
lscpu
lsblk -d -o NAME,MODEL,SIZE,TRAN
sudo dmidecode -t memory | grep -E '^[[:space:]]+(Size|Locator|Type|Part Number|Configured Memory Speed):'
```
