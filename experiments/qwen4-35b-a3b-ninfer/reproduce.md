# 在 Linux / NVIDIA Blackwell 上复现

本目录使用四个固定输入。部署所用的工作站和软件版本见[硬件记录](../../docs/hardware.md)。

| 输入 | 来源 / 固定版本 |
|---|---|
| 两个 Q8_0 分片及对应的编辑清单 | [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF · cad1f6b](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/tree/cad1f6be6a0dfaf5fa1fbdd47b2f7a18dd547681) |
| 同底模的 NInfer v3 模板，内含 DFlash2 | [neroued/Qwen4-35B-A3B-NInfer · 007cddb](https://huggingface.co/neroued/Qwen4-35B-A3B-NInfer/tree/007cddbfff128ee6eeddeb516f978b521c8dcb74) |
| 推理引擎、原生量化与容器构建 | [Neroued/ninfer · 8c115d9](https://github.com/Neroued/ninfer/tree/8c115d92dbb1b11701acc0073e265142281f4227) |
| GGUF 读取、反量化与分词 | [Maxrio9/basalt · d3ddafb4](https://github.com/Maxrio9/basalt/tree/d3ddafb4cd75557d9fc17e2e5bcd7a6ae67aae3c) |

## 1. 准备环境

以下命令从仓库根目录开始。需要 Linux x86-64、可用的 NVIDIA 驱动、Docker 与 NVIDIA Container Toolkit、Git、curl。预留约 **200 GiB 或更多**工作空间用于输入权重、转换暂存和输出；Docker 镜像与编译缓存还会占用其自身的数据分区。Python 工具容器包含 PyTorch、nvcc 和编译扩展所需工具。下载目录默认是本案例的 `work/`；可以在运行脚本前把 `Q4_WORK` 设置为其他绝对路径。

```bash
cd experiments/qwen4-35b-a3b-ninfer
export Q4_WORK="$PWD/work"
bash scripts/fetch.sh all
docker build -f Dockerfile.tools -t qwen4-lab-tools:cu130 .
docker build -t qwen4-ninfer:8c115d9 "$Q4_WORK/src/ninfer"
```

首次编译 NInfer 会花一些时间。这里使用该提交自带的 Dockerfile（CUDA 13.1.2）；原始测量在 CUDA 13.0 V13.0.88 工具链构建的同一版本引擎上完成。公开容器配方是可移植的构建入口，原始验收的模型、性能与构建条件分别见[实验记录](README.md)和[硬件表](../../docs/hardware.md)。此次开源整理验证了固定源码、下载校验、补丁应用、离线复算和客户端在线流式请求；公开容器配方尚未从空环境完整重建 31.86 GiB 模型并重跑全套验收。上游把 SM 12.0 的构建目标命名为 `rtx5090`；本案例的物理 GPU 是 RTX PRO 6000 Blackwell Workstation Edition。

主模型 ID 已可用。原部署为兼容已有客户端还使用了一个额外 API 别名；需要这项功能时，在编译引擎镜像**之前**执行下面的命令。该补丁只更改 HTTP 模型名配置、查询和校验。

```bash
git -C "$Q4_WORK/src/ninfer" apply "$PWD/patches/ninfer-model-alias.patch"
```

## 2. 转换并校验模型

AtomicChat 已将编辑合入 Q8_0 分片。转换程序读取配套适配器的张量目录，要求 A、B 两侧完全对应且覆盖 **122 个编辑位置**。对这些位置，从已编辑 GGUF 读取矩阵，恢复 GDN 输出矩阵的列顺序，再编码进 NInfer 的权重布局。路由专家用 NVFP4，部分投影和嵌入使用行缩放 FP8；共享对象中的 PLE 子区间单独替换。其余权重、激活校准和草稿模型继承原生模板。

```bash
bash scripts/tools.sh pack prepare
bash scripts/tools.sh pack assemble
bash scripts/tools.sh check-weights
```

转换使用 GPU，和在线推理同时运行会竞争资源。输出是 `$Q4_WORK/AtomicChat-Qwen4-35B-A3B.ninfer`（本次 **34,205,682,944 字节 / 31.86 GiB**）。组装后重读全部 122 处写入范围并比较 SHA-256。数值核对对每处稠密矩阵抽取三行，对每个专家组抽一个专家；相对源矩阵的最低样本余弦相似度为 **0.99659**。该检查覆盖布局与量化误差，生成质量由单独的任务测试评估。

[本次原生产物 SHA-256、每处转换摘要和抽样余弦值](results/weights.json)。上游写入器为每次组装生成新的 artifact UUID，因此完整文件哈希是本次实物的标识；复建可比较 `work/edit-map.json` 中的各矩阵哈希、数值校验和服务结果。组装器会拒绝覆盖已有输出。再次组装可使用新的工作目录，或先移走已有产物。

## 3. 启动服务

```bash
THINKING=off bash scripts/serve.sh
```

脚本前台运行，默认监听 `http://127.0.0.1:8080`。从第二个终端检查：

```bash
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/monitor/info
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-uncensored","messages":[{"role":"user","content":"用一句话解释稀疏注意力。"}],"max_tokens":256}'
```

运行参数为上下文 1,048,576、并发 8、共享上下文池 20 GiB、FP8 KV、FP32 GDN、主机上下文池 0 B、PLE 放主机、预填充块 4,096。DFlash2 最多提出 7 个 token，自适应验证，使用完整 proposal head 并启用视觉。使用 `THINKING=on` 启动可复测默认思考；单个请求也可以显式发送 `"reasoning_effort":"none"`。停止前台服务可使用 `docker stop qwen4-eight-streams`。[完整启动参数](scripts/serve.sh)

## 4. 压测与验收

保持模型服务运行，在同一案例目录执行。脚本使用源 GGUF 分词器构造各路独立提示。API 返回的实际输入长度包括聊天模板。新轮次使用独立前缀；复跑同一个前缀可能命中缓存。每轮检查 `cached_tokens`、`output_tokens`、八路重叠时间、最慢客户端与服务端解码速度。工具输出 `cold_8x150` 判断结果，并保存所有 lane 的计时。

```bash
for wave in 1 2 3; do
  bash scripts/tools.sh bench speed --mode off --input 1024 --max-tokens 512 \
    --case-id "run-$wave" --save "runs/off-1k-$wave.json"
done
bash scripts/tools.sh bench speed --mode off --input 8192 --max-tokens 512 \
  --case-id long-input --save runs/off-8k.json
bash scripts/tools.sh bench context --mode off --seed 930145 --max-tokens 64 \
  --save runs/off-context.json
bash scripts/tools.sh bench quality --mode off --max-tokens 384 \
  --save runs/off-quality.json
```

开启默认思考并重启服务后，可用下面的设置复测实际可见输出与质量。脚本的 `--mode server` 会省略请求内的思考开关。长文测试在约 8%、48%、88% 三个位置写入随机代码；只对可见回复中按顺序返回的代码评分。

```bash
bash scripts/tools.sh bench speed --mode server --input 1024 --max-tokens 2048 \
  --case-id think-long --save runs/on-1k-long.json
bash scripts/tools.sh bench context --mode server --seed 930157 --max-tokens 1024 \
  --save runs/on-context.json
bash scripts/tools.sh bench quality --mode server --max-tokens 2048 \
  --save runs/on-quality.json
```

本案例采用本机流式客户端。发布的逐路记录可独立复算，新的复测应同时注明显卡型号与功耗、引擎提交、推测解码配置、是否开启思考、输出上限、缓存命中和其他业务流量。[实验结果](README.md)
