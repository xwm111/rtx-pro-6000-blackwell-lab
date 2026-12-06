# Reproduce the Qwen4 experiment on Linux and NVIDIA Blackwell

The conversion and benchmark use the following pinned inputs. The [hardware inventory](../../docs/hardware.md) records the workstation, driver, and compiler used for the measurements.

| Input | Upstream revision |
|---|---|
| Two Q8_0 shards and the adapter that identifies the edited matrices | [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF · cad1f6b](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/tree/cad1f6be6a0dfaf5fa1fbdd47b2f7a18dd547681) |
| Native NInfer v3 template for the same base model, including DFlash2 | [neroued/Qwen4-35B-A3B-NInfer · 007cddb](https://huggingface.co/neroued/Qwen4-35B-A3B-NInfer/tree/007cddbfff128ee6eeddeb516f978b521c8dcb74) |
| Inference engine, native quantization tools, and container build | [Neroued/ninfer · 8c115d9](https://github.com/Neroued/ninfer/tree/8c115d92dbb1b11701acc0073e265142281f4227) |
| GGUF reader, dequantization, and tokenizer | [Maxrio9/basalt · d3ddafb4](https://github.com/Maxrio9/basalt/tree/d3ddafb4cd75557d9fc17e2e5bcd7a6ae67aae3c) |

## 1. Prepare the environment

Start in the repository root on Linux x86-64 with a working NVIDIA driver, Docker, NVIDIA Container Toolkit, Git, and curl. Allow about **200 GiB or more** for source weights, intermediate files, and the final artifact. Docker images and the build cache also need space on Docker's data partition. The tools container supplies PyTorch, nvcc, and the tools for compiling CUDA extensions. The scripts default to this experiment's `work/` directory. You can set `Q4_WORK` to a different absolute path.

```bash
cd experiments/qwen4-35b-a3b-ninfer
export Q4_WORK="$PWD/work"
bash scripts/fetch.sh all
docker build -f Dockerfile.tools -t qwen4-lab-tools:cu130 .
```

The default model ID works without a patch. The measured deployment also supported a second API name for existing clients. If you need that option, apply the following patch **before building the engine image**. It changes HTTP model-name configuration, lookup, and validation.

```bash
git -C "$Q4_WORK/src/ninfer" apply "$PWD/patches/ninfer-model-alias.patch"
```

Build the engine from the pinned source tree:

```bash
docker build -t qwen4-ninfer:8c115d9 "$Q4_WORK/src/ninfer"
```

The upstream Dockerfile uses CUDA 13.1.2. The original deployment compiled the same engine revision with CUDA 13.0 V13.0.88. Upstream calls its SM 12.0 build target `rtx5090`. The measured GPU was an RTX PRO 6000 Blackwell Workstation Edition.

For the public release we verified the pinned sources, download checksums, patch application, offline audit, and live streaming client. A clean build of the full 31.86 GiB model followed by the complete acceptance suite remains unverified for this portable container recipe. [Original experiment](README.md) · [Measured build environment](../../docs/hardware.md)

## 2. Convert and verify the model

AtomicChat merged its edits into the Q8_0 shards. The converter reads the companion adapter's tensor directory and checks that its A and B entries match across all **122 edited matrices**. It reads the edited values from the GGUF shards, restores the native column order of the GDN output matrices, and encodes the values in NInfer's layout. Routed experts use NVFP4. Selected projections and embeddings use row-scaled FP8. The converter replaces only the PLE slice inside its shared object. The native template supplies the remaining weights, activation calibration, and draft model.

```bash
bash scripts/tools.sh pack prepare
bash scripts/tools.sh pack assemble
bash scripts/tools.sh check-weights
```

Conversion uses the GPU and can compete with a live inference service. The output is `$Q4_WORK/AtomicChat-Qwen4-35B-A3B.ninfer`. The measured artifact was **34,205,682,944 bytes (31.86 GiB)**. After assembly, the converter reads back all 122 edited ranges and checks their SHA-256 digests. The numerical check samples three rows per dense matrix and one expert per expert group. The lowest sampled cosine similarity to the source was **0.99659**. These checks cover tensor layout and quantization error. The date-understanding benchmark measures answer quality separately. [Per-matrix checksums, cosine values, and artifact digest](results/weights.json)

The upstream writer generates a fresh artifact UUID for each build. The full-file digest identifies the measured artifact. To compare a new build, use the per-matrix hashes from `work/edit-map.json`, the numerical checks, and the service results. The writer refuses to overwrite an existing artifact. Move the previous artifact or choose a new working directory before assembling again.

## 3. Start the server

```bash
THINKING=off bash scripts/serve.sh
```

The script runs in the foreground and listens on `http://127.0.0.1:8080` by default. From a second terminal, check readiness, inspect the model, and send a short request.

```bash
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/monitor/info
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-uncensored","messages":[{"role":"user","content":"Explain sparse attention in one sentence."}],"max_tokens":256}'
```

The configuration provides a 1,048,576-token window and eight request slots. It uses a shared 20 GiB device context pool, FP8 KV, FP32 GDN state, a 0 B host context pool, host placement for PLE, and 4,096-token prefill chunks. DFlash2 proposes up to seven tokens with adaptive verification and the full proposal head. Vision is enabled. To test thinking as the server default, restart with `THINKING=on`. An individual request can disable thinking with `"reasoning_effort":"none"`. Stop the foreground service with `docker stop qwen4-eight-streams`. [Launch script](scripts/serve.sh)

## 4. Run the benchmarks

Keep the server running and execute these commands from the same experiment directory. The client uses the source GGUF tokenizer to construct independent prompts. The server-reported input length includes the chat template. Use distinct prefixes for cold waves. A repeated prefix can produce a cache hit.

For each speed run, inspect `cached_tokens`, `output_tokens`, the eight-stream overlap, and the slowest client and server decode rates. The client saves all per-stream timings and reports whether the run met the `cold_8x150` criterion.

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

After restarting with thinking on, use these settings to test visible output and quality. With `--mode server`, the client omits the request-level thinking override. The retrieval workload places random codes at about 8%, 48%, and 88% of the document and scores them in the order they appear in the visible reply.

```bash
bash scripts/tools.sh bench speed --mode server --input 1024 --max-tokens 2048 \
  --case-id think-long --save runs/on-1k-long.json
bash scripts/tools.sh bench context --mode server --seed 930157 --max-tokens 1024 \
  --save runs/on-context.json
bash scripts/tools.sh bench quality --mode server --max-tokens 2048 \
  --save runs/on-quality.json
```

The measurements used a local streaming client. When reporting a new run, include the GPU model and power limit, engine revision, speculative decoding settings, thinking mode, output limit, cache hits, and other traffic during the test. The published per-stream records can be audited without a GPU. [Experiment results](README.md)
