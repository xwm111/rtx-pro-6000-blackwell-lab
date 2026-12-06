# Qwen4-35B-A3B on one GPU: eight streams above 150 tok/s each

On one RTX PRO 6000 Blackwell, the slowest of 24 cold requests across three eight-stream waves reached **161.3 decode tok/s**. The workload used the **AtomicChat edit of Qwen4-35B-A3B**, with thinking off, 1,046 input tokens and 512 output tokens per request. Two separate tests measured single-request retrieval near the 1M-token context limit and model quality after weight conversion. All three workloads used the NInfer HTTP API. [Test workstation](../../docs/hardware.md) · [Reproduction guide](reproduce.md)

## Eight concurrent streams

A barrier released eight clients together. Each client received a writing task on a different topic. The standard waves used temperature 0.7 and a 512-token output limit. Every stream in the table reached its output limit with zero cached input tokens. The client used a monotonic clock and recorded the server's decode rate alongside its own estimate.

| Thinking | Actual input × output per request | Wave | Slowest decode (tok/s) | Slowest end-to-end (tok/s) | Aggregate end-to-end (tok/s) | Eight-stream overlap |
|---|---|---|---:|---:|---:|---:|
| Off | 1,046 × 512 | 1 | 164.3 | 154.1 | 1,233.0 | 2.76 s |
| Off | 1,046 × 512 | 2 | 162.0 | 152.3 | 1,218.4 | 2.88 s |
| Off | 1,046 × 512 | 3 | 161.3 | 152.9 | 1,222.9 | 2.65 s |
| Off | 8,214 × 512 | Longer input | 156.9 | 105.3 | 842.5 | 2.90 s |
| On | 1,045 × 512 | Waves 1 / 2 / 3 | 160.6 / 162.0 / 165.1 | 147.9 / 157.9 / 153.7 | 1,183.5 / 1,262.9 / 1,229.1 | 2.40 / 2.36 / 2.50 s |
| On | 8,213 × 512 | Longer input | 156.1 | 106.1 | 848.7 | 2.21 s |
| On | 1,045 × 2,048 | Longer output | 161.7 | 159.7 | 1,277.2 | 10.33 s |

- **Decode rate** uses `(output tokens − 1) / (last text event − first text event)` for each stream. A streaming event can carry several tokens, so this is a client-side estimate.
- **End-to-end rate** divides each stream's output count by its elapsed time from request submission to the end of the SSE response. It includes queueing and time to first token.
- **Aggregate end-to-end rate** divides all eight streams' output tokens by wall time from the earliest request start to the latest finish.
- **Eight-stream overlap** measures the intersection of the eight intervals between each stream's first and last text events. Prompt content, the chat template, and thinking mode affect the actual input count. [Per-stream timings, server rates, and draft counts](results/throughput.json) · [Offline audit](scripts/audit.py)

**Thinking and visible text share the output budget.** With thinking on, the first text event can carry reasoning. In the three 1K-input waves capped at 512 tokens, reasoning consumed 12,001 of 12,288 output tokens. Only 4 of 24 requests produced visible answer text. With a 2,048-token limit, all eight requests produced visible text. Time to the first visible answer token ranged from 2.74 to 11.43 seconds, with a median of 6.92 seconds. After visible text began, re-tokenizing it gave estimated rates of 155.5–185.1 tok/s. Counting only visible tokens over the full request gave 17.2–128.2 tok/s. All eight long-form requests reached the 2,048-token limit.

The three thinking-off acceptance waves used an isolated test window. The thinking-on runs shared the GPU with live traffic. The three 1K waves saw 3, 4, and 3 additional requests submitted during sampling, respectively. The 8K wave saw 5, and the long-output wave saw 6. Comparisons between these modes therefore include a change in load.

## Single-request 1M retrieval

The configured **1,048,576-token window** holds both prompt and generated tokens. We placed three verifiable codes at approximately 8%, 48%, and 88% of a synthetic document and checked the order in which they appeared in the visible answer. Each request used a cold prompt.

| Thinking | Actual input tokens | Output limit | Tokens generated | Codes recovered | End-to-end time |
|---|---:|---:|---:|---|---:|
| Off | 1,048,471 | 64 | 27 | 3/3 | 46.46 s |
| On | 1,048,470 | 64 | 64 | 2/3, third code truncated | 48.73 s |
| On | 1,047,510 | 1,024 | 80 | 3/3 | 48.26 s |

The eight-stream throughput measurements used the shorter prompts in the concurrency table above. [Document seeds, expected codes, replies, and timings](results/context.json)

## Quality after conversion

We ran all **250 questions in BIG-Bench Hard's `date_understanding` task**, using the authors' three chain-of-thought examples and temperature 0. The scorer takes the final option letter matching `answer is (X)` in visible answer text. An unmatched answer scores zero. The acceptance threshold was set to 90% before testing.

| Total output limit per question | Thinking off | Thinking on |
|---|---:|---:|
| 384 | 230/250 (92.0%) | 209/250 (83.6%) |
| 2,048 | 236/250 (94.4%) | 239/250 (95.6%) |

At the 384-token limit with thinking on, 39 of 41 misses hit the output limit, including 27 with no visible answer. At 2,048 tokens, 30 of those truncated answers became correct. These scores cover the date-understanding task alone. [Per-question scores](results/quality.json) · [Pinned dataset and prompts](https://github.com/suzgunmirac/BIG-Bench-Hard/tree/9ee07bd481feebf959a6b59d61ea57bdcf30964d)

## Engine comparisons

On the same card, llama.cpp Q8_0 with one MTP draft token reached **48.8 tok/s** on the slowest of eight requests, each with 50–54 input tokens and 512 output tokens. On those short prompts, Q4_K_M reached 34.6 tok/s without a draft and 25.0 tok/s with seven-token DFlash2. Basalt, tested before NInfer with 1,046 input tokens, 512 output tokens, and thinking off, reached **117.0 tok/s** on its slowest stream and **884.5 tok/s** aggregate end to end. Weight formats, kernels, and scheduling differed across engines. The shorter llama.cpp prompts also limit direct comparisons. [Baseline measurements](results/baselines.json)

The final NInfer configuration kept routed experts on the GPU and used Blackwell NVFP4 kernels, CUDA Graphs, and adaptive DFlash2 verification. In the first formal wave, NInfer accepted 1,977 draft tokens out of 4,096 total output tokens. Draft acceptance, the slowest stream, and wall-clock throughput together show how speculation behaved under load. [Weight conversion and launch settings](reproduce.md)

## Checking the measurements

From this directory, run `python3 scripts/audit.py` to recompute the main figures. Published timestamps are seconds relative to the start of each wave. The quality records retain question indices, scores, and termination details where available. The fetch script retrieves weights and evaluation data from pinned upstream revisions.

Before publication, we also exercised the packaged client against the live API. The 128-output-token probe completed eight responses, but there was no interval when all eight were generating, so it failed the concurrency gate. At 512 output tokens, the slowest stream reached **161.8 tok/s**, aggregate throughput reached **1,209.8 tok/s**, and all eight streams overlapped for 2.83 seconds. No additional requests were submitted during that sampling interval. These two checks are recorded separately from the three acceptance waves. [Client verification runs](results/client-check.json)
