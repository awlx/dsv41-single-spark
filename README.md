# Single-Spark TensorFold recipes

Run large open-weight models on **one NVIDIA DGX Spark** (GB10, 128 GB) with
[TensorFold](https://github.com/ashhart/TensorFold). Each recipe has patches, build steps and a start script.

## Single-Spark measurements

| Model | Code (tok/s) | Prose (tok/s) | 4 requests, total (tok/s) | Prefill (tok/s) | Context | Quality |
|---|---:|---:|---:|---:|---:|---:|
| [**DeepSeek V4.1 Flash 1214**](deepseek-v4.1-flash/), 763B | **76.4** | **37.8** | **84.3** | **2,740** at 59K | 1M | 85.8 |
| [**GLM 5.3 Flash**](glm-5.3-flash/), 321B | **47.3** | **31.3** | **61.2** | **1,392** at 30K | 524K | 87.2 |
| [**Mistral 5 Nano Preview**](mistral-5-nano/), 95B | **69.0** | **52.9** | **122.9** | **3,525** at 64K | 262K | 84.0 |
| [**Qwen3.8 Flash Next**](qwen3.8-flash-next/) (Swift 1.5) | **78.9** | **49.4** | **107.7** | **2,464** at 64K | 262K | 83.1 |
| [**Muse Glimmer 1.5**](muse-glimmer-1.5/), 30B | **55.4** | **27.9** | **55.9** | **3,466** at 64K | 131K | 78.8 |

- **Code and prose:** one request, 512 tokens, temperature 0, thinking off. All models got the same two prompts.
- **4 requests:** four essays at the same time. The rate includes the time to the first token.
  Muse Glimmer runs two requests at the same time, so two of the four wait.
- **Prefill:** new text without a cache hit.
- **Context:** maximum tokens for one request. Requests share the memory for the context.
- **Quality:** [BenchLoop](https://github.com/outsourc-e/bench-loop) 0.2.3, 81 tasks. Small differences are not significant.
- The Mistral and Qwen quality tests used an earlier build of the same recipe.
- Muse Glimmer shared the Spark with two idle models. In the quality test, 9 of its 16 failed tasks
  reached the limit of 2,048 output tokens.

GLM can run six requests at the same time, with 72.4 tok/s in total.
DeepSeek read a prompt of 855,762 tokens in 365 s.

## Select a model

| Model | Best for | Weights | Engine | Memory |
|---|---|---|---|---|
| [DeepSeek](deepseek-v4.1-flash/) | Very long prompts, up to 1M tokens | EXL3 1.55 bpw, 109 GiB + 189 GiB on NVMe | TensorFold v1.5.2 | Full Spark and [spark-attic](https://github.com/bertholomus/spark-attic) |
| [GLM](glm-5.3-flash/) | Highest quality score, up to six requests at the same time | EXL3 2.60 bpw, 101.5 GiB | TensorFold v1.4.7 | Full Spark |
| [Mistral](mistral-5-nano/) | Fastest prose, highest total speed for four requests | MXFP4, original weights | TensorFold `8ee0dcfa` | 82 GiB container limit |
| [Qwen](qwen3.8-flash-next/) | Fastest code | NVFP4 and MXFP8, 99 GiB | TensorFold v1.4.5 | 88 GB CUDA limit |
| [Muse Glimmer](muse-glimmer-1.5/) | Smallest memory use, fast short prompts | NVFP4, 19.9 GiB in use | TensorFold `40b2bb87` | 25.5 GiB and spark-attic |

DeepSeek needs a fast local NVMe SSD during inference. The DeepSeek guide also has a 2.92 bpw option.

## Start

1. Open the guide of the model.
2. Use a separate, clean TensorFold checkout for each model. Do not combine patch sets.
3. Build with Zig 0.17.0 and CUDA 13 on the Spark.
4. Run the checks in the guide before you use the server.

All recipes except Qwen include [cache metrics](CACHE-METRICS.md) for `/metrics`.

## Security and licenses

- Every launch script binds to `127.0.0.1` by default without authentication. Put an authenticated reverse proxy in
  front of the server before exposing it on a network.
- All patches and scripts in this repository are licensed under **Apache-2.0** (matching TensorFold).
- Model weights, drafters, and third-party dependencies keep their own licenses. Check each model card before use
  (notably `incoai/GLM-5.3-Flash-DFlash2` at the pinned revision is **CC BY-NC-ND 4.0**, and `Swift 1.5` uses the
  **Qwen Community License 1.0**).
