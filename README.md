# Single-DGX-Spark TensorFold Recipes

Native Zig/CUDA patches, build instructions, and launch scripts for serving three frontier open-weight MoE models on a
single **NVIDIA DGX Spark (GB10, `sm_121`, 128 GB unified memory)** with
[ashhart/TensorFold](https://github.com/ashhart/TensorFold).

## Models

| Directory | Model & Quant | Base TensorFold | Decode (code / prose, T=0) | Cold Prefill | Context & Slots | Quality (BenchLoop) |
|---|---|---|---|---|---|---|
| [`deepseek-v4.1-flash/`](./deepseek-v4.1-flash/) | **DeepSeek-V4.1-Flash-1214** (`Mia-AiLab` EXL3 `2.9 bpw`, 199 GiB + 189 GiB NVMe Engram, TP=1 NVMe slab) | `daf238352321` + 22 patches | **27.4 / 17.3 tok/s** (peak 47.2 / 19.4) | **1,284 tok/s** @ 64K (51.2 s) | 4 × 262K (1M KV pool) | **85.7** quality |
| [`glm-5.3-flash/`](./glm-5.3-flash/) | **GLM-5.3-Flash** (`turboderp` EXL3 `sc_2.60bpw`, 101.5 GiB + DFlash2) | `v1.4.1` (`2ff9f5c33d`) + 35 patches | **47.6 / 31.3 tok/s** | **1,395–1,469 tok/s** (2K–128K) | 4 × 524K (FP8 paged KV + 64 GiB disk cache) | **87.0** quality |
| [`qwen3.8-flash-next/`](./qwen3.8-flash-next/) | **Qwen3.8-Flash-Next Swift 1.5** (NVFP4/MXFP8 Mia layout, 99 GiB + MTP 6, 88 GB cap) | `v1.4.2` (`4781e2836f`) + 1 combined patch | **90.1 / 43.9 tok/s** (4-stream ~269–288) | **~2,380–2,450 tok/s** (100K in 40.8 s) | 4 × 262K (INT8 KV + 64 GiB disk cache) | **83.1–86.0** quality |

## Security and licenses

- Every launch script binds to `127.0.0.1` by default without authentication. Put an authenticated reverse proxy in
  front of the server before exposing it on a network.
- All patches and scripts in this repository are licensed under **Apache-2.0** (matching TensorFold).
- Model weights, drafters, and third-party dependencies keep their own licenses. Check each model card before use
  (notably `incoai/GLM-5.3-Flash-DFlash2` at the pinned revision is **CC BY-NC-ND 4.0**, and `Swift 1.5` uses the
  **Qwen Community License 1.0**).
