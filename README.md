# Single-DGX-Spark TensorFold Recipes

Native Zig/CUDA patches, build instructions, and launch scripts for serving four open-weight MoE models on a
single **NVIDIA DGX Spark (GB10, `sm_121`, 128 GB unified memory)** with
[ashhart/TensorFold](https://github.com/ashhart/TensorFold).

## Cache metrics

The GLM, DeepSeek, Mistral Nano and Muse Glimmer recipes include
[cache-metrics.patch](cache-metrics.patch). The patch adds aggregate counters
to the existing `/metrics` response. It does not enable `/stats`, change
authentication or change the cache policy. Keep the metrics listener private.

| TensorFold metric | Meaning |
|---|---|
| `tensorfold:prompt_cache_evictions_total` | Prompt states removed from memory under pressure |
| `tensorfold:disk_cache_evictions_total` | States removed to meet the disk limit |
| `tensorfold:disk_cache_held_bytes` | Bytes charged to the disk cache |
| `tensorfold:disk_cache_capacity_bytes` | Disk cache limit |
| `tensorfold:disk_cache_written_bytes_total` | Bytes written to the disk cache |
| `tensorfold:disk_cache_read_bytes_total` | Bytes read from the disk cache |

GLM uses its native cache counts. Nano counts budget and slot evictions.
Glimmer counts copied states and parked slots reclaimed for pages or slots.
DeepSeek counts sessions that leave RAM, including successful transfers to
disk. Disk metrics appear only when a disk tier reports them. A state can
leave both tiers. Do not add the counters to count unique conversations.
Bytes written are not bytes evicted.

Use `increase(tensorfold:prompt_cache_evictions_total[1d])` for a rolling
day. Compare it with `tensorfold:prompt_cache_lookups_total{reason="evicted"}`
and `tensorfold:prompt_cache_lost_tokens_total{reason="evicted"}` where
available. Those counters measure later reuse, not state removals.

To test the response without a GPU, run this in the patched TensorFold tree:

```sh
zig test -lc -j1 --dep engine_api --dep sys -Mroot=zig/src/server/metrics.zig \
  --dep lanes --dep sys -Mengine_api=zig/src/core/engine_api.zig \
  -Mlanes=zig/src/core/lanes/lanes.zig -Msys=zig/src/platform/sys.zig \
  --test-filter 'render exposes aggregate'
```

Use [vllm-dashboard v0.2.4](https://github.com/awlx/vllm-dashboard/releases/tag/v0.2.4)
or later on the agents and collector. Leave `tensorfold_stats` off.
The exporter replaces `tensorfold:` with
`vllm_dashboard_model_` for the six metrics above.

## DeepSeek V4.1 Flash 1214 with NVMe streaming (TensorFold v1.4.7)

**DeepSeek requires a fast local NVMe SSD during inference.** Engram data
always streams from NVMe. The 1.55 bpw model keeps all experts in RAM.
The 2.92 bpw model also streams uncached experts from NVMe.

Follow the [DeepSeek guide](deepseek-v4.1-flash/) for the combined patch,
two Zig source files and TP=1 assets. Use this patch set alone.

## GLM-5.3-Flash on TensorFold v1.4.7

The [GLM guide](glm-5.3-flash/) includes a v1.4.7 patch set with six-stream
support, multi-fill and optional KV pages in the `spark-attic` display-memory
loan. The loan is off by default. The existing GLM benchmark values below are
the v1.4.5 baseline; the guide describes how to build the newer recipe.

## TensorFold v1.4.5 source ports

Use a separate, clean TensorFold checkout for each model. Run these commands
from the root of this repository. Select one model and apply only its patch set.

```bash
set -eu
model=glm-5.3-flash  # or qwen3.8-flash-next
tf="$HOME/tensorfold-145-$model"
git clone --depth 1 --branch v1.4.5 https://github.com/ashhart/TensorFold.git "$tf"
test "$(git -C "$tf" rev-parse HEAD)" = c922e1398255155c76f7ea2505e6ff5b188db2cb
case "$model" in
  glm-5.3-flash)
    git -C "$tf" apply --index "$PWD/$model/patches-v145/"*.patch
    git -C "$tf" apply --index "$PWD/cache-metrics.patch"
    ;;
  qwen3.8-flash-next)
    git -C "$tf" apply --index "$PWD/$model/patches/0001-v1.4.5-swift-int8-mia.patch"
    ;;
  *) exit 1 ;;
esac
```

Use Zig 0.17.0 and CUDA 13. Start at the build step in the model guide.
Skip its checkout and patch commands. Keep the listener on loopback.
TensorFold requires an API key for other addresses.

- [GLM](glm-5.3-flash/): Build in `$tf` with `zig build -Dgpu=spark -Doptimize=fast -Dnvcc=/usr/local/cuda/bin/nvcc`.
  Use a separate prompt cache directory. Leave `TF_KV_SHARE` unset.
  Use the [GLM launcher](glm-5.3-flash/run-glm.sh) for the PDL and FP8 settings.
- [Qwen](qwen3.8-flash-next/): Mount `$tf` instead of `$ROOT/src` at `/src`.
  Use `-Dversion=1.4.5 -j1` and [Dockerfile.v145](qwen3.8-flash-next/Dockerfile.v145).
  Use the same image tag for the build and the server, for example `qwen-flash-next:tf145`.

### Single-Spark measurements

| Model | Code / prose decode (T=0, tok/s) | Cold prefill | Four streams (total tok/s) |
|---|---:|---:|---:|
| DeepSeek V4.1 Flash 1214, 1.55 bpw (v1.4.7) | 76.2 / 35.0 | 1,905 tok/s at 58,834 tokens | 82.8 |
| DeepSeek V4.1 Flash 1214, 2.92 bpw (v1.4.7) | 27.7 / 17.4 | 1,269 tok/s at 58,875 tokens | 35.4 |
| GLM 5.3 Flash (v1.4.5 baseline) | 45.9 / 30.5 | 1,333 tok/s at 133,247 tokens | 58.5 |

## Model recipes and measurements by base revision

| Directory | Model & Quant | Base TensorFold | Decode (code / prose, T=0) | Cold Prefill | Context & Slots | Quality (BenchLoop) |
|---|---|---|---|---|---|---|
| [`deepseek-v4.1-flash/`](./deepseek-v4.1-flash/) | **DeepSeek-V4.1-Flash-1214** (Mia-AiLab EXL3 1.55 bpw, 109 GiB + 189 GiB Engram). All experts in RAM. **NVMe streaming** for Engram. A 2.92 bpw option is in the guide. | `v1.4.7` + TP=1 patch | **76.2 / 35.0 tok/s** | **1,905 tok/s** at 58,834 tokens | 4 slots, 1M window (1M KV pool) | **84.6** quality |
| [`glm-5.3-flash/`](./glm-5.3-flash/) | **GLM-5.3-Flash** (`turboderp` EXL3 `sc_2.60bpw`, 101.5 GiB + DFlash2) | v1.4.5 baseline; v1.4.7 recipe + 5 patches | Baseline: **45.9 / 30.5 tok/s** | Baseline: **1,333 tok/s** at 133,247 tokens | 6 slots in v1.4.7; optional display-memory KV loan | Baseline: **87.2** quality |
| [`qwen3.8-flash-next/`](./qwen3.8-flash-next/) | **Qwen3.8-Flash-Next Swift 1.5** (NVFP4/MXFP8 Mia layout, 99 GiB + MTP 6, 88 GB cap) | `v1.4.2` (`4781e2836f`) + 1 combined patch | **90.1 / 43.9 tok/s** (4-stream ~269–288) | **~2,380–2,450 tok/s** (100K in 40.8 s) | 4 × 262K (INT8 KV + 64 GiB disk cache) | **83.1–86.0** quality |
| [`mistral-5-nano/`](./mistral-5-nano/) | **Mistral 5 Nano Preview** (95B-A7B, original MXFP4) | `8ee0dcfa1c48` + [Nano patches](./mistral-5-nano/#build) | **68.95 / 52.87 tok/s** | **3,727.58 / 3,260.03 tok/s** at 8K / 128K | 4 slots, 262,144-token window | — |
| [`muse-glimmer-1.5/`](./muse-glimmer-1.5/) | **Muse Glimmer 1.5 30B** (NVFP4, DFlash-2, vision) | `40b2bb87bfd8` + Mia and Spark patches | — | — | 2 × 131,072 tokens, 4 images per request | — |

## Security and licenses

- Every launch script binds to `127.0.0.1` by default without authentication. Put an authenticated reverse proxy in
  front of the server before exposing it on a network.
- All patches and scripts in this repository are licensed under **Apache-2.0** (matching TensorFold).
- Model weights, drafters, and third-party dependencies keep their own licenses. Check each model card before use
  (notably `incoai/GLM-5.3-Flash-DFlash2` at the pinned revision is **CC BY-NC-ND 4.0**, and `Swift 1.5` uses the
  **Qwen Community License 1.0**).
