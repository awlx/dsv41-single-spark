# DeepSeek-V4.1-Flash-1214 on one DGX Spark with TensorFold

This guide sets up **DeepSeek-V4.1-Flash-1214** (763B MoE) on **one** NVIDIA DGX Spark (GB10, `sm_121`, 128 GB unified
memory) using [ashhart/TensorFold](https://github.com/ashhart/TensorFold). Select one of two models.
Each model has its own engine build.

| | 1.55 bpw (recommended) | 2.92 bpw |
|---|---|---|
| Model | [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) | [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) |
| Engine | TensorFold v1.5.2 with [`patches-v152`](patches-v152/) | TensorFold v1.4.7 with [`patches-v147`](patches-v147/) |
| Start script | `serve-dsv41-155.sh` | `serve-dsv41.sh` |
| Experts | All in RAM | RAM cache, the rest streams from NVMe |
| Engram | Streams from NVMe | Streams from NVMe |
| Context | 4 slots share 1M tokens, up to 1M per request | 4 slots share 1M tokens, up to 262K per request |
| Code / prose | **76.4 / 37.8 tok/s** | 27.7 / 17.4 tok/s |
| Four requests | **84.3 tok/s** | 35.4 tok/s |
| Prefill, about 59K tokens | **2,740 tok/s** | 1,269 tok/s |
| BenchLoop 0.2.3 quality | 85.8 | 84.5 to 86.1 |
| Disk space | About 300 GiB | About 600 GiB |
| `spark-attic` | Required | Optional |

Both models need a fast local NVMe SSD during inference.

Read this first:

- Keep `HOST=127.0.0.1`. For network access, configure `TENSORFOLD_API_KEY` outside the repository and use TLS. `--metrics-open` leaves metrics public.
- Check the licenses of the model weights, engine, and optional dependencies before use.
- Clients must validate tool names and arguments before executing any tool call.

![DeepSeek-V4.1-Flash-1214 1.55 bpw benchmark card](card.png)

## 1. What you get with 2.92 bpw

| Item | Value |
|---|---|
| Target model | `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` (EXL3 `mul1`, 2.92 bpw avg, 199 GiB, 41 shards, 0.00985 KL) |
| External Engram | `model-00047-of-00048.safetensors` & `model-00048-of-00048.safetensors` from `deepseek-ai/DeepSeek-V4.1-Flash-1214` (packed to 189 GiB on NVMe) |
| Engine | TensorFold `v1.4.7` (`beb7f1f4e40e79d7f48c9b83ca36cf10a0d9a082`) with the TP=1 patch |
| API | OpenAI + Anthropic compatible: `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/models`, `/metrics` |
| Streams & KV | 4 concurrent slots × 262,144 context (1M shared compressed KV pool = 1.75 GiB + 253 MiB extra buffers = 2,043/2,044 MiB in display carveout when `spark-attic` is running) + VMM paged RoPE + 1 GiB RAM LCP prefix cache |
| Expert slab cache | 89.0 GiB budget with display carveout (86 GiB without): 83.1 GiB Pool A (6,722 / 15,360 routed experts, 43.8% resident, persisted LFU `experts.freq`) + 5.9 GiB double-buffered Pool B for Layer-Major `M=8` prefill |
| Native vision | Up to 16 images per request |
| Decode | 27.7 tok/s for code and 17.4 tok/s for prose. See [measurements](#7-measurements). |

## 2. Requirements

- One NVIDIA DGX Spark (GB10, `sm_121`, 128 GB unified memory) with a fast PCIe Gen4/Gen5 NVMe SSD (~5+ GB/s read).
- Disk space for 2.92 bpw: ~600 GiB free (~199 GiB EXL3 checkpoint + ~184 GiB packed `experts.nvme` + ~189 GiB packed Engram shards; raw Engram safetensors can be deleted after packing).
- Disk space for 1.55 bpw: ~300 GiB (~109 GiB checkpoint + ~189 GiB packed Engram shards). Packing needs ~189 GiB more for the raw Engram shards.
- For 1.55 bpw: no desktop session and no other GPU process. About 3.3 GiB of memory stays free with a prompt of 856K tokens. Sessions use up to 32 GiB more disk space.
- Build tools: Zig **0.17.0** (aarch64 Linux), CUDA 13 toolkit (`nvcc`), NCCL 2 (`libnccl.so.2`), `git`, `python3` with `torch` and `triton` (for the one-time `rope.bin` / Triton AOT asset step).
- Optional: xgrammar **v0.2.8** (`libtfgrammar.so`) for structured output and required tool calls; libjpeg-turbo `3.1.4.1` and libwebp `1.6.0` for JPEG/WebP vision inputs; `spark-attic` display carveout daemon (+2,044 MiB device memory for the 1.75 GiB KV pool).

## 3. Files

| File | Purpose |
|---|---|
| `patches-v152/dsv41-tp1.patch` | Combined engine patch for 1.55 bpw on TensorFold v1.5.2. It includes the cache metrics |
| `patches-v147/dsv41-tp1-nvme.patch` | Combined engine patch for 2.92 bpw on TensorFold v1.4.7 |
| `patches-v147/expert_slab.zig` | NVMe expert cache for 2.92 bpw |
| `patches-v147/forward_prefill_lm.zig` | Layer-major prefill for 2.92 bpw |
| `results-155.json`, `results.json` | Measurements for 1.55 bpw and 2.92 bpw |
| `generate-assets-tp1.sh` | Self-contained TP=1 generator for `engram-token-map.bin`, `rope.bin`, `sigs.json`, `needs.json`, and all `sm_121` Triton AOT cubins (`aot/`) |
| `pfdense-table.json` | Tuned `sm_121` `pfdense` dispatch table |
| `serve-dsv41-155.sh`, `serve-dsv41.sh` | Start scripts for 1.55 bpw and 2.92 bpw |
| `reliability.py` | Checks tool calls, JSON output, images, long prompts, cancellation and free memory |
| `dsv41.service` | Portable systemd user unit |

## 4. Build

Start in the root of this recipe repository. Use a clean checkout for each engine. Do not combine patch sets.

### 4.1 Engine for 1.55 bpw

```bash
set -eu
export RECIPE="$PWD/deepseek-v4.1-flash"
export ROOT="$HOME/tf-dsv41"
mkdir -p "$ROOT/bin" "$ROOT/lib" "$ROOT/models" "$ROOT/engram-packed-1214" "$ROOT/assets-tp1-155"
cd "$ROOT"

git clone --depth 1 --branch v1.5.2 https://github.com/ashhart/TensorFold.git upstream-152
cd upstream-152
git rev-parse HEAD   # must print ea1914d9bf12d249b41dd6287c3b4cf2756497a2
git apply --index "$RECIPE/patches-v152/dsv41-tp1.patch"

zig build test-dsv41-draft test-dsv41-cuda-host test-lane-status-host test-dsv41-env-host -j1
zig build dsv41-serve emit-dsv41-catalog -Dsm=121 -Doptimize=ReleaseSafe \
  -Dnvcc=/usr/local/cuda/bin/nvcc -Ddsv41-nvcc=/usr/local/cuda/bin/nvcc \
  --prefix "$ROOT/out-155" -j4
zig build dsv41-assets dsv41-engram-pack -Doptimize=ReleaseSafe --prefix "$ROOT/out-155" -j4
ln -sfn "$ROOT/out-155/bin" "$ROOT/bin-155"
cp "$ROOT/out-155/bin/"tf-dsv41-* "$ROOT/bin/"
```

### 4.2 Engine for 2.92 bpw

```bash
set -eu
export RECIPE="$PWD/deepseek-v4.1-flash"
export ROOT="$HOME/tf-dsv41"
mkdir -p "$ROOT/bin" "$ROOT/lib" "$ROOT/share" "$ROOT/assets-tp1" "$ROOT/models" \
         "$ROOT/engram-packed-1214" "$ROOT/experts-1214-2.9bpw"
cd "$ROOT"

git clone --depth 1 --branch v1.4.7 https://github.com/ashhart/TensorFold.git upstream
cd upstream
test "$(git rev-parse HEAD)" = beb7f1f4e40e79d7f48c9b83ca36cf10a0d9a082
p="$RECIPE/patches-v147"
git apply --index "$p/dsv41-tp1-nvme.patch"
git apply --index "$RECIPE/../cache-metrics.patch" "$RECIPE/cache-metrics.patch"
cp "$p/expert_slab.zig" "$p/forward_prefill_lm.zig" zig/src/families/deepseek_v41/

zig build test-lane-status-host test-dsv41-sampling-launch-host test-dsv41-env-host test-dsv41-draft test-dsv41-kv -j1
zig build dsv41-serve -Dsm=121 -Doptimize=ReleaseSafe \
  -Dnvcc=/usr/local/cuda/bin/nvcc -Ddsv41-nvcc=/usr/local/cuda/bin/nvcc \
  --prefix "$ROOT" -j4
zig build dsv41-assets dsv41-engram-pack -Doptimize=ReleaseSafe --prefix "$ROOT" -j4
```

Optional grammar library (`libtfgrammar.so` for structured output and required tool calls):

```bash
git clone --depth 1 --branch v0.2.8 --recurse-submodules --shallow-submodules \
  https://github.com/mlc-ai/xgrammar "$ROOT/xgrammar"
cd "$ROOT/upstream"
zig build grammar -Dxgrammar="$ROOT/xgrammar" -Doptimize=ReleaseFast --prefix "$ROOT/grammar-out" -j4
cp "$ROOT/grammar-out/native/lib/libtfgrammar.so" "$ROOT/lib/"
```

## 5. Download weights and pack Engram & assets

### 5.1 Download a checkpoint

For 1.55 bpw (109 GiB):

```bash
hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark \
  --revision 79cfc0c795b7a4035e0ea4f74bc79d8fd47cb7a0 \
  --local-dir "$ROOT/models/dsv41-1214-mia-1.55bpw"
(cd "$ROOT/models/dsv41-1214-mia-1.55bpw" && sha256sum --quiet -c SHA256SUMS)
```

At this revision, the check reports `README.md: FAILED`. The list has an old hash for that file.
All other files must pass.

For 2.92 bpw (199 GiB):

```bash
hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw \
  --local-dir "$ROOT/models/dsv41-1214-mia-2.9bpw"
```

### 5.2 Download and pack external Engram shards (layers 1 & 14) for TP=1

```bash
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  config.json model.safetensors.index.json \
  model-00047-of-00048.safetensors model-00048-of-00048.safetensors \
  --local-dir "$ROOT/engram-raw-1214"

"$ROOT/bin/tf-dsv41-engram-pack" pack \
  "$ROOT/engram-raw-1214" "$ROOT/engram-packed-1214" --rank 0 --world 1
"$ROOT/bin/tf-dsv41-engram-pack" verify \
  "$ROOT/engram-raw-1214" "$ROOT/engram-packed-1214" --rank 0 --world 1
# Once verified, remove $ROOT/engram-raw-1214 to reclaim ~189 GiB.
```

### 5.3 Generate TP=1 assets (`engram-token-map.bin`, `rope.bin`, `sigs.json`, `aot/`)

Run `generate-assets-tp1.sh` (requires Python with `torch` and `triton`, e.g. from a CUDA 13 PyTorch venv or container):

```bash
cd "$RECIPE"
chmod +x generate-assets-tp1.sh

# 1.55 bpw, 1M context
mkdir -p "$ROOT/assets-tp1-155"
cp pfdense-table.json "$ROOT/assets-tp1-155/"
ROOT="$ROOT" MODEL_DIR="$ROOT/models/dsv41-1214-mia-1.55bpw" ASSETS_DIR="$ROOT/assets-tp1-155" \
  ASSETS_BIN="$ROOT/bin-155/tf-dsv41-assets" TF_DSV41_CONTEXT=1048576 \
  SERVE_SCRIPT="$RECIPE/serve-dsv41-155.sh" ./generate-assets-tp1.sh

# 2.92 bpw, 262K context
cp pfdense-table.json "$ROOT/assets-tp1/"
ROOT="$ROOT" ./generate-assets-tp1.sh
```

With `SERVE_SCRIPT`, the generator reads the settings from the start script.

What `generate-assets-tp1.sh` executes for 2.92 bpw (pinned commits):

1. `tf-dsv41-token-map --tokenizer "$MODEL_DIR/tokenizer.json" --config "$MODEL_DIR/config.json" --output "$ASSETS_DIR/engram-token-map.bin"`
2. Fetches the build-only Python reference tree (`ashhart/TensorFold` @ `c4646171139ee8a3c38103eaa1699dad226ec12b` + 3 reference patches from `jayleaton/deepseek-v41-tensorfold-spark` @ `391d677b300d9b53e64f4265a261c0b329ea58e0`) and the generator scripts (`jayleaton/deepseek-v41-tensorfold-spark` @ `c2ff5c723979b258dd40dbbc8177d19b2911ee45`, `engine/zig/tools/zig/`).
3. `PYTHONPATH="$REF_DIR/src" python3 "$TOOLS_DIR/dsv41_rope_tables.py" --config "$MODEL_DIR/config.json" --rows 266240 --out "$ASSETS_DIR/rope.bin"` (`262144 + 4096` rows).
4. `python3 "$TOOLS_DIR/triton_fill.py" sigs --py "$REF_DIR/src" --out "$ASSETS_DIR/sigs.json"`.
5. Runs `tf-dsv41-assets aot-needs "$ASSETS_DIR/sigs.json" "$ASSETS_DIR/needs.json"` with `TF_TP_WORLD=1 TF_TP_RANK=0` and the serving env flags, then compiles all 150 `sm_121` cubins:
   `python3 "$TOOLS_DIR/triton_fill.py" compile --py "$REF_DIR/src" --needs "$ASSETS_DIR/needs.json" --options "$TOOLS_DIR/dsv41_triton_options.json" --arch 121 --have "$ASSETS_DIR/aot" --out "$ASSETS_DIR/aot"`.

### 5.4 Expert slab (`experts.nvme` + `experts.idx`), 2.92 bpw only

Built automatically on first server start inside `TF_DSV41_EXPERT_PACK` (`$ROOT/experts-1214-2.9bpw`) as a 4 KiB-aligned
per-expert file (~184 GiB) so one `O_DIRECT` read fetches `[w1 | w3 | w2]` together. Warm LFU frequencies persist in
`experts.freq` across restarts (~16 s warm preload at 5.3 GB/s).

## 6. Run

```bash
# 1.55 bpw. For 2.92 bpw, copy serve-dsv41.sh instead.
cp "$RECIPE/serve-dsv41-155.sh" "$ROOT/serve-dsv41.sh" && chmod +x "$ROOT/serve-dsv41.sh"
"$ROOT/serve-dsv41.sh"                  # foreground; binds 127.0.0.1:8000 by default
```

Or install `dsv41.service` into `~/.config/systemd/user/` and enable with `systemctl --user enable --now dsv41.service`.

Verify:

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "deepseek-v4.1-flash-1214",
  "temperature": 0,
  "max_tokens": 64,
  "chat_template_kwargs": {"enable_thinking": false},
  "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}]
}'
```

Then run `python3 reliability.py` on the Spark. It uses `TENSORFOLD_API_KEY` if it is set.
Set `LONG_WORDS=20000,440000` to test a prompt of about 856K tokens.

## 7. Measurements

### 1.55 bpw, 1M context

[Raw results](results-155.json) for one DGX Spark with `spark-attic`.
Decode uses the mean of three 512-token runs at temperature 0 with thinking off.

| Target | Actual tokens | First token | Prefill (tok/s) |
|---|---:|---:|---:|
| 2K | 1,857 | 1.1 s | 1,669 |
| 8K | 7,372 | 3.7 s | 1,985 |
| 16K | 14,841 | 6.2 s | 2,389 |
| 32K | 29,434 | 11.0 s | 2,672 |
| 64K | 58,996 | 21.5 s | 2,740 |

| Streams | Total tok/s | Mean tok/s per request |
|---|---:|---:|
| 1 | 35.2 | 35.2 |
| 2 | 56.6 | 28.5 |
| 4 | 84.3 | 21.3 |

The reliability test passed. A prompt of 855,762 tokens took 365 s and gave the correct answer.
The lowest free memory was 3.3 GiB. One request near 1M tokens uses the full KV pool. Other requests then wait.
BenchLoop 0.2.3 quality was 85.8 in two runs.

### 2.92 bpw, 262K context

[Raw results](results.json) for one DGX Spark, 2.92 bpw, 89 GiB expert cache and `spark-attic`.
Decode uses the mean of three 512-token runs at temperature 0 with thinking off.
The code rate was **27.7 tok/s**. The prose rate was **17.4 tok/s**.

Cold prompts used unique text. The table shows median input lengths, time to first token and prefill rates.

| Target | Actual tokens | First token | Prefill (tok/s) |
|---|---:|---:|---:|
| 2K | 1,862 | 16.2 s | 115 |
| 8K | 7,417 | 17.6 s | 423 |
| 16K | 14,709 | 18.9 s | 779 |
| 32K | 29,382 | 25.1 s | 1,171 |
| 64K | 58,875 | 46.4 s | 1,269 |

Concurrent 512-token essays, including time to first token:

| Streams | Total tok/s | Mean tok/s per request |
|---|---:|---:|
| 1 | 17.4 | 17.4 |
| 2 | 24.4 | 12.3 |
| 4 | 35.4 | 9.0 |

## 8. Key settings

### 1.55 bpw

| Setting | Default | Purpose |
|---|---|---|
| `TF_DSV41_PREFILL_ROWS` | `2048` | Prompt rows in each segment. Generate the assets again after a change |
| `TF_DSV41_STREAM_RB`, `TF_DSV41_PF_IX` | `2`, `1` | Faster long prompts. They need the `_stream_rb2` kernels. Generate the assets again after a change |
| `TF_DSV41_GRAPHS_MAX`, `TF_DSV41_DRAFT_GRAPHS_MAX` | `12`, `8` | CUDA graphs that stay in memory. Lower values use less memory |
| `TF_DSV41_ENGRAM_CACHE` | `131072` | Engram rows for each layer that stay in RAM |
| `TF_DSV41_SESSION_DISK`, `TF_DSV41_SESSION_DISK_GIB` | `$ROOT/sessions-155`, `32` | NVMe storage for prompt sessions. The directory contains prompt data. Keep it private |
| `TF_DSV41_DS_HEAD_Q` | `3` | 3-bit draft head. It only proposes tokens. The full model checks each token |
| `TF_DSV41_GM_FP8`, `TF_DSV41_GM_FP8_DN` | `1`, `1` | FP8 kernels for prompt experts |
| `TF_DSV41_VISION_MAX_IMAGES` | `32` | Maximum images per request |

### 2.92 bpw

| Setting | Default | Purpose |
|---|---|---|
| `TF_DSV41_EXPERT_CACHE_GIB` | `86` (`89.0` with display carveout) | Unified-memory budget for Pool A (LFU hot experts) + Pool B (double-buffered prefill ring) |
| `TF_DSV41_NON_BOS_GUARD` | `1` | Masks 22 `1214` BOS-spine experts across 19 layers for `pos > 0` (`pos == 0` bitwise untouched) |
| `TF_DSV41_PAGED_ROPE`, `TF_DSV41_STREAM_BUDGET_MIB` | `1`, `64` | VMM-backed sparse FP32 RoPE + 64 MiB `L.ix.stream` (aliased with `L.ix.scores`) |
| `TF_DSV41_GM_FP8`, `TF_DSV41_GM_V3_FIXED` | `1`, `1` | `sm_121` FP8 E4M3 Tensor Core routed MoE prefill + direct `K2=5/6` `x3gm3` |
| `TF_DSV41_SLAB_PRUNE_MAX`, `TF_DSV41_SLAB_PRUNE_COV` | `0.12`, `0.80` | Cache-aware cold-expert tail pruning with weight renormalization and free-ride rescue |
| `TF_DSV41_SLAB_LOOKAHEAD`, `TF_DSV41_ACCEPT_HEAT` | `0`, `0` | Optional L->L+1 look-ahead prefetch and rejected-draft LFU rollback (A/B fastest off at ~95–96% hit rate) |
| `TF_DSV41_EXPERT_TOPP` | `0.85` | Routed expert top-p cutoff |
| `TF_DSV41_CONTEXT`, `TF_DSV41_SLOTS`, `TF_DSV41_POOL_TOKENS` | `262144`, `4`, `1048576` | 4 concurrent slots sharing a 1M-token compressed KV pool (1.75 GiB) |
| `TF_DSV41_PF_LM_BATCH` | `8` | Layer-Major prefill segment batch size (reuses Pool B across 8×4K segments, bit-exact) |
| `TF_DSV41_ENGRAM_AIO`, `TF_DSV41_ENGRAM_CACHE` | `1`, `524288` | 512-entry `io_uring`/AIO Engram streaming with zero-tombstone cache and APST keepalive |
| `TF_DSV41_DEPTH_OVERHEAD_MS` | `35` | NVMe-overhead-aware DSpark speculative draft depth pricing |
| `TF_DSV41_VISION_MAX_IMAGES` | `16` | Maximum images per request |
| `TF_DSV41_ARENA`, `TF_DSV41_EX_STACKS` | `pack`, `1` | Pack boot buffers and reuse expert stacks |
| `TF_DSV41_CUDA_FUSE_DEC` | `1` | Use native CUDA for Engram fusion |
| `TF_DSV41_DRAFT_AUTOSKIP` | `0` | Keep speculative drafting enabled |
| `TF_DSV41_PREFILL_DECODE_ROWS`, `TF_DSV41_PREFILL_OLDEST_PCT` | `512`, `25` | Limit prefill work during decode and reserve a share for the oldest eligible prompt |

## 9. Troubleshooting

| Symptom | Action |
|---|---|
| Patches fail to apply | Use commit `ea1914d9bf12d249b41dd6287c3b4cf2756497a2` for `patches-v152` and `beb7f1f4e40e79d7f48c9b83ca36cf10a0d9a082` for `patches-v147` |
| First boot takes several minutes | Normal once: `expert_slab` packs `experts.nvme` (~184 GiB) on first start; subsequent boots warm-preload in ~16 s |
| 1.55 bpw does not start or runs out of memory | Start `spark-attic`. Stop the desktop session and other GPU processes. Run `echo 1 > /proc/sys/vm/compact_memory` as root. If necessary, set `TF_DSV41_CONTEXT=262144` |
| Low `MemAvailable` during long prefills with 2.92 bpw | Lower `TF_DSV41_EXPERT_CACHE_GIB` (e.g., `84` without display carveout) |
| `libnccl.so.2` or `libtfgrammar.so` not found | Add CUDA 13 `lib64`, NCCL `lib`, and `$ROOT/lib` to `LD_LIBRARY_PATH` |
| `O_DIRECT` open fails on `experts.nvme` | Place `TF_DSV41_EXPERT_PACK` on a local filesystem that supports `O_DIRECT` (ext4/xfs on NVMe, not tmpfs/overlayfs) |

## 10. Credits and licenses

- Engine: [ashhart/TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0). Patches are derived work under the same license.
- Kernel, vision, sampling, RAM-pack, and `io_uring` Engram ports from [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks), [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks), and [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark).
- Triton AOT & RoPE generator scripts from [jayleaton/deepseek-v41-tensorfold-spark](https://github.com/jayleaton/deepseek-v41-tensorfold-spark).
- Model: `deepseek-ai/DeepSeek-V4.1-Flash-1214` (MIT) and the `Mia-AiLab` EXL3 quants (MIT, ExLlamaV3 by turboderp).
