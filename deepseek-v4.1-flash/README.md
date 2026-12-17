# DeepSeek-V4.1-Flash-1214 (EXL3 2.9 bpw) on one DGX Spark with TensorFold

This guide sets up **DeepSeek-V4.1-Flash-1214** (763B MoE) on **one** NVIDIA DGX Spark (GB10, `sm_121`, 128 GB unified
memory) using [ashhart/TensorFold](https://github.com/ashhart/TensorFold) with 26 modular patches (`0001`–`0026`).
Backbone routed experts are served through a zero-copy unified-memory LFU/LRU NVMe slab cache (`O_DIRECT` Linux AIO)
with GPU+NVMe hit/miss overlap, while the external 189 GiB Engram tables stream from NVMe via `io_uring`.

Read this first:

- The server has no authentication by default. Keep `HOST=127.0.0.1`, or place an authenticated proxy in front of it.
- Check the licenses of the model weights, engine, and optional dependencies before use.
- Clients must validate tool names and arguments before executing any tool call.

![DeepSeek-V4.1-Flash-1214 benchmark card](card.png)

## 1. What you get

| Item | Value |
|---|---|
| Target model | `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` (EXL3 `mul1`, 2.92 bpw avg, 199 GiB, 41 shards, 0.00985 KL) |
| External Engram | `model-00047-of-00048.safetensors` & `model-00048-of-00048.safetensors` from `deepseek-ai/DeepSeek-V4.1-Flash-1214` (packed to 189 GiB on NVMe) |
| Engine | `ashhart/TensorFold` @ `daf2383523218288dd4b77584db144568b1f9b25` + 26 patches (`0001`–`0026`) |
| API | OpenAI + Anthropic compatible: `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/models`, `/metrics` |
| Streams & KV | 4 concurrent slots × 262,144 context (1M shared compressed KV pool = 1.75 GiB + 253 MiB extra buffers = 2,043/2,044 MiB in display carveout when `spark-attic` is running) + VMM paged RoPE + 1 GiB RAM LCP prefix cache |
| Expert slab cache | 89.0 GiB budget with display carveout (86 GiB without): 83.1 GiB Pool A (6,722 / 15,360 routed experts, 43.8% resident, persisted LFU `experts.freq`, ~96–97% steady-state decode hit rate, 1.10 ms/layer) + 5.9 GiB double-buffered Pool B for Layer-Major `M=8` prefill |
| Decode (1 request, 512 tok, T=0, thinking off) | **27.5 tok/s** code mean (peak **47.9 tok/s**), **17.8 tok/s** prose mean (peak **20.4 tok/s**) |
| Cold prefill (Layer-Major `M=8`) | 2K: **120** · 8K: **457** · 16K: **828** · 32K: **1,177** · 64K: **1,244–1,284 tok/s** (51–53 s TTFT) |
| Concurrent (512-tok essays, end-to-end) | 1 slot: **16.8** · 2 slots: **24.1** (12.1/req) · 4 slots: **35.5 tok/s** (9.0/req) |
| Quality (BenchLoop v0.2.3, 81 tasks, thinking on) | **Quality 85.7** (`instructfollow` 94.5, `coding` 93.8, `toolcall` 90.0, `reasonmath` 77.0, `dataextract` 73.3) in 40.1 min (96.0% LFU hit, 1.55 ms/layer) |
| Multimodal & tools | Native vision tower (up to 8 images/req, `bias_vl`), parallel tool calling, grounding markers (`0073`), xgrammar structured output, thinking |

## 2. Requirements

- One NVIDIA DGX Spark (GB10, `sm_121`, 128 GB unified memory) with a fast PCIe Gen4/Gen5 NVMe SSD (~5+ GB/s read).
- Disk space: ~600 GiB free (~199 GiB EXL3 checkpoint + ~184 GiB packed `experts.nvme` + ~189 GiB packed Engram shards; raw Engram safetensors can be deleted after packing).
- Build tools: Zig **0.17.0** (aarch64 Linux), CUDA 13 toolkit (`nvcc`), NCCL 2 (`libnccl.so.2`), `git`, `python3` with `torch` and `triton` (for the one-time `rope.bin` / Triton AOT asset step).
- Optional: xgrammar **v0.2.8** (`libtfgrammar.so`) for structured output and required tool calls; libjpeg-turbo `3.1.4.1` and libwebp `1.6.0` for JPEG/WebP vision inputs; `spark-attic` display carveout daemon (+2,044 MiB device memory for the 1.75 GiB KV pool).

## 3. Files

| File | Purpose |
|---|---|
| `0001` | TP=1 zero-copy GB10 unified-memory LFU/LRU NVMe expert slab cache (`expert_slab.zig`, `O_DIRECT` AIO, auto-packs `experts.nvme` + `experts.idx`, persists `experts.freq`) |
| `0002`–`0003` | `sm_121` EXL3 kernels (`IDX_IOTA`, `ROT_FOLD`), K4 scratch aliasing, 4K workspace retain, depth overhead pricing, LCP session resume |
| `0004` | Native vision stack (`dsv41_vision` CUDA kernels, `bias_vl`, image planner & host tests) |
| `0005`–`0007` | Layer-Major `M=8` prefill (`forward_prefill_lm.zig`) + `<=1024`-row sparse prefill, CUDA Graphs with `expert_slab` via `cuLaunchHostFunc`, zero-copy `DEVICEMAP` `tp/pick` + spin-wait |
| `0008`–`0009` | DeepSeek-V4.1-Flash-1214 grounding markers (`tokenize_prompt`) and float-linear support for plain `engram.wkv.weight` |
| `0010`–`0014` | cuBLASLt plain BF16, `x3ld_epi` L2-discard, `sm_121` FP8 QMMA `pfdense`, 512-entry `io_uring` Engram + zero-tombstone cache + APST keepalive, `COPY_FIRST` + OpenAI prediction copy-drafting, `dense3` GB10 split-K, `attn P=2` 80KB + SWA direct + fused mHC boundary |
| `0015`–`0017` | Split hit/miss MoE GPU+NVMe overlap + early parallel L1/L14 Engram prefetch, warm-preload LFU aging/grace tuning, `SharedFeedbackLost` fix, `pfdense` K10 wave fill, short-ctx indexer skip, 4-warp `rot_in` |
| `0018`–`0019` | GPU EMC, native CUDA `draft_chain`, exact Tier-1/2 BF16 nucleus sampling, Markov rescue, `TCP_NODELAY`/SSE, CED mHC await, bounded program caches, Anthropic budget, cut-tool-call withholding |
| `0020`–`0022` | Shared-first uids, cache-aware cold-expert tail pruning with weight renorm & free-ride rescue, optional STBLarge L->L+1 look-ahead & `accept_heat` toggles |
| `0023` | Bank-conflict-free SMEM XOR reduction + `float2`/`float4` vectorization in `x3ld_epi.cu` & `dense3.cu`, plus opt-in `TF_DSV41_NON_BOS_GUARD` (masks 22 `1214` BOS-spine experts for `pos > 0`; `pos == 0` untouched) |
| `0024`–`0026` | Single-Spark RAM pack (carveout extra +253 MiB, `expert_rows=64`, temp arenas + `malloc_trim`, 64 MiB `L.ix.stream` + alias, lazy Markov host mirror, VMM paged RoPE with Layer-Major range mapping) + `sm_121` FP8 E4M3 routed MoE prefill (`0101`), `K2=5/6` fixed-width `x3gm3`, `L2::128B`, `e4m3x2` `pfdense`, `NW=4` narrow router, `x3ld_epi` trims, L20 identity candidates |
| `generate-assets-tp1.sh` | Self-contained TP=1 generator for `engram-token-map.bin`, `rope.bin`, `sigs.json`, `needs.json`, and all 150 `sm_121` Triton AOT cubins (`aot/`) |
| `pfdense-table.json` | Tuned `sm_121` `pfdense` dispatch table |
| `serve-dsv41.sh` | Portable start script with measured TP=1 settings |
| `dsv41.service` | Portable systemd user unit |

## 4. Build

Apply all 26 patches in order to `ashhart/TensorFold` commit **`daf2383523218288dd4b77584db144568b1f9b25`**:

```bash
export ROOT="$HOME/tf-dsv41"
mkdir -p "$ROOT/bin" "$ROOT/lib" "$ROOT/share" "$ROOT/assets-tp1" "$ROOT/models" \
         "$ROOT/engram-packed-1214" "$ROOT/experts-1214-2.9bpw"
cd "$ROOT"

git clone https://github.com/ashhart/TensorFold.git upstream
git -C upstream checkout --detach daf2383523218288dd4b77584db144568b1f9b25
for p in "$REPO_DIR/deepseek-v4.1-flash/patches"/00*.patch; do
  git -C upstream apply --check "$p" && git -C upstream apply "$p" || exit 1
done

cd upstream
nvcc -fatbin -O3 -std=c++17 -gencode=arch=compute_121,code=sm_121 \
  -o "$ROOT/share/tp_mailbox.fatbin" zig/src/fabric/tp/mailbox.cu

zig build dsv41-serve \
  -Dnvcc=/usr/local/cuda/bin/nvcc -Ddsv41-nvcc=/usr/local/cuda/bin/nvcc \
  -Dtp-fatbin="$ROOT/share/tp_mailbox.fatbin" -Dsm=121 \
  -Doptimize=ReleaseFast --prefix "$ROOT" -j4

zig build dsv41-assets dsv41-engram-pack \
  -Doptimize=ReleaseFast --prefix "$ROOT" -j4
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

### 5.1 Download the 2.9 bpw EXL3 checkpoint (199 GiB)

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
cp pfdense-table.json "$ROOT/assets-tp1/pfdense-table.json"
chmod +x generate-assets-tp1.sh
ROOT="$ROOT" ./generate-assets-tp1.sh
```

What `generate-assets-tp1.sh` executes (pinned commits):

1. `tf-dsv41-token-map --tokenizer "$MODEL_DIR/tokenizer.json" --config "$MODEL_DIR/config.json" --output "$ASSETS_DIR/engram-token-map.bin"`
2. Fetches the build-only Python reference tree (`ashhart/TensorFold` @ `c4646171139ee8a3c38103eaa1699dad226ec12b` + 3 reference patches from `jayleaton/deepseek-v41-tensorfold-spark` @ `391d677b300d9b53e64f4265a261c0b329ea58e0`) and the generator scripts (`jayleaton/deepseek-v41-tensorfold-spark` @ `c2ff5c723979b258dd40dbbc8177d19b2911ee45`, `engine/zig/tools/zig/`).
3. `PYTHONPATH="$REF_DIR/src" python3 "$TOOLS_DIR/dsv41_rope_tables.py" --config "$MODEL_DIR/config.json" --rows 264192 --out "$ASSETS_DIR/rope.bin"` (`262144 + 2048` rows).
4. `python3 "$TOOLS_DIR/triton_fill.py" sigs --py "$REF_DIR/src" --out "$ASSETS_DIR/sigs.json"`.
5. Runs `tf-dsv41-assets aot-needs "$ASSETS_DIR/sigs.json" "$ASSETS_DIR/needs.json"` with `TF_TP_WORLD=1 TF_TP_RANK=0` and the serving env flags, then compiles all 150 `sm_121` cubins:
   `python3 "$TOOLS_DIR/triton_fill.py" compile --py "$REF_DIR/src" --needs "$ASSETS_DIR/needs.json" --options "$TOOLS_DIR/dsv41_triton_options.json" --arch 121 --have "$ASSETS_DIR/aot" --out "$ASSETS_DIR/aot"`.

### 5.4 Expert slab (`experts.nvme` + `experts.idx`)

Built automatically on first server start inside `TF_DSV41_EXPERT_PACK` (`$ROOT/experts-1214-2.9bpw`) as a 4 KiB-aligned
per-expert file (~184 GiB) so one `O_DIRECT` read fetches `[w1 | w3 | w2]` together. Warm LFU frequencies persist in
`experts.freq` across restarts (~16 s warm preload at 5.3 GB/s).

## 6. Run

```bash
cp serve-dsv41.sh "$ROOT/serve-dsv41.sh" && chmod +x "$ROOT/serve-dsv41.sh"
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

## 7. Measured results (one DGX Spark, GB10, 128 GB)

Measured with `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` (199 GiB + 189 GiB Engram), 89.0 GiB slab budget
(1.75 GiB KV pool + 253 MiB extra buffers = 2,043/2,044 MiB in display carveout via `spark-attic`), `TF_DSV41_NON_BOS_GUARD=1`,
`TF_DSV41_SLAB_PRUNE_MAX=0.12`, `TF_DSV41_SLAB_PRUNE_COV=0.80`, `TF_DSV41_EXPERT_TOPP=0.85`, DSpark drafts on:

### Decode (one request, 512 tokens, `temperature=0`, mean of 3 runs, thinking off)

| Workload | Mean tok/s | Peak warm tok/s |
|---|---:|---:|
| Code | **27.5 tok/s** | **47.9 tok/s** |
| Prose | **17.8 tok/s** | **20.4 tok/s** |

### Cold prefill (unique text, no cache hit, Layer-Major `M=8`)

| Prompt length | First token (TTFT) | Prefill tok/s |
|---|---:|---:|
| 2K (`2,052` tok) | 17.1 s | 120 tok/s |
| 8K (`8,228` tok) | 18.0 s | 457 tok/s |
| 16K (`16,591` tok) | 20.0 s | 828 tok/s |
| 32K (`32,838` tok) | 27.9 s | 1,177 tok/s |
| 64K (`65,743` tok) | **52.8 s** | **1,244 tok/s** |

Warm follow-up turns resume 98%+ of the prompt from the RAM LCP prefix cache in ~2 s.

### Concurrent requests (end-to-end, 4 slots, 512-token essays)

| Streams | Total tok/s | Per request |
|---|---:|---:|
| 1 | 16.8 tok/s | 16.8 tok/s |
| 2 | 24.1 tok/s | 12.1 tok/s |
| 4 | **35.5 tok/s** | 9.0 tok/s |

### Quality (BenchLoop v0.2.3, 81 tasks, thinking on)

| Overall Quality | `instructfollow` | `coding` | `toolcall` | `reasonmath` | `dataextract` | Runtime | Slab stats |
|---:|---:|---:|---:|---:|---:|---:|---|
| **85.7** | 94.5 | 93.8 | 90.0 | 77.0 | 73.3 | 40.1 min | 96.0% LFU hit, 1.55 ms/layer |

## 8. Key settings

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
| `TF_DSV41_IMAGES`, `TF_DSV41_BIAS_VL` | `native`, `$MODEL_DIR` | Native CUDA vision tower (up to 8 images/req) |

## 9. Troubleshooting

| Symptom | Action |
|---|---|
| Patches fail to apply | Check out exact upstream commit `daf2383523218288dd4b77584db144568b1f9b25` |
| First boot takes several minutes | Normal once: `expert_slab` packs `experts.nvme` (~184 GiB) on first start; subsequent boots warm-preload in ~16 s |
| Low `MemAvailable` during long prefills | Lower `TF_DSV41_EXPERT_CACHE_GIB` (e.g., `84` without display carveout) |
| `libnccl.so.2` or `libtfgrammar.so` not found | Add CUDA 13 `lib64`, NCCL `lib`, and `$ROOT/lib` to `LD_LIBRARY_PATH` |
| `O_DIRECT` open fails on `experts.nvme` | Place `TF_DSV41_EXPERT_PACK` on a local filesystem that supports `O_DIRECT` (ext4/xfs on NVMe, not tmpfs/overlayfs) |

## 10. Credits and licenses

- Engine: [ashhart/TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0). Patches are derived work under the same license.
- Kernel, vision, sampling, RAM-pack, and `io_uring` Engram ports from [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks), [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks), and [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark).
- Triton AOT & RoPE generator scripts from [jayleaton/deepseek-v41-tensorfold-spark](https://github.com/jayleaton/deepseek-v41-tensorfold-spark).
- Model: `deepseek-ai/DeepSeek-V4.1-Flash-1214` (MIT) and `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` (MIT, ExLlamaV3 by turboderp).
