# Qwen3.8-Flash-Next (Swift 1.5) on one DGX Spark with TensorFold

One NVIDIA **DGX Spark (GB10, 128 GB)** serves Swift 1.5 (Qwen3.8-Flash-Next fine-tune) with the native
[ashhart/TensorFold](https://github.com/ashhart/TensorFold) **`v1.4.5`** server: 262,144 context, 4 parallel streams,
INT8 KV cache, 6-token MTP drafts, BF16 image input, and an NVMe disk prompt cache. The 88 GB CUDA memory cap leaves
room for a second small model (such as Gemma 4 26B) on the same Spark.

| Item | Value |
|---|---|
| Decode | **78.9 tok/s** code, **49.4 tok/s** prose |
| Total for 4 requests | **107.7 tok/s** |
| Cold prefill | **2,464 tok/s** at 64K tokens, 2,387 tok/s at 128K tokens |
| BenchLoop 0.2.3 | **83.1** quality |

![Qwen3.8 Flash Next single-Spark benchmark](card.png)

See [measured results](#8-measured-results) for all numbers.

Read this first:

- Check the licenses of both model sources. Swift 1.5 uses the Qwen Community License 1.0. This repository does not grant
  model access or redistribution rights.
- The server has no authentication. Bind it to loopback, or put an authenticated proxy in front of it.
- The client must validate tool names and arguments. Never execute a tool call only because the model emitted it.

## 1. Pins

| Component | Pin |
|---|---|
| TensorFold | [`v1.4.5`](https://github.com/ashhart/TensorFold/tree/c922e1398255155c76f7ea2505e6ff5b188db2cb), commit `c922e1398255155c76f7ea2505e6ff5b188db2cb` |
| Patch | `patches/0001-v1.4.5-swift-int8-mia.patch` |
| Zig | `0.17.0` |
| Build and convert image | `nvcr.io/nvidia/pytorch:26.07-py3` |
| Runtime image | `nvidia/cuda:13.0.2-runtime-ubuntu24.04` + signed `tensorfold-1.4.5-linux-aarch64.tar.gz` |
| Image decoders | libjpeg-turbo `3.1.4.1`, libwebp `1.6.0` (built from source) |
| Swift weights (weight donor) | `ukisai/Swift-1.5-Qwen3.8-Flash-Next-NVFP4` @ `3ff0520224f264a2d0ac4ab56ece8f2f13aadb38` (174 GiB) |
| Mia checkpoint (layout donor) | `Mia-AiLab/Qwen3.8-Flash-Next-NVFP4` @ `925d7be6c14c6c9442ef83e8f05b5a3c39304f69` (99 GiB) |

## 2. What the patch adds

- **Swift 1.5 in the Mia layout:** mixed MXFP8/NVFP4 weights, the `qwen3_8_flash_next` model alias, and the separate BF16 vision tower (`TENSORFOLD_VISION_WEIGHTS`).
- **INT8 KV cache (`--kv-dtype int8`):** INT8 attention kernels (`flashnext_kvi8.cuh`), paged INT8 snapshots, disk-cache entries, and MTP draft/verify on the same INT8 pages.
- **Exact optimizations (always on):**
  - `TF_FLASHNEXT_HC_UPMIX=1` (Mia `0006`: fused HC up-mix + MXFP8 strided shared down);
  - `TF_FLASHNEXT_HEAD_TWOSTAGE=1` (Mia `0007`: affine4 shortlist + provable exact BF16 verify `lm_head`);
  - `TF_FLASHNEXT_WARM_AHEAD=1`, `TF_FLASHNEXT_WARM_ASYNC=1` (async PLE read-ahead);
  - `TF_FLASHNEXT_PDL=1` (Blackwell Programmatic Dependent Launch, with `flashnext_pdl::enter()` guards in `fn_qsa_scores_tc` and `fn_hc_up_mix_k32`);
  - `TF_FLASHNEXT_MTP_WEIGHTS=mxfp8` (re-codes 135 MiB of BF16 MTP linears to MXFP8);
  - `TF_FLASHNEXT_PROMPT_EXPERT_TILE=2` (K32 W4A16 prompt tile);
  - `cuda_window_graph` QSA-cluster / draft-pg key fix (`0009`).
- **Prefill-only opt-ins (on in production; decode stays bit-exact W4A16):**
  - `TF_FLASHNEXT_PROMPT_MX128` (Mia `0004`: 128×128 MXFP8 prompt tile for projections with `>= 1024` columns; requires every MXFP8 scale byte `< 135`, verified by `check-mx-scales.py`);
  - `TF_FLASHNEXT_GDN_WY=1` (Mia `0011`: 16-row chunkwise WY DeltaNet MMA prefill, `n >= 128`);
  - `TF_FLASHNEXT_QSA_TC=1` (Mia `0010`: BF16 MMA QSA indexer scores, context `> 2048`).
- **Optional max-prefill toggles (off by default, no rebuild needed):**
  - `TF_FLASHNEXT_PROMPT_FP4_TC=1` (Mia `0008`: `sm_121a` `mxf4nvf4` W4A4 MoE `gate_up`, also runs on decode);
  - `TF_FLASHNEXT_MOE_B16=1` (Mia `0013`: BF16 MoE output slots, also rounds decode slots on read).
- **Tool calls:** `tool_choice: "none"` keeps tool schemas in the prompt so the prefix cache stays valid; in non-strict requests, well-formed calls to unknown tools return as tool calls for client-side rejection.

## 3. Get the files

Run every step from the `qwen3.8-flash-next/` directory of this repository.
Put both models on one local filesystem that supports hard links.
Keep about 500 GiB free during conversion (around 200 GiB after deleting the raw Swift download).

```bash
set -euo pipefail
umask 077
export ROOT="$PWD"
mkdir -p models vision cache out zig-cache
nvidia-smi

python3 -m venv .venv
.venv/bin/pip install huggingface_hub
# If needed: .venv/bin/hf auth login   (never paste a token into a file or log)
.venv/bin/hf download ukisai/Swift-1.5-Qwen3.8-Flash-Next-NVFP4 \
  --revision 3ff0520224f264a2d0ac4ab56ece8f2f13aadb38 --local-dir "$ROOT/models/swift"
.venv/bin/hf download Mia-AiLab/Qwen3.8-Flash-Next-NVFP4 \
  --revision 925d7be6c14c6c9442ef83e8f05b5a3c39304f69 --local-dir "$ROOT/models/layout"
```

## 4. Build the patched server

Build on the Spark (`sm_121` / `sm_121a`). Keep host test builds bounded (`--memory 6g --cpus 12 -j1`).

```bash
git clone https://github.com/ashhart/TensorFold.git src
git -C src checkout c922e1398255155c76f7ea2505e6ff5b188db2cb
git -C src apply --check ../patches/0001-v1.4.5-swift-int8-mia.patch
git -C src apply ../patches/0001-v1.4.5-swift-int8-mia.patch

curl -fsSLO https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz
tar -xJf zig-aarch64-linux-0.17.0.tar.xz

docker run --rm --network none --user "$(id -u):$(id -g)" \
  -e ZIG_GLOBAL_CACHE_DIR=/zc/global \
  -v "$ROOT/src:/src:ro" -v "$ROOT/zig-aarch64-linux-0.17.0:/zig:ro" \
  -v "$ROOT/zig-cache:/zc" -v "$ROOT/out:/out" \
  -w /src --entrypoint /zig/zig nvcr.io/nvidia/pytorch:26.07-py3 \
  build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc -Dversion=1.4.5 -j1 \
  --cache-dir /zc/local --prefix /out --summary all

docker build -t qwen-flash-next:tf145 -f Dockerfile.v145 out   # context: only the build output
docker run --rm qwen-flash-next:tf145 --version          # tensorfold-native 1.4.5
docker run --rm qwen-flash-next:tf145 capabilities --json
```

`Dockerfile.v145`:

- checks the checksum and signature of the `1.4.5` release archive and takes its grammar runtime,
- builds the exact decoders the server accepts for images: libjpeg-turbo `3.1.4.1` and libwebp `1.6.0`,
- uses the CUDA 13 runtime image for cuBLASLt (vision tower),
- replaces only `bin/tensorfold-native` with your build.

In `capabilities --json`, `cuBLASLt` and `TensorFold grammar` must be found, and `libjpeg-turbo` and `libwebp` must be usable.

## 5. Convert the checkpoint and vision tower

Conversion runs on CPU only. It preserves the Swift weights in Mia's tensor layout and mixed MXFP8/NVFP4 formats
(16 patched shards; the other 18 shards are hard-linked to the layout donor).

```bash
docker build -t qwen-convert - <<'DOCKERFILE'
FROM nvcr.io/nvidia/pytorch:26.07-py3
RUN pip install --no-cache-dir safetensors numpy
DOCKERFILE

run() { docker run --rm --network none --memory 8g --memory-swap 8g --cpus 4 \
  --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$ROOT/models:/models" -v "$ROOT/vision:/vision" -v "$ROOT:/recipe:ro" -w /recipe \
  qwen-convert "$@"; }

run python convert.py --mia /models/layout --swift /models/swift \
  --out /models/converted --threads 4
run python dequant_vision.py /models/converted /vision/tower.safetensors
run python check-mx-scales.py /models/converted   # must exit 0
```

- `convert.py` requires a new output directory. It stops on any shape, scale, or unused-tensor mismatch.
- Unchanged shards are hard links. Do not edit the output in place.
- `dequant_vision.py` writes the 0.84 GiB BF16 vision sidecar read via `TENSORFOLD_VISION_WEIGHTS`. `--vision` alone is not enough.
- If `check-mx-scales.py` exits non-zero on another checkpoint, launch with `-e TF_FLASHNEXT_PROMPT_MX128=0`.

## 6. Serve

Production settings (leaves ~17 GiB host `MemAvailable` even with Gemma 4 26B co-resident):

```bash
docker run --rm --name tf-flash-next --gpus all --network host \
  --user "$(id -u):$(id -g)" -e HOME=/cache \
  --shm-size 1g --memory 96g --memory-swap 96g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e HF_HUB_OFFLINE=1 -e TENSORFOLD_NO_UPDATE_CHECK=1 \
  -e TF_FLASHNEXT_DRAFTS=6 -e TF_FLASHNEXT_CONFIDENCE=0.70 \
  -e TENSORFOLD_MEMORY_RESERVE_GIB=2 -e TENSORFOLD_CUDA_MEMORY_LIMIT_GB=88 \
  -e TENSORFOLD_VISION_WEIGHTS=/vision/tower.safetensors \
  -e TF_PROMPT_INTERMEDIATE=1 \
  -e TF_FLASHNEXT_HC_UPMIX=1 -e TF_FLASHNEXT_HEAD_TWOSTAGE=1 \
  -e TF_FLASHNEXT_WARM_AHEAD=1 -e TF_FLASHNEXT_WARM_ASYNC=1 \
  -e TF_FLASHNEXT_PDL=1 -e TF_FLASHNEXT_MTP_WEIGHTS=mxfp8 \
  -e TF_FLASHNEXT_PROMPT_EXPERT_TILE=2 \
  -e TF_FLASHNEXT_GDN_WY=1 -e TF_FLASHNEXT_QSA_TC=1 \
  -v "$ROOT/models/converted:/model:ro" \
  -v "$ROOT/vision/tower.safetensors:/vision/tower.safetensors:ro" \
  -v "$ROOT/cache:/cache" \
  qwen-flash-next:tf145 serve /model --name qwen3.8-flash-next \
  --host 127.0.0.1 --port 8000 --parallel 4 --context 262144 \
  --kv-dtype int8 --max-tokens 65536 --metrics-open --vision \
  --prompt-cache-gib 4 --prompt-cache-disk /cache/prompt-disk \
  --learn-gib 64 --learn-daily-gib 256 --learn-min-free-gib 50
```

| Setting | Purpose |
|---|---|
| `TENSORFOLD_CUDA_MEMORY_LIMIT_GB=88`, `--prompt-cache-gib 4` | Prevents host OOM pressure when co-running a second model (raise only on a dedicated Spark) |
| `TF_FLASHNEXT_DRAFTS=6`, `TF_FLASHNEXT_CONFIDENCE=0.70` | 6-token MTP speculative drafting |
| `TF_PROMPT_INTERMEDIATE=1` | Resumes compacted prompts from the kept prefix |
| `--prompt-cache-disk`, `--learn-*` | 64 GiB NVMe disk tier, max 256 GiB/day writes, stops below 50 GiB free disk |
| `TF_FLASHNEXT_PROMPT_FP4_TC=1`, `TF_FLASHNEXT_MOE_B16=1` | Optional: faster prefill, slower decode. Not in the measurements below |

Four streams share one KV pool; they do not each hold a full 262,144-token context simultaneously.

## 7. Check

```bash
curl -fsS http://127.0.0.1:8000/v1/models
python3 verify.py
```

`verify.py` checks the model ID and context, `tensorfold:` metrics, plain text, reasoning, image input, and tool calls
(normal and streamed) using synthetic data.

## 8. Measured results

[Raw results](results.json) for one DGX Spark, 88 GB CUDA limit and 4 GiB prompt cache.
Decode is the median of three 512-token runs at temperature 0 with thinking off.

| Prompt | Actual tokens | First token | Prefill (tok/s) |
|---|---:|---:|---:|
| 2K | 2,048 | 0.9 s | 2,237 |
| 8K | 8,192 | 3.4 s | 2,434 |
| 16K | 16,384 | 6.5 s | 2,506 |
| 32K | 32,770 | 13.0 s | 2,523 |
| 64K | 65,538 | 26.6 s | 2,464 |
| 128K | 131,073 | 54.9 s | 2,387 |

| Requests | Total tok/s | Mean tok/s per request |
|---|---:|---:|
| 1 | 36.1 | 36.1 |
| 2 | 73.9 | 37.1 |
| 4 | 107.7 | 27.4 |

- A prompt of 262,136 tokens took 109.5 s while three other requests ran.
- After a restart, the server read 91,361 tokens from disk. The reply took 5.4 s.
- BenchLoop 0.2.3 quality was 83.1 and overall 80.2. This test used the v1.4.2 build of the same recipe.

To build for TensorFold v1.4.2, use commit `4781e2836f6fe6b01ac423480585fc4cad151317`,
`patches/0001-v1.4.2-swift-int8-mia.patch` and `Dockerfile`.

## 9. Problems

| Symptom | Action |
|---|---|
| Patch does not apply | Check out commit `c922e1398255155c76f7ea2505e6ff5b188db2cb` (`v1.4.5`) exactly |
| Host OOM kills co-resident model | Keep `TENSORFOLD_CUDA_MEMORY_LIMIT_GB=88` and `--prompt-cache-gib 4` |
| Server refuses the GPU | Build with `-Dgpu=spark` |
| No structured output or tool grammar | Include the release archive's `lib/` (`libtfgrammar.so`) in the runtime image |
| Conversion error | Check both model revisions and downloads |
| Image input sees packed integers | Generate and mount `vision/tower.safetensors` and set `TENSORFOLD_VISION_WEIGHTS` |

Stop: `docker stop tf-flash-next`.

## Credits

- Engine: [ashhart/TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0).
- Optimizations (`0004`–`0013`): [MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold).
- Weights: `ukisai/Swift-1.5-Qwen3.8-Flash-Next-NVFP4` (Qwen Community License 1.0) and layout donor `Mia-AiLab/Qwen3.8-Flash-Next-NVFP4` (Apache-2.0).
