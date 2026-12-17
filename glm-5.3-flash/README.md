# GLM-5.3-Flash on one DGX Spark with TensorFold

This guide sets up GLM-5.3-Flash (321B MoE, about 17B active) on **one** NVIDIA DGX Spark (GB10, 128 GB unified
memory). It uses the native Zig/CUDA server of [ashhart/TensorFold](https://github.com/ashhart/TensorFold) `v1.4.1`
with 35 modular patches. An operator or a coding agent can follow these steps directly.

The recorded deployment runs inside a CUDA 13.3 / NCCL 2.30 container. The portable `run-glm.sh` script reproduces the
exact engine flags for a host-native installation.

## 1. What you get

| Item | Value |
|---|---|
| Model | `turboderp/GLM-5.3-Flash-exl3`, branch `sc_2.60bpw` (EXL3 `mul1`, 101.5 GiB) |
| Drafter | `incoai/GLM-5.3-Flash-DFlash2` (pinned revision: CC BY-NC-ND 4.0; see licenses below) |
| Engine | TensorFold `v1.4.1` (`2ff9f5c33d`) + 35 modular patches (`0001`–`0035`) |
| API | OpenAI-compatible: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/metrics` |
| Streams & KV | 4 concurrent slots, up to 524,288 tokens each; shared FP8 paged KV pool (`TF_KV_PAGES=on`, 1,116 × 512-row pages = 3.70 GiB / 571K concurrent tokens, 0 B padding) + 64 GiB NVMe disk tier |
| Decode, one request | 47.6 tok/s code, 31.3 tok/s prose (T=0, exact card prompts) (512 tokens, thinking off, DFlash2 drafts) |
| Decode, 1 / 2 / 4 requests | 29.6 / 43.6 / 62.1 tok/s aggregate (512-tok essays) |
| Cold prefill | 1,395–1,469 tok/s flat from 2K to 128K (128K TTFT: 80.9 s; 1,575–1,637 tok/s e2e on 14K–69K needles) |
| Quality | BenchLoop 87.0 quality / 81.3 overall (coding 93.8, dataextract 90.2); 9/9 needle retrieval PASS (300 to 69K tokens); `vision-check.py` 3/3 PASS |
| Agent features | Streaming GLM tool deltas (`#5470`), cancelled-prefill retention (`#4420`), NVMe disk-tier conversation resume |

![GLM-5.3-Flash benchmark card](card.svg) Single-device measurements on NVIDIA driver 580.196.07.

## 2. Requirements

- One DGX Spark (GB10, `sm_121`), CUDA 13 driver, about 110 GiB free disk for the model plus up to 64 GiB for the NVMe prompt cache.
- Dedicated GPU memory: the image-enabled model uses 104.92 GiB, plus 3.70 GiB shared FP8 KV pages, 1.5 GiB in-GPU prompt cache, and 3.0 GiB OS reserve.
- Build tools: Zig **0.17.0** (aarch64 Linux), CUDA toolkit with `nvcc` (13.x), `git`, `python3`.
- Runtime libraries: CUDA 13 user space and NCCL 2 (`libnccl.so.2`, CUDA 13 build) in `LD_LIBRARY_PATH`.
- Optional, for structured output and `tool_choice: "required"`: xgrammar **v0.2.8** source.

## 3. Files

| File | Purpose |
|---|---|
| `0001`–`0010` | Native EXL3 `mul1` support on single-rank GLM (`TF_GLM_MTP_LAYER=0`, `TF_GLM_VISION_DIR`, F16→BF16 rounding, `exl3_split` sizing), MiaAI-Lab KDA WY prefill, DFlash2 vectorized attention & register top-16, and EXL3 `mul1` prompt kernels |
| `0011`–`0018` | `TF_GLM_ABSORB_MMA=1`, strided `exl3_linear` output, whole-chunk `Pfdense`, specialized `mul1` grouped `k4`/`k5` decode, `k5_mul1_nsx` interleaved prompt, atomic Q16 routed down-projection, vectorized FP8 `chunks_wide` and `chunks_64_fp8`, vectorized `absorb_q`/`expand_v`, EXL3 PDL |
| `0021`–`0035` | Mia 1210 TP=1 stack: `wc10`, `4×2` FWHT `pfdense`, hoisted `K2=5` + `L2::256B`, double-buffered KDA WY, 256-col L2-tiled atomic down, `cp.async` DFlash2, FP8 Tensor Core `QMMA.16832` MLA / routed `gu` / `Pfdense` (`TF_GLM_*_FP8_TC`), batched FP8 paged MLA decode + batched indexer, lazy-commit KDA multi-round deferred journal, calibrated `TP=1` `mul1` cost tables |
| `0019`–`0020` | FP8 paged KV pool (`TF_KV_PAGES=on`), paged `kv8` snapshot layout, `TP=1` / `all_exl3` scratch trims, and `chunks_64_fp8_paged_direct` for all prefill rows `>= 64` |
| `card.svg` | Full benchmark card (decode, cold prefill 3K–194K, concurrent 1/2/4, quality) |
| `chat-template-thinking-off.diff` | Patch for the checkpoint's `chat_template.jinja`: thinking-off handling and image tokens |
| `run-glm.sh` | Start script with the measured `4 × 524K` FP8 paged KV settings |
| `glm53.service` | systemd user unit |
| `check-glm.py` | Smoke test: prose log-probabilities, chat, math, tool call, code |
| `vision-check.py` | Synthetic PNG data-URL OCR, shape, and counting checks (requires Pillow) |

## 4. Build

Apply all 35 patches in order to TensorFold **`v1.4.1`**, commit **`2ff9f5c33d`**:

```bash
mkdir -p ~/glm53/bin && cd ~/glm53
git clone https://github.com/awlx/dsv41-single-spark.git recipe
git clone https://github.com/ashhart/TensorFold.git src && cd src
git checkout --detach 2ff9f5c33d
for p in ~/glm53/recipe/glm-5.3-flash/patches/00*.patch; do git apply --check "$p" && git apply "$p" || exit 1; done
umask 022
export ZIG_GLOBAL_CACHE_DIR=~/glm53/zig-cache
zig build -Dgpu=spark -Doptimize=fast -Dnvcc=/usr/local/cuda/bin/nvcc -j12
cp zig-out/native/bin/tensorfold-native ~/glm53/bin/
```

Optional grammar library (structured output, required tool calls):

```bash
git clone --branch v0.2.8 --recurse-submodules https://github.com/mlc-ai/xgrammar ~/glm53/xgrammar
zig build grammar -Dxgrammar=$HOME/glm53/xgrammar
find zig-out -name 'libtfgrammar.so' -exec cp {} ~/glm53/bin/ \;
```

## 5. Download the model

Pin the revisions:

```bash
python3 -m pip install 'huggingface_hub==1.30.0'
python3 - <<'PY'
from huggingface_hub import snapshot_download
import os
m = os.path.expanduser("~/glm53/models")
snapshot_download("turboderp/GLM-5.3-Flash-exl3", revision="24781209f2862a939cc21e01d256c943bd1a58a3",
                  local_dir=f"{m}/target-sc260", max_workers=8)          # branch sc_2.60bpw, 101.5 GiB
snapshot_download("incoai/GLM-5.3-Flash-DFlash2", revision="bf582e4eacc1810f76656d1811693ff6c6737d2a",
                  local_dir=f"{m}/dflash2")                              # CC BY-NC-ND 4.0 at this revision
PY
```

## 6. Chat template

The checkpoint's template writes `Reasoning Effort: Max` even when thinking is off, which causes the 2.6-bit model to
loop. The diff removes that line when thinking is off, closes the think block immediately, and emits Z.ai's image
tokens (`<|begin_of_image|><|image|><|end_of_image|>`):

```bash
cp ~/glm53/models/target-sc260/chat_template.jinja ~/glm53/chat_template.jinja
cd ~/glm53 && patch -p1 < ~/glm53/recipe/glm-5.3-flash/chat-template-thinking-off.diff
```

## 7. Run

```bash
cp ~/glm53/recipe/glm-5.3-flash/run-glm.sh ~/glm53/ && chmod +x ~/glm53/run-glm.sh
~/glm53/run-glm.sh                       # foreground; or install glm53.service
```

Startup takes about 73 seconds and reports `model 104.92 GiB; 4 streams at once ... 1116 pages of 512 rows (3.70 GiB)
as they need them (enough for 1 at a 524288-token window) ... 3.0 GiB reserve ... a 1.5 GiB prompt cache`. Then verify:

```bash
python3 ~/glm53/recipe/glm-5.3-flash/check-glm.py http://127.0.0.1:8888
python3 -m pip install Pillow
python3 ~/glm53/recipe/glm-5.3-flash/vision-check.py http://127.0.0.1:8888
```

**Security:** the server has no API key by default. Keep `HOST=127.0.0.1`, or set `API_KEY_FILE` and network controls.

## 8. Key settings

| Setting | Value | Purpose |
|---|---|---|
| `--context 524288 --parallel 4` | | Up to 4 concurrent streams sharing the paged KV pool |
| `--kv-cache fp8`, `TF_KV_PAGES=on` | | Shared 512-row FP8 KV pages (`3.40 MiB` each, `0 B` padding, 571K concurrent tokens) |
| `TF_GLM_OVERLAP_PIECES=1` | | Disables 3-piece multi-rank TP staging on `--tp 1` for full single-GPU prefill speed |
| `TF_GLM_L2PF=1`, `TF_GLM_L2PF_SITES=f` | | L2 weight prefetch on decode gather sites |
| `TF_GLM_ABSORB_MMA=1`, `TF_GLM_INDEX_SHARE=1`, `TF_CUDA_HOST_WFE=1` | | Tensor-core absorb/expand, shared DSA indexer tables, low-overhead host waits |
| `--drafter` DFlash2, `TF_GLM_MTP_LAYER=0` | | Uses DFlash2 only and skips loading the unused MTP layer |
| `TENSORFOLD_MEMORY_RESERVE_GIB=3.0` | | Leaves 3.0 GiB free for the OS on unified GB10 memory |
| `--prompt-cache-gib 1.5 --prompt-cache-disk ...` | | Reserves 1.5 GiB (3 snapshot slots) for in-RAM prefix hits and activates the 64 GiB NVMe disk tier |
| `--loop-guard`, `TENSORFOLD_REPEAT_SAMPLING=2`, `TENSORFOLD_REPEAT_STOP=5` | | Stops reasoning loops and consecutive identical tool-call loops |

Do **not** set `TF_GLM_DENSE_BITS=8` or `TF_GLM_HEAD_BITS=8` on `sc_2.60bpw`: all dense/MLP layers are already EXL3,
so those flags quantize the small unquantized KDA/router matrices, free only 0.11 GiB, and degrade quality.

## 9. Agent clients

- Send tools in the `tools` field. Streaming GLM tool deltas (`#5470`) and cancelled-prefill retention (`#4420`) are active.
- Set the client's stream idle timeout to at least 180 s for cold 128K–194K prompts.
- Images: send `image_url` parts with data URLs (`data:image/png;base64,...`). PNG works directly; JPEG and WebP require `libturbojpeg.so.0` (3.1.4.1) and `libwebpdecoder.so.3` (1.6.0) in `~/glm53/bin`. Video is refused.

## 10. Troubleshooting

| Symptom | Cause and action |
|---|---|
| Start fails with `NoSnapshotRoom` or "fits no stream" | Other GPU work is running, or `--prompt-cache-gib` is too large for the free pool. Keep `--prompt-cache-gib 1.5` with `TENSORFOLD_MEMORY_RESERVE_GIB=3.0` (never `0`, which disables prefix caching and disk tier) |
| HTTP 400 "Tool-call loop" | Same tool call 5 times in a row. The client must change its approach |
| Empty or broken replies with thinking off | `chat-template-thinking-off.diff` was not applied |
| `libnccl.so.2` not found | Install NCCL 2 for CUDA 13 and add it to `LD_LIBRARY_PATH` |

## 11. Credits and licenses

- Engine: [ashhart/TensorFold](https://github.com/ashhart/TensorFold), Apache-2.0. The patches are derived work under the same license.
- Ported single-Spark kernels and optimizations from [MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104](https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104), Apache-2.0.
- Quantization: turboderp (ExLlamaV3, EXL3). Model: Z.ai GLM-5.3-Flash. Drafter: incoai DFlash2 (pinned revision: **CC BY-NC-ND 4.0**; verify license terms before use).
