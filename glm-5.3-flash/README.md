# GLM-5.3-Flash on one DGX Spark with TensorFold

This guide sets up GLM-5.3-Flash (321B MoE, about 17B active) on **one** NVIDIA DGX Spark (GB10, 128 GB unified
memory).

## 1. What you get

| Item | Value |
|---|---|
| Decode | **47.3 tok/s** code, **31.3 tok/s** prose |
| Total for 1 / 2 / 4 / 6 requests | 29.6 / 45.2 / 61.2 / **72.4 tok/s** |
| Cold prefill | **1,392 tok/s** at 29,885 tokens, 1,327 tok/s at 133,452 tokens |
| BenchLoop 0.2.3 | **87.2** quality, 81.6 overall |
| Context | 524,288 tokens per request. Six streams share one FP8 KV pool of 733,184 tokens |
| Model | `turboderp/GLM-5.3-Flash-exl3`, branch `sc_2.60bpw` (EXL3 `mul1`, 101.5 GiB) |
| Drafter | `incoai/GLM-5.3-Flash-DFlash2` (pinned revision: CC BY-NC-ND 4.0; see licenses below) |
| Engine | TensorFold `v1.4.7` (`beb7f1f4e40e79d7f48c9b83ca36cf10a0d9a082`) with `patches-v147/` |
| API | OpenAI-compatible: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/metrics` |

![GLM single-Spark benchmark](card.png)

[Raw timings](results-v147.json). Decode is one run of 512 tokens at temperature 0 with thinking off.
The speed test used six streams and the [display-memory loan](#display-memory).
The BenchLoop and 133K-token tests used four streams without the loan.

## 2. Requirements

- One DGX Spark (GB10, `sm_121`), CUDA 13 driver, about 110 GiB free disk for the model plus up to 64 GiB for the NVMe prompt cache.
- Dedicated GPU memory: the image-enabled model uses 104.92 GiB, plus the shared FP8 KV pages, 1.5 GiB in-GPU prompt cache, and 3.0 GiB OS reserve.
- Build tools: Zig **0.17.0** (aarch64 Linux), CUDA toolkit with `nvcc` (13.x), `git`, `python3`.
- Runtime libraries: CUDA 13 user space and NCCL 2 (`libnccl.so.2`, CUDA 13 build) in `LD_LIBRARY_PATH`.
- Optional, for structured output and `tool_choice: "required"`: xgrammar **v0.2.8** source.

## 3. Files

| File | Purpose |
|---|---|
| `patches-v147/` | Patch series for v1.4.7: EXL3 and KDA, CUDA, agent guards, latent PDL waits, display-memory KV |
| `run-glm-v147.sh` | Start script for v1.4.7 |
| `chat-template-thinking-off.diff` | Patch for the checkpoint's `chat_template.jinja`: thinking-off handling and image tokens |
| `glm53.service` | systemd user unit |
| `check-glm.py` | Smoke test: prose log-probabilities, chat, math, tool call, code |
| `vision-check.py` | Synthetic PNG data-URL OCR, shape, and counting checks (requires Pillow) |
| `patches-v145/`, `run-glm.sh`, `results.json` | The same recipe for [TensorFold v1.4.5](#tensorfold-v145) |

## 4. Build

```bash
set -eu
mkdir -p ~/glm53/bin && cd ~/glm53
git clone https://github.com/awlx/dsv41-single-spark.git recipe
git clone --depth 1 --branch v1.4.7 https://github.com/ashhart/TensorFold.git src && cd src
git rev-parse HEAD   # must print beb7f1f4e40e79d7f48c9b83ca36cf10a0d9a082
for p in ~/glm53/recipe/glm-5.3-flash/patches-v147/00*.patch ~/glm53/recipe/cache-metrics.patch; do
  git apply --check "$p"
  git apply "$p"
done
umask 022
export ZIG_GLOBAL_CACHE_DIR=~/glm53/zig-cache
zig build -Dgpu=spark -Doptimize=fast -Dnvcc=/usr/local/cuda/bin/nvcc -j12
install -m 755 zig-out/native/bin/tensorfold-native ~/glm53/bin/
install -m 755 ~/glm53/recipe/glm-5.3-flash/run-glm-v147.sh ~/glm53/run-glm.sh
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
~/glm53/run-glm.sh                       # foreground; or install glm53.service
```

In a second shell:

```bash
python3 ~/glm53/recipe/glm-5.3-flash/check-glm.py http://127.0.0.1:8888
python3 -m pip install Pillow
python3 ~/glm53/recipe/glm-5.3-flash/vision-check.py http://127.0.0.1:8888
```

Use `HOST=127.0.0.1` for local access. For LAN access, set `API_KEY_FILE` to a protected key file outside this repository. Non-loopback listeners require authentication.

### Display memory

On a headless Spark, `TF_GLM_ATTIC=1` puts the first 2,044 MiB of the KV pool into display memory.

1. Install [spark-attic](https://github.com/bertholomus/spark-attic) 0.1.9 with its installation guide.
2. Let the GLM process write to the daemon socket and read its key.
3. Make sure that the daemon reports `ready`.
4. Start the server:

```bash
TF_GLM_ATTIC=1 ~/glm53/run-glm.sh
```

Set `ATTIC_SOCKET`, `ATTIC_KEY_FILE` or `ATTIC_MIB` if your installation does not use the defaults.
If the loan fails, GLM does not start. It does not use system memory instead.

## 8. Key settings

The launcher enables `TF_GLM_PDL=1` and `TF_EXL3_PDL=1`. It enables FP8 Tensor Cores
for MLA and experts (`TF_GLM_MLA_FP8_TC=1`, `TF_GLM_EXPERTS_FP8_TC=1`) and disables
them for dense prefill (`TF_GLM_PFDENSE_FP8_TC=0`). Leave `TF_KV_SHARE` unset.

| Setting | Value | Purpose |
|---|---|---|
| `--context 524288 --parallel 6` | | Up to 6 concurrent streams sharing the paged KV pool. Set `PARALLEL` to change |
| `TF_GLM_MULTI_FILL=1` | | Reads several short prompts in one pass. Set `0` to disable |
| `TF_GLM_ATTIC=1` | off by default | KV pages in display memory. See [Display memory](#display-memory) |
| `--kv-cache fp8`, `TF_KV_PAGES=on` | | Shared 512-row FP8 KV pages (`3.40 MiB` each, `0 B` padding, shared capacity) |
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

## TensorFold v1.4.5

`patches-v145/` has the same recipe for v1.4.5 (`c922e1398255155c76f7ea2505e6ff5b188db2cb`), without multi-fill and
display memory. Use the build steps above with `--branch v1.4.5`, `patches-v145/` and `run-glm.sh`. It runs four streams.
It measured 45.9 tok/s for code, 30.5 tok/s for prose and 58.5 tok/s in total for four requests ([raw timings](results.json)).
