# Single-DGX-Spark TensorFold Recipes

Native Zig/CUDA patches, build instructions, and launch scripts for serving four open-weight MoE models on a
single **NVIDIA DGX Spark (GB10, `sm_121`, 128 GB unified memory)** with
[ashhart/TensorFold](https://github.com/ashhart/TensorFold).

For [Mistral 5 Nano Preview](./mistral-5-nano/), use the pinned TensorFold
commit and build instructions in its guide, not the v1.4.5 commands below.

## TensorFold v1.4.5 source ports

Use a separate, clean TensorFold checkout for each model. Run these commands
from the root of this repository. Select one model and apply only its patch set.

```bash
set -eu
model=deepseek-v4.1-flash  # or glm-5.3-flash or qwen3.8-flash-next
tf="$HOME/tensorfold-145-$model"
git clone --depth 1 --branch v1.4.5 https://github.com/ashhart/TensorFold.git "$tf"
test "$(git -C "$tf" rev-parse HEAD)" = c922e1398255155c76f7ea2505e6ff5b188db2cb
case "$model" in
  deepseek-v4.1-flash)
    p="$PWD/$model/patches-v145"
    git -C "$tf" apply --index "$p/dsv41-tp1-nvme.patch"
    cp "$p/expert_slab.zig" "$p/forward_prefill_lm.zig" "$tf/zig/src/families/deepseek_v41/"
    ;;
  glm-5.3-flash)
    git -C "$tf" apply --index "$PWD/$model/patches-v145/"*.patch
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

- [DeepSeek](deepseek-v4.1-flash/): Run the mailbox and server build commands
  in `$tf` with `-Doptimize=ReleaseSafe`. Set `ROOT` as shown in the guide.
  From the recipe directory, run `ROPE_EXTRA_ROWS=4096 ./generate-assets-tp1.sh`.
  A 262,144-token context needs 266,240 RoPE rows.
- [GLM](glm-5.3-flash/): Build in `$tf` with `zig build -Dgpu=spark -Doptimize=fast -Dnvcc=/usr/local/cuda/bin/nvcc`.
  Use a separate prompt cache directory. Leave `TF_KV_SHARE` unset.
  Use the [GLM launcher](glm-5.3-flash/run-glm.sh) for the PDL and FP8 settings.
- [Qwen](qwen3.8-flash-next/): Mount `$tf` instead of `$ROOT/src` at `/src`.
  Use `-Dversion=1.4.5 -j1` and [Dockerfile.v145](qwen3.8-flash-next/Dockerfile.v145).
  Use the same image tag for the build and the server, for example `qwen-flash-next:tf145`.

### Single-Spark measurements on v1.4.5

| Model | Code / prose decode (T=0, tok/s) | Cold prefill | Four streams (total tok/s) |
|---|---:|---:|---:|
| DeepSeek V4.1 Flash 1214 | 25.7 / 17.1 | 1,282 tok/s at 59,041 tokens | 35.6 |
| GLM 5.3 Flash | 45.9 / 30.5 | 1,333 tok/s at 133,247 tokens | 58.5 |

## Model recipes and measurements by base revision

| Directory | Model & Quant | Base TensorFold | Decode (code / prose, T=0) | Cold Prefill | Context & Slots | Quality (BenchLoop) |
|---|---|---|---|---|---|---|
| [`deepseek-v4.1-flash/`](./deepseek-v4.1-flash/) | **DeepSeek-V4.1-Flash-1214** (`Mia-AiLab` EXL3 `2.9 bpw`, 199 GiB + 189 GiB NVMe Engram, TP=1 NVMe slab) | `daf238352321` + 26 patches | **27.5 / 17.8 tok/s** (peak 47.9 / 20.4) | **1,244–1,284 tok/s** @ 64K | 4 × 262K (1M KV pool) | **85.7** quality |
| [`glm-5.3-flash/`](./glm-5.3-flash/) | **GLM-5.3-Flash** (`turboderp` EXL3 `sc_2.60bpw`, 101.5 GiB + DFlash2) | `v1.4.5` (`c922e13982`) + 4 patches | **45.9 / 30.5 tok/s** | **1,333 tok/s** at 133,247 tokens | 4 slots, 524K window (FP8 paged KV + 64 GiB disk cache) | **87.2** quality |
| [`qwen3.8-flash-next/`](./qwen3.8-flash-next/) | **Qwen3.8-Flash-Next Swift 1.5** (NVFP4/MXFP8 Mia layout, 99 GiB + MTP 6, 88 GB cap) | `v1.4.2` (`4781e2836f`) + 1 combined patch | **90.1 / 43.9 tok/s** (4-stream ~269–288) | **~2,380–2,450 tok/s** (100K in 40.8 s) | 4 × 262K (INT8 KV + 64 GiB disk cache) | **83.1–86.0** quality |
| [`mistral-5-nano/`](./mistral-5-nano/) | **Mistral 5 Nano Preview** (95B-A7B, original MXFP4) | `8ee0dcfa1c48` + cost5 + reuse | **66.23 / 50.81 tok/s** | **2,871.49 / 2,541.39 tok/s** at 8K / 128K | 4 slots, 262,144-token window | — |

The [Nano fair build](mistral-5-nano/#fair-prefill-and-prefix-reuse) uses
the same MXFP4 weights and cost5 flags. In a synthetic red/blue/red test,
each repeat reused 8,192 text tokens before the image. All colours were correct.

The Nano row and stock card measure **cost5 + reuse without fair.patch**.
Four requests reached **122.22 tok/s**
in total. A separate seeded sampling probe reached **52.35 tok/s**.
In a [synthetic tool-prompt test](mistral-5-nano/#synthetic-prefix-test),
time to first token fell from 3.328 s to 25 ms for an exact 98,070-token
repeat. Appending text took 3.395 s versus 3.345 s without the patch.

![Mistral 5 Nano cost5 with prefix reuse](mistral-5-nano/card-reuse.png)

## Security and licenses

- Every launch script binds to `127.0.0.1` by default without authentication. Put an authenticated reverse proxy in
  front of the server before exposing it on a network.
- All patches and scripts in this repository are licensed under **Apache-2.0** (matching TensorFold).
- Nano weights use the [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/LICENSE.md).
- Model weights, drafters, and third-party dependencies keep their own licenses. Check each model card before use
  (notably `incoai/GLM-5.3-Flash-DFlash2` at the pinned revision is **CC BY-NC-ND 4.0**, and `Swift 1.5` uses the
  **Qwen Community License 1.0**).
