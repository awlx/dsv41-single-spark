# Mistral 5 Nano Preview on one DGX Spark

Run NemoChonk Nano 95B-A7B with the original MXFP4 weights on a 128 GB
GB10. The patch includes CUDA attention, sparse decode, linear MTP,
in-memory prefix reuse and TensorFold metrics. Four request slots share
the available memory. The per-request context limit is 262,144 tokens.

## Build

Use Linux ARM64, Zig 0.17.0, CUDA 13 with `nvcc`, Docker with NVIDIA
Container Toolkit, Git and the Hugging Face CLI. Start in this directory.
Keep build outputs and weights outside the recipe.

```bash
set -eu
recipe=$PWD
export ROOT="$HOME/nano-spark"
mkdir -p "$ROOT/fatbin"
git init "$ROOT/src"
cd "$ROOT/src"
git fetch --depth 1 https://github.com/ashhart/TensorFold.git 8ee0dcfa1c4867d64dad2c03efcf572dc187a76a
git checkout --detach FETCH_HEAD
git apply --index --whitespace=error "$recipe/nano.patch"
zig build native -Dsm=121 -Dnvcc="$(command -v nvcc)" -Doptimize=ReleaseSmall -Dstrip=true -j1
nvcc -O3 -arch=sm_121a --fatbin -include zig/src/families/mistral5/vision.cuh \
  zig/kernels/cuda/m5_kernels.cu -o "$ROOT/fatbin/m5_kernels.fatbin"
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --revision 734979ee6f2e51b194a223139ce58b00f7a6dde2 --local-dir "$ROOT/weights"
cd "$recipe"
bash serve.sh
```

The launcher creates a temporary model directory with a TensorFold configuration.
It does not edit the checkpoint. Use a trusted Linux ARM64 CUDA 13 runtime
image with cuBLASLt. Set `IMAGE` to override the default. The server listens
on loopback only, without authentication. Do not expose it directly.

In another shell, check the model ID and send a short request:

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mistral-5-nano","messages":[{"role":"user","content":"What is 17 times 23?"}],"max_tokens":256}'
```

## Single-Spark measurements

### Production cost5

The card shows the production build with single-pass sampling and cost-aware
MTP. The launcher in this directory uses the linear MTP baseline below.

![Mistral 5 Nano cost5 benchmark on one DGX Spark](card.png)

### Linear MTP baseline

The sparse linear MTP benchmark used greedy decoding and 512 output tokens.
These are reference measurements, not a benchmark of the packaged launcher.

| Workload | Tokens/s |
|---|---:|
| Code decode | 65.45 |
| Prose decode | 49.57 |
| Cold prefill, 131,067 tokens | 2,549 |
| Four concurrent requests, aggregate including first-token latency | 122.22 |

## Sources and terms

This patch modifies [TensorFold](https://github.com/ashhart/TensorFold/tree/8ee0dcfa1c4867d64dad2c03efcf572dc187a76a).
It adapts [David Kinnes's attention code](https://github.com/davidkinnes/NemoChonk-Nano-95B-DGX-Spark/blob/695361dcb3d430436b0ca6a7b2379e34a7bd2f74/patches/0005-tensorfold-dsa-tc.patch).
Keep the Apache-2.0 notices. No model weights are included.
Review the [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/LICENSE.md)
before use.
