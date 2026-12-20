# Mistral 5 Nano Preview

Use the original NemoChonk 95B-A7B MXFP4 weights. The server has four
slots. Each request can contain up to 262,144 tokens and 16 images.
The image limit includes the chat history.

## Build

Use the [Spark hardware](../README.md), Linux ARM64, Zig 0.17.0, CUDA 13,
Git, Python 3, the Hugging Face CLI and Docker with NVIDIA Container Toolkit.
Start in this directory. Use an empty build directory.

```bash
set -eu
recipe=$PWD
export ROOT="$HOME/nano-spark"
mkdir -p "$ROOT/fatbin"
git init "$ROOT/src"
cd "$ROOT/src"
git fetch --depth 1 https://github.com/ashhart/TensorFold.git 8ee0dcfa1c4867d64dad2c03efcf572dc187a76a
git checkout --detach FETCH_HEAD
for patch in nano speed reuse fair fast stream; do
  git apply --index --whitespace=error "$recipe/$patch.patch"
done
cp "$recipe/speed-policy.zig" zig/src/families/mistral5/
zig build native -Dsm=121 -Dnvcc="$(command -v nvcc)" -Doptimize=ReleaseSmall -Dstrip=true -j1
nvcc -O3 -arch=sm_121a --fatbin -include zig/src/families/mistral5/vision.cuh \
  zig/kernels/cuda/m5_kernels.cu -o "$ROOT/fatbin/m5_kernels.fatbin"
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a \
  -x cu -shared -Xcompiler -fPIC "$recipe/df-sample.cuh" -o "$ROOT/sample.so"
cd "$recipe"
```

## Run

Check the [weight license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/LICENSE.md).
Run these commands in the same shell:

```bash
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --revision 734979ee6f2e51b194a223139ce58b00f7a6dde2 --local-dir "$ROOT/weights"
bash serve.sh
```

Use `mistral5-nano` in requests. Keep `TF_NANO_INDEX_64X64` unset.
The CUDA kernel uses 16 query rows per block.

In a second shell, run each test once on an idle server:

```bash
curl -fsS http://127.0.0.1:8000/v1/models
python3 fair-test.py
python3 reuse-test.py
python3 stream-test.py
python3 fast-probe.py
```

## Tool streams

Collect argument fragments by call index. Wait for `finish_reason: tool_calls`
and a complete stream. Validate the tool name and JSON before you run the
tool. Discard incomplete calls. An empty text fragment can indicate progress.

The [stream test](stream-test.py) checks that arguments arrive in several
fragments and match the complete response. To run the parser tests without
a GPU, use `zig build test-tekken-stream -j1` in the TensorFold checkout.

## Measurements

![Decode, cold prefill and concurrent throughput](card-fast.png)

[Card timings](benchmarks/results.json) include first-token latency for
concurrent requests. Single-request decode excludes this latency.

The [sampling probe](benchmarks/sampling.json) measured **79.09 tokens/s**
with two requests and **132.11 tokens/s** with four. Each rate is the median
total throughput of three batches. Each request generated 192 tokens
at temperature 0.7 with `top_k=20`.

## Attribution

The patches modify [TensorFold](https://github.com/ashhart/TensorFold/tree/8ee0dcfa1c4867d64dad2c03efcf572dc187a76a)
and adapt [David Kinnes's attention code](https://github.com/davidkinnes/NemoChonk-Nano-95B-DGX-Spark/blob/695361dcb3d430436b0ca6a7b2379e34a7bd2f74/patches/0005-tensorfold-dsa-tc.patch).
Keep the [license](LICENSE) and [notices](NOTICE).
