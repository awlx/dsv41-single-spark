# Mistral 5 Nano Preview

Use the original NemoChonk 95B-A7B MXFP4 weights. The server has four
slots. Each request can contain up to 262,144 tokens and 32 images.
The image limit includes the chat history.

| Item | Value |
|---|---|
| Decode | **69.0 tok/s** code, **52.9 tok/s** prose |
| Total for 4 requests | **122.9 tok/s** |
| Cold prefill | **3,728 tok/s** at 8K tokens, 3,525 at 64K, 3,260 at 128K |
| BenchLoop 0.2.3 | **84.0** quality, 82.0 overall |

See [measurements](#measurements) for the test conditions.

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
for patch in nano speed reuse fair fast stream prefill reply chat answer images; do
  git apply --index --whitespace=error "$recipe/$patch.patch"
done
git apply --index "$recipe/../cache-metrics.patch" "$recipe/cache-metrics.patch"
git apply --index --whitespace=error "$recipe/vision-draft.patch"
cp "$recipe/speed-policy.zig" zig/src/families/mistral5/
cp "$recipe/s8.cuh" "$recipe/s8-decode.cuh" zig/kernels/cuda/
zig build native -Dsm=121 -Dnvcc="$(command -v nvcc)" -Doptimize=ReleaseSmall -Dstrip=true -j1
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a --fatbin \
  -DNANO_STREAM_LOADS -include zig/src/families/mistral5/vision.cuh \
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
The CUDA kernel uses 32 query rows per block.

In a second shell, run each test once on an idle server:

```bash
curl -fsS http://127.0.0.1:8000/v1/models
python3 fair-test.py
python3 reuse-test.py
python3 stream-test.py
python3 fast-probe.py
```

### Draft head

Build the draft head once. It needs Python 3 with NumPy and about 12 GB of free
memory while the server is stopped. Without it, the server drafts from a list
of 49,152 tokens.

```bash
DRAFT_TAP=1 bash serve.sh
```

When the server is ready, run these commands in a second shell with the same
`ROOT`:

```bash
python3 draft-states.py
docker stop -t 60 nano-states
python3 draft-pca.py "$ROOT/weights" "$ROOT/draft-pca.bin" --states "$ROOT/states/draft-states.bin"
rm "$ROOT/states/draft-states.bin"
bash serve.sh
```

`draft-states.py` generates 52 texts in about 9 minutes. The states come from these
texts. Do not send private chats to this server while it records.

## Tool streams

Collect argument fragments by call index. Wait for `finish_reason: tool_calls`
and a complete stream. Validate the tool name and JSON before you run the
tool. Discard incomplete calls. An empty text fragment can indicate progress.

The server writes earlier tool calls with the JSON separators of
`mistral_common`. Without `reply.patch`, tool calls in long chats can lose a
quote and fail.

If a request offers no tools, the model can still start a tool call.
With `answer.patch`, the reply ends after its text instead of with an error.
Without text, the server draws the token again. For a real answer, ask for it
in the last message.

The [stream test](stream-test.py) checks that arguments arrive in several
fragments and match the complete response. To run the parser tests without
a GPU, use `zig build test-tekken-stream -j1` in the TensorFold checkout.

## Long chats

`chat.patch` makes long agent chats faster:

- `TF_NANO_TAIL_REUSE`: a prompt continues from the end of an earlier prompt.
  Turns of one chat share saved blocks in a 4 GiB cache.
- `TF_NANO_DRAFT_TILES`: the draft head reads the chat once for all 16 heads.

| One DGX Spark | Without | With |
|---|---:|---:|
| Follow-up turn, 60K chat | 2.22 s | 0.55 s |
| Follow-up turn, 150K chat | 2.14 s | 0.61 s |
| Follow-up turn, six 40K chats in rotation | 11.59 s | 0.33 s |
| Decode, 60K chat | 46.6 tok/s | 58.0 tok/s |
| Decode, 150K chat | 35.6 tok/s | 53.4 tok/s |

Send the chat with thinking enabled. A prompt with thinking off ends with an
empty thought that the next turn does not have. It continues from the last
8,192-token boundary. A continued prompt can round differently from a cold read.

`TF_NANO_INDEX_SHARED` is optional. It gives the same scores but no clear gain.

## Image chats

`images.patch` lets a chat with images continue from the last prompt. The cache
compares images by content. With `--vision-image-share ordered`, a new image
does not resize the older ones.

## Image encoder and draft head

`vision-draft.patch` adds two switches:

- `TF_NANO_VISION_TILES`: image attention on Tensor Cores.
- `TF_NANO_DRAFT_PCA`: the draft head reads a small copy of all 262,144 tokens and
  then scores 2,048 candidates exactly. The target model verifies every draft,
  so the output does not change.

| One DGX Spark | Without | With |
|---|---:|---:|
| New 1680 × 1050 image in a chat | 5 to 9 s | 1.3 to 1.6 s |
| Prompt with 17 images | 78 s | 13 s |
| Accepted drafts | 45.0% | 47.5% |
| Decode, German | 47.0 tok/s | 48.3 tok/s |
| Decode, English | 51.9 tok/s | 53.9 tok/s |
| Decode, code | 69.9 tok/s | 71.8 tok/s |
| Decode, four German requests | 112.1 tok/s | 116.2 tok/s |

All 77 text outputs of the test matched the older kernels. The image attention differs
by 0.17% because of BF16 rounding.

## Kernel switches

[serve.sh](serve.sh) sets these switches. Remove one to use the original
kernel. They do not change the weight precision or the output.

| Switch | Change |
|---|---|
| `TF_NANO_L2_EXPERTS` | 128-row expert tiles with L2 prefetch |
| `TF_NANO_GDP_TILES` | Recurrence in tiles of eight tokens |
| `TF_NANO_ATTN_AHEAD` | Attention loads one tile ahead |
| `TF_NANO_INDEX_Q32` | Index scores for 32 queries per key tile |
| `TF_NANO_FORK` | Shared and routed experts run together in decode |

With all five switches and `NANO_STREAM_LOADS`, cold prefill was 29% faster
and decode 3% faster than without `prefill.patch`. All 45 test outputs were identical.

`TF_NANO_HEAD_TILES` (0.4 GiB) and `TF_NANO_PLANES` (1.0 GiB) are optional.
They keep extra weight copies in memory and gave no clear gain here.

## Measurements

![Decode, cold prefill and concurrent throughput](card.png)

[Card timings](benchmarks/results.json) include first-token latency for
concurrent requests. Single-request decode excludes this latency.
The 128K prompt was measured separately on the same build. These values do not
include the [draft head](#image-encoder-and-draft-head), which makes decode about 3% faster.

The BenchLoop test used an earlier build without `prefill.patch`.

The [sampling probe](benchmarks/sampling.json) measured **84.89 tokens/s**
with two requests and **141.11 tokens/s** with four. Each rate is the median
total throughput of three batches. Each request generated 192 tokens
at temperature 0.7 with `top_k=20`.

## Attribution

The patches modify [TensorFold](https://github.com/ashhart/TensorFold/tree/8ee0dcfa1c4867d64dad2c03efcf572dc187a76a)
and adapt [David Kinnes's attention code](https://github.com/davidkinnes/NemoChonk-Nano-95B-DGX-Spark/blob/695361dcb3d430436b0ca6a7b2379e34a7bd2f74/patches/0005-tensorfold-dsa-tc.patch).
The prefill and decode kernels also adapt work from
[Loke-60000](https://github.com/Loke-60000/Mistral-5-NemoChonk-Nano-Single-DGX-Spark/tree/e7433a02e2f38c9686e205c4ec264c2f08b9723f)
and [gunjoh001](https://github.com/gunjoh001/mistral5-nano-dgx-spark-lossless/tree/e97f9bbcc988147011b337fe4562fc11ade9bd65)
(both Apache-2.0). The idea to run both expert paths together in decode is from
[spark.cu](https://github.com/andginja/spark.cu/tree/b4737c7ad3d8869e161af2c52c21572cb661f121).
The image attention and the idea for the two-stage draft head are from MiaAI-Lab's
[NemoChonk-Engine](https://github.com/MiaAI-Lab/NemoChonk-Engine/tree/d791b4d) (Apache-2.0).
Keep the [license](LICENSE) and [notices](NOTICE).
