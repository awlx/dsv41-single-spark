# Mistral 5 Nano Preview on one DGX Spark

Run NemoChonk Nano 95B-A7B with the original MXFP4 weights on a 128 GB
GB10. The cost5 recipe includes CUDA attention, sparse decode, adaptive MTP,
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
git apply --index --whitespace=error "$recipe/speed.patch"
cp "$recipe/speed-policy.zig" zig/src/families/mistral5/
git apply --index --whitespace=error "$recipe/reuse.patch"
git apply --index --whitespace=error "$recipe/fair.patch"
zig test "$recipe/speed-policy.zig" -j1
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a \
  -x cu -shared -Xcompiler -fPIC "$recipe/df-sample.cuh" -o "$ROOT/sample.so"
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

## Fair prefill and prefix reuse

The launcher uses single-pass sampled verification and adjusts MTP depth from
1 to 5. The GPU sampler handles top-k 1–32. Other top-k values use the CPU
selector. The sampler uses the target model. No separate drafter is required.

Keep the cost5 flags unchanged. The fair build:

- Reuses text only if the checkpoint and the next token precede the first image.
- Runs long prefill slices in round-robin order. Active decoders get a 150 ms
  window between slices. This is not a limit on the stream gap.
- Keeps up to 16 snapshots within 4 GiB.
- Sums active prefill slices for each completed request. This excludes time
  spent waiting between slices.

### Synthetic checks

Start a fresh server with `bash serve.sh`. With no other traffic, run
`python3 fair-test.py` from this directory in another shell. The test uses
the standard library and generates its own images. It checks retention,
prefill counters, image isolation and stream progress.

Three 9,743-token prompts used red, blue and red images. All answers were
correct. Each repeat reused 8,192 text tokens. Prefill fell from 3.56 s to
0.73 s. With two concurrent long prefills, the largest gap across 256 stream
events was 2.92 s. The test requires a gap below 6 s.

In a separate 828-token synthetic probe, time to first token fell from
834 ms to 7.8 ms on repeat. The prefill histogram counted both requests.
All 32 output hashes matched the reuse build. Ten HTTP checks passed.
A 262,136-token request completed with three other slots active.
These probes do not measure application performance.

## Single-Spark measurements without fair.patch

The stock cards below do not measure the fair build. Rates are in tokens
per second. The four-request total includes first-token latency.
The separate sampled probe reports the median of three 256-token requests
at temperature 0.7, top-k 20, with seeds 42, 72 and 102.

| Run | Code | Prose | 8K prefill | 128K prefill | Four requests | Sampled probe |
|---|---:|---:|---:|---:|---:|---:|
| [Cost5 + reuse](card-reuse.png) | 66.23 | 50.81 | 2,871.49 | 2,541.39 | 122.22 | 52.35 |
| [Original](card.png) | 66.23 | 50.61 | 2,870.37 | 2,550.61 | 122.21 | 51.89 |
| [Repeat](card-repeat.png) | 65.47 | 50.90 | 2,861.64 | 2,543.95 | 117.81 | 52.39 |

The original and repeat rows use cost5 without the reuse patch.

![Nano cost5 with prefix reuse](card-reuse.png)

### Synthetic prefix test

Time to first token for sampled text with a tool schema, not a production workload:

| Input | Cost5 | Cost5 + reuse | Tokens reused / prompt |
|---|---:|---:|---:|
| Exact repeat | 3.328 s | 25 ms | 98,070 / 98,070 |
| Append a sentence | 3.345 s | 3.395 s | 90,112 / 98,074 |
| Edit after the first third | 11.460 s | 8.662 s | 8,192 / 32,731 |

The 14 cache cases and 18 separate probe cases matched all 32 reference
output hashes. Ten HTTP checks passed. A 262,136-token request completed
with three other streams active.

To reproduce the 14 cache cases, use two clean builds. For the reference,
omit `reuse.patch` and `fair.patch`. For the comparison, omit only
`fair.patch`. Use the same weights and flags. Start
each server with an empty in-memory cache and no other traffic. The test
checks global counters. Run these commands from the recipe in a second shell:

```bash
evidence=$(mktemp -d)
python3 reuse-test.py reference "$evidence"
# Stop the reference server. Start the build with reuse.patch on the same port.
python3 reuse-test.py candidate "$evidence"
```

<details>
<summary>Cost5 without prefix reuse patch</summary>

![Mistral 5 Nano cost5 benchmark on one DGX Spark](card.png)

![Mistral 5 Nano cost5 repeat](card-repeat.png)

</details>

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
