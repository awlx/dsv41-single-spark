# Muse Glimmer 1.5 30B

Serve text and images on one headless DGX Spark. Use Meta NVFP4 weights,
the DFlash-2 assistant and FP8 KV pages. Each of the two requests can use
131,072 tokens, including the reply.

![Verified memory and image limits on one GB10](card.svg)

## Requirements

- Linux ARM64, GB10 (`sm_121`), 128 GB unified memory, CUDA 13.0 and Zig 0.17.0.
- Git with `git apply --3way --theirs` (tested with 2.56.1), Bash, a C compiler,
  CMake, Make, Python 3 and the Hugging Face CLI (`hf`).
- [spark-attic 0.1.9](https://github.com/bertholomus/spark-attic/blob/47c6d47aab3c59ad832ba3add5f8aafd51ed4d49/INSTALL.md)
  in heap mode. Follow the installation and driver checks. The test used
  driver `580.196.07`. Keep the display off while the loan is active.

Give the server account access to the daemon socket and read access to the
daemon key. Use a dedicated group with `--socket-group`. Do not run the
model as root. Check `/run/spark-attic/status.json`. The state must be
`ready` with 2,044 MiB free. The KV arenas have no fallback to system RAM.

## Build

Start in this directory. Use a new build directory on local storage.
Keep the same shell for all steps. The stripped build used 11.3 GiB at its
peak. Allow 13 GiB of RAM. Do not build while the model runs on the same Spark.

```bash
set -eu
recipe=$PWD
work="$HOME/glimmer-build"
./prepare.sh "$work"
cd "$work"
cmake -S jpeg -B jpeg-build -DENABLE_STATIC=OFF -DENABLE_SHARED=ON -DCMAKE_BUILD_TYPE=Release
cmake --build jpeg-build --target turbojpeg -j2
cmake -S webp -B webp-build -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build webp-build --target webpdecoder -j2
cd tf
git apply --index "$recipe/../cache-metrics.patch" "$recipe/cache-metrics.patch"
zig build test-cuda-dense-host -j1
zig build native -Dnvcc="$(command -v nvcc)" -Dsm=121 -Doptimize=fast -Dstrip=true -j1
cd "$work"
```

[prepare.sh](prepare.sh) pins TensorFold, Mia's patch and chat template,
libjpeg-turbo 3.1.4.1 and libwebp 1.6.0. It checks the complete source tree.
[spark.patch](spark.patch) does these tasks:

- It adapts the drafter and the tests.
- It releases file pages after each weight upload.
- It reserves display memory for both streams before admission.
- It keeps a finished conversation in its KV slot for the next turn.
- It accepts a tool name with a namespace, for example `view.view` for `view`.

[template.patch](template.patch) lets the model select a tool when
`reasoning_effort` is `none`.

## Run

Download the [model](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
and [assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
separately. Read their licenses and usage policies. Before startup, check
`free -h`. Keep at least 25.5 GiB free and 25 GiB available.

```bash
model=Muse-Glimmer-1.5-30B-NVFP4
hf download "meta-models/$model" --revision 10be8b0abc62ea899ac715f7d9ad29517b203604 --local-dir "$model"
hf download "meta-models/$model-assistant" --revision 29586efd3008f8df8f0c6fd573ec283e3cd85e43 --local-dir "$model-assistant"
"$recipe/serve.sh" "$work"
```

Use `http://127.0.0.1:8888/v1` and model ID `muse-glimmer-1.5`.
The server accepts local connections without authentication. Do not expose
this listener to a network. Check `curl -fsS http://127.0.0.1:8888/v1/models`.
Stop with Ctrl+C. Check that the daemon has all 2,044 MiB free again.

## Follow-up turns

A finished text conversation stays in its KV slot. The next turn reads only
its new tokens. This uses no more memory. These limits apply:

- The server keeps two conversations. A new one replaces the oldest.
- The shared prefix must have at least 8,192 tokens. The next turn can change
  the last 4,096 tokens or fewer.
- The server does not keep requests with images in a slot.
- Requests with a different `cache_salt` do not share a slot.

Set the environment variable `TF_MG_KEEP_SLOTS=0` to stop this function.

## Tool calls

Send OpenAI function tools. With `reasoning_effort` set to `none`, the model can
write a short reasoning message before a call. The server does not return it.

## Check the result

Check for 514 pages of 512 rows and two full windows at startup. The model
used 19.88 GiB. The two KV arenas used 2,121,826,304 bytes of the loan.
Keep the prompt cache at 256 MiB.

These results are from a Spark that also served two other models. They are not
a throughput benchmark.

| Check | Result |
|---|---|
| Dense host tests | 60 passed, 1 skipped |
| First token, 60,219-token prompt | 34.5 s for a full read, 0.24 s for a follow-up turn |
| Follow-up reply at temperature 0 | Same text as after a full read |
| Requests that need a tool | 72 of 72 returned calls (`none` and `low`) |
| Four PNG images in one request | Correct order. A fifth image gives HTTP 400. |
| Lowest available memory | 4,684 MiB |

## Licenses

The recipe and patch use [Apache-2.0](LICENSE). Retain the upstream notices
for [TensorFold](NOTICE), its [MIT code](LICENSE-MIT) and [Mia](NOTICE-MIA).
The patch modifies both projects as described above. The notices include
upstream dependencies that this native build does not use.

Separate downloads: Meta weights (Apache-2.0), spark-attic (MIT or Apache-2.0),
[libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo/blob/9217719d3a58633923b096af4c1d50d304768a64/LICENSE.md)
(IJG, BSD and zlib) and [libwebp](https://github.com/webmproject/libwebp/blob/4fa21912338357f89e4fd51cf2368325b59e9bd9/COPYING)
(BSD). No weights or libraries are included.
