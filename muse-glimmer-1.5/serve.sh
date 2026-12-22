#!/usr/bin/env bash
set -euo pipefail
cd -- "${1:?Specify the build directory}"
model="$PWD/Muse-Glimmer-1.5-30B-NVFP4"
export TF_CUDA_CARVEOUT=1 TF_CUDA_CARVEOUT_SOURCE=daemon TF_CUDA_CARVEOUT_MIB=2044
export TF_CUDA_CARVEOUT_SOCKET=/run/spark-attic/attic.sock
export TF_CUDA_CARVEOUT_KEY_FILE=/etc/spark-attic/key
export TF_MEMPOOL_WARM_MIB=0 TF_MG_KV_FP8=1 TF_MG_BUCKET_SNAP=1 TF_QMMF_PDL=1
export TF_MG_DF2_NODES=63 TF_MG_DF2_CHILDREN=6 TF_MG_DF2_TAU=1.6 TF_MG_DF2_GPU_SELECT=1
# KV uses display memory and the prompt cache is fixed: this reserve only gates startup.
export TENSORFOLD_MEMORY_RESERVE_GIB=4 TENSORFOLD_CUDA_MEMORY_LIMIT_GB=22
export TENSORFOLD_LIBTURBOJPEG="$PWD/jpeg-build/libturbojpeg.so.0"
export TENSORFOLD_LIBWEBP="$PWD/webp-build/libwebpdecoder.so.3"

if [[ ! -S $TF_CUDA_CARVEOUT_SOCKET || ! -w $TF_CUDA_CARVEOUT_SOCKET ||
      ! -r $TF_CUDA_CARVEOUT_KEY_FILE ]]; then
    echo "Check spark-attic and the service account permissions." >&2
    exit 1
fi
for file in "$TENSORFOLD_LIBTURBOJPEG" "$TENSORFOLD_LIBWEBP" \
    "$model/model.safetensors.index.json" "$model-assistant/model.safetensors.index.json" \
    mia/scripts/chat_template.jinja; do
    if [[ ! -r $file ]]; then
        echo "Cannot read $file" >&2
        exit 1
    fi
done
# Files read before startup stay in the page cache. Release only the files of this recipe.
find "$model" "$model-assistant" tf/.zig-cache tf/zig-out -type f -size +1M -print0 2>/dev/null |
    while IFS= read -r -d '' file; do dd if="$file" iflag=nocache count=0 status=none || true; done || true
awk '/^MemAvailable:/ {available = $2} /^MemFree:/ {free = $2}
     END {exit !(available >= 25 * 1048576 && free >= 25.5 * 1048576)}' /proc/meminfo || {
    echo "Need 25 GiB available and 25.5 GiB free." >&2
    exit 1
}
exec tf/zig-out/native/bin/tensorfold-native serve "$model" \
    --drafter "$model-assistant" --chat-template mia/scripts/chat_template.jinja \
    --host 127.0.0.1 --port 8888 --name muse-glimmer-1.5 \
    --vision --vision-max-images 4 --vision-image-tokens 16384 \
    --context 131072 --parallel 2 --max-tokens 8192 --prompt-cache-gib 0.25 --no-update-check
