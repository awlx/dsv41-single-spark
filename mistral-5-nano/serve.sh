#!/usr/bin/env bash
set -euo pipefail
root=${ROOT:-"$HOME/nano-spark"}
binary="$root/src/zig-out/native/bin/tensorfold-native"
for file in "$binary" "$root/fatbin/m5_kernels.fatbin" "$root/sample.so" "$root/weights/params.json"; do
  [[ -s "$file" ]] || { echo "Missing or empty: $file" >&2; exit 1; }
done
draft=(-e TF_NANO_DRAFT_VOCAB=49152)
if [[ ${DRAFT_TAP:-} == 1 ]]; then
  mkdir -p "$root/states"
  draft+=(--name nano-states -e TF_NANO_DRAFT_TAP=1 -v "$root/states:/states")
elif [[ -s "$root/draft-pca.bin" ]]; then
  draft=(-e TF_NANO_DRAFT_PCA=1 -v "$root/draft-pca.bin:/nano/draft-pca.bin:ro")
fi
model=$(mktemp -d)
trap 'rm -f "$model/config.json"; find "$model" -maxdepth 1 -type l -delete; rmdir "$model"' EXIT
for file in "$root"/weights/*; do
  [[ -f "$file" && ${file##*/} != config.json ]] || continue
  ln -s "/weights/${file##*/}" "$model/"
done
printf '%s\n' '{"model_type":"mistral5","vocab_size":262144,"max_position_embeddings":262144,"eos_token_id":2,"vision_config":{}}' > "$model/config.json"
docker run --rm --network host --gpus all --user "$(id -u):$(id -g)" \
  --cap-drop ALL --security-opt no-new-privileges --memory 82g --memory-swap 82g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e TF_NANO_DECODE_STATS=1 -e TF_NANO_INDEX_128=1 \
  -e TF_NANO_MTP_DEPTH=5 -e TF_NANO_PREFILL_8192=1 \
  -e TF_NANO_COST=1 -e TF_NANO_SAMPLE_ONCE=1 -e TF_NANO_OVERLAP=1 \
  -e TF_NANO_SHARED_PREFIX=1 -e TF_NANO_COPY_BACKOFF=1 \
  -e TF_NANO_L2_EXPERTS=1 -e TF_NANO_GDP_TILES=1 -e TF_NANO_ATTN_AHEAD=1 \
  -e TF_NANO_INDEX_Q32=1 -e TF_NANO_FORK=1 \
  -e TF_NANO_TAIL_REUSE=1 -e TF_NANO_DRAFT_TILES=1 -e TF_NANO_VISION_TILES=1 "${draft[@]}" \
  -e TENSORFOLD_CUDA_MEMORY_LIMIT_GB=88 -e TENSORFOLD_NO_UPDATE_CHECK=1 -e HF_HUB_OFFLINE=1 \
  -v "$binary:/tensorfold-native:ro" -v "$root/fatbin:/nano/fatbin:ro" \
  -v "$root/sample.so:/nano/sample.so:ro" \
  -v "$root/weights:/weights:ro" -v "$model:/model:ro" \
  --entrypoint /tensorfold-native "${IMAGE:-nvidia/cuda:13.0.2-runtime-ubuntu24.04}" \
  serve /model --name mistral5-nano --host 127.0.0.1 --port 8000 \
  --parallel 4 --context 262144 --max-tokens 65536 --vision --vision-max-images 32 --vision-image-share ordered \
  --vision-image-tokens 32768 --metrics-open
