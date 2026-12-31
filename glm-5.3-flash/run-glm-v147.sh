#!/usr/bin/env bash
# GLM-5.3-Flash on one DGX Spark (GB10): TensorFold v1.4.7, EXL3 sc_2.60bpw, DFlash2.
# Local-native adaptation of the recorded container settings; runtime library setup is separate.
set -euo pipefail
BIN=${BIN:-$HOME/glm53/bin}                    # tensorfold-native and libtfgrammar.so
MODEL_DIR=${MODEL_DIR:-$HOME/glm53/models/target-sc260}
DRAFTER_DIR=${DRAFTER_DIR:-$HOME/glm53/models/dflash2}
CHAT_TEMPLATE=${CHAT_TEMPLATE:-$HOME/glm53/chat_template.jinja}
HOST=${HOST:-127.0.0.1}                        # keep on loopback, or set API_KEY_FILE
PORT=${PORT:-8888}
CONTEXT=${CONTEXT:-524288}
PARALLEL=${PARALLEL:-6}
PROMPT_CACHE_GIB=${PROMPT_CACHE_GIB:-1.5}      # 1.5 GiB in-GPU prompt cache (3 snapshot slots) + 64 GiB NVMe disk tier
VISION=${VISION:-1}                            # 1: image input; set VISION_DIR for BF16 vision sidecar
VISION_DIR=${VISION_DIR:-}                     # optional: path to BF16 vision tower (e.g. $HOME/glm53/models/vision-bf16)
PROMPT_CACHE_DISK=${PROMPT_CACHE_DISK:-$HOME/glm53/prompt-disk}   # empty: no disk tier
API_KEY_FILE=${API_KEY_FILE:-}
TF_GLM_ATTIC=${TF_GLM_ATTIC:-0}

export LD_LIBRARY_PATH="$BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TF_GLM_MTP_LAYER=0                      # DFlash2 only: do not load the MTP layer (saves memory)
export TENSORFOLD_MEMORY_RESERVE_GIB=${TENSORFOLD_MEMORY_RESERVE_GIB:-3.0}
export TF_KV_PAGES=on                          # shared FP8 paged KV pool
export TF_GLM_MULTI_FILL=${TF_GLM_MULTI_FILL:-1}
export TF_GLM_OVERLAP_PIECES=1                 # single-GPU whole-chunk prefill (disables 3-piece multi-rank TP staging)
export TF_GLM_L2PF=1
export TF_GLM_L2PF_SITES=f
export TF_GLM_CHUNK_SOLO=2048
export TF_CUDA_HOST_WFE=1
export TF_GLM_INDEX_SHARE=1
export TF_GLM_PDL=1 TF_EXL3_PDL=1
export TF_GLM_PFDENSE_FP8_TC=0 TF_GLM_MLA_FP8_TC=1 TF_GLM_EXPERTS_FP8_TC=1
export TF_GLM_ABSORB_MMA=1
export TENSORFOLD_REPEAT_SAMPLING=2            # 2nd identical tool call in a row samples
export TENSORFOLD_REPEAT_STOP=5                # 5th identical tool call in a row is refused
export TENSORFOLD_TOOL_SAMPLING_FLOOR=0
export TENSORFOLD_NO_UPDATE_CHECK=1 HF_HUB_OFFLINE=1
[[ -z "$VISION_DIR" ]] || export TF_GLM_VISION_DIR="$VISION_DIR"
if [[ "$TF_GLM_ATTIC" == 1 ]]; then
  ATTIC_SOCKET=${ATTIC_SOCKET:-/run/spark-attic/attic.sock}
  ATTIC_KEY_FILE=${ATTIC_KEY_FILE:-/etc/spark-attic/key}
  test -r "$ATTIC_KEY_FILE" && test -w "$ATTIC_SOCKET" || {
    echo "TF_GLM_ATTIC=1 requires a readable key file and a writable spark-attic socket" >&2
    exit 1
  }
  export TF_GLM_ATTIC=1 TF_CUDA_CARVEOUT_SOURCE=daemon
  export TF_CUDA_CARVEOUT_MIB=${ATTIC_MIB:-2044}
  export TF_CUDA_CARVEOUT_SOCKET="$ATTIC_SOCKET"
  export TF_CUDA_CARVEOUT_KEY_FILE="$ATTIC_KEY_FILE"
fi

args=(serve "$MODEL_DIR" --backend cuda --tp 1 --rank 0 --name glm-5.3-flash --host "$HOST" --port "$PORT"
      --context "$CONTEXT" --parallel "$PARALLEL" --max-tokens 32768
      --reasoning-effort high --thinking-budget 16384 --loop-guard
      --drafter "$DRAFTER_DIR" --kv-cache fp8 --prompt-cache-gib "$PROMPT_CACHE_GIB"
      --chat-template "$CHAT_TEMPLATE" --metrics-open)
[[ -z "$API_KEY_FILE" ]] || args+=(--api-key-file "$API_KEY_FILE")
# data-URL images only (no --vision-urls: the server fetches nothing); no video library, so no video rows set aside
[[ "$VISION" != 1 ]] || args+=(--vision --vision-video-tokens 64)
# conversation states on NVMe disk: a restart or eviction resumes from disk (64 GiB cap, 50 GiB kept free)
[[ -z "$PROMPT_CACHE_DISK" ]] || args+=(--prompt-cache-disk "$PROMPT_CACHE_DISK" --learn-gib 64 --learn-min-free-gib 50 --learn-daily-gib 64)
exec "$BIN/tensorfold-native" "${args[@]}"
