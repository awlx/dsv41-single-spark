#!/usr/bin/env bash
# Generate DeepSeek-V4.1-Flash TP=1 (single DGX Spark, sm_121) CUDA runtime assets:
#   - engram-token-map.bin  (tf-dsv41-token-map, CPU only)
#   - rope.bin              (dsv41_rope_tables.py, context plus one prefill chunk)
#   - sigs.json             (triton_fill.py sigs)
#   - needs.json & aot/     (tf-dsv41-assets aot-needs + triton_fill.py compile --arch 121)
#
# Requirements:
#   - Built $ROOT/bin/tf-dsv41-token-map and $ROOT/bin/tf-dsv41-assets
#   - Python 3 with torch + triton (for example inside nvcr.io/nvidia/pytorch or a CUDA 13 venv)
#   - Network access on first run to fetch the pinned build-only reference scripts
set -euo pipefail

ROOT="${ROOT:-$HOME/tf-dsv41}"
MODEL_DIR="${MODEL_DIR:-$ROOT/models/dsv41-1214-mia-2.9bpw}"
ASSETS_DIR="${ASSETS_DIR:-$ROOT/assets-tp1}"
CACHE_DIR="${CACHE_DIR:-$ROOT/asset-tools-cache}"
PYTHON="${PYTHON:-python3}"

CONTEXT="${TF_DSV41_CONTEXT:-262144}"
SLOTS="${TF_DSV41_SLOTS:-4}"
POOL_TOKENS="${TF_DSV41_POOL_TOKENS:-1048576}"

# Pinned build-only reference tools (same pins as MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)
TF_REPO="https://github.com/ashhart/TensorFold.git"
REF_TF_REV="c4646171139ee8a3c38103eaa1699dad226ec12b"
REF_RECIPE_REPO="https://github.com/jayleaton/deepseek-v41-tensorfold-spark.git"
REF_RECIPE_REV="c2ff5c723979b258dd40dbbc8177d19b2911ee45"
REF_PATCHES_REV="391d677b300d9b53e64f4265a261c0b329ea58e0"

REF_DIR="$CACHE_DIR/triton-ref-${REF_TF_REV:0:8}"
TOOLS_DIR="$CACHE_DIR/triton-tools-${REF_RECIPE_REV:0:8}"

mkdir -p "$ASSETS_DIR/aot" "$CACHE_DIR"

# 1. Native Engram token map (CPU only)
if [[ ! -s "$ASSETS_DIR/engram-token-map.bin" ]]; then
  echo "[1/5] Generating engram-token-map.bin..."
  "$ROOT/bin/tf-dsv41-token-map" \
    --tokenizer "$MODEL_DIR/tokenizer.json" \
    --config "$MODEL_DIR/config.json" \
    --output "$ASSETS_DIR/engram-token-map.bin"
fi

# 2. Fetch pinned Python reference tree + Triton AOT & RoPE generator scripts
if [[ ! -f "$REF_DIR/src/tensorfold/families/deepseek_v41/cuda/rope.py" ]]; then
  echo "[2/5] Fetching pinned reference tree ($REF_TF_REV)..."
  rm -rf "$REF_DIR.tmp" && mkdir -p "$REF_DIR.tmp"
  git init -q "$REF_DIR.tmp"
  git -C "$REF_DIR.tmp" remote add origin "$TF_REPO"
  git -C "$REF_DIR.tmp" fetch -q --depth 1 origin "$REF_TF_REV"
  git -C "$REF_DIR.tmp" checkout -q --detach FETCH_HEAD
  mkdir -p "$REF_DIR.tmp/.rec" "$REF_DIR.tmp/.patches"
  git init -q "$REF_DIR.tmp/.rec"
  git -C "$REF_DIR.tmp/.rec" fetch -q --no-tags --depth 1 "$REF_RECIPE_REPO" "$REF_PATCHES_REV"
  git -C "$REF_DIR.tmp/.rec" archive "$REF_PATCHES_REV" patches | tar -x -C "$REF_DIR.tmp/.patches"
  for p in 0001-spark-stack-060.patch 0002-deepseek-v41-family.patch 0003-dsv41-literal-added-tokens.patch; do
    git -C "$REF_DIR.tmp" apply --whitespace=nowarn "$REF_DIR.tmp/.patches/patches/$p"
  done
  rm -rf "$REF_DIR.tmp/.rec" "$REF_DIR.tmp/.patches"
  mv "$REF_DIR.tmp" "$REF_DIR"
fi

if [[ ! -f "$TOOLS_DIR/triton_fill.py" || ! -f "$TOOLS_DIR/dsv41_rope_tables.py" ]]; then
  echo "[2/5] Fetching Triton AOT & RoPE scripts ($REF_RECIPE_REV)..."
  rm -rf "$TOOLS_DIR.tmp" && mkdir -p "$TOOLS_DIR.tmp/.gitrec"
  git init -q "$TOOLS_DIR.tmp/.gitrec"
  git -C "$TOOLS_DIR.tmp/.gitrec" fetch -q --no-tags --depth 1 "$REF_RECIPE_REPO" "$REF_RECIPE_REV"
  git -C "$TOOLS_DIR.tmp/.gitrec" archive "$REF_RECIPE_REV" engine/zig/tools/zig | \
    tar -x --strip-components=4 -C "$TOOLS_DIR.tmp"
  rm -rf "$TOOLS_DIR.tmp/.gitrec"
  mv "$TOOLS_DIR.tmp" "$TOOLS_DIR"
fi

# 3. RoPE tables
case "${ROPE_EXTRA_ROWS:-4096}" in
  2048|4096) ROPE_ROWS=$(( CONTEXT + ${ROPE_EXTRA_ROWS:-4096} )) ;;
  *) echo "ROPE_EXTRA_ROWS must be 2048 or 4096" >&2; exit 1 ;;
esac
WANT_ROPE_BYTES=$(( 16 + 2 * ROPE_ROWS * 64 * 4 ))
if [[ ! -s "$ASSETS_DIR/rope.bin" || "$(stat -c %s "$ASSETS_DIR/rope.bin" 2>/dev/null || echo 0)" != "$WANT_ROPE_BYTES" ]]; then
  echo "[3/5] Generating rope.bin ($ROPE_ROWS rows for CONTEXT=$CONTEXT)..."
  PYTHONPATH="$REF_DIR/src" "$PYTHON" "$TOOLS_DIR/dsv41_rope_tables.py" \
    --config "$MODEL_DIR/config.json" \
    --rows "$ROPE_ROWS" \
    --out "$ASSETS_DIR/rope.bin"
fi

# 4. Triton kernel signatures (sigs.json)
if [[ ! -s "$ASSETS_DIR/sigs.json" ]]; then
  echo "[4/5] Generating sigs.json..."
  "$PYTHON" "$TOOLS_DIR/triton_fill.py" sigs \
    --py "$REF_DIR/src" \
    --out "$ASSETS_DIR/sigs.json"
fi

# 5. Enumerate TP=1 (world=1, rank=0) AOT needs under the exact serving env, then compile sm_121 cubins
echo "[5/5] Enumerating TP=1 AOT needs and compiling sm_121 cubins..."
if [[ -n "${SERVE_SCRIPT:-}" ]]; then
  # Read the settings from the start script. Run aot-needs instead of the server.
  NEEDS_CMD="$(mktemp)"
  trap 'rm -f "$NEEDS_CMD"' EXIT
  printf '#!/bin/sh\nexec "%s" aot-needs "%s" "%s"\n' \
    "${ASSETS_BIN:-$ROOT/bin/tf-dsv41-assets}" "$ASSETS_DIR/sigs.json" "$ASSETS_DIR/needs.json" > "$NEEDS_CMD"
  chmod +x "$NEEDS_CMD"
  DSV41_BIN="$NEEDS_CMD" TF_DSV41_ASSETS="$ASSETS_DIR" TF_DSV41_CONTEXT="$CONTEXT" bash "$SERVE_SCRIPT"
else
TF_EXPERIMENTAL=deepseek \
TF_TP_WORLD=1 \
TF_TP_RANK=0 \
TF_DSV41_ASSETS="$ASSETS_DIR" \
TF_DSV41_CONTEXT="$CONTEXT" \
TF_DSV41_SLOTS="$SLOTS" \
TF_DSV41_POOL_TOKENS="$POOL_TOKENS" \
TF_DSV41_ROWS_CAP="${TF_DSV41_ROWS_CAP:-64}" \
TF_DSV41_INDEX_BUDGET_MIB=64 \
TF_DSV41_SESSIONS=1 \
TF_DSV41_SESSION_SLOTS=1 \
TF_DSV41_SESSION_RAM_MIB=1024 \
TF_DSV41_R1=1 \
TF_DSV41_X3LD_EPI=1 \
TF_DSV41_ROT_FOLD=3 \
TF_DSV41_IDX_IOTA=1 \
TF_DSV41_LIN2=1 \
TF_DSV41_BRANCHES=1 \
TF_DSV41_FORMS_INPLACE=1 \
TF_DSV41_ROUTER_GROUP_ROT=1 \
TF_DSV41_MHC_PFDEC=17 \
TF_DSV41_INDEX_BOUND=1 \
TF_DSV41_SHORT_IDX_SKIP=1 \
TF_DSV41_DRAFTS=1 \
TF_DSV41_SLOT_DRAFTS=1 \
TF_DSV41_SPEC_DRAFT=1 \
TF_DSV41_DRAFT_GRAPHS=1 \
TF_DSV41_DRAFT_BATCH_PROJ=1 \
TF_DSV41_DRAFT_CHAIN=1 \
TF_DSV41_DRAFT_OVERLAP=1 \
TF_DSV41_DRAFT_CAPTURE=1 \
TF_DSV41_JOIN_DRAFTS=1 \
TF_DSV41_TAIL_JOIN=1 \
TF_DSV41_LOOKUP=1 \
TF_DSV41_KV_NORM_STORE=1 \
TF_DSV41_KV_SKIP_CLEAN_SYNC=1 \
TF_DSV41_FLOAT_LINEAR=1 \
TF_DSV41_GREEDY_GPU=1 \
TF_DSV41_OWN_PREFILL=1 \
TF_DSV41_PREFILL=replay \
TF_DSV41_PREFILL_PIECES=1 \
TF_DSV41_PIECE_RUNS=1 \
TF_DSV41_REPLAY_RUNS=1 \
TF_DSV41_PREFETCH_AHEAD=1 \
TF_DSV41_PF_4K=1 \
TF_DSV41_PF_4K_MEMORY_OK=1 \
TF_DSV41_PF_SCRATCH_ALIAS=1 \
TF_DSV41_PF_WS_SHARE=1 \
TF_DSV41_PREFILL_CHUNK=4096 \
TF_DSV41_PREFILL_ROWS=4096 \
TF_DSV41_PF_DENSE=fused \
TF_DSV41_PF_DENSE_FP8=1 \
TF_DSV41_GM_V2=1 \
TF_DSV41_GM_V3=1 \
TF_DSV41_IMAGES=native \
TF_DSV41_BIAS_VL=1 \
TF_DSV41_SAMPLING=1 \
TF_DSV41_GRAMMAR=1 \
TF_DSV41_GRAPHS=0 \
  "${ASSETS_BIN:-$ROOT/bin/tf-dsv41-assets}" aot-needs "$ASSETS_DIR/sigs.json" "$ASSETS_DIR/needs.json"
fi

# A short last prompt segment can use _dtopk when decode uses _dtopk_b. Add the missing variants.
"$PYTHON" - "$ASSETS_DIR/sigs.json" "$ASSETS_DIR/needs.json" <<'PY'
import json, sys
sigs, path = json.load(open(sys.argv[1]))["kernels"], sys.argv[2]
plan = json.load(open(path))
have = [k for k in plan["kernels"] if k["fn"] == "_dtopk"]
for k in [k for k in plan["kernels"] if k["fn"] == "_dtopk_b"]:
    if not any(p["consts"] == k["consts"] and p["runtime"] == k["runtime"] for p in have):
        plan["kernels"].append(dict(k, fn="_dtopk", function=sigs["_dtopk"][0]["function"], launches=0))
json.dump(plan, open(path, "w"), indent=1)
PY

"$PYTHON" "$TOOLS_DIR/triton_fill.py" compile \
  --py "$REF_DIR/src" \
  --needs "$ASSETS_DIR/needs.json" \
  --options "$TOOLS_DIR/dsv41_triton_options.json" \
  --arch 121 \
  --have "$ASSETS_DIR/aot" \
  --out "$ASSETS_DIR/aot"

test -s "$ASSETS_DIR/engram-token-map.bin"
test -s "$ASSETS_DIR/rope.bin"
test -s "$ASSETS_DIR/aot/aot.json"
echo "Assets ready in $ASSETS_DIR"
