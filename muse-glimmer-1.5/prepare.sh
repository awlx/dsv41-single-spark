#!/usr/bin/env bash
set -euo pipefail
recipe=$(cd "$(dirname "$0")" && pwd)
mkdir -- "${1:?Specify a new build directory}"
cd -- "$1"

fetch() {
    git init -q "$1"
    git -C "$1" fetch -q --depth=1 "https://github.com/$2.git" "$3"
    git -C "$1" switch -q --detach "$3"
}

fetch mia MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark 85b03b3de0be1b654b8d3e230f13cfd498602576
fetch jpeg libjpeg-turbo/libjpeg-turbo 9217719d3a58633923b096af4c1d50d304768a64
fetch webp webmproject/libwebp 4fa21912338357f89e4fd51cf2368325b59e9bd9
fetch tf ashhart/TensorFold 40b2bb87bfd8d4fe23fb929cb33f5765e6e7cd4f
cd tf
# The three-way merge needs the original blobs from Mia's base commit.
git fetch -q --depth=1 https://github.com/ashhart/TensorFold.git 7436b454110b83aca95f830a3383b5ad81c149c8
git apply --3way --theirs ../mia/zig/patches-upstream/0001-muse-glimmer-1.5-nvfp4-dflash2-gb10.patch
git apply --index "$recipe/spark.patch"
git diff --cached --check
tree=$(git write-tree)
if [[ $tree != 3975f6960b6861d2e70df20da3ea46e04c91cad7 ]]; then
    echo "Unexpected TensorFold source tree: $tree" >&2
    exit 1
fi
echo "Verified TensorFold source tree: $tree"
