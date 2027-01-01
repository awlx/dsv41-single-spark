#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the low-rank draft head for TF_NANO_DRAFT_PCA from the output weights.

Usage: draft-pca.py <model directory> <output file> [--states <file>] [--rank 128]

--states: the file from draft-states.py. The head then fits these states instead of
all directions equally. Without it, the head misses one best token in six. The idea is from MiaAI-Lab's NemoChonk-Engine (Apache-2.0).
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np

GROUP = 128


def bf16(raw):
    return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)


def to_bf16(x):
    bits = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")


def output_weights(model):
    index = json.loads((model / "consolidated.safetensors.index.json").read_text())["weight_map"]
    with open(model / index["output.weight"], "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        info = json.loads(f.read(size))["output.weight"]
        start, end = info["data_offsets"]
        assert info["dtype"] == "BF16"
        f.seek(8 + size + start)
        return bf16(f.read(end - start)).reshape(info["shape"])


def build(weights, states=None, rank=256):
    """Return the basis [rank, dim], INT8 codes and scales in token order."""
    # Every token gets the same offset from the mean row, so it does not change the order.
    weights = weights - weights.mean(0, dtype=np.float64).astype(np.float32)
    gram = (weights.T @ weights).astype(np.float64)
    root = inverse = None
    if states is not None:
        cov = (states.T @ states).astype(np.float64) / len(states)
        value, vector = np.linalg.eigh(cov)
        value = np.maximum(value, 0) + 1e-3 * value.mean()
        root = (vector * np.sqrt(value)) @ vector.T
        inverse = (vector / np.sqrt(value)) @ vector.T
        gram = root @ gram @ root
    value, vector = np.linalg.eigh(gram)
    top = vector[:, ::-1][:, :rank]
    print(f"rank {rank} holds {value[::-1][:rank].sum() / value.sum():.1%} of the energy")
    basis = top.T if root is None else top.T @ inverse
    rows = weights @ (top if root is None else root @ top).astype(np.float32)
    # Equal column sizes use the INT8 range better.
    size = np.sqrt((rows ** 2).mean(0))
    rows, basis = rows / size, basis * size[:, None]
    scales = np.abs(rows).max(1) / 127
    return basis.astype(np.float32), np.rint(rows / scales[:, None]).astype(np.int8), scales.astype("<f4")


def save(path, basis, codes, scales):
    vocab = len(codes)
    groups = vocab // GROUP
    # Each group of 128 rows holds every groups-th token.
    order = (np.arange(groups)[:, None] + np.arange(GROUP) * groups).ravel()
    with open(path, "wb") as f:
        f.write(b"NANOPCA1" + struct.pack("<4I", vocab, basis.shape[1], len(basis), GROUP))
        f.write(to_bf16(basis).tobytes())
        f.write(codes[order].tobytes())
        f.write(scales[order].tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--states", type=Path)
    parser.add_argument("--rank", type=int, choices=(128, 256), default=256)
    args = parser.parse_args()
    weights = output_weights(args.model)
    states = None
    if args.states:
        raw = args.states.read_bytes()
        states = bf16(raw[256:]).reshape(-1, weights.shape[1])[:struct.unpack("<I", raw[:4])[0]]
        print(len(states), "draft states")
    save(args.output, *build(weights, states, args.rank))
