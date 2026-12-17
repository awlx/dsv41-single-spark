"""The relaxed MXFP8 prompt tile folds a scale byte e as a bf16 exponent e + 120: e >= 135 overflows.

Reads every non-expert F8_E4M3 weight's U8 scale in a checkpoint and fails if any byte is 135 or more.
usage: check-mx-scales.py CHECKPOINT_DIR
"""
import json
import os
import struct
import sys

import numpy as np

directory = sys.argv[1]
index = json.load(open(os.path.join(directory, "model.safetensors.index.json")))["weight_map"]
by_file: dict[str, list[str]] = {}
for name, file in index.items():
    by_file.setdefault(file, []).append(name)
count, low, high, worst = 0, 255, 0, None
for file, names in by_file.items():
    with open(os.path.realpath(os.path.join(directory, file)), "rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(size))
        for name in names:
            weight = name.removesuffix("_scale")
            if not name.endswith("weight_scale") or "experts" in name or header[name]["dtype"] != "U8":
                continue
            if header.get(weight, {}).get("dtype") != "F8_E4M3":
                continue
            start, end = header[name]["data_offsets"]
            handle.seek(8 + size + start)
            scales = np.frombuffer(handle.read(end - start), dtype=np.uint8)
            count += 1
            low = min(low, int(scales.min()))
            if int(scales.max()) > high:
                high, worst = int(scales.max()), name
print(json.dumps({"tensors": count, "min": low, "max": high, "max_at": worst}))
sys.exit(0 if high < 135 else 1)
