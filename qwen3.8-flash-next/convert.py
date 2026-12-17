"""Repack pinned Swift weights into the pinned Mia tensor layout, without GPU access."""
import argparse
import collections
import json
import os
import re
import shutil
import time

import torch

from quant import E2M1_MAX, E4M3_MAX, NAMES, Source, mxfp8, nvfp4

PLE_SHARD = re.compile(r"\.ngram_embedding\.shard_(\d+)\.(weight|weight_scale)$")
MTP_EXPERT = re.compile(r"^(mtp\.layers\.\d+\.mlp\.experts)\.(\d+)\.(gate|up|down)_proj\.(weight|weight_scale|weight_scale_2)$")


def as_bytes(tensor):
    return tensor.contiguous().reshape(-1).view(torch.uint8)


def row_chunks(meta):
    shape = meta["shape"]
    if not shape or shape[0] <= 1:
        yield None
        return
    size = meta["data_offsets"][1] - meta["data_offsets"][0]
    step = max(1, (64 << 20) // max(1, size // shape[0]))
    for first in range(0, shape[0], step):
        yield first, min(shape[0], first + step)


class Patcher:
    def __init__(self, source, output, filename):
        self.source = os.path.join(source, filename)
        self.output = os.path.join(output, filename)
        self.handle = None

    def write(self, offset, data):
        if self.handle is None:
            shutil.copyfile(self.source, self.output)
            self.handle = open(self.output, "r+b")
        self.handle.seek(offset)
        self.handle.write(data.numpy().tobytes())

    def close(self):
        if self.handle is None:
            os.link(self.source, self.output)
            return False
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.handle.close()
        if os.path.getsize(self.output) != os.path.getsize(self.source):
            raise RuntimeError(f"shard size changed: {self.output}")
        return True


class Converter:
    def __init__(self, args):
        self.args = args
        self.layout, self.swift_source = Source(args.mia), Source(args.swift)
        self.pending = {}
        self.used_swift = set()
        self.stats = collections.Counter()
        self.changed = []
        self.ple_amax = torch.tensor(0.0)
        scales = [name for name in self.layout.weight_map if name.endswith(".ngram_embedding.weight_scale_2")]
        if len(scales) != 1:
            raise ValueError(f"expected one global n-gram scale, found {len(scales)}")
        self.ple_scale_name = scales[0]
        self.ple_scale_2 = self.layout.get(scales[0]).float().reshape(())

    def swift(self, name, rows=None):
        self.used_swift.add(name)
        return self.swift_source.get(name, rows)

    def same_format(self, name, meta):
        other = self.swift_source.meta(name)[2]
        return other["dtype"] == meta["dtype"] and other["shape"] == meta["shape"]

    def produce(self, name):
        match = MTP_EXPERT.match(name)
        if match:
            prefix, expert = match.group(1), int(match.group(2))
            fused = self.swift(prefix + ".gate_up_proj", (expert, expert + 1))[0]
            down = self.swift(prefix + ".down_proj", (expert, expert + 1))[0]
            gate, up = fused.chunk(2, dim=0)
            shared_scale = torch.maximum(gate.float().abs().amax(), up.float().abs().amax()) / (E2M1_MAX * E4M3_MAX)
            result = {}
            for part, weight, scale in (("gate", gate, shared_scale), ("up", up, shared_scale), ("down", down, None)):
                packed, blocks, global_scale = nvfp4(weight, scale)
                base = f"{prefix}.{expert}.{part}_proj"
                result.update({base + ".weight": packed, base + ".weight_scale": blocks,
                               base + ".weight_scale_2": global_scale.float()})
            return result, "mtp_experts"
        base = name.rsplit(".", 1)[0]
        weight_name = base + ".weight"
        if weight_name in self.swift_source.weight_map and self.swift_source.meta(weight_name)[2]["dtype"] == "BF16":
            dtype = self.layout.meta(weight_name)[2]["dtype"]
            if dtype == "F8_E4M3":
                weight, scale = mxfp8(self.swift(weight_name))
                return {weight_name: weight, base + ".weight_scale": scale}, "mxfp8"
            if dtype == "U8":
                weight, scale, global_scale = nvfp4(self.swift(weight_name))
                return {weight_name: weight, base + ".weight_scale": scale,
                        base + ".weight_scale_2": global_scale.float()}, "nvfp4"
        raise ValueError(f"no conversion defined for {name}")

    def emit(self, patcher, name, meta, offset, new, category):
        if list(new.shape) != meta["shape"] or NAMES[new.dtype] != meta["dtype"]:
            raise ValueError(f"output shape/dtype mismatch: {name}")
        if torch.equal(as_bytes(self.layout.get(name)), as_bytes(new)):
            self.stats[category + ":same"] += 1
            return
        self.stats[category + ":changed"] += 1
        self.changed.append(name)
        patcher.write(offset + meta["data_offsets"][0], as_bytes(new))

    def direct(self, patcher, name, meta, offset):
        if not self.same_format(name, meta):
            raise ValueError(f"source shape/dtype mismatch: {name}")
        size = meta["data_offsets"][1] - meta["data_offsets"][0]
        row_bytes = size // max(1, meta["shape"][0] if meta["shape"] else 1)
        changed = False
        for rows in row_chunks(meta):
            new, old = as_bytes(self.swift(name, rows)), as_bytes(self.layout.get(name, rows))
            if not torch.equal(new, old):
                changed = True
                patcher.write(offset + meta["data_offsets"][0] + (rows[0] * row_bytes if rows else 0), new)
        self.stats["direct:" + ("changed" if changed else "same")] += 1
        if changed:
            self.changed.append(name)

    def ple_shard(self, patcher, filename, name):
        scale_name = name[:-len(".weight")] + ".weight_scale"
        if self.layout.weight_map[scale_name] != filename:
            raise ValueError(f"n-gram weight and scale in different shards: {name}")
        offset, header = self.layout.header(filename)
        weight_meta, scale_meta = header[name], header[scale_name]
        changed = False
        for first in range(0, weight_meta["shape"][0], 131072):
            last = min(weight_meta["shape"][0], first + 131072)
            weight = self.swift(name, (first, last))
            self.ple_amax = torch.maximum(self.ple_amax, weight.float().abs().amax())
            packed, scale, _ = nvfp4(weight, self.ple_scale_2)
            for new, meta, tensor_name in ((packed, weight_meta, name), (scale, scale_meta, scale_name)):
                new = as_bytes(new)
                if not torch.equal(new, as_bytes(self.layout.get(tensor_name, (first, last)))):
                    changed = True
                    patcher.write(offset + meta["data_offsets"][0] + first * meta["shape"][1], new)
        self.stats["ple:" + ("changed" if changed else "same")] += 2
        if changed:
            self.changed.extend([name, scale_name])

    def run(self):
        output = self.args.out
        partial = output + ".partial"
        if os.path.exists(output) or os.path.exists(partial):
            raise FileExistsError("output or partial output already exists; inspect it before retrying")
        os.makedirs(partial)
        started = time.time()
        files = sorted(set(self.layout.weight_map.values()))
        patched = []
        for index, filename in enumerate(files, 1):
            offset, header = self.layout.header(filename)
            patcher = Patcher(self.args.mia, partial, filename)
            for name in sorted(header, key=lambda item: header[item]["data_offsets"][0]):
                meta = header[name]
                if name == self.ple_scale_name:
                    self.stats["ple_scale_2:kept"] += 1
                elif PLE_SHARD.search(name):
                    if name.endswith(".weight"):
                        self.ple_shard(patcher, filename, name)
                elif name.endswith(".input_scale") and name in self.swift_source.weight_map:
                    if self.args.input_scales == "swift":
                        self.direct(patcher, name, meta, offset)
                    else:
                        self.used_swift.add(name)
                        self.stats["input_scale:kept"] += 1
                elif name in self.swift_source.weight_map and self.same_format(name, meta):
                    self.direct(patcher, name, meta, offset)
                else:
                    if name not in self.pending:
                        produced, category = self.produce(name)
                        self.pending.update({key: (value, category) for key, value in produced.items()})
                    new, category = self.pending.pop(name)
                    self.emit(patcher, name, meta, offset, new, category)
            if patcher.close():
                patched.append(filename)
            print(f"[{index}/{len(files)}] {filename} {time.time() - started:.0f}s", flush=True)
        if self.pending:
            raise ValueError(f"unconsumed converted tensors: {sorted(self.pending)}")
        unused = sorted(set(self.swift_source.weight_map) - self.used_swift)
        if unused:
            raise ValueError(f"unused Swift tensors: {unused}")
        expected = (self.ple_amax / (E2M1_MAX * E4M3_MAX)).float()
        if not torch.equal(expected, self.ple_scale_2):
            raise ValueError("Swift n-gram global scale differs from donor")
        for filename in sorted(os.listdir(self.args.mia)):
            source = os.path.join(self.args.mia, filename)
            target = os.path.join(partial, filename)
            if os.path.isfile(source) and not os.path.exists(target):
                os.link(source, target)
        shutil.copyfile(os.path.join(self.args.swift, "LICENSE"), os.path.join(partial, "LICENSE-SWIFT"))
        with open(os.path.join(partial, "CHANGED_TENSORS.txt"), "w") as handle:
            handle.write("\n".join(self.changed) + "\n")
        report = {
            "swift_revision": "3ff0520224f264a2d0ac4ab56ece8f2f13aadb38",
            "layout_revision": "925d7be6c14c6c9442ef83e8f05b5a3c39304f69",
            "input_scales": self.args.input_scales,
            "stats": dict(self.stats),
            "patched_files": patched,
            "ple_global_scale_verified": True,
        }
        with open(os.path.join(partial, "CONVERSION.json"), "w") as handle:
            json.dump(report, handle, indent=2)
        os.rename(partial, output)
        print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mia", required=True)
    parser.add_argument("--swift", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--input-scales", choices=("mia", "swift"), default="mia")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    Converter(args).run()


if __name__ == "__main__":
    main()
