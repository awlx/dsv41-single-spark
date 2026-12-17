"""Materialize a floating-point vision tower from the converted checkpoint."""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    weight_map = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    names = sorted(name for name in weight_map if name.startswith("model.visual."))
    if not names:
        raise ValueError("checkpoint contains no visual tower")
    raw = {}
    for shard in sorted({weight_map[name] for name in names}):
        with safe_open(str(args.checkpoint / shard), framework="pt", device="cpu") as handle:
            for name in names:
                if weight_map[name] == shard:
                    raw[name] = handle.get_tensor(name)
    result = {}
    for name, tensor in raw.items():
        if name.endswith((".weight_scale", ".weight_scale_2", ".input_scale")):
            continue
        if name.endswith(".weight") and name + "_scale" in raw:
            scale = raw[name + "_scale"]
            if tensor.dtype == torch.float8_e4m3fn and scale.dtype == torch.uint8:
                factor = torch.exp2(scale.float() - 127).repeat_interleave(32, dim=1)
                result[name] = (tensor.float() * factor).to(torch.bfloat16)
                continue
            if tensor.dtype == torch.uint8 and scale.dtype == torch.float8_e4m3fn and name + "_scale_2" in raw:
                codes = torch.stack((tensor & 15, tensor >> 4), dim=-1).flatten(-2).long()
                factor = scale.float().repeat_interleave(16, dim=1) * raw[name + "_scale_2"].float()
                result[name] = (E2M1[codes] * factor).to(torch.bfloat16)
                continue
            raise ValueError(f"unknown quantized vision layout: {name}")
        result[name] = tensor.contiguous()
    invalid = [name for name, tensor in result.items()
               if tensor.dtype not in (torch.bfloat16, torch.float16, torch.float32)]
    if invalid:
        raise ValueError(f"non-float vision tensors: {invalid}")
    save_file(result, str(args.output), metadata={"format": "pt"})
    print(json.dumps({"tensors": len(result), "bytes": sum(t.numel() * t.element_size() for t in result.values())}))


if __name__ == "__main__":
    main()
