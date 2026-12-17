"""Tensor readers and MXFP8/NVFP4 quantizers for the pinned checkpoint conversion."""
import json
import struct
from pathlib import Path

import torch

DTYPES = {
    "BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32,
    "F8_E4M3": torch.float8_e4m3fn, "U8": torch.uint8, "I64": torch.int64,
    "I32": torch.int32,
}
NAMES = {value: key for key, value in DTYPES.items()}
E4M3_MAX = 448.0
E2M1_MAX = 6.0
E2M1_BOUNDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])


class Source:
    def __init__(self, base):
        self.base = Path(base)
        self.weight_map = json.loads(
            (self.base / "model.safetensors.index.json").read_text()
        )["weight_map"]
        self.headers = {}

    def read(self, name, start, end):
        with (self.base / name).open("rb") as handle:
            handle.seek(start)
            data = handle.read(end - start)
        if len(data) != end - start:
            raise IOError(f"short read: {name} {start}:{end}")
        return data

    def header(self, filename):
        if filename not in self.headers:
            size = struct.unpack("<Q", self.read(filename, 0, 8))[0]
            header = json.loads(self.read(filename, 8, 8 + size))
            header.pop("__metadata__", None)
            self.headers[filename] = (8 + size, header)
        return self.headers[filename]

    def meta(self, name):
        filename = self.weight_map[name]
        offset, header = self.header(filename)
        return filename, offset, header[name]

    def get(self, name, rows=None):
        filename, offset, meta = self.meta(name)
        dtype = DTYPES[meta["dtype"]]
        shape = list(meta["shape"])
        start, end = meta["data_offsets"]
        if rows is not None:
            row_bytes = (end - start) // shape[0]
            first, last = rows
            start, end = start + first * row_bytes, start + last * row_bytes
            shape[0] = last - first
        data = bytearray(self.read(filename, offset + start, offset + end))
        return torch.frombuffer(data, dtype=dtype).reshape(shape) if data else torch.empty(shape, dtype=dtype)


def mxfp8(weight):
    out, inp = weight.shape
    if inp % 32:
        raise ValueError(f"MXFP8 width is not divisible by 32: {weight.shape}")
    blocks = weight.float().reshape(out, inp // 32, 32)
    amax = blocks.abs().amax(-1)
    exponent = torch.ceil(torch.log2(amax / E4M3_MAX))
    exponent = torch.where(amax > 0, exponent, torch.full_like(exponent, -127.0)).clamp(-127, 127)
    values = (blocks / torch.exp2(exponent).unsqueeze(-1)).clamp(-E4M3_MAX, E4M3_MAX)
    return values.to(torch.float8_e4m3fn).reshape(out, inp), (exponent + 127).to(torch.uint8)


def e2m1_codes(values):
    absolute = values.abs()
    codes = torch.bucketize(absolute, E2M1_BOUNDS, right=False).to(torch.uint8)
    ties = torch.isin(absolute, E2M1_BOUNDS)
    codes = torch.where(ties & (codes % 2 == 1), codes + 1, codes)
    return codes | ((values < 0).to(torch.uint8) << 3)


def nvfp4(weight, scale_2=None):
    *leading, inp = weight.shape
    if inp % 16:
        raise ValueError(f"NVFP4 width is not divisible by 16: {weight.shape}")
    values = weight.float()
    if scale_2 is None:
        scale_2 = values.abs().amax() / (E2M1_MAX * E4M3_MAX)
    scale_2 = torch.as_tensor(scale_2, dtype=torch.float32)
    if not torch.isfinite(scale_2).all() or not (scale_2 > 0).all():
        raise ValueError("NVFP4 global scale must be finite and positive")
    blocks = values.reshape(*leading, inp // 16, 16)
    scales = blocks.abs().amax(-1) / (E2M1_MAX * scale_2)
    scales = torch.where(scales == 0, torch.ones_like(scales), scales).to(torch.float8_e4m3fn)
    scaled = blocks / (scales.float() * scale_2).unsqueeze(-1)
    codes = e2m1_codes(scaled.clamp(-E2M1_MAX, E2M1_MAX)).reshape(*leading, inp)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    return packed.contiguous(), scales, scale_2.reshape(())
