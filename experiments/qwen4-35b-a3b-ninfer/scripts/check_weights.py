"""Check physical payloads against the AtomicChat GGUF along all edited paths."""

from pack_ninfer import (
    require,
    base_dir,
    work,
    model,
    names_a,
    binding,
    dense_rows,
    ggufq,
)
from tools.artifact.reader import Artifact
from tools.artifact.layouts import block_scale_geometry, row_scale_geometry
from tools.artifact.codecs.nvfp4 import unswizzle_nvfp4_scales
import json
import torch


def read(archive, obj, offset, size, dtype):
    return torch.frombuffer(
        bytearray(archive.read_range(obj.offset + offset, size)), dtype=dtype
    )


def dense(archive, obj, row, part, k):
    if part:
        return read(
            archive, obj, 2 * (part[0] + row * k), 2 * k, torch.bfloat16
        ).float()
    g = row_scale_geometry(obj.format, obj.shape)
    codes = (
        read(archive, obj, row * k, k, torch.uint8).view(torch.float8_e4m3fn).float()
    )
    return (
        codes
        * read(archive, obj, g.scale_plane_offset + 2 * row, 2, torch.bfloat16).float()
    )


def expert(archive, obj, index):
    _, n, k = obj.shape
    g = block_scale_geometry(obj.format, obj.shape)
    codes = read(archive, obj, index * n * k // 2, n * k // 2, torch.uint8).reshape(
        n, k // 2
    )
    scales = read(
        archive,
        obj,
        g.scale_plane_offset + index * n * k // 16,
        n * k // 16,
        torch.uint8,
    )
    scale = unswizzle_nvfp4_scales(scales, (n, k)).view(torch.float8_e4m3fn).float()
    divisor = read(archive, obj, g.matrix_scale_offset + 4 * index, 4, torch.float32)
    lookup = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
    )
    ids = torch.stack((codes & 15, codes >> 4), dim=-1).reshape(n, k).long()
    return lookup[ids] * scale.repeat_interleave(16, 1) / divisor


def cosine(x, y):
    return torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0).item()


rows = []
with (
    Artifact.open(base_dir / "base.ninfer") as base,
    Artifact.open(work / "AtomicChat-Qwen4-35B-A3B.ninfer") as native,
):
    for name in sorted(names_a):
        logical, raw_obj, part = binding(name)
        obj = native.object(raw_obj["id"])
        rows_src = model.where[name][1].shape
        if obj.format == "nvfp4":
            idx = (int(name.split(".")[1]) * 37 + 11) % 256
            raw = model.bytes(name).reshape(256, -1)[idx]
            src = torch.from_numpy(
                ggufq.dequantize(raw, ggufq.GGMLQuantizationType.Q8_0).reshape(
                    *obj.shape[-2:]
                )
            )
            dst = expert(native, obj, idx)
            old = expert(base, obj, idx)
        else:
            k, height = rows_src
            indices = [int(height * f) for f in (0.11, 0.43, 0.79)]
            src = torch.stack([dense_rows(name, i, i + 1)[0] for i in indices])
            dst = torch.stack([dense(native, obj, i, part, k) for i in indices])
            old = torch.stack([dense(base, obj, i, part, k) for i in indices])
        rows.append(
            dict(
                site=logical,
                source_cosine=cosine(src, dst),
                base_cosine=cosine(src, old),
            )
        )
require(len(rows) == 122, "Missing sampled edit sites")
minimum = min(r["source_cosine"] for r in rows)
require(minimum > 0.98, sorted(rows, key=lambda r: r["source_cosine"])[:3])
# A transposed GDN head layout decorrelates columns from the unedited native model.
require(
    min((r["base_cosine"] for r in rows if r["site"].endswith("/gdn/output"))) > 0.75,
    "GDN column alignment check failed against the native base",
)
result = dict(sites=len(rows), min_source_cosine=minimum, rows=rows)
(work / "ninfer-weight-check.json").write_text(json.dumps(result, indent=2) + "\n")
print(len(rows), minimum, flush=True)
