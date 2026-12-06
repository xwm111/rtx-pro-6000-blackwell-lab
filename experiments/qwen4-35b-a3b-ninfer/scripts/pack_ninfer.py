"""Rebuild an NInfer Qwen4 package with every AtomicChat-edited matrix from Q8_0.

The adapter's tensor directory specifies the entire edit set. The published
GGUF weights already include that edit. No adapter arithmetic is applied here.
Run the 'prepare' and 'assemble' subcommands in the CUDA tools environment.
"""

import argparse
import fcntl
import hashlib
import json
import math
import struct
import sys

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "assemble"])
    phase = parser.parse_args().phase

import numpy as np
import torch

from paths import WORK as work, WEIGHTS as base_dir, NINFER, BASALT, SHARDS

patch_dir = work / "converted"
patch_dir.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(NINFER))
from tools.artifact.reader import Artifact
from tools.artifact.writer import ArtifactWriter
from tools.artifact.schema import TensorSpec, ResourceSpec, TensorObject
from tools.artifact.codecs.fp8_row import encode_fp8_row_scaled
from tools.artifact.codecs.nvfp4 import encode_nvfp4
from tools.convert.quantization.fp8_row import quantize_fp32_rows
from tools.convert.quantization.stored_scale import quantize_nvfp4_bank

basalt = BASALT / "tools"
sys.path.insert(0, str(basalt))
sys.path.insert(0, str(basalt / "convert"))
from gguf_reader import GGUFFile
import ggufq
from model_sections import SourceModel


def require(condition, message):
    if not condition:
        raise ValueError(message)


torch.set_num_threads(4)
parent = base_dir / "base.ninfer"
model = SourceModel(SHARDS)
adapter = GGUFFile(base_dir / "atomic-adapter.gguf")
names_a = {
    t.name.removesuffix(".lora_a")
    for t in adapter.tensors
    if t.name.endswith(".lora_a")
}
names_b = {
    t.name.removesuffix(".lora_b")
    for t in adapter.tensors
    if t.name.endswith(".lora_b")
}
require(
    names_a == names_b
    and len(names_a) == int(adapter.metadata["atomic.abliterate.sites"]) == 122,
    "The adapter must declare 122 paired matrices",
)
with parent.open("rb") as handle:
    magic, nbytes, _ = struct.unpack("<8sQ16s", handle.read(32))
    require(magic == b"NINFER\x00\x03", "Invalid NInfer v3 header")
    directory = json.loads(handle.read(nbytes))
objects = {o["id"]: o for o in directory["objects"]}
roles = {
    "attn_output.weight": "attention/output",
    "ssm_out.weight": "gdn/output",
    "ffn_down_shexp.weight": "moe/shared/down",
    "ffn_down_exps.weight": "moe/experts/down",
    "ple_value.weight": "ple/value",
}


def binding(name):
    if name == "token_embd.weight":
        logical = "text/token_embedding"
    else:
        prefix, layer, suffix = name.split(".", 2)
        require(prefix == "blk", "Unexpected GGUF tensor prefix")
        logical = f"text/layers/{int(layer)}/{roles[suffix]}"
    ref = directory["bindings"][logical]
    if "object" in ref:
        return logical, objects[ref["object"]], None
    require(
        len(ref["parts"]) == 1 and logical.endswith("/ple/value"),
        "Unsupported partial tensor binding",
    )
    part = ref["parts"][0]
    return logical, objects[part["object"]], part["range"]


def dense_rows(name, start, stop):
    tensor = model.where[name][1]
    cols = tensor.shape[0]
    raw = model.bytes(name).reshape(tensor.shape[1], -1)[start:stop]
    values = ggufq.dequantize(
        raw, ggufq.GGMLQuantizationType[tensor.type_name]
    ).reshape(stop - start, cols)
    if name.endswith(".ssm_out.weight"):
        # Undo llama.cpp grouped->tiled GDN value-head columns (16 key heads, 2 values each).
        values = (
            values.reshape(stop - start, 2, 16, 128)
            .transpose(0, 2, 1, 3)
            .reshape(stop - start, cols)
        )
    return torch.from_numpy(np.ascontiguousarray(values)).float()


def convert_weight(name, obj, part):
    tensor = model.where[name][1]
    shape = tuple(reversed(tensor.shape))
    if part:
        require(
            obj["format"] == "bf16" and part[1] - part[0] == math.prod(shape),
            "Invalid PLE BF16 slice size",
        )
        return (
            dense_rows(name, 0, shape[0])
            .bfloat16()
            .view(torch.uint16)
            .numpy()
            .tobytes()
        )
    require(shape == tuple(obj["shape"]), (name, shape, obj["shape"]))
    if obj["format"] == "fp8_e4m3fn_row_bf16":
        codes, scales = [], []
        for start in range(0, shape[0], 512):
            words = quantize_fp32_rows(
                dense_rows(name, start, min(start + 512, shape[0])).cuda()
            )
            codes.append(words.codes.cpu())
            scales.append(words.scales.cpu())
        return encode_fp8_row_scaled(torch.cat(codes), torch.cat(scales), shape)
    require(
        obj["format"] == "nvfp4" and name.endswith(".ffn_down_exps.weight"),
        "Unexpected routed expert representation",
    )
    experts, rows, cols = shape
    raw = model.bytes(name).reshape(experts, -1)
    codes, scales, divisors = [], [], []
    for start in range(0, experts, 8):
        batch = raw[start : start + 8]
        values = ggufq.dequantize(
            batch, ggufq.GGMLQuantizationType[tensor.type_name]
        ).reshape(-1, rows, cols)
        words, divisor = quantize_nvfp4_bank(torch.from_numpy(values), device="cuda")
        codes.append(words.codes.cpu())
        scales.append(words.scales.cpu())
        divisors.append(divisor.cpu())
    return encode_nvfp4(torch.cat(codes), torch.cat(scales), torch.cat(divisors), shape)


def file_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare():
    records = {}
    prior_path = work / "edit-map.json"
    prior = json.loads(prior_path.read_text()) if prior_path.exists() else {}
    for i, name in enumerate(sorted(names_a)):
        logical, obj, part = binding(name)
        dst = patch_dir / (name + ".bin")
        expected = (part[1] - part[0]) * 2 if part else obj["bytes"]
        previous = prior.get(obj["id"], {})
        reuse = (
            dst.exists()
            and dst.stat().st_size == expected
            and previous.get("gguf") == name
            and file_digest(dst) == previous.get("sha256")
        )
        if not reuse:
            data = convert_weight(name, obj, part)
            require(len(data) == expected, "Encoded matrix has the wrong byte length")
            tmp = dst.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(dst)
        require(
            dst.stat().st_size == expected,
            "Cached matrix has the wrong byte length",
        )
        with dst.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        require(
            obj["id"] not in records, "Two edited matrices resolve to the same object"
        )
        records[obj["id"]] = dict(
            gguf=name, logical=logical, slice=part, file=dst.name, sha256=digest
        )
        print(i + 1, logical, flush=True)
        staged = prior_path.with_suffix(".json.tmp")
        staged.write_text(json.dumps({**prior, **records}, indent=2) + "\n")
        staged.replace(prior_path)


def assemble():
    records = json.loads((work / "edit-map.json").read_text())
    require(
        {r["gguf"] for r in records.values()} == names_a,
        "Prepared map does not cover all edited source matrices",
    )
    with parent.open("rb") as handle:
        require(
            hashlib.file_digest(handle, "sha256").hexdigest()
            == "e9a56be3a40a0976a3cb1a6fe9d9bffcd8da44afcf72d96daeed51f5e1854d85",
            "Template SHA-256 differs from the pinned release",
        )
    for key, record in records.items():
        logical, obj, part = binding(record["gguf"])
        require(
            (logical, obj["id"], part, record["gguf"] + ".bin")
            == (record["logical"], key, record["slice"], record["file"]),
            "Binding mismatch: " + key,
        )
    output = work / "AtomicChat-Qwen4-35B-A3B.ninfer"
    with Artifact.open(parent) as original:
        d = original.directory
        specs = [
            TensorSpec(o.id, o.shape, o.format, o.layout, o.layout_parameters)
            if isinstance(o, TensorObject)
            else ResourceSpec(o.id, o.bytes, o.encoding)
            for o in original.objects
        ]
        provenance = dict(
            d.provenance,
            atomicchat_gguf=dict(
                repo="AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
                revision="cad1f6be6a0dfaf5fa1fbdd47b2f7a18dd547681",
                edited_matrices=len(records),
                quantization="AtomicChat Q8_0 edit sites re-encoded in NInfer formats; inherited base quantization and activation calibration",
            ),
        )
        with ArtifactWriter(
            output,
            specs,
            components=d.components,
            bindings=d.bindings,
            uses=d.uses,
            metadata=d.metadata,
            provenance=provenance,
            max_file_bytes=48_000_000_000,
        ) as writer:
            for obj in original.objects:
                if obj.id not in records:
                    writer.write_object(obj.id, original.iter_object(obj.id))
                    continue
                rec = records[obj.id]
                data = (patch_dir / rec["file"]).read_bytes()
                require(
                    hashlib.sha256(data).hexdigest() == rec["sha256"],
                    "Prepared matrix SHA-256 mismatch",
                )
                if rec["slice"]:
                    lo, hi = rec["slice"]
                    full = bytearray(original.read_object(obj.id))
                    full[lo * 2 : hi * 2] = data
                    data = bytes(full)
                writer.write_object(obj.id, data)
    with Artifact.open(output) as built:
        for oid, rec in records.items():
            obj = built.object(oid)
            if rec["slice"]:
                lo, hi = rec["slice"]
                chunks = built.iter_range(obj.offset + 2 * lo, 2 * (hi - lo))
            else:
                chunks = built.iter_object(oid)
            check = hashlib.sha256()
            for chunk in chunks:
                check.update(chunk)
            require(check.hexdigest() == rec["sha256"], oid)
        print(
            f"Verified {len(records)} edit sites; size={output.stat().st_size}; id={built.artifact_id.hex()}",
            flush=True,
        )


if __name__ == "__main__":
    with (work / ".conversion.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        {"prepare": prepare, "assemble": assemble}[phase]()
