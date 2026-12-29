#!/usr/bin/env python3
"""Converts a DFlash 2 draft from GGUF to the safetensors directory `--draft-model` reads.

Its matrices keep their GGUF blocks, as U8 rows named after their format (X.weight_q4k); its norms, kernels and
codebooks become bf16. REFERENCE is a safetensors draft of the same target, for its config.json. Needs gguf.
"""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader
from gguf.quants import dequantize

# By the names runtime/model/ModelDescriptor.mm reads.
FORMATS = {
    getattr(GGMLQuantizationType, name.upper()): name.replace("_", "").lower()
    for name in (
        "Q2_K Q3_K Q4_K Q5_K Q6_K Q8_0 IQ1_S IQ1_M IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS"
    ).split()
}
LAYER_NAMES = {
    "attn_norm.weight": "input_layernorm.weight",
    "attn_conv_base": "attention_conv.base_kernel",
    "attn_conv_proj.weight": "attention_conv.kernel_projection",
    "attn_q.weight": "self_attn.q_proj",
    "attn_k.weight": "self_attn.k_proj",
    "attn_v.weight": "self_attn.v_proj",
    "attn_output.weight": "self_attn.o_proj",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "ffn_conv_base": "mlp_conv.base_kernel",
    "ffn_conv_proj.weight": "mlp_conv.kernel_projection",
    "ffn_gate.weight": "mlp.gate_proj",
    "ffn_up.weight": "mlp.up_proj",
    "ffn_down.weight": "mlp.down_proj",
}
NAMES = {
    "fc.weight": "fc",
    "enc.output_norm.weight": "hidden_norm.weight",
    "output_norm.weight": "norm.weight",
    "selector_hidden.weight": "candidate_selector.hidden_projection",
    "selector_predecessor.weight": "candidate_selector.predecessor_codebook",
    "selector_successor.weight": "candidate_selector.successor_codebook",
}


def bf16(values: np.ndarray) -> bytes:
    """Rounded to the nearest, ties to even."""
    bits = np.ascontiguousarray(values, np.float32).reshape(-1).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16).tobytes()


def draft_name(name: str) -> str | None:
    if layer := re.match(r"blk\.(\d+)\.(.+)", name):
        return f"layers.{layer[1]}.{LAYER_NAMES[layer[2]]}"
    return NAMES.get(name)


def convert(source: Path) -> tuple[dict, list[bytes], set[str]]:
    header, blobs, formats, offset = {}, [], set(), 0
    for tensor in GGUFReader(source).tensors:
        name = draft_name(tensor.name)
        if name is None:
            print(f"left out: {tensor.name}")
            continue
        sizes = [int(size) for size in tensor.shape]
        while len(sizes) > 1 and sizes[-1] == 1:
            sizes.pop()
        shape = sizes[::-1]
        matrix = not name.endswith((".weight", "base_kernel", "codebook"))
        if matrix and tensor.tensor_type in FORMATS:
            blocks = FORMATS[tensor.tensor_type]
            formats.add(blocks)
            kind, data = "U8", tensor.data.tobytes()
            name, shape = f"{name}.weight_{blocks}", [shape[0], len(data) // shape[0]]
        else:
            kind, name = "BF16", f"{name}.weight" if matrix else name
            if tensor.tensor_type == GGMLQuantizationType.BF16:
                data = tensor.data.tobytes()
            elif tensor.tensor_type == GGMLQuantizationType.F32:
                data = bf16(tensor.data)
            else:
                data = bf16(dequantize(tensor.data, tensor.tensor_type))
            if len(data) != 2 * math.prod(shape):
                raise ValueError(f"{tensor.name} does not hold the values of {shape}")
        header[name] = {
            "dtype": kind,
            "shape": shape,
            "data_offsets": [offset, offset + len(data)],
        }
        offset += len(data)
        blobs.append(data)
    return header, blobs, formats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="the draft's GGUF")
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    header, blobs, formats = convert(args.source)
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    args.output.mkdir(parents=True, exist_ok=True)
    with open(args.output / "model.safetensors", "wb") as file:
        file.write(len(text).to_bytes(8, "little") + text)
        file.writelines(blobs)
    config = json.loads((args.reference / "config.json").read_text())
    config["quantization_config"] = {"quant_method": "gguf", "formats": sorted(formats)}
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"{len(header)} tensors, {', '.join(sorted(formats))}")


if __name__ == "__main__":
    main()
