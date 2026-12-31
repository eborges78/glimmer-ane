#!/usr/bin/env python3
"""Writes the Neural Engine programs of a Muse Glimmer target, which hold its layers' every matrix.

WEIGHTS holds
  ffnNN.npz, one a layer: gate, up and down. Its neurons go by pairs, those of the largest product first,
  attNN.npz, one a layer: q, ag (the gate), k, v and o, and `maxi`, whose first is the calibration's largest |stream|.
    The channels of q, ag and o's inputs go by KV head, dimension and query head,
  norms.npz: weights [layers, 4, hidden] of the norms before and after the attention and before and after the FFN,
    query_scale and sliding, whether a layer attends over a window,
  bytes.npz: attention, heads and ffn [layers, n], the channels to repeat of an attention's input, of its heads and of
    an FFN's input, each as often as it is; and largest [layers, 5], the calibration's largest |q|, |k|, |o|,
    |2 product| and |down| where each row of their inputs is over its largest value, o and down times the norm after.
A matrix X gives X_lut (64, n): a table of the values n neighbouring rows take together, 2 in 3 bits a weight or 1 in 6;
X_idx (rows / n, columns), uint8: which of the table's their weights are; X_s (rows): a weight is its value in the table
times its row's scale.

OUTPUT gets a directory a program (model.mil and weights/weight.bin) and the manifest runtime/ops/NeuralLayers.cpp
reads. The GPU attends for a layer from its projections, [q, ag, k, v], and returns `heads`, what its gated heads add
up. Q and k come times a power of two, which their norms make nothing of. A program starts there in a full-attention
layer (the first program, before layer 0), runs the sliding layers after it and ends with the next full layer's
projections. Its functions read the same weights and take the residual stream, `x`:
  first_rROWS: layer 0's projections,
  lN_rROWS: layer N from `heads` on, to the stream `y` and the next layer's `projections`,
  step_rROWS: the program's every layer for rows of a decode step. The sliding ones attend there, and `rest` gives their
    keys and values, the captured layers' streams and the next full layer's projections.

The Neural Engine multiplies 8 bits by 8 twice as fast as fp16, but keeps a copy of the weights for either, so every
matrix is a table of 8 bits times its input in 8 bits, each row over its largest value. A few channels hold most of an
input's range, which would leave the others few of the 255 steps: they are repeated, each copy with its share. Down's
input has too many of those: its neurons go in packets, each over its own largest value. The Neural Engine also keeps
two copies of a matrix whose outputs do not come in halves to join, and of one that a function of more than 64 rows
reads. What a norm makes nothing of is left out: the scales of o's rows and down's, of q's and k's, and of the FFN's
product. Needs coremltools.

--adapter adds a LoRA of o_proj and gate_proj to the programs, as a branch in fp16 beside each adapted matrix: the
weights and their calibration stay as they are, and without it the programs are the same to the byte.
"""

import argparse
import hashlib
import json
import math
import re
from functools import partial, reduce
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import numpy as np

# A layer's function takes a slice of a prompt or its tail; a program's, a decode step.
SLICES = (16, 64)
STEPS = (16, 32)
# Where the packets of an FFN's neurons start.
PACKETS = (0, 1024, 5120, 11264)
WINDOW = 2048
KV_HEADS, HEAD = 2, 128
# What a norm squares, and an FFN's product, are scaled so that the calibration's largest is near these: fp16 ends at
# 65504, a prompt may exceed the calibration's, and the Neural Engine takes what is below 2^-14 for zero.
SQUARED = 64.0
PRODUCT = 2048.0
SMALLEST = 2.0**-14
# What the scales of a matrix's rows and the weights of a norm's mean are raised by, for the same reason.
RAISED = 16.0
MEAN = 64.0


def tensor(*sizes: int, kind: str = "fp16") -> str:
    return f"tensor<{kind}, [{', '.join(map(str, sizes))}]>"


def ints(*values: int) -> str:
    return f"tensor<int32, [{len(values)}]>([{', '.join(map(str, values))}])"


def number(value: float) -> str:
    return f"fp16({float(np.float16(value)).hex()})"


def blob(offset: int) -> str:
    return f'BLOBFILE(path = string("@model_path/weights/weight.bin"), offset = uint64({offset}))'


def shrink(largest: float, bound: float) -> float:
    """The power of two that brings `largest` within `bound`; it loses nothing."""
    return 2.0 ** math.floor(math.log2(bound / largest))


class Store:
    """A program's constants, at the offsets its functions name."""

    def __init__(self, directory: Path):
        from coremltools.libmilstoragepython import _BlobStorageWriter

        self.writer = _BlobStorageWriter(str(directory / "weight.bin"))

    def halves(self, values: np.ndarray) -> int:
        bits = np.ascontiguousarray(values, np.float16).reshape(-1).view(np.uint16)
        return self.writer.write_fp16_data(bits)

    def bytes(self, values: np.ndarray) -> int:
        return self.writer.write_int8_data(
            np.ascontiguousarray(values, np.int8).reshape(-1)
        )

    def bits(self, values: np.ndarray) -> int:
        return self.writer.write_uint1_data(
            np.ascontiguousarray(values, np.uint8).reshape(-1)
        )

    def indices(self, values: np.ndarray) -> int:
        return self.writer.write_uint6_data(np.ascontiguousarray(values).reshape(-1))


class Repeated:
    """The channels of an input that are repeated after it, and every channel's share of its value."""

    def __init__(self, store: Store, inputs: int, channels: np.ndarray):
        self.channels = channels
        self.share = 1 / (1 + np.bincount(channels, minlength=inputs))
        self.chosen, self.values = (
            store.bits(channels[:, None] == np.arange(inputs)),
            store.halves(np.arange(2)),
        )


class Half(NamedTuple):
    outputs: int
    indices: int
    scales: int


class Matrix:
    """A projection, or some pairs of its outputs or some of its inputs, in halves. Its outputs come times `factor`."""

    def __init__(
        self,
        store: Store,
        layer,
        name: str,
        factor: float | np.ndarray = 1.0,
        pairs: slice = slice(None),
        inputs: slice = slice(None),
        repeated: Repeated | None = None,
    ):
        table = layer[f"{name}_lut"].astype(np.float32)
        self.together = table.shape[1]
        unit = np.abs(table).max() / 127
        self.table = store.bytes(np.round(table / unit))
        scales = (layer[f"{name}_s"] * factor * unit * RAISED).reshape(
            -1, self.together
        )[pairs]
        indices = layer[f"{name}_idx"][pairs, inputs]
        if repeated:
            indices = np.concatenate([indices, indices[:, repeated.channels]], axis=1)
        self.outputs, self.inputs = scales.size, indices.shape[1]
        self.halves = [
            Half(rows.size, store.indices(half), store.halves(rows))
            for half, rows in zip(np.split(indices, 2), np.split(scales, 2))
        ]


class Function:
    """Emits a function's MIL. A value is its name; its sizes are the caller's to know."""

    def __init__(self, name: str, inputs: dict[str, tuple[int, ...]]):
        self.head = f"func {name}<ios18>({', '.join(f'{tensor(*sizes)} {key}' for key, sizes in inputs.items())})"
        self.lines: list[str] = []

    def value(self, sizes: tuple[int, ...], expression: str, kind: str = "fp16") -> str:
        name = f"v{len(self.lines)}"
        self.lines.append(f"{tensor(*sizes, kind=kind)} {name} = {expression};")
        return name

    def end(self, **results: str) -> str:
        body = "\n".join(self.lines)
        for name, value in results.items():
            body = re.sub(rf"\b{value}\b", name, body)
        return f"{self.head} {{\n{body}\n}} -> ({', '.join(results)});\n"

    def constant(self, sizes: tuple[int, ...], offset: int) -> str:
        name = f"v{len(self.lines)}"
        kind = tensor(*sizes)
        self.lines.append(
            f'{kind} {name} = const()[name = string("{name}"), val = {kind}({blob(offset)})];'
        )
        return name

    def binary(self, operation: str, sizes: tuple[int, ...], x: str, y: str) -> str:
        return self.value(sizes, f"{operation}(x = {x}, y = {y})")

    def reshape(self, x: str, sizes: tuple[int, ...]) -> str:
        return self.value(sizes, f"reshape(shape = {ints(*sizes)}, x = {x})")

    def cut(self, x: str, begin: tuple[int, ...], sizes: tuple[int, ...]) -> str:
        return self.value(
            sizes,
            f"slice_by_size(x = {x}, begin = {ints(*begin)}, size = {ints(*sizes)})",
        )

    def join(self, sizes: tuple[int, ...], axis: int, values: list[str]) -> str:
        return self.value(
            sizes,
            f"concat(axis = int32({axis}), interleave = bool(false), values = ({', '.join(values)}))",
        )

    def scaled(self, x: str, channels: int, rows: int, offset: int) -> str:
        return self.binary(
            "mul", (1, channels, 1, rows), x, self.constant((1, channels, 1, 1), offset)
        )

    def inverse(self, x: str, rows: int) -> str:
        return self.value(
            (1, 1, 1, rows), f"inverse(epsilon = {number(SMALLEST)}, x = {x})"
        )

    def looked_up(
        self,
        sizes: tuple[int, ...],
        bits: int,
        together: int,
        indices: int,
        table: int,
        kind: str,
    ) -> str:
        """The matrix whose indices, one for `together` rows, are of a table of `kind`."""
        return self.value(
            sizes,
            "constexpr_lut_to_dense("
            f"indices = tensor<uint{bits}, [{sizes[0] // together}, {sizes[1]}, 1, 1]>({blob(indices)}), "
            f"lut = {tensor(1, 1, 1, 1, 2**bits, together, kind=kind)}({blob(table)}), vector_axis = int32(0))",
            kind,
        )

    def convolve(self, x: str, weight: str, sizes: tuple[int, ...]) -> str:
        return self.value(
            sizes,
            f"conv(dilations = {ints(1, 1)}, groups = int32(1), pad = {ints(0, 0, 0, 0)}, "
            f'pad_type = string("valid"), strides = {ints(1, 1)}, weight = {weight}, x = {x})',
        )

    def bytes(
        self, x: str, channels: int, rows: int, repeated: Repeated | None = None
    ) -> tuple[str, str]:
        """The rows [1, channels, 1, rows] over their largest values in 8 bits, repeated channels last; those values."""
        sizes, single = (1, channels, 1, rows), (1, 1, 1, rows)
        size = self.value(sizes, f"abs(x = {x})")
        largest = self.value(
            single, f"reduce_max(axes = {ints(1)}, keep_dims = bool(true), x = {size})"
        )
        if repeated:
            count = len(repeated.channels)
            chosen = self.looked_up(
                (count, channels, 1, 1), 1, 1, repeated.chosen, repeated.values, "fp16"
            )
            copies = self.convolve(x, chosen, (1, count, 1, rows))
            sizes = (1, channels + count, 1, rows)
            x = self.join(sizes, 1, [x, copies])
        x = self.binary("mul", sizes, x, self.inverse(largest, rows))
        step = f'output_dtype = string("int8"), scale = {number(1 / 127)}'
        x = self.value(sizes, f"quantize(input = {x}, {step})", "int8")
        return self.value(
            sizes, f"dequantize(input = {x}, scale = {number(1 / 127 / RAISED)})"
        ), largest

    def project(self, x: str, matrix: Matrix, rows: int) -> str:
        """The matrix times the rows [1, inputs, 1, rows], in 8 bits."""
        results = []
        for half in matrix.halves:
            sizes = (half.outputs, matrix.inputs, 1, 1)
            weight = self.looked_up(
                sizes, 6, matrix.together, half.indices, matrix.table, "int8"
            )
            # In the weights, the scales cost no pass over the outputs.
            scales = f"{tensor(half.outputs, 1, 1, 1)}({blob(half.scales)})"
            weight = self.value(
                sizes,
                f"constexpr_blockwise_shift_scale(data = {weight}, scale = {scales})",
            )
            results.append(self.convolve(x, weight, (1, half.outputs, 1, rows)))
        return self.join((1, matrix.outputs, 1, rows), 1, results)

    def inverse_root(self, x: str, sizes: tuple[int, ...], axis: int) -> str:
        """1 over x's root mean square along `axis`. No row is zeros: the epsilon is lost to fp16."""
        single = tuple(1 if at == axis else size for at, size in enumerate(sizes))
        square = self.binary("mul", sizes, x, x)
        mean = self.value(
            single,
            f"reduce_mean(axes = {ints(axis)}, keep_dims = bool(true), x = {square})",
        )
        return self.value(single, f"rsqrt(epsilon = {number(0.0)}, x = {mean})")

    def normalize(self, x: str, sizes: tuple[int, ...], axis: int) -> str:
        return self.binary("mul", sizes, x, self.inverse_root(x, sizes, axis))

    def twice_sigmoid(self, half: str, sizes: tuple[int, ...]) -> str:
        """2 sigmoid(2 x) = 1 + tanh(x), ten times closer than the Neural Engine's own sigmoid."""
        return self.binary(
            "add", sizes, self.value(sizes, f"tanh(x = {half})"), number(1.0)
        )


class LowRank:
    """An adapter's change of a matrix, B A, in fp16 beside the matrix's 8 bits: what it adds to the matrix's outputs.

    `a` [rank, inputs] reads the rows the matrix's 8 bits are made of, each over its largest value, and `b`
    [outputs, rank] comes times what the matrix's outputs do. A power of two between them keeps both in fp16's range.
    """

    def __init__(self, store: Store, a: np.ndarray, b: np.ndarray):
        self.rank, self.inputs, self.outputs = *a.shape, b.shape[0]
        gain = 2.0 ** round(math.log2(np.abs(b).mean() / np.abs(a).mean()) / 2)
        self.a, self.b = store.halves(a * gain), store.halves(b / gain)

    def add(self, f: Function, output: str, scaled: str, largest: str, rows: int) -> str:
        x = f.binary(
            "mul", (1, self.inputs, 1, rows), scaled, f.inverse(largest, rows)
        )
        read = f.convolve(
            x,
            f.constant((self.rank, self.inputs, 1, 1), self.a),
            (1, self.rank, 1, rows),
        )
        change = f.convolve(
            read,
            f.constant((self.outputs, self.rank, 1, 1), self.b),
            (1, self.outputs, 1, rows),
        )
        return f.binary("add", (1, self.outputs, 1, rows), output, change)


class Before:
    """The norm before an attention or an FFN, whose matrices take its rows in 8 bits."""

    def __init__(
        self, store: Store, norm: np.ndarray, repeated: np.ndarray, largest: float
    ):
        self.hidden, self.scale = len(norm), shrink(largest, SQUARED)
        self.repeated = Repeated(store, self.hidden, repeated)
        self.norm = store.halves(norm * self.repeated.share)

    def read(self, f: Function, stream: str, rows: int) -> tuple[str, str, str, str]:
        """The rows, what the matrices' outputs are to be multiplied by, and the rows before their 8 bits with their
        largest values."""
        sizes = (1, self.hidden, 1, rows)
        x = f.binary("mul", sizes, stream, number(self.scale))
        inverse = f.inverse_root(x, sizes, 1)
        scaled = f.scaled(x, self.hidden, rows, self.norm)
        x, largest = f.bytes(scaled, self.hidden, rows, self.repeated)
        return x, f.binary("mul", (1, 1, 1, rows), largest, inverse), scaled, largest

    def add(self, f: Function, stream: str, rows: int) -> tuple[str, str]:
        """The rows, and what the matrices' outputs are to be multiplied by."""
        return self.read(f, stream, rows)[:2]


class After:
    """The norm after an attention or an FFN, whose last matrix's scales hold its weights."""

    def __init__(self, store: Store, norm: np.ndarray):
        self.hidden = len(norm)
        self.mean = store.halves(MEAN / self.hidden / norm**2)

    def add(self, f: Function, stream: str, change: str, rows: int) -> str:
        """The stream and the change, over the root mean square it has without the weights."""
        sizes, single = (1, self.hidden, 1, rows), (1, 1, 1, rows)
        square = f.binary("mul", sizes, change, change)
        mean = f.convolve(square, f.constant((1, self.hidden, 1, 1), self.mean), single)
        mean = f.binary("mul", single, mean, number(1 / MEAN))
        inverse = f.value(single, f"rsqrt(epsilon = {number(0.0)}, x = {mean})")
        return f.binary("add", sizes, stream, f.binary("mul", sizes, change, inverse))


class Projections:
    """The matrices that read an attention's input."""

    def __init__(
        self,
        store: Store,
        arrays,
        norm: np.ndarray,
        repeated: np.ndarray,
        largest: np.ndarray,
        gate: tuple[np.ndarray, np.ndarray] | None = None,
    ):
        self.before = Before(store, norm, repeated, float(arrays["maxi"][0]))
        factors = {
            "q": shrink(largest[0], SQUARED),
            "ag": 1.0,
            "k": shrink(largest[1], SQUARED),
            "v": 1.0,
        }
        self.matrices = {
            name: Matrix(store, arrays, name, factor, repeated=self.before.repeated)
            for name, factor in factors.items()
        }
        self.outputs = sum(matrix.outputs for matrix in self.matrices.values())
        # An adapter's change of the gate, whose factor is 1.
        self.low = {}
        if gate:
            a, b = gate
            self.low["ag"] = LowRank(store, a / self.before.repeated.share, b)

    def add(self, f: Function, stream: str, rows: int) -> tuple[dict[str, str], str]:
        """What each gives, and what to multiply it by."""
        x, largest, scaled, most = self.before.read(f, stream, rows)
        projected = {
            name: f.project(x, matrix, rows) for name, matrix in self.matrices.items()
        }
        for name, low in self.low.items():
            projected[name] = low.add(f, projected[name], scaled, most, rows)
        return projected, largest

    def joined(self, f: Function, stream: str, rows: int) -> str:
        projected, largest = self.add(f, stream, rows)
        sizes = (1, self.outputs, 1, rows)
        return f.binary(
            "mul", sizes, f.join(sizes, 1, list(projected.values())), largest
        )


class Ffn:
    """down(silu(gate x) * up x), between its norms."""

    def __init__(
        self,
        store: Store,
        arrays,
        stream: float,
        norms: np.ndarray,
        repeated: np.ndarray,
        largest: np.ndarray,
    ):
        self.before, self.after = (
            Before(store, norms[0], repeated, stream),
            After(store, norms[1]),
        )
        factors = {"gate": 1.0, "up": shrink(largest[0], PRODUCT)}
        down = shrink(largest[1], SQUARED) * norms[1]
        self.packets = []
        for begin, end in pairwise((*PACKETS, len(arrays["gate_s"]))):
            read = {
                "pairs": slice(begin // 2, end // 2),
                "repeated": self.before.repeated,
            }
            gate, up = (
                Matrix(store, arrays, name, factor, **read)
                for name, factor in factors.items()
            )
            self.packets.append(
                (
                    gate,
                    up,
                    Matrix(store, arrays, "down", down, inputs=slice(begin, end)),
                )
            )

    def add(self, f: Function, stream: str, rows: int) -> str:
        x, largest = self.before.add(f, stream, rows)
        single, whole = (1, 1, 1, rows), (1, self.before.hidden, 1, rows)
        half = f.binary("mul", single, largest, number(0.5))
        outputs, values = [], []
        for gate, up, down in self.packets:
            sizes = (1, down.inputs, 1, rows)
            gated = f.project(x, gate, rows)
            gated = f.binary(
                "mul",
                sizes,
                gated,
                f.twice_sigmoid(f.binary("mul", sizes, gated, half), sizes),
            )
            product = f.binary("mul", sizes, gated, f.project(x, up, rows))
            packet, largest = f.bytes(product, down.inputs, rows)
            outputs.append(f.project(packet, down, rows))
            values.append(largest)
        # Over the largest of all, which leaves what the norm squares in range.
        inverse = f.inverse(reduce(partial(f.binary, "maximum", single), values), rows)
        changes = [
            f.binary("mul", whole, output, f.binary("mul", single, value, inverse))
            for output, value in zip(outputs, values)
        ]
        return self.after.add(
            f, stream, reduce(partial(f.binary, "add", whole), changes), rows
        )


class Rest:
    """What a layer does after its attention: the heads' projection and the norm after it, then the FFN."""

    def __init__(
        self,
        store: Store,
        attention,
        ffn,
        norms: np.ndarray,
        heads: np.ndarray,
        x: np.ndarray,
        largest: np.ndarray,
        o: tuple[np.ndarray, np.ndarray] | None = None,
    ):
        self.width = attention["o_idx"].shape[1]
        self.repeated = Repeated(store, self.width, heads)
        self.share = store.halves(self.repeated.share)
        factor = shrink(largest[2], SQUARED) * norms[1]
        self.o = Matrix(store, attention, "o", factor, repeated=self.repeated)
        # An adapter's change of o, times what o's outputs come times.
        self.low = None
        if o:
            a, b = o
            self.low = LowRank(store, a / self.repeated.share, b * factor[:, None])
        self.after = After(store, norms[1])
        self.ffn = Ffn(
            store, ffn, float(attention["maxi"][0]), norms[2:], x, largest[3:]
        )

    def add(self, f: Function, stream: str, heads: str, rows: int) -> str:
        scaled = f.scaled(heads, self.width, rows, self.share)
        x, largest = f.bytes(scaled, self.width, rows, self.repeated)
        change = f.project(x, self.o, rows)
        if self.low:
            change = self.low.add(f, change, scaled, largest, rows)
        return self.ffn.add(f, self.after.add(f, stream, change, rows), rows)


class Window:
    """A decode step's attention over a window's K/V, which come rotated, and over its rows' own."""

    def __init__(
        self, f: Function, rows: int, group: int, layers: int, query_scale: float
    ):
        self.f, self.rows, self.group, self.query_scale = f, rows, group, query_scale
        self.kv = 2 * KV_HEADS * HEAD
        self.mask = f.reshape("mask", (1, 1, rows, WINDOW + rows))
        rope = f.reshape("rope", (1, 1, HEAD, group * rows))
        # The rows repeat for every query head of a group, so the first of them are the rows' own.
        self.query_rope, self.key_rope = (
            [
                f.cut(rope, (0, 0, half * HEAD // 2, 0), (1, 1, HEAD // 2, width))
                for half in range(2)
            ]
            for width in (group * rows, rows)
        )
        self.pasts = [
            f.reshape(
                f.cut("kv", (0, self.kv * at, 0, 0), (1, self.kv, 1, WINDOW)),
                (1, 2 * KV_HEADS, HEAD, WINDOW),
            )
            for at in range(layers)
        ]

    def rotate(self, x: str, rope: list[str], rows: int) -> str:
        f, half = self.f, (1, KV_HEADS, HEAD // 2, rows)
        first, second = (f.cut(x, (0, 0, at * HEAD // 2, 0), half) for at in range(2))
        cosine, sine = rope
        rotated = []
        for operation, a, b in (("sub", first, second), ("add", second, first)):
            rotated.append(
                f.binary(
                    operation,
                    half,
                    f.binary("mul", half, a, cosine),
                    f.binary("mul", half, b, sine),
                )
            )
        return f.join((1, KV_HEADS, HEAD, rows), 2, rotated)

    def attend(
        self, projected: dict[str, str], largest: str, at: int
    ) -> tuple[str, list[str]]:
        """Twice the gated heads of the step's whole layer `at`, and its rows' keys and values."""
        f, group, single = self.f, self.group, (1, 1, 1, self.rows)
        fused, keys = group * self.rows, WINDOW + self.rows
        queries, rows = (1, KV_HEADS, HEAD, fused), (1, KV_HEADS, HEAD, self.rows)
        q = f.normalize(f.reshape(projected["q"], queries), queries, 2)
        q = f.binary(
            "mul",
            queries,
            self.rotate(q, self.query_rope, fused),
            number(self.query_scale),
        )
        k = f.normalize(f.reshape(projected["k"], rows), rows, 2)
        k = self.rotate(k, self.key_rope, self.rows)
        flat = (1, KV_HEADS * HEAD, 1, self.rows)
        v = f.reshape(f.binary("mul", flat, projected["v"], largest), rows)
        attended = []
        for index, own in enumerate((k, v)):
            before = f.cut(
                self.pasts[at], (0, index * KV_HEADS, 0, 0), (1, KV_HEADS, HEAD, WINDOW)
            )
            attended.append(f.join((1, KV_HEADS, HEAD, keys), 3, [before, own]))
        # Past 16 rows the scores of all the heads together leave the engine's memory: they take turns.
        parts = 2 if self.rows > 16 else 1
        width, by_row = fused // parts, (KV_HEADS, group // parts, self.rows, keys)
        heads = []
        for part in range(parts):
            asked = f.cut(q, (0, 0, 0, part * width), (1, KV_HEADS, HEAD, width)) if parts > 1 else q
            scores = f.value(
                (1, KV_HEADS, width, keys),
                f"matmul(transpose_x = bool(true), transpose_y = bool(false), x = {asked}, y = {attended[0]})",
            )
            scores = f.binary("add", by_row, f.reshape(scores, by_row), self.mask)
            weights = f.reshape(
                f.value(by_row, f"softmax(axis = int32(3), x = {scores})"),
                (1, KV_HEADS, width, keys),
            )
            heads.append(
                f.value(
                    (1, KV_HEADS, HEAD, width),
                    f"matmul(transpose_x = bool(false), transpose_y = bool(true), x = {attended[1]}, y = {weights})",
                )
            )
        heads = f.join(queries, 3, heads) if parts > 1 else heads[0]
        whole = (1, KV_HEADS * HEAD * group, 1, self.rows)
        half = f.binary("mul", single, largest, number(0.5))
        gate = f.twice_sigmoid(f.binary("mul", whole, projected["ag"], half), whole)
        return f.binary("mul", whole, f.reshape(heads, whole), gate), [
            f.reshape(value, flat) for value in (k, v)
        ]


class Program:
    def __init__(
        self,
        store: Store,
        weights: Path,
        first: int,
        end: int,
        norms,
        inputs,
        captured: set[int],
        adapter: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]],
    ):
        self.layers = range(first, end)
        self.captured = captured
        self.query_scale = float(norms["query_scale"])
        sliding, norm = norms["sliding"], norms["weights"]
        # Those of a full layer the program starts in are the last one's.
        projected = [layer for layer in self.layers if sliding[layer]] + [end] * (
            end < len(sliding)
        )
        attentions = {
            layer: np.load(weights / f"att{layer:02d}.npz")
            for layer in {*self.layers, *projected}
        }
        ffns = {
            layer: np.load(weights / f"ffn{layer:02d}.npz") for layer in self.layers
        }
        repeated, largest = (
            (inputs["attention"], inputs["heads"], inputs["ffn"]),
            inputs["largest"],
        )
        self.projections = {
            layer: Projections(
                store,
                attentions[layer],
                norm[layer][0],
                repeated[0][layer],
                largest[layer],
                adapter.get((layer, "ag")),
            )
            for layer in projected
        }
        self.rests = {
            layer: Rest(
                store,
                attentions[layer],
                ffns[layer],
                norm[layer],
                *(of[layer] for of in repeated[1:]),
                largest[layer],
                adapter.get((layer, "o")),
            )
            for layer in self.layers
        }
        rest = self.rests[first]
        self.hidden, self.width = rest.o.outputs, rest.width

    def slice(self, rows: int, layer: int) -> str:
        f = Function(
            f"l{layer}_r{rows}",
            {"x": (1, self.hidden, 1, rows), "heads": (1, self.width, 1, rows)},
        )
        results = {"y": self.rests[layer].add(f, "x", "heads", rows)}
        if following := self.projections.get(layer + 1):
            results["projections"] = following.joined(f, results["y"], rows)
        return f.end(**results)

    def step(self, rows: int) -> str:
        whole = [layer for layer in self.layers if layer in self.projections]
        inputs = {"x": (1, self.hidden, 1, rows)}
        if self.layers[0] not in whole:
            inputs["heads"] = (1, self.width, 1, rows)
        group, kv = self.width // (KV_HEADS * HEAD), 2 * KV_HEADS * HEAD
        if whole:
            inputs |= {
                "kv": (1, kv * len(whole), 1, WINDOW),
                "mask": (1, rows, 1, WINDOW + rows),
                "rope": (1, HEAD, 1, group * rows),
            }
        f = Function(f"step_r{rows}", inputs)
        window = Window(f, rows, group, len(whole), self.query_scale) if whole else None
        stream, keys, captures, channels = "x", [], [], 0
        for layer in self.layers:
            heads = "heads"
            if layer in whole:
                heads, own = window.attend(
                    *self.projections[layer].add(f, stream, rows), whole.index(layer)
                )
                keys.extend(own)
                channels += kv
            stream = self.rests[layer].add(f, stream, heads, rows)
            if layer in self.captured:
                captures.append(stream)
                channels += self.hidden
        rest = [*keys, *captures]
        if following := self.projections.get(self.layers.stop):
            rest.append(following.joined(f, stream, rows))
            channels += following.outputs
        results = {"y": stream}
        if rest:
            results["rest"] = f.join((1, channels, 1, rows), 1, rest)
        return f.end(**results)

    def text(self) -> str:
        functions = []
        for rows in SLICES:
            if not self.layers[0]:
                f = Function(f"first_r{rows}", {"x": (1, self.hidden, 1, rows)})
                functions.append(
                    f.end(projections=self.projections[0].joined(f, "x", rows))
                )
            functions += [self.slice(rows, layer) for layer in self.layers]
        return (
            "program(1.3)\n{\n"
            + "".join(functions + [self.step(rows) for rows in STEPS])
            + "}\n"
        )


def adapted(path: Path, scale: float) -> dict[tuple[int, str], tuple[np.ndarray, np.ndarray]]:
    """A LoRA's changes of the layers' o and gate, (A, B) in the order of the weights' channels: B A times `scale` is
    what the adapter adds to a matrix. The file is PEFT's safetensors, whose matrices are in the model's order."""
    names = {"o_proj": "o", "gate_proj": "ag"}
    wanted = re.compile(r"layers\.(\d+)\.self_attn\.(\w+)\.lora_([AB])\.weight$")
    kinds = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}
    with open(path, "rb") as file:
        header = json.loads(file.read(int.from_bytes(file.read(8), "little")))
        data = file.read()
    found: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        match = wanted.search(name)
        if not match or match[2] not in names:
            raise SystemExit(f"{path}: {name} changes what the programs cannot adapt")
        values = np.frombuffer(
            data[slice(*entry["data_offsets"])], kinds[entry["dtype"]]
        )
        if entry["dtype"] == "BF16":
            values = (values.astype(np.uint32) << 16).view(np.float32)
        found.setdefault((int(match[1]), names[match[2]]), {})[match[3]] = (
            values.astype(np.float64).reshape(entry["shape"])
        )
    result = {}
    for (layer, name), pair in found.items():
        a, b = pair["A"], pair["B"] * scale
        # The channels of the gate's outputs and of o's inputs go by KV head, dimension and query head.
        width = a.shape[1] if name == "o" else b.shape[0]
        order = (
            np.arange(width)
            .reshape(KV_HEADS, -1, HEAD)
            .transpose(0, 2, 1)
            .reshape(-1)
        )
        result[layer, name] = (a[:, order], b) if name == "o" else (a, b[order])
    return result


def digest(directory: Path) -> str:
    result = hashlib.sha256()
    for name in ("model.mil", "weights/weight.bin"):
        with open(directory / name, "rb") as file:
            while block := file.read(1 << 24):
                result.update(block)
    return result.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    # The layers whose outputs the draft reads: its config's target_layer_ids.
    parser.add_argument("--captured", type=int, nargs="*", default=[])
    parser.add_argument(
        "--programs", type=int, help="write only the first ones, without a manifest"
    )
    parser.add_argument(
        "--adapter",
        type=Path,
        help="a LoRA of o_proj and gate_proj (PEFT's safetensors) the programs add, exactly, beside their matrices",
    )
    parser.add_argument(
        "--adapter-scale",
        type=float,
        default=1.0,
        help="the adapter's lora_alpha over its rank (default: 1)",
    )
    args = parser.parse_args()
    adapter = adapted(args.adapter, args.adapter_scale) if args.adapter else {}
    norms, inputs = (
        dict(np.load(args.weights / f"{name}.npz")) for name in ("norms", "bytes")
    )
    sliding = norms["sliding"]
    # A program starts at each full-attention layer.
    starts = [layer for layer in range(len(sliding)) if not layer or not sliding[layer]]
    args.output.mkdir(parents=True)
    programs = []
    for index, (first, end) in enumerate(
        list(zip(starts, [*starts[1:], len(sliding)]))[: args.programs]
    ):
        name = f"p{index:02d}"
        directory = args.output / name
        (directory / "weights").mkdir(parents=True)
        store = Store(directory / "weights")
        program = Program(
            store, args.weights, first, end, norms, inputs, set(args.captured), adapter
        )
        (directory / "model.mil").write_text(program.text())
        # The writer finishes its file when it goes.
        del program, store
        size = (directory / "weights" / "weight.bin").stat().st_size
        programs.append(
            f"program {name} {first} {end - first} {size} {digest(directory)}"
        )
        print(programs[-1], flush=True)
    if args.programs:
        return
    manifest = [
        "splash-neural-layers 2",
        f"layers {len(sliding)}",
        f"hidden {norms['weights'].shape[2]}",
        f"window {WINDOW}",
        *(f"slice {rows}" for rows in SLICES),
        *(f"step {rows}" for rows in STEPS),
        *(f"sliding {layer}" for layer in range(len(sliding)) if sliding[layer]),
        *(f"captured {layer}" for layer in sorted(args.captured)),
        *programs,
    ]
    (args.output / "manifest.txt").write_text("\n".join(manifest) + "\n")


if __name__ == "__main__":
    main()
