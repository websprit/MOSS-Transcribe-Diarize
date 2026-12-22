"""Audit quantized MOSS projection weights against the original safetensors.

Example (run this on a development machine, not in the inference image):
python weights.py --source "$WORK/source" --reference /path/to/input.safetensors \
    "$WORK/mixed.gguf" > weights.csv
"""

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import gguf
import numpy as np
from safetensors import safe_open


def w7_values(values):
    """Reconstruct the grouped weights only, without rounding activations."""
    x = values.astype(np.float32, copy=False).reshape(-1, 128)
    scale = np.max(np.abs(x), axis=1, keepdims=True) / np.float32(63)
    inv = np.divide(1, scale, where=scale > 0, out=np.zeros_like(scale))
    return (np.clip(np.rint(x * inv), -63, 63) * scale).reshape(values.shape)


def norm2(a):
    return float(np.sum(np.square(a, dtype=np.float64)))


def audit(reader, reference, names):
    parts = defaultdict(lambda: defaultdict(float))
    for t in reader.tensors:
        if t.tensor_type.name == "F32":
            continue
        original = reference.get_slice(names[t.name])
        shape = original.get_shape()
        if len(shape) != 2 or tuple(reversed(shape)) != tuple(t.shape):
            raise ValueError(f"Unexpected shape {t.name}")
        group = t.name.split(".")[0]
        stats = parts[(group, t.tensor_type.name)]
        stats["matrices"] += 1
        stats["elements"] += int(t.n_elements)
        stats["bytes"] += int(t.data.nbytes)
        step = max(1, 1048576 // shape[1])
        for start in range(0, shape[0], step):
            section = slice(start, min(shape[0], start + step))
            source = np.asarray(original[section, :], dtype=np.float32)
            restored = gguf.dequantize(t.data[section], t.tensor_type)
            if restored.shape != source.shape:
                raise ValueError(f"Unexpected layout {t.name}")
            stats["energy"] += norm2(source)
            stats["error"] += norm2(restored - source)
            if group == "enc" and t.tensor_type.name == "Q8_0":
                stats["w7_error"] += norm2(w7_values(restored) - source)
    if sum(s["matrices"] for s in parts.values()) != 343:
        raise ValueError("Expected the pinned MOSS conversion with 343 large weights")
    for (group, dtype), s in sorted(parts.items()):
        if not s["energy"] or not math.isfinite(s["error"] + s["energy"]):
            raise ValueError("Invalid tensor norms")
        yield {
            "group": group,
            "type": dtype,
            **{k: int(s[k]) for k in ("matrices", "elements", "bytes")},
            "relative_l2": round(math.sqrt(s["error"] / s["energy"]), 9),
            "w7_weight_relative_l2": round(math.sqrt(s["w7_error"] / s["energy"]), 9)
            if "w7_error" in s
            else None,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Prepared public moss-transcribe.cpp source",
    )
    parser.add_argument(
        "--reference", type=Path, required=True, help="Original BF16 safetensors file"
    )
    parser.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve() / "scripts"))
    from convert_moss_transcribe_to_gguf import rename

    writer = None
    with safe_open(str(args.reference), framework="numpy") as ref:
        keys = ref.keys()
        names = {rename(k): k for k in keys}
        for model in args.models:
            for row in audit(gguf.GGUFReader(str(model)), ref, names):
                result = {"model": model.name, **row}
                if writer is None:
                    writer = csv.DictWriter(
                        sys.stdout, fieldnames=list(result), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(result)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
