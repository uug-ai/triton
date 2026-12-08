#!/usr/bin/env python3
"""Check exported ONNX models against their Triton config.pbtxt.

Triton refuses to load a model whose tensors don't match its config, and with
strict readiness one bad model keeps the whole server from becoming Ready. So
the models image build runs this for every model and fails on a mismatch
instead of shipping it.

For each model directory it checks the model.onnx inputs and outputs against
config.pbtxt: the names, data types and rank, and every fixed dimension. Then
it runs the model once on CPU (onnxruntime, batch 1, imgsz x imgsz) and checks
the actual output shapes against the config too. That catches an export whose
static shapes say little (all dynamic) but whose real output is different,
e.g. a raw [84, 8400] head where the config expects [300, 6] detections.

Usage:
    python check_model_config.py MODEL_DIR [MODEL_DIR ...] [--imgsz 640]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto

TRITON_TO_ONNX = {
    "TYPE_FP32": TensorProto.FLOAT,
    "TYPE_FP16": TensorProto.FLOAT16,
    "TYPE_UINT8": TensorProto.UINT8,
    "TYPE_INT32": TensorProto.INT32,
    "TYPE_INT64": TensorProto.INT64,
}
TRITON_TO_NUMPY = {
    "TYPE_FP32": np.float32,
    "TYPE_FP16": np.float16,
    "TYPE_UINT8": np.uint8,
    "TYPE_INT32": np.int32,
    "TYPE_INT64": np.int64,
}


def parse_config(text: str) -> dict:
    """Read max_batch_size and the input/output tensors from a config.pbtxt.

    A small parser for the fields this check needs, not a full protobuf
    text-format parser.
    """
    text = re.sub(r"#[^\n]*", "", text)
    batch = re.search(r"\bmax_batch_size\s*:\s*(\d+)", text)
    config = {"max_batch_size": int(batch.group(1)) if batch else 0}
    for section in ("input", "output"):
        block = re.search(rf"\b{section}\s*\[(.*?)\]\s*(?=\n\w|\Z)", text, re.S)
        tensors = []
        for entry in re.findall(r"\{(.*?)\}", block.group(1) if block else "", re.S):
            name = re.search(r'\bname\s*:\s*"([^"]+)"', entry)
            data_type = re.search(r"\bdata_type\s*:\s*(\w+)", entry)
            dims = re.search(r"\bdims\s*:\s*\[([^\]]*)\]", entry)
            if not (name and data_type and dims):
                raise ValueError(f"cannot parse {section} entry: {entry.strip()}")
            tensors.append({
                "name": name.group(1),
                "data_type": data_type.group(1),
                "dims": [int(d) for d in dims.group(1).split(",") if d.strip()],
            })
        config[section] = tensors
    return config


def onnx_dims(value: onnx.ValueInfoProto) -> list[int | None]:
    """Static dims of an ONNX tensor; None for a dynamic dimension."""
    return [d.dim_value if d.HasField("dim_value") else None
            for d in value.type.tensor_type.shape.dim]


def dims_match(config_dims: list[int], actual: list[int | None]) -> bool:
    if len(config_dims) != len(actual):
        return False
    return all(want == -1 or got is None or want == got for want, got in zip(config_dims, actual))


def check_model(model_dir: Path, imgsz: int) -> list[str]:
    config = parse_config((model_dir / "config.pbtxt").read_text())
    model_path = model_dir / "1" / "model.onnx"
    model = onnx.load(str(model_path))
    batched = config["max_batch_size"] > 0
    errors = []

    graph_tensors = {"input": {i.name: i for i in model.graph.input},
                     "output": {o.name: o for o in model.graph.output}}
    for section in ("input", "output"):
        for tensor in config[section]:
            value = graph_tensors[section].get(tensor["name"])
            if value is None:
                errors.append(f"{section} {tensor['name']!r} is not in the model "
                              f"(model has {sorted(graph_tensors[section])})")
                continue
            want_type = TRITON_TO_ONNX.get(tensor["data_type"])
            got_type = value.type.tensor_type.elem_type
            if want_type != got_type:
                errors.append(f"{section} {tensor['name']!r} is "
                              f"{TensorProto.DataType.Name(got_type)}, config says {tensor['data_type']}")
            dims = onnx_dims(value)
            if batched:
                dims = dims[1:]
            if not dims_match(tensor["dims"], dims):
                errors.append(f"{section} {tensor['name']!r} has dims {dims}, config says {tensor['dims']}")
    if errors:
        return errors

    import onnxruntime as ort

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    feeds = {}
    for tensor in config["input"]:
        shape = [imgsz if d == -1 else d for d in tensor["dims"]]
        if batched:
            shape = [1, *shape]
        feeds[tensor["name"]] = np.zeros(shape, dtype=TRITON_TO_NUMPY[tensor["data_type"]])
    names = [tensor["name"] for tensor in config["output"]]
    for tensor, result in zip(config["output"], session.run(names, feeds)):
        shape = list(result.shape[1:] if batched else result.shape)
        if not dims_match(tensor["dims"], shape):
            errors.append(f"output {tensor['name']!r} is {shape} at run time, config says {tensor['dims']}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_dirs", nargs="+", type=Path, help="model directories (config.pbtxt + 1/model.onnx)")
    parser.add_argument("--imgsz", type=int, default=640, help="image size for the run-time check")
    args = parser.parse_args()

    failed = False
    for model_dir in args.model_dirs:
        errors = check_model(model_dir, args.imgsz)
        if errors:
            failed = True
            print(f"{model_dir.name}: MISMATCH")
            for error in errors:
                print(f"  - {error}")
        else:
            print(f"{model_dir.name}: matches config.pbtxt")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
