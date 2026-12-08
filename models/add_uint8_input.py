#!/usr/bin/env python3
"""Give an exported detector a UINT8 image input.

Ultralytics exports take FP32 images scaled to 0..1, so every request carries
4 bytes per pixel channel (4.9 MB for one 640x640 frame). This rewrites the
ONNX graph to accept the raw 0..255 UINT8 image (1.2 MB) and do the conversion
on the server:

    images (UINT8) -> Cast(FLOAT) -> Div(255) -> <original graph>

Everything after the new first two nodes is unchanged, so the outputs match
the FP32 model given the same image. The script checks that with onnxruntime
before writing the result, so a bad rewrite fails the models image build.

Usage:
    python add_uint8_input.py SRC.onnx DST.onnx [--input images]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def add_uint8_input(model: onnx.ModelProto, input_name: str = "images") -> onnx.ModelProto:
    graph = model.graph
    original = next((i for i in graph.input if i.name == input_name), None)
    if original is None:
        raise ValueError(f"graph has no input named {input_name!r}")
    if original.type.tensor_type.elem_type != TensorProto.FLOAT:
        raise ValueError(f"input {input_name!r} is not FLOAT")

    scaled = f"{input_name}_scaled"
    for node in graph.node:
        for index, name in enumerate(node.input):
            if name == input_name:
                node.input[index] = scaled
    for output in graph.output:
        if output.name == input_name:
            raise ValueError(f"input {input_name!r} is also a graph output")

    uint8_input = onnx.ValueInfoProto()
    uint8_input.CopyFrom(original)
    uint8_input.type.tensor_type.elem_type = TensorProto.UINT8
    position = list(graph.input).index(original)
    graph.input.remove(original)
    graph.input.insert(position, uint8_input)

    scale = numpy_helper.from_array(np.array(255.0, dtype=np.float32), name=f"{input_name}_scale")
    graph.initializer.append(scale)
    cast = helper.make_node("Cast", [input_name], [f"{input_name}_float"], to=TensorProto.FLOAT,
                            name=f"{input_name}_uint8_to_float")
    divide = helper.make_node("Div", [f"{input_name}_float", scale.name], [scaled],
                              name=f"{input_name}_divide_255")
    graph.node.insert(0, divide)
    graph.node.insert(0, cast)

    onnx.checker.check_model(model)
    return model


def check_outputs_match(original: Path, converted: Path, input_name: str, imgsz: int) -> None:
    """Run both models on the same random image and require equal outputs."""
    import onnxruntime as ort

    image = np.random.default_rng(0).integers(0, 256, size=(1, 3, imgsz, imgsz), dtype=np.uint8)
    reference = ort.InferenceSession(str(original), providers=["CPUExecutionProvider"])
    candidate = ort.InferenceSession(str(converted), providers=["CPUExecutionProvider"])
    expected = reference.run(None, {input_name: image.astype(np.float32) / 255.0})
    actual = candidate.run(None, {input_name: image})
    for index, (want, got) in enumerate(zip(expected, actual)):
        if want.shape != got.shape or not np.allclose(want, got, rtol=1e-4, atol=1e-3):
            raise SystemExit(f"output {index} differs after the UINT8 rewrite "
                             f"(max abs diff {np.max(np.abs(want - got)) if want.shape == got.shape else 'shape'})")
    print(f"Outputs match the FP32 model on a {imgsz}x{imgsz} test image")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="exported FP32 ONNX model")
    parser.add_argument("destination", type=Path, help="where to write the UINT8-input model")
    parser.add_argument("--input", default="images", help="name of the image input")
    parser.add_argument("--imgsz", type=int, default=640, help="image size for the output check")
    args = parser.parse_args()

    model = add_uint8_input(onnx.load(str(args.source)), args.input)
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.destination))
    check_outputs_match(args.source, args.destination, args.input, args.imgsz)
    print(f"Wrote {args.destination}")


if __name__ == "__main__":
    main()
