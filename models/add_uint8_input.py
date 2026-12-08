#!/usr/bin/env python3
"""Give an exported detector a UINT8 image input (and optionally FP16 outputs).

Ultralytics exports take FP32 images scaled to 0..1, so every request carries
4 bytes per pixel channel (4.9 MB for one 640x640 frame). This rewrites the
ONNX graph to accept the raw 0..255 UINT8 image (1.2 MB) and do the conversion
on the server:

    images (UINT8) -> Cast(FLOAT) -> Div(255) -> <original graph>

Everything after the new first two nodes is unchanged, so the outputs match
the FP32 model given the same image. The script checks that with onnxruntime
after writing the result, so a bad rewrite fails the models image build.

With --fp16-output every output also gets a final Cast(FLOAT16), which halves
the response (raw YOLOv8 predictions: 2.8 MB -> 1.4 MB per frame). The check
then allows FP16 rounding (relative error <= 1e-3).

Usage:
    python add_uint8_input.py SRC.onnx DST.onnx [--input images] [--fp16-output]
        [--image path/to/test.jpg]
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


def add_fp16_outputs(model: onnx.ModelProto) -> onnx.ModelProto:
    """Cast every FLOAT graph output to FLOAT16 as the graph's last step."""
    graph = model.graph
    for output in graph.output:
        if output.type.tensor_type.elem_type != TensorProto.FLOAT:
            raise ValueError(f"output {output.name!r} is not FLOAT")
        name = output.name
        renamed = f"{name}_fp32"
        for node in graph.node:
            for index, value in enumerate(node.output):
                if value == name:
                    node.output[index] = renamed
            for index, value in enumerate(node.input):
                if value == name:
                    node.input[index] = renamed
        graph.node.append(helper.make_node("Cast", [renamed], [name], to=TensorProto.FLOAT16,
                                           name=f"{name}_float_to_float16"))
        output.type.tensor_type.elem_type = TensorProto.FLOAT16

    onnx.checker.check_model(model)
    return model


def load_test_image(path: Path | None, imgsz: int) -> np.ndarray:
    """A 1x3xHxW UINT8 RGB test image: the given file resized, or random noise.

    Random noise barely triggers any class score, so pass a real photo to check
    the outputs that matter.
    """
    if path is None:
        return np.random.default_rng(0).integers(0, 256, size=(1, 3, imgsz, imgsz), dtype=np.uint8)
    import cv2

    image = cv2.imread(str(path))
    if image is None:
        raise SystemExit(f"cannot read test image {path}")
    image = cv2.cvtColor(cv2.resize(image, (imgsz, imgsz)), cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(image.transpose(2, 0, 1)[None])


def check_outputs_match(original: Path, converted: Path, input_name: str, imgsz: int,
                        image_path: Path | None = None, fp16_output: bool = False) -> None:
    """Run both models on the same image and require equal outputs."""
    import onnxruntime as ort

    image = load_test_image(image_path, imgsz)
    reference = ort.InferenceSession(str(original), providers=["CPUExecutionProvider"])
    candidate = ort.InferenceSession(str(converted), providers=["CPUExecutionProvider"])
    expected = reference.run(None, {input_name: image.astype(np.float32) / 255.0})
    actual = candidate.run(None, {input_name: image})
    # FP16 keeps 11 significant bits (relative error <= 2**-11).
    rtol, atol = (1e-3, 1e-3) if fp16_output else (1e-4, 1e-3)
    for index, (want, got) in enumerate(zip(expected, actual)):
        if fp16_output and got.dtype != np.float16:
            raise SystemExit(f"output {index} is {got.dtype}, expected float16")
        got = got.astype(np.float32)
        if want.shape != got.shape or not np.allclose(want, got, rtol=rtol, atol=atol):
            raise SystemExit(f"output {index} differs after the rewrite "
                             f"(max abs diff {np.max(np.abs(want - got)) if want.shape == got.shape else 'shape'})")
    source = image_path.name if image_path else "random"
    print(f"Outputs match the FP32 model on a {imgsz}x{imgsz} {source} test image")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="exported FP32 ONNX model")
    parser.add_argument("destination", type=Path, help="where to write the UINT8-input model")
    parser.add_argument("--input", default="images", help="name of the image input")
    parser.add_argument("--imgsz", type=int, default=640, help="image size for the output check")
    parser.add_argument("--fp16-output", action="store_true", help="also cast the outputs to FLOAT16")
    parser.add_argument("--image", type=Path, help="real test image for the output check (default: noise)")
    args = parser.parse_args()

    model = add_uint8_input(onnx.load(str(args.source)), args.input)
    if args.fp16_output:
        model = add_fp16_outputs(model)
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.destination))
    check_outputs_match(args.source, args.destination, args.input, args.imgsz,
                        args.image, args.fp16_output)
    print(f"Wrote {args.destination}")


if __name__ == "__main__":
    main()
