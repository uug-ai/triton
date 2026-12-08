# Model export scripts

Scripts and notes for producing the model files that live in the Triton
[`../model-repository`](../model-repository). The exported weights are **not**
committed (see the model repository's `.gitignore`); regenerate them here.

## Setup

```bash
pip install -r requirements.txt
```

## Export the example models

```bash
python export_yolov8.py   # -> ../model-repository/yolov8/1/model.onnx
python export_yolo26.py   # -> ../model-repository/yolo26/1/model.onnx
python add_uint8_input.py ../model-repository/yolo26/1/model.onnx \
  ../model-repository/yolo26_u8/1/model.onnx --image bus.jpg
python add_uint8_input.py ../model-repository/yolov8/1/model.onnx \
  ../model-repository/yolov8_u8/1/model.onnx --fp16-output --image bus.jpg
python download_onnx.py https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-t-384-license-plates-end2end.onnx \
  888397b96d761c89db40bc9c305838e8652660f5e282c2cadebbe8d2951a77a8 plate_detector.onnx
python add_uint8_input.py plate_detector.onnx \
  ../model-repository/plate_detector_u8/1/model.onnx --imgsz 384 --image bus.jpg
python check_model_config.py ../model-repository/*/
```

`add_uint8_input.py` gives an exported model a UINT8 0..255 image input by
adding `Cast` and `Div(255)` in front of the graph, then checks with
onnxruntime that its outputs match the FP32 model. Clients send 1.2 MB instead
of 4.9 MB per 640x640 frame. `--fp16-output` also casts the outputs to FP16,
which halves the response (raw YOLOv8: 2.8 MB to 1.4 MB). Pass `--image` with
a real photo: random noise barely triggers any class score, so it checks
little. The models image uses Ultralytics' `bus.jpg`.

`check_model_config.py` checks every model against its `config.pbtxt`: the
tensor names, types and shapes, and the real output shapes after one run on
CPU. Triton won't load a mismatched model, and with strict readiness it then
isn't Ready at all, so the models image build fails on a mismatch instead.

`requirements.txt` pins Ultralytics: its exports change between releases
(8.4.230 exported YOLO26 as a raw head instead of `[300, 6]` detections).

The export scripts accept `--weights`, `--imgsz` and `--opset` (run with `-h`
for details). To inspect a model's tensors by hand:

```bash
polygraphy inspect model ../model-repository/yolov8/1/model.onnx
```

## YOLOv8 vs YOLO26

- **YOLOv8** produces raw head predictions (`[84, 8400]`); the client must run
  NMS.
- **YOLO26** is end-to-end / **NMS-free**: it emits final detections directly
  (`[300, 6]` = `x1, y1, x2, y2, score, class`), so no client-side NMS is needed.

## Optional: TensorRT for production

ONNX is portable and a good default. For maximum throughput, convert the ONNX
model to a TensorRT engine on a machine with the **same GPU/driver** as the
serving nodes, then switch the model's `config.pbtxt` to
`platform: "tensorrt_plan"` with a `model.plan` file:

```bash
trtexec --onnx=model.onnx --saveEngine=model.plan --fp16 \
  --minShapes=images:1x3x640x640 \
  --optShapes=images:8x3x640x640 \
  --maxShapes=images:16x3x640x640
```

`coco-labels.txt` lists the 80 COCO class names (index order) for mapping the
class ids returned by the detectors.
