"""Export the fine-tuned MiniLM (models/minilm) to an int8 ONNX model for CPU inference.

Needs torch, onnx, onnxscript and onnxruntime on the training machine only:
  python export_minilm_onnx.py
"""
import json
import shutil
import tempfile
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from encoder import load

SOURCE = Path("models/minilm")
TARGET = Path("models/minilm_onnx")


def export_float(model, path):
    ids = torch.ones((2, 16), dtype=torch.long)
    mask = torch.ones((2, 16), dtype=torch.bool)
    mask[1, 8:] = False
    torch.onnx.export(
        model, (ids, mask), str(path), input_names=["ids", "mask"], output_names=["logits"],
        dynamic_axes={"ids": {0: "batch", 1: "length"}, "mask": {0: "batch", 1: "length"}, "logits": {0: "batch"}},
        opset_version=17, dynamo=False)


def main():
    model, _, config = load(SOURCE, torch.device("cpu"))
    TARGET.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        full = Path(directory) / "model.onnx"
        export_float(model, full)
        # reduce_range avoids int8 overflow on x86 CPUs without VNNI, such as the
        # evaluator's EPYC 7413, so results match across machines.
        quantize_dynamic(str(full), str(TARGET / "model.onnx"), weight_type=QuantType.QInt8,
                         per_channel=True, reduce_range=True, op_types_to_quantize=["MatMul"])
    shutil.copy(SOURCE / "tokenizer.json", TARGET / "tokenizer.json")
    settings = {key: config[key] for key in ("max_length", "threshold")}
    (TARGET / "config.json").write_text(json.dumps(settings), encoding="utf-8")


if __name__ == "__main__":
    main()
