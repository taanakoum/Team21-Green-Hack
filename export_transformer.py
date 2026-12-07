"""Export top-block-fine-tuned multilingual encoders to compact CPU ONNX bundles."""
import gc
import hashlib
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from torch import nn
from transformers import AutoModel

from prepare_transformer import MAX_LENGTH, SOURCE
from train_transformer_cv import FineTunedTop, initial_layer


class Int8Embedding(nn.Module):
    """Store embedding rows in int8, dequantizing only the looked-up rows."""
    def __init__(self, source):
        super().__init__()
        weight = source.weight.detach().cpu().numpy()
        quantized = np.empty(weight.shape, dtype=np.int8)
        scales = np.empty((len(weight), 1), dtype=np.float32)
        for start in range(0, len(weight), 8192):
            part = weight[start:start+8192]
            scale = np.maximum(np.max(np.abs(part), axis=1, keepdims=True)/127, 1e-12)
            quantized[start:start+len(part)] = np.rint(part/scale).clip(-127,127).astype(np.int8)
            scales[start:start+len(part)] = scale
        self.register_buffer("weight", torch.from_numpy(quantized))
        self.register_buffer("scales", torch.from_numpy(scales))

    def forward(self, ids):
        return nn.functional.embedding(ids, self.weight).float()*nn.functional.embedding(ids, self.scales)


class DeploymentEncoder(nn.Module):
    def __init__(self, backbone, top):
        super().__init__()
        backbone.encoder.layer[-1] = top.layer
        self.backbone = backbone
        self.norm, self.classifier = top.norm, top.classifier

    def forward(self, input_ids, attention_mask):
        states = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mean = (states*attention_mask[:, :, None]).sum(1)/attention_mask.sum(1)[:, None]
        return self.classifier(self.norm(torch.cat([states[:, 0], mean], dim=1))).squeeze(-1)


def export_bundle(model, target, tokenizer=None):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    target = Path(target); target.mkdir(parents=True, exist_ok=True)
    temporary = target/"embedding_int8_float_blocks.onnx"
    model.eval()
    ids = torch.tensor([[0, 100, 200, 2], [0, 123, 2, 1]], dtype=torch.long)
    mask = ids.ne(1).long()
    torch.onnx.export(model, (ids, mask), str(temporary), input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "sequence"}, "attention_mask": {0: "batch", 1: "sequence"}, "logits": {0: "batch"}},
        opset_version=17, dynamo=False, external_data=False)
    quantize_dynamic(str(temporary), str(target/"model.onnx"), weight_type=QuantType.QInt8, per_channel=True,
        op_types_to_quantize=["MatMul", "Gemm"], extra_options={"MatMulConstBOnly": True})
    temporary.unlink()
    if tokenizer is not None: shutil.copyfile(tokenizer, target/"tokenizer.json")
    metadata = {"onnx_file": "model.onnx", "max_length": MAX_LENGTH, "bos_id": 0, "eos_id": 2, "pad_id": 1,
        "batch_size": 32, "threshold": .5, "quantization": "Row-wise int8 embeddings with gathered-row dequantization; per-channel dynamic int8 constant MatMul/Gemm weights; CPU only",
        "onnx_sha256": hashlib.sha256((target/"model.onnx").read_bytes()).hexdigest()}
    (target/"metadata.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    return metadata


def build(checkpoint, quantize_embedding=True):
    top = FineTunedTop(initial_layer())
    top.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    backbone = AutoModel.from_pretrained(SOURCE, local_files_only=True, trust_remote_code=False, attn_implementation="eager", add_pooling_layer=False)
    if quantize_embedding:
        backbone.embeddings.word_embeddings = Int8Embedding(backbone.embeddings.word_embeddings)
    gc.collect()
    return DeploymentEncoder(backbone, top).eval()


def main():
    torch.set_num_threads(4)
    report = json.loads(Path("reports/transformer_cv_results.json").read_text())
    assert report["complete"]
    bundles = {}
    for label, checkpoint, folder in [("outer_"+str(f), f"models/minilm_outer_{f}.pt", f"models/minilm_outer_{f}") for f in range(3)]+[("final", "models/minilm_final.pt", "models/minilm_int8")]:
        model = build(checkpoint)
        metadata = export_bundle(model, folder, SOURCE/"tokenizer.json")
        bundles[label] = {"directory": folder, **metadata, "size_mib": sum(p.stat().st_size for p in Path(folder).iterdir() if p.is_file())/2**20}
        del model; gc.collect()
        print(json.dumps({"exported": label, "size_mib": bundles[label]["size_mib"]}), flush=True)
    Path("reports/transformer_exports.json").write_text(json.dumps(bundles, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__": main()
