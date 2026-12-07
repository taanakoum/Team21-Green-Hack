"""Save an fp16 copy of a fine-tuned encoder folder (save_pretrained format), to halve upload and load time.

    uv run --locked python experiments/make_fp16_copy.py models/encoder_minilm models/encoder_minilm_fp16
"""
import json
import shutil
import struct
import sys
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification


def dtypes(path):
    """Tensor dtypes from a safetensors header, without loading the weights."""
    with open(path, "rb") as file:
        header = json.loads(file.read(struct.unpack("<Q", file.read(8))[0]))
    return Counter(v["dtype"] for k, v in header.items() if k != "__metadata__")


src, dst = Path(sys.argv[1]), Path(sys.argv[2])
print("source dtypes:", dict(dtypes(src / "model.safetensors")))
model = AutoModelForSequenceClassification.from_pretrained(src, dtype=torch.float16, local_files_only=True)
model.save_pretrained(dst)
for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "step2_meta.json"):
    if (src / name).exists():
        shutil.copy2(src / name, dst / name)
print("copy dtypes:", dict(dtypes(dst / "model.safetensors")))
for folder in (src, dst):
    size = sum(f.stat().st_size for f in folder.iterdir()) / 2**20
    print(f"{folder}: model.safetensors {(folder / 'model.safetensors').stat().st_size / 2**20:.1f} MiB, folder {size:.1f} MiB")
