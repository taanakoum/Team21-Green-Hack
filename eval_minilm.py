"""Offline inference with the fine-tuned MiniLM. Never logs inputs or predictions."""
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch

from encoder import load, logits_for, tokenize

MODEL = Path("models/minilm")


def main():
    path = Path(os.environ.get("GREENAIHACK_TEST_DATA") or "data/sample.csv")
    csv.field_size_limit(2**31 - 1)
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not {"id", "text"}.issubset(reader.fieldnames or []):
            raise ValueError("Input CSV must contain id and text columns")
        texts = [row["text"] for row in reader]

    gpu = torch.cuda.is_available()
    device = torch.device("cuda" if gpu else "cpu")
    if not gpu:
        torch.set_num_threads(min(8, os.cpu_count() or 1))
    model, tokenizer, config = load(MODEL, device)
    sequences = tokenize(tokenizer, texts, config["max_length"])
    logits = logits_for(model, sequences, device, 128 if gpu else 16)
    predictions = (logits > config["threshold"]).int().tolist()

    output = json.dumps({"predictions": predictions}, separators=(",", ":"))
    Path("predictions.json").write_text(output, encoding="utf-8")
    print(f"rows={len(predictions)} device={device.type}")


if __name__ == "__main__":
    main()
