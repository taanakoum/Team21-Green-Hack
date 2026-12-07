"""Offline CPU-only tokenizer + ONNX inference for the fine-tuned encoder."""
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from transformer_runtime import OnnxSafetyTransformer


def main():
    model = OnnxSafetyTransformer("models/minilm_int8")
    inputs = Path(os.environ.get("GREENAIHACK_TEST_DATA") or "data/sample.csv")
    predictions, batch = [], []
    with inputs.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not {"id", "text"}.issubset(reader.fieldnames or []):
            raise ValueError("Input CSV must contain id and text columns")
        for row in reader:
            batch.append(row["text"])
            if len(batch) == 512:
                predictions.extend(int(p) for p in model.predict(batch)); batch.clear()
    if batch: predictions.extend(int(p) for p in model.predict(batch))
    assert all(p in (0,1) for p in predictions)
    output = json.dumps({"predictions": predictions}, separators=(",", ":"))
    if len(output.encode("utf-8")) > 5_000_000: raise ValueError("Predictions exceed evaluation size limit")
    Path("predictions.json").write_text(output, encoding="utf-8")


if __name__ == "__main__": main()
