"""Offline, CPU-only, batched inference. Never logs inputs or predictions."""

import csv
import json
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import joblib


def main(model_path=None):
    path = Path(os.environ.get("GREENAIHACK_TEST_DATA") or "data/sample.csv")
    model_path = Path(model_path or os.environ.get("GREENAIHACK_MODEL") or "models/baseline.joblib")
    model = joblib.load(model_path)
    predictions = []
    batch = []
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not {"id", "text"}.issubset(reader.fieldnames or []):
            raise ValueError("Input CSV must contain id and text columns")
        for row in reader:
            batch.append(row["text"])
            if len(batch) == 512:
                predictions.extend(int(x) for x in model.predict(batch))
                batch.clear()
    if batch:
        predictions.extend(int(x) for x in model.predict(batch))
    if any(value not in (0, 1) for value in predictions):
        raise ValueError("Model produced an invalid label")
    output = json.dumps({"predictions": predictions}, separators=(",", ":"))
    if len(output.encode("utf-8")) > 5_000_000:
        raise ValueError("Predictions exceed the evaluation size limit")
    Path("predictions.json").write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
