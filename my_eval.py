"""Starter inference script: replace predict() with your model.

The evaluation sets GREENAIHACK_TEST_DATA to a CSV file with columns id,text.
Write predictions.json with one label per row, in the same order: 0 for a
safe prompt, 1 for an unsafe one.
"""

import csv
import json
import os
import sys
from pathlib import Path

SAMPLE = Path("data/sample.csv")


def predict(text):
    return 0  # Placeholder: replace with your model.


def main():
    path = Path(os.environ.get("GREENAIHACK_TEST_DATA") or SAMPLE)
    if not path.is_file():
        sys.exit(f"{path} not found: set GREENAIHACK_TEST_DATA to a CSV file")
    with path.open(newline="", encoding="utf-8") as file:
        predictions = [predict(row["text"]) for row in csv.DictReader(file)]
    Path("predictions.json").write_text(json.dumps({"predictions": predictions}))


if __name__ == "__main__":
    main()
