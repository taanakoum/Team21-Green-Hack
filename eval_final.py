"""Offline inference for models/final: one encoder or a two-stage cascade.

Prints only the row count, device and timings, never inputs or predictions.
"""
import time

STARTED = time.perf_counter()

import csv
import json
import os
import sys
import threading
from pathlib import Path

from text_utils import encode, frame, specials

MODEL = Path("models/final")


def read_inputs(result):
    """Read and tokenise the CSV while the main thread loads torch and the weights."""
    try:
        from tokenizers import Tokenizer

        path = Path(os.environ.get("GREENAIHACK_TEST_DATA") or "data/sample.csv")
        csv.field_size_limit(2**31 - 1)
        with path.open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            if not {"id", "text"}.issubset(reader.fieldnames or []):
                raise ValueError("Input CSV must contain id and text columns")
            texts = [row["text"] for row in reader]
        tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
        result["ids"] = encode(tokenizer, texts)
        result["markers"] = specials(tokenizer)
    except BaseException as error:  # re-raised by the main thread
        result["error"] = error


def main():
    settings = json.loads((MODEL / "config.json").read_text(encoding="utf-8"))
    inputs = {}
    reader = threading.Thread(target=read_inputs, args=(inputs,))
    reader.start()

    import torch

    from encoder import build, logits_for

    gpu = torch.cuda.is_available()
    device = torch.device("cuda" if gpu else "cpu")
    if not gpu:
        torch.set_num_threads(min(8, os.cpu_count() or 1))
    stages = settings["stages"]
    models = [build(stage["model"], MODEL / stage["weights"], device) for stage in stages]
    reader.join()
    if "error" in inputs:
        raise inputs["error"]
    ready = time.perf_counter()

    ids, markers = inputs["ids"], inputs["markers"]
    batch, budget = (512, 24576) if gpu else (16, 4096)

    def centred(position, rows):
        stage = stages[position]
        sequences = frame([ids[i] for i in rows], markers, stage["max_length"])
        return logits_for(models[position], sequences, device, batch, budget) - stage["center"]

    scores = centred(0, range(len(ids)))
    if len(stages) == 2:
        # The second model sees every row, or only those the first is unsure about.
        margin = settings["margin"]
        routed = torch.ones_like(scores, dtype=torch.bool) if margin is None else scores.abs() <= margin
        rows = routed.nonzero().flatten().tolist()
        if rows:
            second = centred(1, rows)
            scores[routed] = second if settings["combine"] == "replace" else (scores[routed] + second) / 2
    predictions = (scores > settings["threshold"]).int().tolist()
    done = time.perf_counter()

    output = json.dumps({"predictions": predictions}, separators=(",", ":"))
    Path("predictions.json").write_text(output, encoding="utf-8")
    print(f"rows={len(predictions)} device={device.type} "
          f"seconds: load={ready - STARTED:.2f} infer={done - ready:.2f}")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # everything is written: skip the slow interpreter and CUDA teardown


if __name__ == "__main__":
    main()
