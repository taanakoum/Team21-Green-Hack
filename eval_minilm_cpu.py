"""Offline CPU inference with the int8 MiniLM. Never logs inputs or predictions.

Needs only numpy, onnxruntime and tokenizers, so the evaluation installs no CUDA stack.
"""
import csv
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODEL = Path("models/minilm_onnx")
BATCH = 32


def tokenize(tokenizer, texts, max_length):
    """Same rule as encoder.tokenize: long inputs keep their beginning and their end."""
    encoded = tokenizer.encode_batch_fast([t or "" for t in texts], add_special_tokens=False)
    start, end = tokenizer.token_to_id("<s>"), tokenizer.token_to_id("</s>")
    room = max_length - 2
    head = room // 2
    result = []
    for item in encoded:
        ids = item.ids
        if len(ids) > room:
            ids = ids[:head] + ids[head - room:]
        result.append([start, *ids, end])
    return result


def logits_for(session, sequences):
    """Logits in input order; batching by length minimises padding work."""
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
    result = np.empty(len(sequences), dtype=np.float32)
    for start in range(0, len(order), BATCH):
        rows = order[start:start + BATCH]
        length = max(len(sequences[i]) for i in rows)
        ids = np.ones((len(rows), length), dtype=np.int64)
        mask = np.zeros((len(rows), length), dtype=bool)
        for position, i in enumerate(rows):
            ids[position, : len(sequences[i])] = sequences[i]
            mask[position, : len(sequences[i])] = True
        result[rows] = session.run(["logits"], {"ids": ids, "mask": mask})[0]
    return result


def open_session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = int(os.environ.get("MINILM_THREADS") or min(8, os.cpu_count() or 1))
    options.inter_op_num_threads = 1
    # Idle threads sleep instead of spinning, which would count as CPU load.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def main():
    path = Path(os.environ.get("GREENAIHACK_TEST_DATA") or "data/sample.csv")
    csv.field_size_limit(2**31 - 1)
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not {"id", "text"}.issubset(reader.fieldnames or []):
            raise ValueError("Input CSV must contain id and text columns")
        texts = [row["text"] for row in reader]

    config = json.loads((MODEL / "config.json").read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    session = open_session(MODEL / "model.onnx")
    logits = logits_for(session, tokenize(tokenizer, texts, config["max_length"]))
    predictions = (logits > config["threshold"]).astype(int).tolist()

    output = json.dumps({"predictions": predictions}, separators=(",", ":"))
    Path("predictions.json").write_text(output, encoding="utf-8")
    print(f"rows={len(predictions)} device=cpu threads={session.get_session_options().intra_op_num_threads}")


if __name__ == "__main__":
    main()
