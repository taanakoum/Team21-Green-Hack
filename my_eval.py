"""Green AI Hack inference: fine-tuned multilingual encoder (see encoder.py, train.py).

GPU in fp16 when CUDA is available, CPU in fp32 otherwise. Fully offline: everything is
loaded from models/safety_model/. Never prints test rows or predictions.

Energy optimisations (imports, loading and prediction are all measured):
- no `transformers` import: a ~150-line pure-torch encoder (encoder.py);
- torch import, CUDA initialisation and weight loading run in a background thread
  while the CSV is read and tokenized (Rust `tokenizers`, batch encoding);
- pruned vocabulary and fp16 weights: fewer bytes to read, loaded straight to the GPU;
- texts sorted by length and packed into token-budget batches: almost no padding;
- the optional TF-IDF blend runs on the CPU while the GPU model is still loading.
"""

import csv
import json
import math
import os
import threading
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

DEFAULT_MODEL_DIR = "models/safety_model"


def batches(lengths, token_budget, max_rows):
    """Index lists, longest first, each with rows x longest length <= token_budget."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    batch, width = [], 0
    for index in order:
        new_width = max(width, lengths[index])
        if batch and (new_width * (len(batch) + 1) > token_budget or len(batch) >= max_rows):
            yield batch
            batch, new_width = [], lengths[index]
        batch.append(index)
        width = new_width
    if batch:
        yield batch


def _load(model_dir, box):
    try:
        import torch

        from encoder import load_model

        cuda = torch.cuda.is_available()
        device = torch.device("cuda" if cuda else "cpu")
        if not cuda:
            torch.set_num_threads(min(8, os.cpu_count() or 1))
        box.update(torch=torch, device=device, model=load_model(model_dir, device))
    except BaseException as error:  # re-raised in the main thread
        box["error"] = error


def unsafe_probabilities(box, sequences, pad_id):
    from encoder import pad

    torch, model, device = box["torch"], box["model"], box["device"]
    budget, max_rows = (65536, 1024) if device.type == "cuda" else (4096, 64)
    lengths = [len(s) for s in sequences]
    result = [0.0] * len(sequences)
    with torch.inference_mode():
        for batch in batches(lengths, budget, max_rows):
            ids, mask = pad([sequences[i] for i in batch], device, pad_id)
            for index, value in zip(batch, torch.sigmoid(model(ids, mask).float()).cpu().tolist()):
                result[index] = value
    return result


def read_texts(path):
    csv.field_size_limit(2**31 - 1)
    with Path(path).open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not {"id", "text"}.issubset(reader.fieldnames or []):
            raise ValueError("Input CSV must contain id and text columns")
        return [row["text"] or "" for row in reader]


def decide(probabilities, config):
    if config.get("decision") == "balanced":
        # Rank-based: label the top `unsafe_share` of rows unsafe. Off by default; enable
        # only if the organizers confirm using the stated 50/50 test balance is allowed.
        count = round(len(probabilities) * config.get("unsafe_share", 0.5))
        predictions = [0] * len(probabilities)
        for index in sorted(range(len(probabilities)), key=lambda i: -probabilities[i])[:count]:
            predictions[index] = 1
        return predictions
    threshold = 1 / (1 + math.exp(-config.get("threshold", 0.0)))  # stored as a logit
    return [int(p > threshold) for p in probabilities]


def main(data_path=None, model_dir=None, output="predictions.json"):
    started = time.perf_counter()
    data_path = data_path or os.environ.get("GREENAIHACK_TEST_DATA") or "data/sample.csv"
    model_dir = Path(model_dir or os.environ.get("GREENAIHACK_MODEL_DIR") or DEFAULT_MODEL_DIR)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))

    box = {}
    loader = threading.Thread(target=_load, args=(model_dir, box), daemon=True)
    loader.start()

    from encoder import load_tokenizer, tokenize

    texts = read_texts(data_path)
    sequences = tokenize(load_tokenizer(model_dir), texts, config["max_length"],
                         config.get("cls_id", 0), config.get("sep_id", 2))

    blend = config.get("blend") or {}
    linear = None
    if blend.get("weight", 0) > 0:
        import joblib

        linear = joblib.load(model_dir / blend["file"]).predict_proba(texts)[:, 1].tolist()

    loader.join()
    if "error" in box:
        raise box["error"]
    probabilities = unsafe_probabilities(box, sequences, config.get("pad_id", 1))
    if linear is not None:
        w = blend["weight"]
        probabilities = [(1 - w) * p + w * q for p, q in zip(probabilities, linear)]

    predictions = decide(probabilities, config)
    if len(predictions) != len(texts):
        raise RuntimeError("Prediction count does not match the number of input rows")
    Path(output).write_text(json.dumps({"predictions": predictions}, separators=(",", ":")), encoding="utf-8")
    print(f"rows={len(texts)} device={box['device'].type} blend={linear is not None} seconds={time.perf_counter() - started:.2f}")


if __name__ == "__main__":
    main()
