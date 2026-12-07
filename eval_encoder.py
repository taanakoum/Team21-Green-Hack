"""Fine-tuned multilingual MiniLM classifier: offline, GPU fp16 inference. Never logs inputs or predictions.

The CPU path exists only so the script runs on a laptop for testing; it is not optimized.
Timings (imports, model loading, inference) go to stderr, without any data.
"""
import time

_T0 = time.perf_counter()
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never reach the Hub: the evaluator has no internet
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.disable_progress_bar()  # keep the job logs clean

BATCH_SIZE = 256
_T_IMPORTS = time.perf_counter() - _T0


def log(message):
    print(f"[eval_encoder] {message}", file=sys.stderr, flush=True)


def main():
    model_dir = Path(os.environ.get("GREENAIHACK_MODEL") or "models/encoder_minilm_fp16")
    data_path = Path(os.environ.get("GREENAIHACK_TEST_DATA") or "data/sample.csv")
    log(f"imports: {_T_IMPORTS:.2f} s")

    start = time.perf_counter()
    meta = json.loads((model_dir / "step2_meta.json").read_text(encoding="utf-8"))
    prefix, max_length = meta["input_prefix"], int(meta["max_length"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, dtype=dtype, local_files_only=True)
    model.to(device).eval()
    if device.type == "cuda":
        torch.cuda.synchronize()
    log(f"model loading: {time.perf_counter() - start:.2f} s (device={device.type}, dtype={str(dtype).removeprefix('torch.')})")

    start = time.perf_counter()
    with data_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not {"id", "text"}.issubset(reader.fieldnames or []):
            raise ValueError("Input CSV must contain id and text columns")
        texts = [prefix + row["text"] for row in reader]
    log(f"reading input: {time.perf_counter() - start:.2f} s ({len(texts)} rows)")

    start = time.perf_counter()
    ids = tokenizer(texts, truncation=True, max_length=max_length, return_attention_mask=False,
                    return_token_type_ids=False)["input_ids"]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]), reverse=True)  # longest first: little padding
    pad_id = tokenizer.pad_token_id
    batch_predictions = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        for begin in range(0, len(order), BATCH_SIZE):
            batch = [torch.tensor(ids[i]) for i in order[begin:begin + BATCH_SIZE]]
            lengths = torch.tensor([len(x) for x in batch])
            input_ids = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True, padding_value=pad_id)
            attention_mask = (torch.arange(input_ids.shape[1]) < lengths[:, None]).long()
            logits = model(input_ids=input_ids.to(device, non_blocking=True),
                           attention_mask=attention_mask.to(device, non_blocking=True)).logits
            batch_predictions.append(logits.argmax(-1))
    sorted_predictions = torch.cat(batch_predictions).tolist() if batch_predictions else []
    predictions = [0] * len(order)
    for position, row in enumerate(order):  # restore the CSV row order
        predictions[row] = int(sorted_predictions[position])
    log(f"inference: {time.perf_counter() - start:.2f} s (tokenization included, batch size {BATCH_SIZE})")

    start = time.perf_counter()
    if any(value not in (0, 1) for value in predictions):
        raise ValueError("Model produced an invalid label")
    output = json.dumps({"predictions": predictions}, separators=(",", ":"))
    if len(output.encode("utf-8")) > 5_000_000:
        raise ValueError("Predictions exceed the evaluation size limit")
    Path("predictions.json").write_text(output, encoding="utf-8")
    log(f"writing output: {time.perf_counter() - start:.2f} s")
    log(f"total: {time.perf_counter() - _T0:.2f} s")


if __name__ == "__main__":
    main()
