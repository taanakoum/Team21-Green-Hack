"""Fine-tune a general multilingual MiniLM on the supplied training set only.

Base weights: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
(paraphrase pretraining, not a safety/moderation model), downloaded into
artifacts/pretrained/ (config.json, tokenizer.json, model.safetensors).

  python train_minilm.py --stage prepare    # duplicate-grouped split and token cache
  python train_minilm.py --stage validate   # train on 90%, choose the epoch
  python train_minilm.py --stage final      # all rows, epochs chosen by validate
"""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch.nn import functional as F

from encoder import load_pretrained, logits_for, pad, save, tokenize

BASE = Path("artifacts/pretrained")
REPORT = Path("reports/minilm_results.json")
SPLIT = Path("artifacts/minilm_split_valid.npy")
CACHE = Path("artifacts/minilm_tokens.json")
SEED = 20261207
MAX_LENGTH, BATCH, ENCODER_LR, HEAD_LR = 128, 32, 5e-5, 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU = DEVICE.type == "cuda"
# Cap on padded tokens per forward pass: small on CPU laptops, a whole batch on GPU.
MICRO_TOKENS = BATCH * MAX_LENGTH if GPU else 1024
KEEP_FREQUENT = 12000  # most frequent base pieces kept for words unseen in training


def prune_tokenizer(texts):
    """Drop unused vocabulary; training text segments exactly as before.

    The Unigram model re-segments unseen words into the remaining smaller pieces,
    so pruning does not turn them into unknown tokens.
    """
    source = json.loads((BASE / "tokenizer.json").read_text(encoding="utf-8"))
    source["truncation"] = source["padding"] = None  # the base file cuts at 128 tokens
    full = Tokenizer.from_str(json.dumps(source))
    used = set(range(KEEP_FREQUENT))
    for item in full.encode_batch_fast(texts, add_special_tokens=False):
        used.update(item.ids)
    vocabulary = source["model"]["vocab"]
    # Single characters stay so that arbitrary words remain representable.
    used.update(i for i, (piece, _) in enumerate(vocabulary)
                if len(piece.lstrip("▁")) <= 1 and i < 60000)
    keep = sorted(i for i in used if i < len(vocabulary))
    new_id = {old: new for new, old in enumerate(keep)}
    source["model"]["vocab"] = [vocabulary[i] for i in keep]
    source["model"]["unk_id"] = new_id[source["model"]["unk_id"]]
    source["added_tokens"] = [dict(t, id=new_id[t["id"]]) for t in source["added_tokens"] if t["id"] in new_id]
    source["post_processor"] = None
    text = json.dumps(source, ensure_ascii=False, separators=(",", ":"))
    return Tokenizer.from_str(text), text, keep


def batches(sequences, rows, rng):
    """Shuffle, then group similar lengths within large windows to limit padding."""
    rows = list(rows)
    rng.shuffle(rows)
    result = []
    window = BATCH * 40
    for start in range(0, len(rows), window):
        chunk = sorted(rows[start:start + window], key=lambda i: len(sequences[i]))
        result += [chunk[i:i + BATCH] for i in range(0, len(chunk), BATCH)]
    rng.shuffle(result)
    return result


def scores(logits, labels):
    thresholds = np.linspace(-1, 1, 81)
    accuracy = [float(((logits > t) == labels).mean()) for t in thresholds]
    return {
        "accuracy": float(((logits > 0) == labels).mean()),
        "log_loss": float(F.binary_cross_entropy_with_logits(torch.tensor(logits), torch.tensor(labels, dtype=torch.float32))),
        "best_threshold": float(thresholds[int(np.argmax(accuracy))]),
        "accuracy_at_best_threshold": max(accuracy),
    }


def train(sequences, labels, fit, valid, config, keep, epochs, tokenizer_json, output, planned_epochs):
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    state = load_file(str(BASE / "model.safetensors"))
    model, model_config = load_pretrained(config, state, torch.tensor(keep))
    del state
    model.to(DEVICE)
    scaler = torch.amp.GradScaler("cuda", enabled=GPU)
    decay, plain, head = [], [], []
    for name, parameter in model.named_parameters():
        if name.startswith("words") and not GPU:
            parameter.requires_grad_(False)  # frozen on CPU only, to fit in a few GB of RAM
            continue
        (head if name.startswith("head") else plain if parameter.ndim == 1 or "norm" in name else decay).append(parameter)
    optimizer = torch.optim.AdamW([
        {"params": decay, "lr": ENCODER_LR, "weight_decay": 0.01},
        {"params": plain, "lr": ENCODER_LR, "weight_decay": 0.0},
        {"params": head, "lr": HEAD_LR, "weight_decay": 0.01},
    ], foreach=False)
    # The schedule is sized for planned_epochs; the final fit reuses the same one.
    total = planned_epochs * math.ceil(len(fit) / BATCH)
    warmup = total // 10
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: s / max(1, warmup) if s < warmup else max(0.0, (total - s) / max(1, total - warmup)))
    history, best, started = [], None, time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running, count = 0.0, 0
        plan = batches(sequences, fit, rng)
        for step, rows in enumerate(plan, 1):
            total_loss = 0.0
            size = max(1, MICRO_TOKENS // max(len(sequences[i]) for i in rows))
            for start in range(0, len(rows), size):  # gradient accumulation
                part = rows[start:start + size]
                ids, mask = pad([sequences[i] for i in part], DEVICE)
                target = torch.tensor(labels[part], dtype=torch.float32, device=DEVICE)
                with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=GPU):
                    loss = F.binary_cross_entropy_with_logits(model(ids, mask), target, reduction="sum") / len(rows)
                scaler.scale(loss).backward()
                total_loss += loss.item()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            running += total_loss
            count += 1
            if step % 50 == 0 or step == len(plan):
                print(f"epoch {epoch} step {step}/{len(plan)} loss {running / count:.4f} minutes {(time.time() - started) / 60:.1f}", flush=True)
                running, count = 0.0, 0
        record = {"epoch": epoch, "minutes": round((time.time() - started) / 60, 1)}
        model.eval()
        if valid is not None:
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=GPU):
                logits = logits_for(model, [sequences[i] for i in valid], DEVICE, 128 if GPU else 32).numpy()
            record.update(scores(logits, labels[valid]))
            print("validation", json.dumps(record), flush=True)
            if best is None or record["accuracy"] > best["accuracy"]:
                best = record
                save(output, model, dict(model_config, max_length=MAX_LENGTH, threshold=0.0), tokenizer_json)
                np.save(Path(output) / "validation_logits.npy", logits)
        else:
            save(output, model, dict(model_config, max_length=MAX_LENGTH, threshold=0.0), tokenizer_json)
        history.append(record)
    return history, best


def make_split(texts, labels):
    """One tenth for validation; near-duplicate prompts never cross the cut."""
    from sklearn.model_selection import StratifiedGroupKFold

    from data_protocol import stronger_groups

    groups, _ = stronger_groups(texts)
    fit, valid = next(StratifiedGroupKFold(10, shuffle=True, random_state=SEED).split(texts, labels, groups))
    assert not set(groups[fit]) & set(groups[valid])
    SPLIT.parent.mkdir(exist_ok=True)
    np.save(SPLIT, valid)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["prepare", "validate", "final"], required=True)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(6)

    with open("data/train.csv", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    texts = [r["text"] for r in rows]
    labels = np.array([int(r["label"]) for r in rows])
    # Preparation runs in its own process: the full tokenizer and the duplicate
    # grouping each need far more memory than training can spare.
    if args.stage == "prepare":
        make_split(texts, labels)
        _, tokenizer_json, keep = prune_tokenizer(texts)
        tokenizer = Tokenizer.from_str(tokenizer_json)
        CACHE.write_text(json.dumps({"tokenizer": tokenizer_json, "keep": keep,
                                     "sequences": tokenize(tokenizer, texts, MAX_LENGTH)}), encoding="utf-8")
        return
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    tokenizer_json, keep, sequences = cache["tokenizer"], cache["keep"], cache["sequences"]
    del cache, texts, rows
    config = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
    lengths = np.array([len(s) for s in sequences])
    print(f"device {DEVICE.type} vocabulary {len(keep)} mean tokens {lengths.mean():.1f} truncated {(lengths == MAX_LENGTH).mean():.3f}", flush=True)
    report = json.loads(REPORT.read_text()) if REPORT.exists() else {}

    if args.stage == "validate":
        # The grouping needs about 1 GB, so it runs once in its own process (--stage prepare).
        valid = np.load(SPLIT)
        fit = np.setdiff1d(np.arange(len(labels)), valid)
        history, best = train(sequences, labels, fit, valid, config, keep, args.epochs, tokenizer_json,
                              "artifacts/minilm_validate", args.epochs)
        report.update(base_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                      settings={"max_length": MAX_LENGTH, "batch": BATCH, "encoder_lr": ENCODER_LR, "head_lr": HEAD_LR,
                                "planned_epochs": args.epochs, "seed": SEED, "vocabulary": len(keep),
                                "device": DEVICE.type, "frozen_word_embeddings": not GPU},
                      split={"fit_rows": len(fit), "validation_rows": len(valid), "grouping": "data_protocol.stronger_groups"},
                      validation_history=history, selected_epoch=best["epoch"],
                      caveat="One split, also used to pick the epoch: slightly optimistic, not a hidden-test result.")
    else:
        selected = report["selected_epoch"]
        history, _ = train(sequences, labels, np.arange(len(labels)), None, config, keep, selected, tokenizer_json,
                           "models/minilm", report["settings"]["planned_epochs"])
        report["final_fit"] = {"rows": len(labels), "epochs": selected, "history": history}
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
