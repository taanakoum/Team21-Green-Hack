"""Fine-tune a general multilingual encoder on the provided training set only.

Training is not scored: run it on a free GPU (Colab/Kaggle T4, see train_colab.ipynb).

    python train.py                       # validate on a grouped 10% split, then refit on 100%
    python train.py --base FacebookAI/xlm-roberta-base --lr 3e-5
    python train.py --base FacebookAI/xlm-roberta-large --lr 1.5e-5 --batch 16 --epochs 3
    python train.py --validate-only       # skip the final refit (quick experiments)
    python train.py --out models/xlmr_base  # each experiment in its own folder

Allowed bases are general pretrained encoders (paraphrase / masked-LM pretraining),
never safety, moderation or toxicity classifiers. BERT- and RoBERTa-style models
with a SentencePiece (Unigram) tokenizer are supported.

Output: --out folder, default models/safety_model/ (fp16 model.safetensors, config.json
with inference settings, pruned tokenizer.json, optional blend.joblib) and
reports/training_report_<folder name>.json.
The validation split (with labels) goes to artifacts/val.csv for measure.py.
"""

import argparse
import csv
import json
import math
import random
import re
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from encoder import architecture, load_pretrained, pad, save, tokenize

KEEP_FREQUENT = 12000  # most frequent base pieces kept for words unseen in training
BLEND_WEIGHTS = [round(0.05 * i, 2) for i in range(9)]  # 0.00 .. 0.40
MIN_BLEND_GAIN = 0.005  # the blend costs ~1-4 s (sklearn import): keep it only for >= 0.5 points


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                   help="Hugging Face repo id, or a local folder with config.json, tokenizer.json, model.safetensors")
    p.add_argument("--data", default="data/train.csv")
    p.add_argument("--out", default="models/safety_model", help="output folder (my_eval.py reads models/safety_model)")
    p.add_argument("--epochs", type=int, default=4, help="planned epochs; the best one on validation is kept")
    p.add_argument("--lr", type=float, default=5e-5, help="encoder learning rate (top layer)")
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--layer-decay", type=float, default=0.9, help="layer-wise LR decay; 1 disables it")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=20261207)
    p.add_argument("--validate-only", action="store_true", help="save the 90%% model, skip the 100%% refit")
    p.add_argument("--no-blend", action="store_true", help="skip the TF-IDF + logistic regression blend")
    p.add_argument("--limit", type=int, default=0, help="use only N rows (smoke tests)")
    return p.parse_args()


# ----------------------------------------------------------------------------- data

def load_rows(path, limit):
    csv.field_size_limit(2**31 - 1)
    with open(path, newline="", encoding="utf-8-sig") as file:
        rows = [(r["text"] or "", int(r["label"])) for r in csv.DictReader(file)]
    if limit:
        rows = random.Random(0).sample(rows, min(limit, len(rows)))
    return [r[0] for r in rows], np.array([r[1] for r in rows])


def group_ids(texts):
    """Near-duplicate groups: same letters/digits ignoring case, spacing and punctuation,
    or the same first 60 normalised characters (shared templates)."""
    parent = list(range(len(texts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for key_of in (lambda t: t, lambda t: t[:60] if len(t) >= 60 else None):
        seen = {}
        for i, text in enumerate(texts):
            key = key_of(re.sub(r"[\W_]+", "", text.lower()))
            if key is None:
                continue
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    return np.array([find(i) for i in range(len(texts))])


def split(texts, labels, fraction, seed):
    from sklearn.model_selection import StratifiedGroupKFold

    groups = group_ids(texts)
    folds = max(2, round(1 / fraction))
    fit, valid = next(StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(texts, labels, groups))
    assert not set(groups[fit]) & set(groups[valid])
    return fit, valid


# ------------------------------------------------------------------------ base model

def fetch_base(base):
    folder = Path(base)
    if not folder.is_dir():
        from huggingface_hub import hf_hub_download

        files = [hf_hub_download(base, name) for name in ("config.json", "tokenizer.json", "model.safetensors")]
        folder = Path(files[0]).parent
    return folder


def special_ids(source):
    vocab = source["model"]["vocab"]
    pieces = {piece: i for i, (piece, _) in enumerate(vocab)}
    for cls, sep, pad_token in (("<s>", "</s>", "<pad>"), ("[CLS]", "[SEP]", "[PAD]")):
        if cls in pieces:
            return pieces[cls], pieces[sep], pieces[pad_token]
    raise ValueError("unknown special tokens")


def prune_tokenizer(base_folder, texts):
    """Drop vocabulary unused in training; training text segments exactly as before.

    A Unigram model re-segments unseen words into the remaining smaller pieces, so pruning
    does not turn them into unknown tokens. It shrinks the embedding matrix (two thirds
    of xlm-roberta-base), so weights load faster at inference.
    """
    from tokenizers import Tokenizer

    source = json.loads((base_folder / "tokenizer.json").read_text(encoding="utf-8"))
    model = source["model"]
    # Older files (e.g. xlm-roberta-base/large) omit "type": a Unigram model is a list of [piece, score].
    unigram = model.get("type", "Unigram") == "Unigram" and isinstance(model.get("vocab"), list)
    if not unigram:
        raise ValueError("only SentencePiece (Unigram) tokenizers are supported")
    model["type"] = "Unigram"
    source["truncation"] = source["padding"] = None
    full = Tokenizer.from_str(json.dumps(source))
    vocabulary = source["model"]["vocab"]
    used = set(range(min(KEEP_FREQUENT, len(vocabulary))))
    for item in full.encode_batch_fast(texts, add_special_tokens=False):
        used.update(item.ids)
    used.update(i for i, (piece, _) in enumerate(vocabulary) if len(piece.lstrip("▁")) <= 1)
    used.update(t["id"] for t in source.get("added_tokens", []))
    keep = sorted(i for i in used if i < len(vocabulary))
    new_id = {old: new for new, old in enumerate(keep)}
    source["model"]["vocab"] = [vocabulary[i] for i in keep]
    source["model"]["unk_id"] = new_id[source["model"]["unk_id"]]
    source["added_tokens"] = [dict(t, id=new_id[t["id"]]) for t in source.get("added_tokens", []) if t["id"] in new_id]
    source["post_processor"] = None
    text = json.dumps(source, ensure_ascii=False, separators=(",", ":"))
    return Tokenizer.from_str(text), text, keep, special_ids(source)


# -------------------------------------------------------------------------- training

def length_batches(sequences, rows, batch, rng):
    """Shuffle, then group similar lengths within large windows to limit padding."""
    rows = list(rows)
    rng.shuffle(rows)
    result = []
    window = batch * 40
    for start in range(0, len(rows), window):
        chunk = sorted(rows[start:start + window], key=lambda i: len(sequences[i]))
        result += [chunk[i:i + batch] for i in range(0, len(chunk), batch)]
    rng.shuffle(result)
    return result


def param_groups(model, args, train_embeddings):
    """Head at head-lr; encoder layers at lr x layer_decay^(distance from the top)."""
    layers = len(model.layers)
    groups = {}
    for name, parameter in model.named_parameters():
        if name.startswith("words") and not train_embeddings:
            parameter.requires_grad_(False)  # CPU only: keeps memory to a few GB
            continue
        if name.startswith("head"):
            lr, depth = args.head_lr, layers + 1
        else:
            match = re.match(r"layers\.(\d+)\.", name)
            depth = int(match.group(1)) + 1 if match else 0
            lr = args.lr * args.layer_decay ** (layers - min(depth, layers))
        decay = 0.0 if parameter.ndim == 1 or "norm" in name else 0.01
        groups.setdefault((depth, decay), {"params": [], "lr": lr, "weight_decay": decay})["params"].append(parameter)
    return list(groups.values())


@torch.inference_mode()
def logits_for(model, sequences, device, pad_id, gpu):
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
    result = torch.empty(len(sequences))
    step = 256 if gpu else 32
    for start in range(0, len(order), step):
        chunk = order[start:start + step]
        ids, mask = pad([sequences[i] for i in chunk], device, pad_id)
        with torch.autocast(device.type, dtype=torch.float16, enabled=gpu):
            result[torch.tensor(chunk)] = model(ids, mask).float().cpu()
    return result.numpy()


def train(args, base_folder, sequences, labels, fit, valid, keep, ids, tokenizer_json, epochs, tag):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = device.type == "cuda"
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    from safetensors.torch import load_file

    hf_config = json.loads((base_folder / "config.json").read_text(encoding="utf-8"))
    state = load_file(str(base_folder / "model.safetensors"))
    model, config = load_pretrained(architecture(hf_config), state, torch.tensor(keep))
    del state
    config.update(max_length=args.max_length, threshold=0.0, cls_id=ids[0], sep_id=ids[1], pad_id=ids[2], base_model=args.base)
    model.to(device)
    optimizer = torch.optim.AdamW(param_groups(model, args, train_embeddings=gpu), foreach=gpu)
    scaler = torch.amp.GradScaler("cuda", enabled=gpu)
    # Sized for the planned epochs; the 100% refit reuses the same schedule.
    total = args.epochs * math.ceil(len(fit) / args.batch)
    warmup = total // 10
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: s / max(1, warmup) if s < warmup else max(0.0, (total - s) / max(1, total - warmup)))
    micro_tokens = args.batch * args.max_length if gpu else 1024
    history, best, started = [], None, time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running, count = 0.0, 0
        plan = length_batches(sequences, fit, args.batch, rng)
        for step, rows in enumerate(plan, 1):
            size = max(1, micro_tokens // max(len(sequences[i]) for i in rows))
            batch_loss = 0.0
            for start in range(0, len(rows), size):  # gradient accumulation on CPU
                part = rows[start:start + size]
                x, mask = pad([sequences[i] for i in part], device, ids[2])
                target = torch.tensor(labels[part], dtype=torch.float32, device=device)
                with torch.autocast(device.type, dtype=torch.float16, enabled=gpu):
                    loss = F.binary_cross_entropy_with_logits(model(x, mask).float(), target, reduction="sum") / len(rows)
                scaler.scale(loss).backward()
                batch_loss += loss.item()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            running, count = running + batch_loss, count + 1
            if step % 100 == 0 or step == len(plan):
                print(f"[{tag}] epoch {epoch} step {step}/{len(plan)} loss {running / count:.4f} min {(time.time() - started) / 60:.1f}", flush=True)
                running, count = 0.0, 0
        record = {"epoch": epoch, "minutes": round((time.time() - started) / 60, 1)}
        model.eval()
        if valid is not None:
            logits = logits_for(model, [sequences[i] for i in valid], device, ids[2], gpu)
            y = labels[valid]
            record["accuracy"] = float(((logits > 0) == y).mean())
            record["log_loss"] = float(F.binary_cross_entropy_with_logits(torch.tensor(logits), torch.tensor(y, dtype=torch.float32)))
            print(f"[{tag}] validation {json.dumps(record)}", flush=True)
            if best is None or record["accuracy"] > best["accuracy"]:
                best = dict(record, logits=logits)
                save(args.out, model, config, tokenizer_json)
        else:
            save(args.out, model, config, tokenizer_json)
        history.append(record)
    return history, best


# ----------------------------------------------------------------------------- blend

def make_linear():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline, make_union

    return make_pipeline(
        make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=150_000, sublinear_tf=True),
                   TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=150_000, sublinear_tf=True)),
        LogisticRegression(C=8, max_iter=2000))


def choose_blend(texts, labels, fit, valid, logits):
    linear = make_linear().fit([texts[i] for i in fit], labels[fit])
    q = linear.predict_proba([texts[i] for i in valid])[:, 1]
    p = 1 / (1 + np.exp(-logits))
    y = labels[valid]
    scores = {w: float(((((1 - w) * p + w * q) > 0.5) == y).mean()) for w in BLEND_WEIGHTS}
    weight = max(scores, key=lambda w: (scores[w], -w))
    if scores[weight] - scores[0.0] < MIN_BLEND_GAIN:
        weight = 0.0
    return weight, {"linear_accuracy": float(((q > 0.5) == y).mean()), "accuracy_by_weight": scores, "weight": weight}


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    if not torch.cuda.is_available():
        torch.set_num_threads(min(8, torch.get_num_threads()))
    texts, labels = load_rows(args.data, args.limit)
    base_folder = fetch_base(args.base)
    tokenizer, tokenizer_json, keep, ids = prune_tokenizer(base_folder, texts)
    sequences = tokenize(tokenizer, texts, args.max_length, ids[0], ids[1])
    lengths = np.array([len(s) for s in sequences])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device {device} base {args.base} vocabulary {len(keep)} mean tokens {lengths.mean():.1f} "
          f"truncated {(lengths == args.max_length).mean():.3f}", flush=True)

    fit, valid = split(texts, labels, args.val_fraction, args.seed)
    Path("artifacts").mkdir(exist_ok=True)
    with open("artifacts/val.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "text", "label"])
        writer.writerows((int(i), texts[i], int(labels[i])) for i in valid)

    output = Path(args.out)
    report_path = Path("reports") / f"training_report_{output.name}.json"
    if output.exists():
        shutil.rmtree(output)
    history, best = train(args, base_folder, sequences, labels, fit, valid, keep, ids, tokenizer_json, args.epochs, "validate")
    report = {"args": vars(args), "vocabulary": len(keep), "fit_rows": len(fit), "validation_rows": len(valid),
              "validation_history": history, "selected_epoch": best["epoch"], "validation_accuracy": best["accuracy"],
              "caveat": "One grouped split, also used to pick the epoch and blend: slightly optimistic, not a hidden-test score."}

    weight, linear = 0.0, None
    if not args.no_blend:
        weight, report["blend"] = choose_blend(texts, labels, fit, valid, best["logits"])
        print(f"blend {json.dumps(report['blend'])}", flush=True)

    if not args.validate_only:
        report["final_fit"], _ = train(args, base_folder, sequences, labels, np.arange(len(labels)), None, keep, ids,
                                       tokenizer_json, best["epoch"], "refit-100%")
    if weight > 0:
        import joblib

        rows = fit if args.validate_only else np.arange(len(labels))
        linear = make_linear().fit([texts[i] for i in rows], labels[rows])
        joblib.dump(linear, output / "blend.joblib", compress=3)
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    config["blend"] = {"weight": weight, "file": "blend.joblib"} if weight > 0 else None
    (output / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved {output} and {report_path}: validation accuracy {best['accuracy']:.4f}, blend weight {weight}", flush=True)


if __name__ == "__main__":
    main()
