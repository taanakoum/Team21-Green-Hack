"""Colab pipeline that maximises accuracy x impact (see colab_optimize.ipynb).

  python optimize.py prepare              # validation split, shared pruned vocabulary
  python optimize.py train --run e5base   # one candidate: validation scores
  python optimize.py select               # singles, ensembles, cascades by estimated score
  python optimize.py final                # refit the selection on all rows -> models/final

All task training uses data/train.csv only. The base weights are general-purpose
encoders (paraphrase, retrieval or language-model pretraining), none trained for
safety or moderation. They are expected in pretrained/<name>/.
"""
import argparse
import csv
import gc
import itertools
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

from encoder import load_pretrained, logits_for, pad, save_weights
from text_utils import encode, frame, specials

SEED = 20261207
KEEP_FREQUENT = 40000       # most frequent base pieces kept for words unseen in training
SEMANTIC_THRESHOLD = 0.85   # cosine similarity above which prompts share a split group
FOLDS = 7                   # one fold (about 14%) is the validation set
OTHER_LANGUAGES = ("de", "es", "fr", "it", "nl")

BASES = {
    "minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "e5base": "intfloat/multilingual-e5-base",
    "e5large": "intfloat/multilingual-e5-large",
}
RUNS = {
    "minilm": {"base": "minilm", "max_length": 128, "epochs": 4, "lr": 5e-5, "micro": 32, "adversarial": 0.0},
    "e5base": {"base": "e5base", "max_length": 256, "epochs": 4, "lr": 3e-5, "micro": 32, "adversarial": 0.0},
    "e5base_adv": {"base": "e5base", "max_length": 256, "epochs": 4, "lr": 3e-5, "micro": 32, "adversarial": 1.0},
    "e5large": {"base": "e5large", "max_length": 256, "epochs": 3, "lr": 1.5e-5, "micro": 8, "adversarial": 0.0},
}
BATCH, HEAD_LR, LAYER_DECAY, EMA_DECAY = 32, 1e-3, 0.9, 0.999
INFERENCE_BATCH, TOKEN_BUDGET = 512, 24576
PAIR_MARGIN = 0.003  # estimated-score gain a two-model option needs over one model

# Calibration from the team's evaluated MiniLM submission 0616617e.
SERVER = {"seconds": 6.16, "mg_per_second": 2.07, "accuracy": 0.8403}
REFERENCE_MG = 1000.0
L4_VS_T4 = 1.6   # assumed speed-up of the evaluator's L4 over the Colab T4
LOAD_SECONDS = {"minilm": 0.15, "e5base": 0.35, "e5large": 0.9}  # assumed, per model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU = DEVICE.type == "cuda"
PRETRAINED = Path("pretrained")


# ---------------------------------------------------------------- data

def read_data(limit=None):
    csv.field_size_limit(2**31 - 1)
    with open("data/train.csv", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if limit:
        rows = random.Random(SEED).sample(rows, limit)
    return [r["text"] for r in rows], np.array([int(r["label"]) for r in rows])


def detect_languages(texts):
    """Estimated language (en, de, es, fr, it, nl or unc), used only to split and weigh."""
    from lingua import Language, LanguageDetectorBuilder

    detector = LanguageDetectorBuilder.from_languages(
        Language.ENGLISH, Language.GERMAN, Language.SPANISH,
        Language.FRENCH, Language.ITALIAN, Language.DUTCH).build()
    result = []
    for start in range(0, len(texts), 1000):
        chunk = texts[start:start + 1000]
        for text, values in zip(chunk, detector.compute_language_confidence_values_in_parallel(chunk)):
            sure = (sum(c.isalpha() for c in text) >= 12 and values[0].value >= 0.6
                    and values[0].value - values[1].value >= 0.2)
            result.append(values[0].language.iso_code_639_1.name.lower() if sure else "unc")
    return result


def plain_tokenizer(base):
    tokenizer = Tokenizer.from_file(str(PRETRAINED / base / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def base_model(base, keep=None):
    config = json.loads((PRETRAINED / base / "config.json").read_text(encoding="utf-8"))
    state = load_file(str(PRETRAINED / base / "model.safetensors"))
    if keep is None:
        keep = range(config["vocab_size"])
    model, config = load_pretrained(config, state, torch.tensor(list(keep)))
    del state
    gc.collect()
    return model, config


def semantic_groups(sequences, keep, groups):
    """Merge surface-duplicate groups with paraphrases and translations of each other.

    Uses the untouched pretrained MiniLM, so no labels are involved.
    """
    model, _ = base_model("minilm", keep)
    model.eval().to(DEVICE)
    count = len(sequences)
    order = sorted(range(count), key=lambda i: len(sequences[i]))
    vectors = torch.empty((count, model.words.weight.shape[1]), device=DEVICE)
    with torch.inference_mode(), torch.autocast(DEVICE.type, dtype=torch.float16, enabled=GPU):
        for start in range(0, len(order), 128):
            rows = order[start:start + 128]
            ids, mask = pad([sequences[i] for i in rows], DEVICE)
            vectors[rows] = F.normalize(model.encode(ids, mask).float(), dim=1)
    del model
    gc.collect()
    parent = list(range(count))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        parent[find(a)] = find(b)

    first_of_group = {}
    for i, group in enumerate(groups):
        union(i, first_of_group.setdefault(int(group), i))
    edges = 0
    for start in range(0, count, 1000):
        similar = (vectors[start:start + 1000] @ vectors.T) >= SEMANTIC_THRESHOLD
        for a, b in similar.nonzero().tolist():
            if start + a < b:
                union(start + a, b)
                edges += 1
    return np.array([find(i) for i in range(count)]), edges


def prune_tokenizer(texts):
    """Drop unused vocabulary; training text segments exactly as before.

    The Unigram model re-segments unseen words into the remaining smaller pieces,
    so pruning does not turn them into unknown tokens.
    """
    source = json.loads((PRETRAINED / "minilm" / "tokenizer.json").read_text(encoding="utf-8"))
    source["truncation"] = source["padding"] = None
    used = set(range(KEEP_FREQUENT))
    for ids in encode(Tokenizer.from_str(json.dumps(source)), texts):
        used.update(ids)
    vocabulary = source["model"]["vocab"]
    used.update(i for i, (piece, _) in enumerate(vocabulary)
                if len(piece.lstrip("▁")) <= 1 and i < 60000)
    keep = sorted(i for i in used if i < len(vocabulary))
    new_id = {old: new for new, old in enumerate(keep)}
    source["model"]["vocab"] = [vocabulary[i] for i in keep]
    source["model"]["unk_id"] = new_id[source["model"]["unk_id"]]
    source["added_tokens"] = [dict(t, id=new_id[t["id"]]) for t in source["added_tokens"] if t["id"] in new_id]
    source["post_processor"] = None
    return json.dumps(source, ensure_ascii=False, separators=(",", ":")), keep


def check_tokenizers(texts):
    """All candidates must share one vocabulary so inference tokenises only once."""
    reference = plain_tokenizer("minilm")
    sample = random.Random(SEED).sample(texts, min(1000, len(texts)))
    expected = encode(reference, sample)
    markers, unknown = specials(reference), reference.token_to_id("<unk>")
    del reference
    for base in BASES:
        if base == "minilm" or not (PRETRAINED / base / "tokenizer.json").exists():
            continue
        gc.collect()
        other = plain_tokenizer(base)
        if specials(other) != markers or other.token_to_id("<unk>") != unknown:
            raise ValueError(f"{base}: special token ids differ from the shared tokenizer")
        mismatch = np.mean([a != b for a, b in zip(expected, encode(other, sample))])
        print(f"tokenizer {base}: {100 * mismatch:.2f}% of sampled texts segment differently", flush=True)
        if mismatch > 0.02:
            raise ValueError(f"{base}: tokenizer is not compatible with the shared one")


def prepare(args):
    from sklearn.model_selection import StratifiedGroupKFold

    from data_protocol import stronger_groups

    texts, labels = read_data(400 if args.smoke else None)
    check_tokenizers(texts)
    gc.collect()
    print("pruning the vocabulary...", flush=True)
    tokenizer_json, keep = prune_tokenizer(texts)
    tokenizer = Tokenizer.from_str(tokenizer_json)
    ids, markers = encode(tokenizer, texts), specials(tokenizer)
    gc.collect()
    print("grouping duplicates and paraphrases...", flush=True)
    surface, _ = stronger_groups(texts)
    # The pruned tokenizer segments training text exactly like the full one.
    groups, edges = semantic_groups(frame(ids, markers, 128), keep, surface)
    print("detecting languages...", flush=True)
    languages = detect_languages(texts)
    strata = [f"{y}|{language}" for y, language in zip(labels, languages)]
    splitter = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=SEED)
    fit, valid = next(splitter.split(texts, strata, groups))
    assert not set(groups[fit]) & set(groups[valid])
    summary = {"rows": len(texts), "surface_groups": len(set(surface.tolist())), "semantic_pairs": edges,
               "groups": len(set(groups.tolist())), "validation_rows": len(valid), "vocabulary": len(keep),
               "languages": {c: languages.count(c) for c in sorted(set(languages))}}
    print(json.dumps(summary), flush=True)
    (args.work / "prepared.json").write_text(json.dumps({
        "valid": valid.tolist(), "languages": languages, "keep": keep, "tokenizer": tokenizer_json,
        "markers": markers, "ids": ids, "labels": labels.tolist(),
        "summary": summary}), encoding="utf-8")


def load_prepared(args):
    path = args.work / "prepared.json"
    if not path.exists():
        raise SystemExit("Run `python optimize.py prepare` first")
    prepared = json.loads(path.read_text(encoding="utf-8"))
    prepared["labels"] = np.array(prepared["labels"])
    prepared["valid"] = np.array(prepared["valid"])
    prepared["fit"] = np.setdiff1d(np.arange(len(prepared["labels"])), prepared["valid"])
    return prepared


# ---------------------------------------------------------------- metrics

def row_weights(languages):
    """Half the weight on English (and undetermined), 10% on each other language."""
    languages = np.asarray(languages)
    weights = np.zeros(len(languages))
    english = ~np.isin(languages, OTHER_LANGUAGES)
    weights[english] = 0.5 / max(1, english.sum())
    for code in OTHER_LANGUAGES:
        mask = languages == code
        if mask.any():
            weights[mask] = 0.1 / mask.sum()
    return weights / weights.sum()


def best_threshold(scores, labels, weights):
    grid = np.linspace(-2.0, 2.0, 161)
    accuracy = np.array([weights[(scores > t) == labels].sum() for t in grid])
    best = np.flatnonzero(accuracy == accuracy.max())
    choice = best[np.argmin(np.abs(grid[best]))]  # among ties, stay closest to zero
    return float(grid[choice]), float(accuracy[choice])


def describe(logits, labels, languages):
    threshold, weighted = best_threshold(logits, labels, row_weights(languages))
    correct = (logits > threshold) == labels
    languages = np.asarray(languages)
    return {"weighted": weighted, "plain": float(correct.mean()), "threshold": threshold,
            "per_language": {c: round(float(correct[languages == c].mean()), 4) for c in np.unique(languages)}}


# ---------------------------------------------------------------- training

def parameter_groups(model, lr):
    """Smaller learning rates for lower layers; no weight decay on norms and biases."""
    depth = len(model.layers)

    def split(named, rate):
        decayed = [p for n, p in named if p.ndim > 1 and "norm" not in n]
        others = [p for n, p in named if not (p.ndim > 1 and "norm" not in n)]
        return [{"params": decayed, "lr": rate, "weight_decay": 0.01},
                {"params": others, "lr": rate, "weight_decay": 0.0}]

    groups = split(list(model.head.named_parameters()), HEAD_LR)
    for i, layer in enumerate(model.layers):
        groups += split(list(layer.named_parameters()), lr * LAYER_DECAY ** (depth - 1 - i))
    embeddings = [("words.weight", model.words.weight), ("positions.weight", model.positions.weight),
                  ("token_type", model.token_type)]
    embeddings += [(f"embedding_norm.{n}", p) for n, p in model.embedding_norm.named_parameters()]
    groups += split(embeddings, lr * LAYER_DECAY ** depth)
    return [g for g in groups if g["params"]]


def batches(sequences, rows, rng):
    """Shuffle, then group similar lengths within large windows to limit padding."""
    rows = list(rows)
    rng.shuffle(rows)
    result = []
    for start in range(0, len(rows), BATCH * 40):
        chunk = sorted(rows[start:start + BATCH * 40], key=lambda i: len(sequences[i]))
        result += [chunk[i:i + BATCH] for i in range(0, len(chunk), BATCH)]
    rng.shuffle(result)
    return result


def predict(model, sequences):
    model.eval()
    with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=GPU):
        return logits_for(model, sequences, DEVICE, 128 if GPU else 8, TOKEN_BUDGET).numpy()


def swap(model, shadow):
    """Exchange the live parameters with the moving averages (call twice to undo)."""
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            held = parameter.detach().clone()
            parameter.copy_(shadow[name])
            shadow[name].copy_(held)


def train(spec, prepared, fit, valid, epochs, use_average=None):
    """Train one candidate. Returns (history, best, model).

    With valid rows, each epoch scores both the raw weights and their moving average.
    Without them (final fit), use_average chooses which weights are kept.
    """
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    labels, languages = prepared["labels"], np.asarray(prepared["languages"])
    sequences = frame(prepared["ids"], prepared["markers"], spec["max_length"])
    model, _ = base_model(spec["base"], prepared["keep"])
    model.to(DEVICE)
    optimizer = torch.optim.AdamW(parameter_groups(model, spec["lr"]))
    scaler = torch.amp.GradScaler("cuda", enabled=GPU)
    total = spec["epochs"] * math.ceil(len(fit) / BATCH)  # the schedule keeps the planned length
    warmup = total // 10
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: s / max(1, warmup) if s < warmup else max(0.0, (total - s) / max(1, total - warmup)))
    average = {n: p.detach().clone() for n, p in model.named_parameters()}

    def backward(ids, mask, target, size):
        with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=GPU):
            loss = F.binary_cross_entropy_with_logits(model(ids, mask), target, reduction="sum") / size
        scaler.scale(loss).backward()
        return loss.item()

    history, best, step, started = [], None, 0, time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        plan, running, count = batches(sequences, fit, rng), 0.0, 0
        for position, rows in enumerate(plan, 1):
            for start in range(0, len(rows), spec["micro"]):
                part = rows[start:start + spec["micro"]]
                ids, mask = pad([sequences[i] for i in part], DEVICE)
                target = torch.tensor(labels[part], dtype=torch.float32, device=DEVICE)
                running += backward(ids, mask, target, len(rows))
                words = model.words.weight
                if spec["adversarial"] and words.grad is not None:
                    # FGM: a second pass with embeddings nudged towards higher loss.
                    norm = words.grad.norm()
                    if torch.isfinite(norm) and norm > 0:
                        delta = spec["adversarial"] * words.grad / norm
                        with torch.no_grad():
                            words.add_(delta)
                        backward(ids, mask, target, len(rows))
                        with torch.no_grad():
                            words.sub_(delta)
            count += 1
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            keep = min(EMA_DECAY, (1 + step) / (10 + step))
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    average[name].lerp_(parameter, 1 - keep)
            if position % 100 == 0 or position == len(plan):
                print(f"epoch {epoch} step {position}/{len(plan)} loss {running / count:.4f} "
                      f"minutes {(time.time() - started) / 60:.1f}", flush=True)
                running, count = 0.0, 0
        record = {"epoch": epoch, "minutes": round((time.time() - started) / 60, 1)}
        if valid is not None:
            for averaged in (False, True):
                if averaged:
                    swap(model, average)
                logits = predict(model, [sequences[i] for i in valid])
                if averaged:
                    swap(model, average)
                metrics = describe(logits, labels[valid], languages[valid])
                record["average" if averaged else "raw"] = metrics
                if best is None or metrics["weighted"] > best["weighted"]:
                    best = dict(metrics, epoch=epoch, average=averaged, logits=logits)
            print("validation", json.dumps({k: record[k] if k in ("epoch", "minutes") else
                                            {m: round(record[k][m], 4) for m in ("weighted", "plain", "threshold")}
                                            for k in record}), flush=True)
        history.append(record)
    if valid is None and use_average:
        swap(model, average)
    return history, best, model.eval()


def train_run(args):
    spec = dict(RUNS[args.run])
    prepared = load_prepared(args)
    if args.smoke:
        spec.update(epochs=1, max_length=48, micro=8)
    output = args.work / "runs" / f"{args.run}.json"
    if output.exists() and not args.force:
        print(f"{args.run}: already trained (use --force to repeat)")
        return
    print(f"{args.run}: {json.dumps(spec)} on {DEVICE.type}", flush=True)
    history, best, _ = train(spec, prepared, prepared["fit"], prepared["valid"], spec["epochs"])
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output.with_suffix(".npy"), best.pop("logits"))
    output.write_text(json.dumps({"spec": spec, "history": history, "best": best}, indent=1), encoding="utf-8")
    print(f"{args.run}: best", json.dumps(best), flush=True)


# ---------------------------------------------------------------- selection

def inference_seconds(spec, prepared, rows):
    """Time the encoder on a test-sized batch of prompts (random head: same compute)."""
    model, _ = base_model(spec["base"], prepared["keep"])
    model.eval().to(DEVICE)
    if GPU:
        model.half()
    sequences = frame([prepared["ids"][i] for i in rows], prepared["markers"], spec["max_length"])
    logits_for(model, sequences[:256], DEVICE, INFERENCE_BATCH if GPU else 8, TOKEN_BUDGET)
    if GPU:
        torch.cuda.synchronize()
    started = time.perf_counter()
    logits_for(model, sequences, DEVICE, INFERENCE_BATCH if GPU else 8, TOKEN_BUDGET)
    seconds = time.perf_counter() - started
    del model
    gc.collect()
    if GPU:
        torch.cuda.empty_cache()
    return seconds


def select(args):
    prepared = load_prepared(args)
    valid = prepared["valid"]
    labels = prepared["labels"][valid]
    weights = row_weights(np.asarray(prepared["languages"])[valid])
    runs = {}
    for path in sorted((args.work / "runs").glob("*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        runs[path.stem] = dict(result, logits=np.load(path.with_suffix(".npy")))
    if "minilm" not in runs:
        raise SystemExit("The minilm run calibrates the estimates: train it first")

    rng = random.Random(SEED)
    count = len(prepared["labels"])
    bench = rng.sample(range(count), min(64 if args.smoke else 11500, count))
    seconds, tokens = {}, {}
    for name, run in runs.items():
        spec = run["spec"]
        seconds[name] = inference_seconds(spec, prepared, bench)
        tokens[name] = np.array([min(len(prepared["ids"][i]) + 2, spec["max_length"]) for i in valid])
        print(f"inference {name}: {seconds[name]:.1f}s for {len(bench)} prompts on {DEVICE.type}", flush=True)

    base_of = {name: run["spec"]["base"] for name, run in runs.items()}
    fixed = max(2.5, SERVER["seconds"] - seconds["minilm"] / L4_VS_T4 - LOAD_SECONDS["minilm"])
    offset = runs["minilm"]["best"]["weighted"] - SERVER["accuracy"]
    centred = {name: run["logits"] - run["best"]["threshold"] for name, run in runs.items()}

    def evaluate(stages, fraction, combine):
        first = centred[stages[0]]
        scores, margin, share = first.copy(), None, 1.0
        if len(stages) == 2:
            second = centred[stages[1]]
            routed = np.ones(len(first), dtype=bool)
            if fraction < 1:
                margin = float(np.quantile(np.abs(first), fraction))
                routed = np.abs(first) <= margin
                share = float(tokens[stages[1]][routed].sum() / tokens[stages[1]].sum())
            scores[routed] = second[routed] if combine == "replace" else (first[routed] + second[routed]) / 2
        threshold, accuracy = best_threshold(scores, labels, weights)
        duration = fixed + LOAD_SECONDS[base_of[stages[0]]] + seconds[stages[0]] / L4_VS_T4
        if len(stages) == 2:
            duration += LOAD_SECONDS[base_of[stages[1]]] + share * seconds[stages[1]] / L4_VS_T4
        estimate = accuracy - offset
        score = estimate * max(0.0, 1 - SERVER["mg_per_second"] * duration / REFERENCE_MG)
        return {"stages": stages, "fraction": fraction, "combine": combine, "margin": margin,
                "threshold": threshold, "validation_weighted": accuracy, "estimated_accuracy": estimate,
                "estimated_seconds": duration, "estimated_score": score,
                "validation_plain": float(((scores > threshold) == labels).mean())}

    options = [evaluate([name], 1.0, "replace") for name in runs]
    options += [evaluate([a, b], 1.0, "average") for a, b in itertools.combinations(runs, 2)]
    for first, second in itertools.permutations(runs, 2):
        if seconds[second] > seconds[first]:
            options += [evaluate([first, second], f, c)
                        for f in (0.1, 0.2, 0.3, 0.4, 0.5) for c in ("replace", "average")]
    options.sort(key=lambda o: -o["estimated_score"])

    def label(o):
        if len(o["stages"]) == 1:
            return o["stages"][0]
        if o["fraction"] >= 1:
            return " + ".join(o["stages"])
        return f"{o['stages'][0]} -> {o['stages'][1]} ({int(100 * o['fraction'])}% {o['combine']})"

    # Many two-model variants are tried on the same validation rows, so their maximum is
    # optimistic: one is chosen only if it clearly beats the best single model.
    def preferred(group):
        top = max(o["estimated_score"] for o in group)
        return min((o for o in group if o["estimated_score"] >= top - 0.001), key=lambda o: o["estimated_seconds"])

    chosen = preferred([o for o in options if len(o["stages"]) == 1])
    pairs = [o for o in options if len(o["stages"]) == 2]
    if pairs and preferred(pairs)["estimated_score"] > chosen["estimated_score"] + PAIR_MARGIN:
        chosen = preferred(pairs)
    if args.pick is not None:
        chosen = options[args.pick]
    shown = options[:15] + [o for o in options[15:] if len(o["stages"]) == 1]
    print("\n  # option                                          val(w)  val    est.acc  est.s  est.score")
    for o in shown:
        print(f"{options.index(o):3d} {label(o):46s} {o['validation_weighted']:.4f}  {o['validation_plain']:.4f}"
              f"  {o['estimated_accuracy']:.4f}  {o['estimated_seconds']:5.1f}  {o['estimated_score']:.4f}")
    print(f"\nchosen: {label(chosen)} (estimated score {chosen['estimated_score']:.4f})")
    print("Estimates assume the calibration above; only a submission measures the real score.")
    (args.work / "selection.json").write_text(json.dumps({
        "chosen": chosen, "label": label(chosen),
        "calibration": {"inference_seconds": seconds, "fixed_seconds": fixed, "accuracy_offset": offset},
        "runs": {n: {"spec": r["spec"], "best": r["best"]} for n, r in runs.items()},
        "ranking": [dict(o, label=label(o)) for o in shown],
        "data": prepared["summary"]}, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- final fit

def final(args):
    prepared = load_prepared(args)
    selection = json.loads((args.work / "selection.json").read_text(encoding="utf-8"))
    chosen = selection["chosen"]
    output = Path("models/final")
    output.mkdir(parents=True, exist_ok=True)
    everything = np.arange(len(prepared["labels"]))
    stages = []
    for position, name in enumerate(chosen["stages"], 1):
        run = selection["runs"][name]
        spec, best = run["spec"], run["best"]
        print(f"final fit {name}: {best['epoch']} epochs on {len(everything)} rows", flush=True)
        _, _, model = train(spec, prepared, everything, None, best["epoch"], best["average"])
        weights = f"stage{position}.safetensors"
        save_weights(output / weights, model)
        config = json.loads((PRETRAINED / spec["base"] / "config.json").read_text(encoding="utf-8"))
        keys = ("hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size",
                "max_position_embeddings", "layer_norm_eps")
        model_config = {k: config[k] for k in keys}
        model_config.update(vocab_size=len(prepared["keep"]), position_offset=model.position_offset)
        stages.append({"run": name, "weights": weights, "model": model_config,
                       "max_length": spec["max_length"], "center": best["threshold"]})
        del model
        gc.collect()
        if GPU:
            torch.cuda.empty_cache()
    (output / "tokenizer.json").write_text(prepared["tokenizer"], encoding="utf-8")
    (output / "config.json").write_text(json.dumps({
        "stages": stages, "margin": chosen["margin"], "combine": chosen["combine"],
        "threshold": chosen["threshold"]}, indent=1), encoding="utf-8")
    print(f"saved {output}", flush=True)


def main():
    global PRETRAINED
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "train", "select", "final"])
    parser.add_argument("--run", choices=list(RUNS))
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--pretrained", type=Path, default=PRETRAINED)
    parser.add_argument("--pick", type=int, help="row of the selection table to use instead")
    parser.add_argument("--force", action="store_true", help="retrain an existing run")
    parser.add_argument("--smoke", action="store_true", help="tiny quick check of the code paths")
    args = parser.parse_args()
    PRETRAINED = args.pretrained
    args.work.mkdir(parents=True, exist_ok=True)
    if args.stage == "train" and not args.run:
        parser.error("train needs --run")
    {"prepare": prepare, "train": train_run, "select": select, "final": final}[args.stage](args)


if __name__ == "__main__":
    main()
