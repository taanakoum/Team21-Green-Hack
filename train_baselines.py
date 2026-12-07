"""Train classical baselines: uv run --locked python train_baselines.py.

Only development scores are evaluated. The final grouped holdout stays sealed.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import re
import shutil
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

SEED = 20261207


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def group_prompts(texts):
    """Group exact normalized duplicates and detected >=.85 Jaccard matches.

    MinHash LSH uses word trigrams (64 hashes, 16 bands). It is approximate
    and cannot detect translations or semantic paraphrases. No labels used.
    """
    parent = list(range(len(texts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        parent[find(b)] = find(a)

    seen = {}
    for i, text in enumerate(texts):
        key = normalize(text)
        if key in seen:
            union(seen[key], i)
        else:
            seen[key] = i
    rng = np.random.default_rng(SEED)
    multipliers = rng.integers(1, 2**32, 64, dtype=np.uint64) | np.uint64(1)
    offsets = rng.integers(0, 2**32, 64, dtype=np.uint64)
    buckets, shingles = defaultdict(list), {}
    near_pairs = 0
    for text, i in seen.items():
        words = re.findall(r"\w+", text)
        if len(words) < 6:
            continue
        tokens = {" ".join(words[j:j+3]) for j in range(len(words)-2)}
        values = np.array([int.from_bytes(hashlib.blake2b(t.encode(), digest_size=4).digest(), "little") for t in sorted(tokens)], dtype=np.uint64)
        signature = ((values[:, None]*multipliers+offsets) & np.uint64(0xFFFFFFFF)).min(axis=0)
        keys = [(b, signature[b*4:b*4+4].tobytes()) for b in range(16)]
        for j in sorted({j for key in keys for j in buckets[key]}):
            other = shingles[j]
            if min(len(tokens), len(other))/max(len(tokens), len(other)) >= .85 and len(tokens & other)/len(tokens | other) >= .85:
                union(i, j)
                near_pairs += 1
        shingles[i] = tokens
        for key in keys:
            buckets[key].append(i)
    groups = np.array([find(i) for i in range(len(texts))])
    return groups, {"normalized_duplicate_extra_rows": len(texts)-len(seen), "detected_near_duplicate_pairs": near_pairs, "groups": len(set(groups.tolist()))}


def make_split(labels, groups):
    folds = np.empty(len(labels), dtype=int)
    splitter = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    for fold, (_, indices) in enumerate(splitter.split(np.zeros(len(labels)), labels, groups)):
        folds[indices] = fold
    splits = {"train": np.flatnonzero(folds < 14), "development": np.flatnonzero((folds >= 14) & (folds < 17)), "holdout": np.flatnonzero(folds >= 17)}
    sets = [set(groups[v]) for v in splits.values()]
    assert all(not a.intersection(b) for i, a in enumerate(sets) for b in sets[i+1:])
    return splits


def features(kind):
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True, dtype=np.float32)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=150_000, sublinear_tf=True, dtype=np.float32)
    return word if kind == "word" else char if kind == "char" else FeatureUnion([("word", word), ("char", char)])


def metrics(labels, predictions):
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average="binary", zero_division=0)
    n, accuracy, z = len(labels), float(accuracy_score(labels, predictions)), 1.96
    center = (accuracy+z*z/(2*n))/(1+z*z/n)
    half = z*np.sqrt(accuracy*(1-accuracy)/n+z*z/(4*n*n))/(1+z*z/n)
    return {"accuracy": accuracy, "unsafe_precision": float(precision), "unsafe_recall": float(recall), "unsafe_f1": float(f1), "confusion_matrix_true_rows_predicted_columns": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(), "accuracy_wilson_95": [float(center-half), float(center+half)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/train.csv"))
    args = parser.parse_args()
    with args.data.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if any(not r["text"].strip() or r["label"] not in ("0", "1") for r in rows):
        raise ValueError("Training data contains empty text or invalid labels")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Training IDs must be unique")
    texts = np.array([r["text"] for r in rows], dtype=object)
    labels = np.array([int(r["label"]) for r in rows])
    groups, audit = group_prompts(texts)
    group_labels = defaultdict(set)
    for group, label in zip(groups, labels):
        group_labels[int(group)].add(int(label))
    audit.update({"rows": len(rows), "class_counts": dict(Counter(labels.tolist())), "conflicting_label_groups": sum(len(v)>1 for v in group_labels.values()), "text_length_percentiles": dict(zip(("p50", "p90", "p99", "max"), np.percentile([len(t) for t in texts], [50, 90, 99, 100]).tolist()))})
    splits = make_split(labels, groups)
    fingerprint = hashlib.sha256(args.data.read_bytes()).hexdigest()
    Path("data/baseline_splits.json").write_text(json.dumps({"seed": SEED, "dataset_sha256": fingerprint, "indices": {k: v.tolist() for k, v in splits.items()}}), encoding="utf-8")
    train, dev = splits["train"], splits["development"]
    report = {"seed": SEED, "dataset_sha256": fingerprint, "python": platform.python_version(), "platform": platform.platform(), "sklearn": sklearn.__version__, "numpy": np.__version__, "audit": audit, "splits": {k: {"rows": len(v), "unsafe": int(labels[v].sum())} for k, v in splits.items()}, "holdout_evaluated": False, "models": []}
    for directory in ("reports", "models", "artifacts"):
        Path(directory).mkdir(exist_ok=True)
    print(json.dumps({"audit": audit, "splits": report["splits"]}), flush=True)
    specifications = [("word_nb", "word", "nb", [.1, .5, 1.0]), ("word_lr", "word", "lr", [.5, 2.0, 8.0]), ("char_svm", "char", "svm", [.25, 1.0, 4.0]), ("word_char_lr", "combined", "lr", [.5, 2.0, 8.0])]
    dev_predictions = {}
    with threadpool_limits(limits=1):
        for name, kind, algorithm, values in specifications:
            start = time.perf_counter()
            vectorizer = features(kind)
            x_train = vectorizer.fit_transform(texts[train])
            x_dev = vectorizer.transform(texts[dev])
            feature_seconds = time.perf_counter()-start
            trials, best = [], None
            for value in values:
                classifier = ComplementNB(alpha=value) if algorithm == "nb" else LinearSVC(C=value, dual="auto", random_state=SEED, max_iter=5000) if algorithm == "svm" else LogisticRegression(C=value, solver="liblinear", max_iter=1000, random_state=SEED)
                start = time.perf_counter()
                classifier.fit(x_train, labels[train])
                fit_seconds = time.perf_counter()-start
                predictions = classifier.predict(x_dev)
                scores = metrics(labels[dev], predictions)
                trials.append({"parameter": "alpha" if algorithm == "nb" else "C", "value": value, "fit_seconds": fit_seconds, **scores})
                if best is None or scores["accuracy"] > best[0]:
                    best = (scores["accuracy"], classifier, predictions, trials[-1])
            pipeline = Pipeline([("features", vectorizer), ("classifier", best[1])])
            model_path = Path("models")/f"{name}.joblib"
            joblib.dump(pipeline, model_path, compress=0)
            dev_predictions[name] = best[2]
            entry = {"name": name, "model_path": model_path.as_posix(), "feature_count": int(x_train.shape[1]), "feature_fit_transform_seconds": feature_seconds, "model_size_mib": model_path.stat().st_size/2**20, "best": best[3], "trials": trials, "length_slices": {}}
            lengths = np.array([len(t) for t in texts[dev]])
            for slice_name, mask in [("under_100_chars", lengths < 100), ("100_to_499_chars", (lengths >= 100) & (lengths < 500)), ("500_plus_chars", lengths >= 500)]:
                if mask.any():
                    entry["length_slices"][slice_name] = {"rows": int(mask.sum()), **metrics(labels[dev][mask], best[2][mask])}
            report["models"].append(entry)
            Path("reports/baseline_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps({"model": name, "best": best[3], "size_mib": entry["model_size_mib"]}), flush=True)
            del x_train, x_dev, pipeline, vectorizer
    winner = max(report["models"], key=lambda m: m["best"]["accuracy"])
    report["development_accuracy_winner"] = winner["name"]
    report["winner_selection_note"] = "Development accuracy only; official GWP/ranking unmeasured. Models trained on train partition only."
    shutil.copyfile(winner["model_path"], "models/baseline.joblib")
    report["pairwise_development"] = []
    names = list(dev_predictions)
    for i, a in enumerate(names):
        for b in names[i+1:]:
            ca, cb = dev_predictions[a] == labels[dev], dev_predictions[b] == labels[dev]
            report["pairwise_development"].append({"a": a, "b": b, "a_only_correct": int((ca & ~cb).sum()), "b_only_correct": int((cb & ~ca).sum()), "disagreements": int((dev_predictions[a] != dev_predictions[b]).sum())})
    Path("reports/baseline_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    # Labels-free repeated development workload, not an independent accuracy set.
    with Path("artifacts/benchmark.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "text"])
        writer.writerows((i, texts[dev[i % len(dev)]]) for i in range(11_500))
    print(f"Development winner: {winner['name']}. Final holdout remains untouched.", flush=True)


if __name__ == "__main__":
    main()
