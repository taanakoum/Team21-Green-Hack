"""Incremental escalation using the original split; never scores final holdout."""
import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from safety_features import NBLogRatio, TextStatistics, skip_bigrams
from train_baselines import SEED, group_prompts, metrics

REPORT = Path("reports/escalation_results.json")


def load_data():
    path = Path("data/train.csv")
    manifest = json.loads(Path("data/baseline_splits.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["dataset_sha256"], "Dataset changed; split cannot be reused"
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    texts = np.array([r["text"] for r in rows], dtype=object)
    labels = np.array([int(r["label"]) for r in rows])
    splits = {k: np.array(v) for k, v in manifest["indices"].items()}
    flat = np.concatenate(list(splits.values()))
    assert sorted(flat.tolist()) == list(range(len(texts)))
    return texts, labels, splits, manifest


def make_features(word_cap=100000, char_cap=150000, char_max=5, word_max=2, stats=False, skips=False):
    parts = [
        ("word", TfidfVectorizer(ngram_range=(1, word_max), min_df=2, max_features=word_cap, sublinear_tf=True, dtype=np.float32)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, char_max), min_df=3, max_features=char_cap, sublinear_tf=True, dtype=np.float32)),
    ]
    if stats:
        parts.append(("stats", Pipeline([("counts", TextStatistics()), ("scale", StandardScaler(with_mean=False))])))
    if skips:
        parts.append(("skip", TfidfVectorizer(analyzer=skip_bigrams, min_df=3, max_features=25000, sublinear_tf=True, dtype=np.float32)))
    return FeatureUnion(parts, transformer_weights={"stats": .15} if stats else None)


def make_subword_features():
    # L1-normalized raw occurrence counts make the first matrix multiplication
    # exactly the mean of learned embeddings of known character subwords.
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=12000, min_df=3, norm="l1", use_idf=False, sublinear_tf=False, dtype=np.float32)


def persist(report):
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")


def add_result(report, name, model, y, prediction, config, fit_seconds, baseline_predictions, extra=None):
    path = Path("models")/f"{name}.joblib"
    joblib.dump(model, path, compress=0)
    correct, control = prediction == y, baseline_predictions == y
    result = {"name": name, "model_path": path.as_posix(), "config": config, "fit_seconds": fit_seconds,
              "model_size_mib": path.stat().st_size/2**20, "best": metrics(y, prediction),
              "paired_vs_original_combined": {"newly_correct": int((correct & ~control).sum()), "regressions": int((control & ~correct).sum())}}
    if extra:
        result.update(extra)
    report["models"].append(result)
    persist(report)
    print(json.dumps({"name": name, "accuracy": result["best"]["accuracy"], "fit_seconds": fit_seconds, "size_mib": result["model_size_mib"]}), flush=True)
    return result


def classical(texts, labels, splits, report, baseline_predictions):
    train, dev = splits["train"], splits["development"]
    # Full features are already fitted exclusively on the identical train split.
    old = joblib.load("models/word_char_lr.joblib")
    full_features = old.named_steps["features"]
    start = time.perf_counter()
    xtrain, xdev = full_features.transform(texts[train]), full_features.transform(texts[dev])
    report["full_feature_transform_seconds"] = time.perf_counter()-start
    full_results = []

    def run(name, vectorizer, xt, xd, C, config, ratio=False):
        if any(m["name"] == name for m in report["models"]):
            return next(m for m in report["models"] if m["name"] == name)
        start = time.perf_counter()
        steps = [("features", vectorizer)]
        if ratio:
            reweight = NBLogRatio().fit(xt, labels[train])
            xt, xd = reweight.transform(xt), reweight.transform(xd)
            steps.append(("nb_ratio", reweight))
        clf = LogisticRegression(C=C, solver="liblinear", max_iter=1500, random_state=SEED).fit(xt, labels[train])
        steps.append(("classifier", clf))
        return add_result(report, name, Pipeline(steps), labels[dev], clf.predict(xd), dict(config, C=C), time.perf_counter()-start, baseline_predictions)

    for C in (16, 32):
        full_results.append(run(f"full_lr_c{C}", full_features, xtrain, xdev, C, {"word_cap": 100000, "char_cap": 150000, "char_max": 5}))
    # Include the original C=8 when choosing regularization; ties prefer smaller C.
    options = [(metrics(labels[dev], baseline_predictions)["accuracy"], 8)]+[(r["best"]["accuracy"], r["config"]["C"]) for r in full_results]
    C = max(options, key=lambda x: (x[0], -x[1]))[1]
    report["selected_full_C"] = C
    del xtrain, xdev
    compact = []
    for word_cap, char_cap in ((50000, 75000), (25000, 50000)):
        config = {"word_cap": word_cap, "char_cap": char_cap, "char_max": 5}
        vectorizer = make_features(**config)
        start = time.perf_counter()
        xt, xd = vectorizer.fit_transform(texts[train]), vectorizer.transform(texts[dev])
        feature_seconds = time.perf_counter()-start
        r = run(f"compact_{word_cap}_{char_cap}", vectorizer, xt, xd, C, config)
        r["feature_fit_transform_seconds"] = feature_seconds
        compact.append(r)
    best_compact = max(compact, key=lambda r: r["best"]["accuracy"])
    config = best_compact["config"].copy()
    config.pop("C")
    report["selected_compact_config"] = config
    variants = [("compact_char34", dict(config, char_max=4)),
                ("enriched_trigrams", dict(config, word_max=3)),
                ("enriched_statistics", dict(config, stats=True)),
                ("enriched_skipgrams", dict(config, skips=True))]
    for name, cfg in variants:
        vec = make_features(**cfg)
        start = time.perf_counter()
        xt, xd = vec.fit_transform(texts[train]), vec.transform(texts[dev])
        feature_seconds = time.perf_counter()-start
        result = run(name, vec, xt, xd, C, cfg)
        result["feature_fit_transform_seconds"] = feature_seconds
        persist(report)
    vec = make_features(**config)
    xt, xd = vec.fit_transform(texts[train]), vec.transform(texts[dev])
    for ratio_C in (.25, 1, 4):
        run(f"nb_ratio_c{ratio_C:g}", vec, xt, xd, ratio_C, dict(config, nb_ratio=True), ratio=True)
    report["classical_complete"] = True
    persist(report)


def inner_partition(texts, labels, train):
    # Recompute groups using training text only. Outer holdout never participates.
    groups, audit = group_prompts(texts[train])
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED+1)
    fit, stop = next(splitter.split(np.zeros(len(train)), labels[train], groups))
    assert not set(groups[fit]) & set(groups[stop])
    return train[fit], train[stop], audit


def ratio_refinement(texts, labels, splits, report, baseline_predictions):
    """Finish the rising C curve for the supervised NB feature reweighting."""
    train, dev = splits["train"], splits["development"]
    base = joblib.load("models/nb_ratio_c4.joblib")
    vec, ratio = base.named_steps["features"], base.named_steps["nb_ratio"]
    xt = ratio.transform(vec.transform(texts[train]))
    xd = ratio.transform(vec.transform(texts[dev]))
    for C in (8, 16, 32):
        name = f"nb_ratio_c{C}"
        if any(m["name"] == name for m in report["models"]):
            continue
        start = time.perf_counter()
        clf = LogisticRegression(C=C, solver="liblinear", max_iter=1500, random_state=SEED).fit(xt, labels[train])
        pipe = Pipeline([("features", vec), ("nb_ratio", ratio), ("classifier", clf)])
        add_result(report, name, pipe, labels[dev], clf.predict(xd), dict(report["selected_compact_config"], nb_ratio=True, C=C), time.perf_counter()-start, baseline_predictions)
    report["ratio_refinement_complete"] = True
    persist(report)


def mlp(texts, labels, splits, report, baseline_predictions, pooled=False):
    train, dev = splits["train"], splits["development"]
    fit, stop, audit = inner_partition(texts, labels, train)
    config = {"word_cap": 25000, "char_cap": 25000, "char_max": 4} if not pooled else {"representation": "mean_character_subword_counts", "subword_cap": 12000, "ngram_range": [3, 5], "activation": "tanh"}

    def vectorizer():
        return make_features(**config) if not pooled else make_subword_features()

    prefix = "subword_avg" if pooled else "mlp"
    report[f"{prefix}_inner_split"] = {"fit_rows": len(fit), "early_stop_rows": len(stop), "audit": audit, "features_fit_only_on_inner_fit": True}
    vec_inner = vectorizer()
    xi, xs = vec_inner.fit_transform(texts[fit]), vec_inner.transform(texts[stop])
    vec = vectorizer()
    xt, xd = vec.fit_transform(texts[train]), vec.transform(texts[dev])
    control = LogisticRegression(C=report["selected_full_C"], solver="liblinear", max_iter=1500, random_state=SEED)
    start = time.perf_counter()
    control.fit(xt, labels[train])
    if not any(r["name"] == f"{prefix}_matched_linear" for r in report["models"]):
        add_result(report, f"{prefix}_matched_linear", Pipeline([("features", vec), ("classifier", control)]), labels[dev], control.predict(xd), dict(config, C=report["selected_full_C"]), time.perf_counter()-start, baseline_predictions)
    control_accuracy = metrics(labels[dev], control.predict(xd))["accuracy"]

    def train_width(width, seed=SEED, alpha=.01, epochs=None):
        clf = MLPClassifier(hidden_layer_sizes=(width,), activation="tanh" if pooled else "relu", solver="adam", alpha=alpha, batch_size=256, learning_rate_init=.001, max_iter=1, shuffle=True, random_state=seed, early_stopping=False)
        history, best_loss, best_epoch, patience = [], float("inf"), 1, 0
        start = time.perf_counter()
        if epochs is None:
            for epoch in range(1, 31):
                clf.partial_fit(xi, labels[fit], classes=np.array([0, 1]))
                probabilities = clf.predict_proba(xs)
                loss = float(log_loss(labels[stop], probabilities))
                accuracy = metrics(labels[stop], (probabilities[:, 1] >= .5).astype(int))["accuracy"]
                history.append({"epoch": epoch, "inner_training_objective": float(clf.loss_), "inner_stop_log_loss": loss, "inner_stop_accuracy": accuracy})
                if loss < best_loss-1e-4:
                    best_loss, best_epoch, patience = loss, epoch, 0
                else:
                    patience += 1
                print(json.dumps({"family": prefix, "width": width, "alpha": alpha, "epoch": epoch, "inner_loss": loss}), flush=True)
                if patience >= 4:
                    break
            return best_epoch, best_loss, history, time.perf_counter()-start
        for _ in range(epochs):
            clf.partial_fit(xt, labels[train], classes=np.array([0, 1]))
        # Strip Adam momentum/variance arrays from the deployment pickle.
        if hasattr(clf, "_optimizer"):
            del clf._optimizer
        return clf, time.perf_counter()-start

    for width in ((32,) if pooled else (32, 64)):
        if width == 64:
            width32 = [r for r in report["models"] if r["name"] == "mlp32"]
            if not width32 or width32[0]["best"]["accuracy"] < control_accuracy-.005:
                report["mlp64_gate"] = "Skipped: 32-unit MLP trails matched linear control by more than 0.5 percentage points."
                break
        name = f"{prefix}{width}"
        if any(r["name"] == name for r in report["models"]):
            continue
        searches = []
        for alpha in ((.0001, .01) if pooled else (.01, .1)):
            epoch, loss, history, seconds = train_width(width, alpha=alpha)
            searches.append({"alpha": alpha, "best_epoch": epoch, "best_inner_loss": loss, "history": history, "search_seconds": seconds})
        chosen = min(searches, key=lambda r: r["best_inner_loss"])
        clf, seconds = train_width(width, alpha=chosen["alpha"], epochs=chosen["best_epoch"])
        add_result(report, name, Pipeline([("features", vec), ("classifier", clf)]), labels[dev], clf.predict(xd), dict(config, width=width, seed=SEED, alpha=chosen["alpha"], epochs=chosen["best_epoch"]), seconds, baseline_predictions, {"inner_search": searches})
    neural_results = [r for r in report["models"] if r["name"] in (f"{prefix}32", f"{prefix}64")]
    best = max(neural_results, key=lambda r: r["best"]["accuracy"])
    if best["best"]["accuracy"] >= control_accuracy:
        cfg = best["config"]
        for seed in (SEED+1, SEED+2):
            name = f"{best['name']}_seed{seed}"
            if any(r["name"] == name for r in report["models"]):
                continue
            clf, seconds = train_width(cfg["width"], seed=seed, alpha=cfg["alpha"], epochs=cfg["epochs"])
            add_result(report, name, Pipeline([("features", vec), ("classifier", clf)]), labels[dev], clf.predict(xd), dict(cfg, seed=seed), seconds, baseline_predictions)
        repeated = [r for r in report["models"] if r["name"] == best["name"] or r["name"].startswith(best["name"]+"_seed")]
        accuracies = [r["best"]["accuracy"] for r in repeated]
        report[f"{prefix}_seed_robustness"] = {"configuration": best["name"], "runs": len(accuracies), "mean_accuracy": float(np.mean(accuracies)), "sample_std_accuracy": float(np.std(accuracies, ddof=1)), "deployment_seed_policy": "Use original fixed seed, not the best repetition."}
    report["subword_complete" if pooled else "mlp_complete"] = True
    persist(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("classical", "mlp", "subword", "ratio", "all"), default="all")
    args = parser.parse_args()
    texts, labels, splits, manifest = load_data()
    report = json.loads(REPORT.read_text(encoding="utf-8")) if REPORT.exists() else {"seed": SEED, "dataset_sha256": manifest["dataset_sha256"], "holdout_evaluated": False, "models": []}
    assert report["dataset_sha256"] == manifest["dataset_sha256"]
    baseline_predictions = joblib.load("models/word_char_lr.joblib").predict(texts[splits["development"]])
    with threadpool_limits(limits=1):
        if args.stage in ("classical", "all") and not report.get("classical_complete"):
            classical(texts, labels, splits, report, baseline_predictions)
        if args.stage in ("mlp", "all") and not report.get("mlp_complete"):
            if not report.get("classical_complete"):
                raise ValueError("Run classical refinement first")
            mlp(texts, labels, splits, report, baseline_predictions)
        if args.stage in ("ratio", "all") and not report.get("ratio_refinement_complete"):
            ratio_refinement(texts, labels, splits, report, baseline_predictions)
        if args.stage in ("subword", "all") and not report.get("subword_complete"):
            if not report.get("mlp_complete"):
                raise ValueError("Run the TF-IDF MLP comparison first")
            mlp(texts, labels, splits, report, baseline_predictions, pooled=True)
    print("Requested escalation stages complete. Final holdout remains reserved.", flush=True)


if __name__ == "__main__":
    main()
