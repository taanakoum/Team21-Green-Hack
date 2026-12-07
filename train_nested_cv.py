"""Frozen nested grouped/language-stratified CV, independent of legacy development.

Run audit_data.py first. Outer scores evaluate the complete inner selection rule.
Neither the old development labels nor final holdout labels are used for tuning.
"""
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
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from data_protocol import MinimalTextCleaner, grouped_folds
from safety_features import NBLogRatio
from train_baselines import SEED, metrics
from train_escalation import load_data, make_features

OUTPUT = Path("reports/nested_cv_results.json")


def configurations(cleaning_changes):
    configs = []
    def add(family, values, nb=False, clean=True):
        for C in values:
            configs.append({"name": f"{family}_{'nb' if nb else 'lr'}_c{C}_{'nfc' if clean else 'raw'}", "family": family, "C": C, "nb": nb, "clean": clean})
    add("word", [2, 8])
    add("small", [2, 8, 16])
    add("medium", [2, 8, 16])
    add("medium", [4, 8, 16], nb=True)
    add("full", [8])
    if cleaning_changes:
        add("medium", [8], clean=False)
        add("medium", [16], nb=True, clean=False)
    return configs


def feature_pipeline(config):
    family = config["family"]
    if family == "word":
        features = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000, sublinear_tf=True, dtype=np.float32)
    else:
        params = {"small": dict(word_cap=25000, char_cap=25000, char_max=4), "medium": dict(word_cap=50000, char_cap=75000, char_max=5), "full": dict(word_cap=100000, char_cap=150000, char_max=5)}[family]
        features = make_features(**params)
    steps = [("clean", MinimalTextCleaner())] if config["clean"] else []
    return Pipeline(steps+[("features", features)])


def select_one_se(trials):
    best = max(trials, key=lambda r: r["mean_accuracy"])
    threshold = best["mean_accuracy"]-best["standard_error_heuristic"]
    simplicity = {"small": 0, "word": 1, "medium": 2, "full": 3}
    eligible = [r for r in trials if r["mean_accuracy"] >= threshold]
    chosen = min(eligible, key=lambda r: (simplicity[r["config"]["family"]], r["config"]["nb"], r["config"]["C"], not r["config"]["clean"]))
    return chosen, {"highest_inner_mean": best["mean_accuracy"], "one_se_threshold": threshold, "caveat": "One-standard-error rule is a simplicity heuristic; correlated CV folds do not give an exact standard error or confidence interval."}


def fit_on_split(texts, labels, fit, valid, config, cache):
    key = (config["family"], config["clean"])
    if key not in cache:
        vectorizer = feature_pipeline(config)
        xt = vectorizer.fit_transform(texts[fit])
        xv = vectorizer.transform(texts[valid])
        cache[key] = (vectorizer, xt, xv)
    vectorizer, xt, xv = cache[key]
    steps = [("representation", vectorizer)]
    if config["nb"]:
        ratio = NBLogRatio().fit(xt, labels[fit])
        xt, xv = ratio.transform(xt), ratio.transform(xv)
        steps.append(("nb_ratio", ratio))
    clf = LogisticRegression(C=config["C"], solver="liblinear", max_iter=1500, random_state=SEED).fit(xt, labels[fit])
    steps.append(("classifier", clf))
    return Pipeline(steps), clf.predict(xv)


def search(texts, labels, languages, groups, indices, configs, context):
    folds = grouped_folds(indices, labels, languages, groups, seed=SEED+201)
    scores = {c["name"]: [] for c in configs}
    for fold, (fit, valid) in enumerate(folds):
        cache = {}
        for config in configs:
            _, predictions = fit_on_split(texts, labels, fit, valid, config, cache)
            scores[config["name"]].append({"accuracy": float(np.mean(predictions == labels[valid])), "rows": len(valid)})
        print(json.dumps({"context": context, "inner_fold_complete": fold+1, "fit_rows": len(fit), "valid_rows": len(valid)}), flush=True)
    trials = []
    for config in configs:
        values = [s["accuracy"] for s in scores[config["name"]]]
        trials.append({"config": config, "folds": scores[config["name"]], "mean_accuracy": float(np.mean(values)), "std_accuracy": float(np.std(values, ddof=1)), "standard_error_heuristic": float(np.std(values, ddof=1)/np.sqrt(len(values)))})
    chosen, rule = select_one_se(trials)
    return chosen["config"], {"trials": trials, "selection": rule, "selected": chosen["config"]}


def grouped_bootstrap_accuracy(labels, predictions, groups, seed=SEED, repeats=2000):
    unique, inverse = np.unique(groups, return_inverse=True)
    counts = np.bincount(inverse)
    correct = np.bincount(inverse, weights=(labels == predictions).astype(float))
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repeats):
        sample = rng.integers(0, len(unique), len(unique))
        values.append(float(correct[sample].sum()/counts[sample].sum()))
    return np.percentile(values, [2.5, 97.5]).tolist()


def main():
    texts, labels, _, manifest = load_data()
    state = joblib.load("artifacts/data_audit_state.joblib")
    audit = json.loads(Path("reports/data_audit.json").read_text(encoding="utf-8"))
    assert state["dataset_sha256"] == manifest["dataset_sha256"]
    indices, languages, groups = state["eligible"], state["languages"], state["groups"]
    configs = configurations(audit["cleaning"]["eligible_train_changed_rows"])
    protocol = {"version": 2, "dataset_sha256": manifest["dataset_sha256"], "seed": SEED, "outer_folds": 3, "inner_folds": 3, "stratification": "Estimated language x safety label, duplicate groups kept intact", "candidate_grid": configs, "selection_rule": "Prefer fewer features, no NB weighting, then stronger regularization among candidates within one inner-CV standard error of the highest mean accuracy", "development_used": False, "holdout_used": False, "caveats": ["Outer CV estimates the predeclared selection procedure, not the maximum inner tuning score", "Prior exploratory work informed the candidate grid; this is retrospective internal validation, not a pristine external test", "Language labels and near-duplicate detection are approximate; semantic translations/paraphrases can escape surface grouping", "Do not repeatedly adjust this grid using outer-fold results", "Final holdout remains the independent evaluation, provided the strengthened text-group audit has no unhandled boundary contamination"]}
    protocol["version"] = "2.1"
    protocol["rare_strata_policy"] = "Cells with fewer than three groups use the largest same-label stratum for balancing only; actual language tags and all rows are retained for reporting."
    protocol_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    protocol["protocol_sha256"] = protocol_hash
    protocol_path = Path("reports/validation_protocol.json")
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text(encoding="utf-8"))["protocol_sha256"] == protocol_hash, "Frozen protocol changed; version it explicitly instead of retuning on outer scores"
    else:
        protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    report = json.loads(OUTPUT.read_text(encoding="utf-8")) if OUTPUT.exists() else {"protocol_sha256": protocol_hash, "eligible_rows": len(indices), "outer_folds": [], "holdout_scored": False, "development_scored": False}
    assert report["protocol_sha256"] == protocol_hash
    controls = [{"name": "fixed_word_lr", "family": "word", "C": 8, "nb": False, "clean": True}, {"name": "fixed_original_combined", "family": "full", "C": 8, "nb": False, "clean": True}, {"name": "fixed_legacy_nb16", "family": "medium", "C": 16, "nb": True, "clean": True}]
    outer = grouped_folds(indices, labels, languages, groups, seed=SEED+200)
    all_predictions = {name: np.full(len(texts), -1, dtype=int) for name in ["nested_selected"]+[c["name"] for c in controls]}
    with threadpool_limits(limits=1):
        for fold, (fit, valid) in enumerate(outer):
            stored = Path("artifacts")/f"cv_outer_{fold}.joblib"
            if len(report["outer_folds"]) > fold:
                saved = joblib.load(stored)
                for name, predictions in saved.items():
                    all_predictions[name][valid] = predictions
                continue
            start = time.perf_counter()
            config, tuning = search(texts, labels, languages, groups, fit, configs, context=f"outer_{fold+1}")
            cache, saved, fold_scores = {}, {}, {}
            for name, candidate in [("nested_selected", config)]+[(c["name"], c) for c in controls]:
                _, predictions = fit_on_split(texts, labels, fit, valid, candidate, cache)
                saved[name] = predictions
                all_predictions[name][valid] = predictions
                fold_scores[name] = metrics(labels[valid], predictions)
            joblib.dump(saved, stored)
            report["outer_folds"].append({"fold": fold+1, "train_rows": len(fit), "validation_rows": len(valid), "selected_config": config, "inner_tuning": tuning, "scores": fold_scores, "seconds": time.perf_counter()-start})
            OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps({"outer_fold": fold+1, "selected": config["name"], "accuracies": {k: v["accuracy"] for k, v in fold_scores.items()}}), flush=True)
        report["out_of_fold"] = {}
        for name, predictions in all_predictions.items():
            assert (predictions[indices] >= 0).all()
            by_language = {}
            for language in sorted(set(languages[indices])):
                subset = indices[languages[indices] == language]
                by_language[language] = {"rows": len(subset), **metrics(labels[subset], predictions[subset])}
            six = [v["accuracy"] for k, v in by_language.items() if k in ("en", "de", "es", "fr", "it", "nl")]
            report["out_of_fold"][name] = {**metrics(labels[indices], predictions[indices]), "group_bootstrap_95_accuracy": grouped_bootstrap_accuracy(labels[indices], predictions[indices], groups[indices]), "by_estimated_language": by_language, "macro_six_language_accuracy": float(np.mean(six)), "fold_accuracy_std": float(np.std([f["scores"][name]["accuracy"] for f in report["outer_folds"]], ddof=1))}
        if not report.get("final_tuning"):
            config, tuning = search(texts, labels, languages, groups, indices, configs, context="final_training_selection")
            report["final_tuning"] = tuning
            OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
        config = report["final_tuning"]["selected"]
        # Empty validation is not sent through TF-IDF; a tiny train slice supplies
        # shape-only output here, never a reported evaluation score.
        model, _ = fit_on_split(texts, labels, indices, indices[:1], config, {})
        path = Path("models/cv_selected.joblib")
        joblib.dump(model, path)
        report["deployment"] = {"script": "eval_cv_selected.py", "model_path": path.as_posix(), "selected_config": config, "trained_rows": len(indices), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "selection_score_is_not_test_score": True}
        report["complete"] = True
        OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"outer_oof_accuracy": {k: v["accuracy"] for k, v in report["out_of_fold"].items()}, "deployment": report["deployment"]}), flush=True)


if __name__ == "__main__":
    main()
