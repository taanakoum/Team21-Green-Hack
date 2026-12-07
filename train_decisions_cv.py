"""Nested threshold selection, calibration, shared-feature stacking and cascades."""
import hashlib
import json
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import joblib
import numpy as np
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from threadpoolctl import threadpool_limits

from data_protocol import grouped_folds
from decision_models import CalibratedDecision, ExpertDecision, SharedLinearExperts, clipped, stack_features
from train_baselines import SEED, metrics
from train_escalation import load_data
from train_nested_cv import fit_on_split, grouped_bootstrap_accuracy

CONFIGS = [dict(name="word", family="word", C=8, nb=False, clean=True), dict(name="plain", family="medium", C=2, nb=False, clean=True), dict(name="nb", family="medium", C=16, nb=True, clean=True), dict(name="full", family="full", C=8, nb=False, clean=True)]
THRESHOLDS = np.round(np.arange(.30, .701, .01), 2)
OUTPUT = Path("reports/decision_cv_results.json")


def best_threshold(y, p):
    scores = np.mean((p[:, None] >= THRESHOLDS) == y[:, None], axis=0)
    best = np.flatnonzero(scores == scores.max())
    index = min(best, key=lambda i: (abs(THRESHOLDS[i]-.5), THRESHOLDS[i]))
    return float(THRESHOLDS[index]), float(scores[index])


def fit_models(texts, labels, fit, valid):
    cache, models, probabilities = {}, {}, []
    for config in CONFIGS:
        model, _ = fit_on_split(texts, labels, fit, valid, config, cache)
        x = cache[(config["family"], True)][2]
        if config["nb"]:
            x = model.named_steps["nb_ratio"].transform(x)
        probabilities.append(model.named_steps["classifier"].predict_proba(x)[:, 1])
        models[config["name"]] = model
    return models, np.column_stack(probabilities)


def inner_oof(texts, labels, languages, groups, rows, context):
    p = np.zeros((len(rows), len(CONFIGS)))
    local = np.full(len(texts), -1, dtype=int); local[rows] = np.arange(len(rows))
    for fold, (fit, valid) in enumerate(grouped_folds(rows, labels, languages, groups, seed=SEED+201)):
        _, values = fit_models(texts, labels, fit, valid)
        p[local[valid]] = values
        print(json.dumps({"context": context, "inner_fold_complete": fold+1}), flush=True)
    return p


def learn(y, p):
    spec, calibrators, candidates = {}, {}, []
    for column, config in enumerate(CONFIGS):
        name = config["name"]
        threshold, accuracy = best_threshold(y, p[:, column])
        spec[name] = {"threshold": threshold, "inner_accuracy": accuracy}
        candidates.append({"kind": name, "threshold": threshold, "accuracy": accuracy, "cost_order": column})
        calibrators[name] = {
            "sigmoid": LogisticRegression(C=1, solver="lbfgs", max_iter=1000).fit(logit(clipped(p[:, column])).reshape(-1, 1), y),
            "isotonic": IsotonicRegression(out_of_bounds="clip").fit(p[:, column], y)}
    ensemble_options = []
    for alpha in (0, .25, .5, .75, 1):
        probabilities = alpha*p[:, 1]+(1-alpha)*p[:, 2]
        threshold, accuracy = best_threshold(y, probabilities)
        ensemble_options.append({"kind": "ensemble", "alpha": alpha, "threshold": threshold, "accuracy": accuracy, "cost_order": 2})
    ensemble = max(ensemble_options, key=lambda c: (c["accuracy"], -abs(c["alpha"]-.5), -abs(c["threshold"]-.5)))
    candidates += ensemble_options
    selected = max(candidates, key=lambda c: (c["accuracy"], -c["cost_order"], -abs(c["threshold"]-.5)))
    fast_threshold = spec["word"]["threshold"]
    slow = ensemble["alpha"]*p[:, 1]+(1-ensemble["alpha"])*p[:, 2]
    cascade_options = []
    for margin in (.05, .1, .15, .2, .3, 1.0):
        routed = np.abs(p[:, 0]-fast_threshold) < margin
        predictions = np.where(routed, slow >= ensemble["threshold"], p[:, 0] >= fast_threshold)
        cascade_options.append({"margin": margin, "accuracy": float(np.mean(predictions == y)), "routed_fraction": float(routed.mean())})
    eligible = [c for c in cascade_options if c["accuracy"] >= ensemble["accuracy"]-.0025]
    cascade = min(eligible, key=lambda c: (c["routed_fraction"], -c["accuracy"]))
    meta = LogisticRegression(C=1, solver="lbfgs", max_iter=1000).fit(stack_features(p[:, :3]), y)
    return {"base": spec, "ensemble": ensemble, "selected": selected, "cascade": cascade, "cascade_options": cascade_options}, calibrators, meta


def deploy_models(models, spec, calibrators, meta):
    result = {}
    for name in models:
        result[name+"_default"] = CalibratedDecision(models[name])
        result[name+"_threshold"] = CalibratedDecision(models[name], threshold=spec["base"][name]["threshold"])
        for method in ("sigmoid", "isotonic"):
            result[name+"_"+method] = CalibratedDecision(models[name], method=method, calibrator=calibrators[name][method])
    experts = SharedLinearExperts(models["word"], models["plain"], models["nb"])
    e = spec["ensemble"]
    result["ensemble"] = ExpertDecision(experts, alpha=e["alpha"], threshold=e["threshold"])
    result["cascade"] = ExpertDecision(experts, kind="cascade", alpha=e["alpha"], threshold=e["threshold"], fast_threshold=spec["base"]["word"]["threshold"], margin=spec["cascade"]["margin"])
    result["stack"] = ExpertDecision(experts, kind="stack", meta=meta)
    chosen = spec["selected"]
    result["nested_selected"] = ExpertDecision(experts, alpha=chosen["alpha"], threshold=chosen["threshold"]) if chosen["kind"] == "ensemble" else CalibratedDecision(models[chosen["kind"]], threshold=chosen["threshold"])
    return result


def score(y, predictions, p):
    return {**metrics(y, predictions), "log_loss": float(log_loss(y, np.column_stack([1-clipped(p), clipped(p)]))), "brier_score": float(brier_score_loss(y, p))}


def main():
    texts, labels, _, dataset = load_data()
    state = joblib.load("artifacts/data_audit_state.joblib")
    rows, languages, groups = state["eligible"], state["languages"], state["groups"]
    assert state["dataset_sha256"] == dataset["dataset_sha256"]
    protocol = {"dataset_sha256": dataset["dataset_sha256"], "classical_protocol_sha256": json.loads(Path("reports/validation_protocol.json").read_text())["protocol_sha256"], "models": CONFIGS, "threshold_grid": THRESHOLDS.tolist(), "ensemble_plain_weight_grid": [0,.25,.5,.75,1], "cascade_margin_grid": [.05,.1,.15,.2,.3,1], "cascade_accuracy_tolerance": .0025, "sigmoid_C": 1, "stack_C": 1, "calibration": "Sigmoid/isotonic fitted on outer-training OOF probabilities, evaluated only on outer validation. Fixed diagnostic procedures, not selected using their in-sample fit accuracy.", "primary_selection": "Highest training-inner-OOF accuracy among base threshold candidates and soft-voting candidates; fixed cost-order and closeness-to-0.5 tie-breaks", "stacking": "Fixed logistic meta model on three OOF log odds and expert disagreement, threshold 0.5", "caveat": "Adaptive internal research after previous CV. Never use outer outcomes, old development or strict holdout to select thresholds/weights/gates."}
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    path = Path("reports/decision_protocol.json")
    if path.exists():
        assert json.loads(path.read_text())["protocol_sha256"] == fingerprint
    else:
        path.write_text(json.dumps(dict(protocol, protocol_sha256=fingerprint), indent=2), encoding="utf-8")
    report = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {"protocol_sha256": fingerprint, "outer_folds": [], "holdout_scored": False, "development_scored": False}
    assert report["protocol_sha256"] == fingerprint
    if report.get("complete"):
        print("Decision experiments already complete."); return
    with threadpool_limits(limits=1):
        oof, probability_oof = {}, {}
        for fold, (fit, valid) in enumerate(grouped_folds(rows, labels, languages, groups, seed=SEED+200)):
            checkpoint = Path(f"artifacts/decision_{fingerprint[:12]}_{fold}.joblib")
            if len(report["outer_folds"]) > fold:
                saved = joblib.load(checkpoint)
                np.testing.assert_array_equal(saved["indices"], valid)
            else:
                inner = inner_oof(texts, labels, languages, groups, fit, f"outer_{fold+1}")
                spec, calibrators, meta = learn(labels[fit], inner)
                models, direct = fit_models(texts, labels, fit, valid)
                deployed = deploy_models(models, spec, calibrators, meta)
                fused = deployed["ensemble"].experts.probabilities(texts[valid])
                np.testing.assert_allclose(fused, direct[:, :3], rtol=2e-6, atol=2e-6)
                saved = {"indices": valid, "predictions": {}, "probabilities": {}}
                scores = {}
                for name, model in deployed.items():
                    # Calculate each deployable path, including routing, exactly.
                    p = model.predict_proba(texts[valid])[:, 1]
                    prediction = model.predict(texts[valid])
                    saved["predictions"][name], saved["probabilities"][name] = prediction, p
                    scores[name] = score(labels[valid], prediction, p)
                joblib.dump(saved, checkpoint)
                report["outer_folds"].append({"fold": fold+1, "inner_selection": spec, "scores": scores, "shared_feature_max_probability_difference": float(np.max(np.abs(fused-direct[:, :3])))})
                OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
                print(json.dumps({"outer_fold_complete": fold+1, "accuracies": {n: v["accuracy"] for n,v in scores.items()}}), flush=True)
            for name in saved["predictions"]:
                if name not in oof:
                    oof[name] = np.full(len(texts), -1, dtype=int)
                    probability_oof[name] = np.zeros(len(texts))
                oof[name][valid] = saved["predictions"][name]
                probability_oof[name][valid] = saved["probabilities"][name]
        report["out_of_fold"] = {}
        for name, prediction in oof.items():
            assert (prediction[rows] >= 0).all()
            lang = {l: {"rows": int((languages[rows]==l).sum()), **metrics(labels[rows[languages[rows]==l]], prediction[rows[languages[rows]==l]])} for l in sorted(set(languages[rows]))}
            report["out_of_fold"][name] = {**score(labels[rows], prediction[rows], probability_oof[name][rows]), "by_estimated_language": lang, "macro_six_language_accuracy": float(np.mean([lang[l]["accuracy"] for l in ("en","de","es","fr","it","nl")]))}
        report["out_of_fold"]["nested_selected"]["group_bootstrap_95_accuracy"] = grouped_bootstrap_accuracy(labels[rows], oof["nested_selected"][rows], groups[rows])
        OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
        final = inner_oof(texts, labels, languages, groups, rows, "final_training_selection")
        spec, calibrators, meta = learn(labels[rows], final)
        models, _ = fit_models(texts, labels, rows, rows[:1])
        deployed = deploy_models(models, spec, calibrators, meta)
        report["deployment"] = {}
        for name in ("nested_selected", "ensemble", "cascade", "stack", "nb_threshold", "nb_sigmoid", "nb_isotonic"):
            target = Path(f"models/decision_{name}.joblib")
            joblib.dump(deployed[name], target)
            report["deployment"][name] = {"path": target.as_posix(), "sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "size_mib": target.stat().st_size/2**20}
        report["final_training_selection"] = spec
        report["complete"] = True
        OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"oof_accuracies": {k: v["accuracy"] for k,v in report["out_of_fold"].items()}, "final_selection": spec}), flush=True)


if __name__ == "__main__":
    main()
