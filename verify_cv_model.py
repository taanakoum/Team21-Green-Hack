"""Verify audited CV integrity, offline inference and local resource use."""
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np

from data_protocol import grouped_folds
from train_baselines import SEED, metrics
from train_escalation import load_data
from verify_baselines import run_inference


def main():
    texts, labels, splits, dataset = load_data()
    state = joblib.load("artifacts/data_audit_state.joblib")
    report = json.loads(Path("reports/nested_cv_results.json").read_text(encoding="utf-8"))
    protocol = json.loads(Path("reports/validation_protocol.json").read_text(encoding="utf-8"))
    assert report["complete"] and not report["holdout_scored"] and not report["development_scored"]
    assert report["protocol_sha256"] == protocol["protocol_sha256"]
    assert state["dataset_sha256"] == dataset["dataset_sha256"]
    eligible, groups, languages = state["eligible"], state["groups"], state["languages"]
    protected = np.concatenate([splits["development"], splits["holdout"]])
    assert not set(groups[eligible]) & set(groups[protected])
    assert not set(groups[state["strict_holdout"]]) & set(groups[np.concatenate([splits["train"], splits["development"]])])
    predictions = {name: np.full(len(texts), -1, dtype=int) for name in report["out_of_fold"]}
    for fold, (fit, valid) in enumerate(grouped_folds(eligible, labels, languages, groups, seed=SEED+200)):
        assert not set(groups[fit]) & set(groups[valid])
        saved = joblib.load(f"artifacts/cv_outer_{fold}.joblib")
        for name, values in saved.items():
            assert len(values) == len(valid)
            assert (predictions[name][valid] == -1).all()
            predictions[name][valid] = values
            assert metrics(labels[valid], values)["accuracy"] == report["outer_folds"][fold]["scores"][name]["accuracy"]
    for name, values in predictions.items():
        assert (values[eligible] >= 0).all()
        assert metrics(labels[eligible], values[eligible])["accuracy"] == report["out_of_fold"][name]["accuracy"]
    model_path = report["deployment"]["model_path"]
    assert hashlib.sha256(Path(model_path).read_bytes()).hexdigest() == report["deployment"]["sha256"]
    model = joblib.load(model_path)
    probes = ["", "A question\nwith two lines", "¿Qué colores tiene?", "Eine Frage über Geschichte", 'A comma, with a "quote"', "  no cafe\u0301\r\n\t```example```"]
    with tempfile.TemporaryDirectory(prefix="greenaihack-cv-") as temporary:
        path = Path(temporary)/"external.csv"
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["id", "text"])
            writer.writerows(enumerate(probes))
        actual, _ = run_inference(path, script="eval_cv_selected.py")
        assert actual == model.predict(probes).tolist()
        path.write_text("id,text\n", encoding="utf-8")
        empty, _ = run_inference(path, script="eval_cv_selected.py")
        assert empty == []
    subprocess.run([sys.executable, "-c", "import sys,joblib; m=joblib.load('models/cv_selected.joblib'); m.predict(['A simple question']); assert 'torch' not in sys.modules and 'lingua' not in sys.modules"], check=True)
    rng = np.random.default_rng(SEED)
    selected = np.concatenate([rng.choice(eligible[labels[eligible] == label], 5750, replace=False) for label in (0, 1)])
    rng.shuffle(selected)
    path = Path("artifacts/cv_benchmark.csv")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "text"])
        writer.writerows((i, texts[index]) for i, index in enumerate(selected))
    runs = []
    for _ in range(3):
        values, timing = run_inference(path.resolve(), script="eval_cv_selected.py")
        assert len(values) == 11500
        runs.append(timing)
    verification = {"protocol_sha256": report["protocol_sha256"], "dataset_sha256": dataset["dataset_sha256"], "group_disjoint_cv_and_protected_partitions": True, "out_of_fold_coverage_and_metrics_verified": True, "external_multiline_unicode_order_empty_text_and_empty_csv": "passed", "runtime_imports_torch_or_lingua": False, "model_path": model_path, "model_sha256": report["deployment"]["sha256"], "model_size_mib": Path(model_path).stat().st_size/2**20, "benchmark_rows": 11500, "benchmark_note": "Distinct class-balanced eligible training rows, performance only. Fresh process per run; local CPU time/RAM, not measured GWP or official ranking.", "runs": runs, "median_wall_seconds": statistics.median(r["wall_seconds"] for r in runs), "peak_rss_mib": max(r["sampled_peak_rss_mib"] for r in runs), "training_source_sha256": {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in ("train_nested_cv.py", "data_protocol.py", "audit_data.py", "safety_features.py")}}
    Path("reports/cv_model_verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    report["uncertainty_note"] = "Group-bootstrap intervals describe clustered OOF sample variability, not all training/split/protocol-design uncertainty. Legacy row-level Wilson intervals are descriptive only and not the primary uncertainty estimate."
    Path("reports/nested_cv_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"verification": "passed", "median_cpu_seconds": verification["median_wall_seconds"], "peak_rss_mib": verification["peak_rss_mib"]}), flush=True)


if __name__ == "__main__":
    main()
