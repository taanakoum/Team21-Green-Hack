"""Verify decision-model OOF records, artifacts and offline entry points."""
import csv
import hashlib
import json
import tempfile
import statistics
from pathlib import Path

import joblib
import numpy as np

from compare_lstm import paired_interval
from data_protocol import grouped_folds
from train_baselines import SEED, metrics
from train_escalation import load_data
from verify_baselines import run_inference


def main():
    report_path = Path("reports/decision_cv_results.json")
    report = json.loads(report_path.read_text())
    assert report["complete"] and not report["holdout_scored"] and not report["development_scored"]
    texts, labels, splits, dataset = load_data()
    state = joblib.load("artifacts/data_audit_state.joblib")
    assert state["dataset_sha256"] == dataset["dataset_sha256"]
    rows, languages, groups = state["eligible"], state["languages"], state["groups"]
    assert not set(groups[rows]) & set(groups[np.concatenate([splits["development"], splits["holdout"]])])
    all_predictions = {name: np.full(len(texts), -1, dtype=int) for name in report["out_of_fold"]}
    for fold, (_, valid) in enumerate(grouped_folds(rows, labels, languages, groups, seed=SEED+200)):
        saved = joblib.load(f"artifacts/decision_{report['protocol_sha256'][:12]}_{fold}.joblib")
        np.testing.assert_array_equal(saved["indices"], valid)
        old = joblib.load(f"artifacts/cv_outer_{fold}.joblib")
        for new_name, old_name in (("word_default", "fixed_word_lr"), ("full_default", "fixed_original_combined"), ("nb_default", "fixed_legacy_nb16")):
            np.testing.assert_array_equal(saved["predictions"][new_name], old[old_name])
        for name, predictions in saved["predictions"].items():
            assert (all_predictions[name][valid] == -1).all()
            all_predictions[name][valid] = predictions
    paired = {}
    for name in ("nested_selected", "ensemble", "cascade", "stack", "nb_threshold", "nb_sigmoid", "nb_isotonic"):
        actual = all_predictions[name][rows]
        baseline = all_predictions["nb_default"][rows]
        assert (actual >= 0).all()
        assert metrics(labels[rows], actual)["accuracy"] == report["out_of_fold"][name]["accuracy"]
        correct, control = actual == labels[rows], baseline == labels[rows]
        paired[name] = {"accuracy_delta_vs_nb_default": float(correct.mean()-control.mean()), "newly_correct": int((correct & ~control).sum()), "regressions": int((control & ~correct).sum()), "conditional_group_bootstrap_95_delta": paired_interval(labels[rows], actual, baseline, groups[rows])}
    checks = []
    probes = ["", "A question\nwith two lines", "¿Qué colores tiene?", "Eine Frage über Geschichte", 'A comma, with a "quote"', "  no cafe\u0301\r\n\t```example```"]
    with tempfile.TemporaryDirectory(prefix="greenaihack-decisions-") as temporary:
        external = Path(temporary)/"external.csv"
        for name, artifact in report["deployment"].items():
            assert hashlib.sha256(Path(artifact["path"]).read_bytes()).hexdigest() == artifact["sha256"]
            script = "eval_decision_selected.py" if name == "nested_selected" else f"eval_decision_{name}.py"
            with external.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file); writer.writerow(["id", "text"]); writer.writerows(enumerate(probes))
            predictions, _ = run_inference(external, script=script)
            assert predictions == joblib.load(artifact["path"]).predict(probes).tolist()
            external.write_text("id,text\n", encoding="utf-8")
            empty, _ = run_inference(external, script=script)
            assert empty == []
            checks.append({"model": name, "script": script, "external_csv_unicode_multiline_order_empty_text_empty_csv": "passed"})
    verification = {"paired_comparisons": paired, "oof_coverage_and_original_controls_verified": True, "all_artifact_hashes_and_offline_contracts": checks, "holdout_scored": False, "caveat": "Diagnostic procedures and bootstrap intervals are internal research evidence, not independent hidden-test scores. Primary nested selection did not choose algorithms from outer results."}
    unseen = Path("artifacts/unseen_benchmark.csv")
    with unseen.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file); writer.writerow(["id", "text"])
        writer.writerows((i, texts[index]) for i,index in enumerate(splits["development"]))
    assert not set(groups[rows]) & set(groups[splits["development"]])
    cascade = joblib.load(report["deployment"]["cascade"]["path"])
    with Path("artifacts/cv_benchmark.csv").open(newline="", encoding="utf-8") as file:
        familiar_texts = [r["text"] for r in csv.DictReader(file)]
    def routed_fraction(values):
        _, _, p = cascade.experts.fast(values)
        return float(np.mean(np.abs(p-cascade.fast_threshold) < cascade.margin))
    verification["resource_workloads"] = {"energy_workload": unseen.as_posix(), "energy_rows": len(splits["development"]), "unseen_by_current_fitted_models": True, "cascade_unseen_routed_fraction": routed_fraction(texts[splits["development"]]), "cascade_familiar_training_routed_fraction": routed_fraction(familiar_texts), "caveat": "No safety scores or decision tuning on old development. Training-workload routing/timing can be optimistic; energy is measured separately on novel text. Strict holdout remains unused."}
    verification["familiar_11500_row_throughput"] = []
    scripts = ["eval_cv_selected.py", "eval_nb16_audited.py", "eval_lstm.py"]+[f"eval_decision_{n}.py" for n in ("selected", "ensemble", "cascade", "stack")]
    for script in scripts:
        timings = []
        for _ in range(3):
            output, timing = run_inference(Path("artifacts/cv_benchmark.csv").resolve(), script=script)
            assert len(output) == 11500
            timings.append(timing)
        verification["familiar_11500_row_throughput"].append({"script": script, "median_wall_seconds": statistics.median(t["wall_seconds"] for t in timings), "peak_rss_mib": max(t["sampled_peak_rss_mib"] for t in timings), "runs": timings})
        print(json.dumps({"script": script, "familiar_11500_median_seconds": verification["familiar_11500_row_throughput"][-1]["median_wall_seconds"]}), flush=True)
    Path("reports/decision_verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    print(json.dumps({"verification": "passed", "paired": paired}), flush=True)


if __name__ == "__main__":
    main()
