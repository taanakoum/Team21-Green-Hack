"""Compare paired audited OOF predictions and prepare equal-training-data artifacts."""
import csv
import hashlib
import json
import tempfile
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from data_protocol import grouped_folds
from train_baselines import SEED
from train_escalation import load_data
from train_nested_cv import fit_on_split
from verify_baselines import run_inference


def paired_interval(labels, a, b, groups):
    unique, inverse = np.unique(groups, return_inverse=True)
    count = np.bincount(inverse)
    advantage = np.bincount(inverse, weights=(a == labels).astype(float)-(b == labels).astype(float))
    rng = np.random.default_rng(SEED)
    estimates = []
    for _ in range(2000):
        sample = rng.integers(0, len(unique), len(unique))
        estimates.append(float(advantage[sample].sum()/count[sample].sum()))
    return np.percentile(estimates, [2.5, 97.5]).tolist()


def main():
    report = json.loads(Path("reports/lstm_cv_results.json").read_text())
    assert report["complete"] and not report["holdout_scored"]
    protocol = json.loads(Path("reports/lstm_protocol.json").read_text())
    classical = json.loads(Path("reports/nested_cv_results.json").read_text())
    assert protocol["classical_protocol_sha256"] == classical["protocol_sha256"]
    texts, labels, _, dataset = load_data()
    state = joblib.load("artifacts/data_audit_state.joblib")
    assert state["dataset_sha256"] == dataset["dataset_sha256"]
    rows, languages, groups = state["eligible"], state["languages"], state["groups"]
    predictions = {name: np.full(len(texts), -1, dtype=int) for name in ("lstm", "fixed_legacy_nb16", "nested_selected")}
    for fold, (_, valid) in enumerate(grouped_folds(rows, labels, languages, groups, seed=SEED+200)):
        recurrent = joblib.load(f"artifacts/lstm_outer_{report['protocol_sha256'][:12]}_{fold}.joblib")
        np.testing.assert_array_equal(recurrent["validation_indices"], valid)
        predictions["lstm"][valid] = recurrent["predictions"]
        control = joblib.load(f"artifacts/cv_outer_{fold}.joblib")
        for name in ("fixed_legacy_nb16", "nested_selected"):
            predictions[name][valid] = control[name]
    assert all((p[rows] >= 0).all() for p in predictions.values())
    summary = {"evaluation": "Same 17,430 audited rows and three outer folds; each procedure tuned only inside its outer training pool", "caveat": "Internal comparison after prior research, not a new independent test. Paired bootstrap conditions on OOF predictions and does not capture all training/protocol uncertainty. No holdout or hidden-test score claimed.", "lstm": report["out_of_fold"], "classical_controls": {}, "paired_lstm_minus_control": {}}
    a = predictions["lstm"][rows] == labels[rows]
    for name in ("fixed_legacy_nb16", "nested_selected"):
        b = predictions[name][rows] == labels[rows]
        summary["classical_controls"][name] = classical["out_of_fold"][name]
        summary["paired_lstm_minus_control"][name] = {"accuracy_delta": float(a.mean()-b.mean()), "lstm_only_correct": int((a & ~b).sum()), "control_only_correct": int((b & ~a).sum()), "group_bootstrap_95_delta": paired_interval(labels[rows], predictions["lstm"][rows], predictions[name][rows], groups[rows])}
    # Refit the fixed strongest classical control on exactly the same audited
    # rows as the LSTM, not its older exploratory training pool.
    target = Path("models/nb16_audited.joblib")
    with threadpool_limits(limits=1):
        control, _ = fit_on_split(texts, labels, rows, rows[:1], {"family": "medium", "C": 16, "nb": True, "clean": True}, {})
    joblib.dump(control, target)
    summary["classical_control_deployment"] = {"script": "eval_nb16_audited.py", "path": target.as_posix(), "rows": len(rows), "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
    probes = ["", "A question\nwith two lines", "¿Qué colores tiene?", "Eine Frage über Geschichte", 'A comma, with a "quote"', " ".join(["A longer example"]*100)]
    checks = []
    with tempfile.TemporaryDirectory(prefix="greenaihack-lstm-") as temporary:
        path = Path(temporary)/"external.csv"
        for script, model_path in [("eval_lstm.py", "models/lstm.joblib"), ("eval_nb16_audited.py", target.as_posix())]:
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file); writer.writerow(["id", "text"]); writer.writerows(enumerate(probes))
            actual, _ = run_inference(path, script=script)
            assert actual == joblib.load(model_path).predict(probes).tolist()
            path.write_text("id,text\n", encoding="utf-8")
            empty, _ = run_inference(path, script=script)
            assert empty == []
            checks.append({"script": script, "external_csv_unicode_multiline_order_empty_text_empty_csv": "passed"})
    summary["offline_checks"] = checks
    subprocess.run([sys.executable, "-c", "import sys,joblib; m=joblib.load('models/lstm.joblib'); m.predict(['A simple question']); assert 'torch' not in sys.modules and 'codecarbon' not in sys.modules and 'lingua' not in sys.modules"], check=True)
    summary["lstm_runtime_imports_torch_codecarbon_or_lingua"] = False
    summary["required_lstm_source_modules"] = ["my_eval.py", "eval_lstm.py", "lstm_models.py", "sequence_models.py"]
    Path("reports/lstm_comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"lstm_accuracy": report["out_of_fold"]["accuracy"], "best_fixed_classical_accuracy": classical["out_of_fold"]["fixed_legacy_nb16"]["accuracy"], "paired": summary["paired_lstm_minus_control"]}), flush=True)


if __name__ == "__main__":
    main()
