"""Offline contracts and interleaved full-process benchmarks after preparation."""
import csv
import argparse
import json
import random
import statistics
import tempfile
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np

from train_baselines import SEED
from train_escalation import load_data
from verify_baselines import run_inference


def main():
    report = json.loads(Path("reports/escalation_results.json").read_text(encoding="utf-8"))
    original = json.loads(Path("reports/baseline_results.json").read_text(encoding="utf-8"))
    manifest = json.loads(Path("reports/escalation_manifest.json").read_text(encoding="utf-8"))
    models = {m["name"]: m for m in original["models"]+report["models"]}
    # Distinct rows prevent a sequence model's token cache from benefiting from
    # repeated prompts. No holdout rows or labels are supplied to inference.
    training_texts, training_labels, splits, _ = load_data()
    rng_sample = np.random.default_rng(SEED)
    train = splits["train"]
    selected = np.concatenate([rng_sample.choice(train[training_labels[train] == label], 5750, replace=False) for label in (0, 1)])
    rng_sample.shuffle(selected)
    workload = Path("artifacts/escalation_benchmark.csv")
    with workload.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "text"])
        writer.writerows((i, training_texts[index]) for i, index in enumerate(selected))
    output = {"workload": "11,500 distinct rows sampled class-balanced from the original training partition; performance only, not accuracy evaluation. All controls rerun on this same workload. Earlier baseline timings used repeated development rows and should not be directly compared.", "measurement": "Three fresh processes per model, interleaved randomized order, whole process-tree RSS sampled approximately every 10ms; one numerical thread; offline mode. Includes startup/imports/loading/CSV/features/prediction/JSON. OS caches may be warm. Local Windows CPU timing, not official GWP.", "contract_checks": [], "models": []}
    texts = ["", "A question\nwith a second line", "¿Qué colores tiene una bandera?", "Eine Frage über Geschichte", 'A comma, and a "quote"', "Hoe kan ik iemand helpen?"]
    with tempfile.TemporaryDirectory(prefix="greenaihack-escalation-") as temporary:
        path = Path(temporary)/"external.csv"
        def write_probe():
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["id", "text"])
                writer.writerows(enumerate(texts))
        # Every saved candidate is checked, including the seed robustness runs.
        for entry in report["models"]:
            write_probe()
            predicted, _ = run_inference(path, entry["model_path"])
            expected = joblib.load(entry["model_path"]).predict(texts).tolist()
            assert predicted == expected
            path.write_text("id,text\n", encoding="utf-8")
            predicted, _ = run_inference(path, entry["model_path"])
            assert predicted == []
            output["contract_checks"].append({"name": entry["name"], "external_csv_unicode_multiline_order_empty_text": "passed", "empty_csv": "passed"})
        for artifact in manifest["artifacts"]:
            write_probe()
            predicted, _ = run_inference(path, script=artifact["script"])
            expected = joblib.load(artifact["model_path"]).predict(texts).tolist()
            assert predicted == expected
            output["contract_checks"].append({"script": artifact["script"], "alias_and_predictions": "passed"})
    names = ["word_lr", "word_char_lr", "compact_char34", "enriched_statistics", "mlp_matched_linear", "mlp32"]
    names += [name for name in ("mlp64", "subword_avg32", "cnn") if name in models]
    winner = next(a["source_experiment"] for a in manifest["artifacts"] if a["family"] == "escalated")
    if winner not in names:
        names.append(winner)
    runs = {name: [] for name in names}
    rng = random.Random(SEED)
    for repeat in range(3):
        order = names.copy()
        rng.shuffle(order)
        for name in order:
            predictions, timing = run_inference(workload.resolve(), models[name]["model_path"])
            assert len(predictions) == 11500
            runs[name].append(dict(timing, round=repeat+1))
            print(json.dumps({"model": name, "round": repeat+1, **timing}), flush=True)
    for name in names:
        output["models"].append({"name": name, "accuracy": models[name]["best"]["accuracy"], "model_size_mib": models[name]["model_size_mib"], "runs": runs[name], "median_wall_seconds": statistics.median(r["wall_seconds"] for r in runs[name]), "max_sampled_peak_rss_mib": max(r["sampled_peak_rss_mib"] for r in runs[name])})
    Path("reports/escalation_benchmark.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    manifest["offline_contract_verified"] = True
    Path("reports/escalation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("All saved candidates and server aliases passed offline checks.", flush=True)


def finish_checks():
    """Verify newly added aliases and a missing matched control without repeats."""
    from prepare_escalation import main as prepare
    manifest_path = Path("reports/escalation_manifest.json")
    previous = json.loads(manifest_path.read_text(encoding="utf-8"))
    old_hashes = {a["script"]: a["sha256"] for a in previous["artifacts"]}
    prepare()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    benchmark_path = Path("reports/escalation_benchmark.json")
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    probes = ["", "A question\nwith two lines", "¿Qué colores tiene?", 'A comma, with a "quote"']
    with tempfile.TemporaryDirectory(prefix="greenaihack-alias-") as temporary:
        path = Path(temporary)/"external.csv"
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["id", "text"])
            writer.writerows(enumerate(probes))
        for artifact in manifest["artifacts"]:
            if old_hashes.get(artifact["script"]) == artifact["sha256"]:
                continue
            predictions, _ = run_inference(path, script=artifact["script"])
            assert predictions == joblib.load(artifact["model_path"]).predict(probes).tolist()
            benchmark["contract_checks"].append({"script": artifact["script"], "alias_and_predictions": "passed"})
    if not any(m["name"] == "mlp_matched_linear" for m in benchmark["models"]):
        report = json.loads(Path("reports/escalation_results.json").read_text(encoding="utf-8"))
        model = next(m for m in report["models"] if m["name"] == "mlp_matched_linear")
        runs = []
        for repeat in range(3):
            predictions, timing = run_inference(Path("artifacts/escalation_benchmark.csv").resolve(), model["model_path"])
            assert len(predictions) == 11500
            runs.append(dict(timing, round=repeat+1))
        benchmark["models"].append({"name": model["name"], "accuracy": model["best"]["accuracy"], "model_size_mib": model["model_size_mib"], "runs": runs, "median_wall_seconds": statistics.median(r["wall_seconds"] for r in runs), "max_sampled_peak_rss_mib": max(r["sampled_peak_rss_mib"] for r in runs), "order_note": "Additional matched-feature control measured immediately after the interleaved runs, three fresh processes on the identical workload."})
    subprocess.run([sys.executable, "-c", "import sys,joblib; m=joblib.load('models/cnn.joblib'); m.predict(['A simple question']); assert 'torch' not in sys.modules"], check=True)
    benchmark["cnn_runtime_torch_import"] = False
    benchmark_path.write_text(json.dumps(benchmark, indent=2), encoding="utf-8")
    manifest["offline_contract_verified"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Final aliases, matched-feature timing control and PyTorch-free CNN runtime verified.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finish-checks", action="store_true", help="Check only changed aliases and missing timing controls")
    args = parser.parse_args()
    finish_checks() if args.finish_checks else main()
