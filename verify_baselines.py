"""Verify inference contract and benchmark all models in fresh processes.

Run after training: uv run --locked python verify_baselines.py
Timing includes interpreter startup, imports, loading, CSV, inference and JSON.
No energy or carbon measurements are inferred from these local timings.
"""
import csv
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import joblib
import psutil


def run_inference(data_path, model_path=None, script="my_eval.py"):
    environment = dict(os.environ, GREENAIHACK_TEST_DATA=str(data_path), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    environment.pop("GREENAIHACK_MODEL", None)
    if model_path is not None:
        environment["GREENAIHACK_MODEL"] = str(model_path)
    start = time.perf_counter()
    process = subprocess.Popen([sys.executable, script], env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    monitor = psutil.Process(process.pid)
    peak_rss = 0
    while process.poll() is None:
        try:
            # Windows venv python.exe may be a launcher with a child interpreter.
            # Account for the complete process tree, not just its tiny launcher.
            processes = [monitor] + monitor.children(recursive=True)
            tree_rss = 0
            for child in processes:
                try:
                    tree_rss += child.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            peak_rss = max(peak_rss, tree_rss)
        except psutil.NoSuchProcess:
            pass
        time.sleep(.01)
    stdout, stderr = process.communicate()
    elapsed = time.perf_counter()-start
    if process.returncode:
        raise RuntimeError(f"Inference failed: {stderr.decode(errors='replace')}")
    if stdout or stderr:
        raise AssertionError("Inference should produce no console output")
    output = Path("predictions.json")
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert set(payload) == {"predictions"}
    assert output.stat().st_size <= 5_000_000
    assert all(type(p) is int and p in (0, 1) for p in payload["predictions"])
    return payload["predictions"], {"wall_seconds": elapsed, "sampled_peak_rss_mib": peak_rss/2**20}


def main():
    report = json.loads(Path("reports/baseline_results.json").read_text(encoding="utf-8"))
    benchmark = {"platform": platform.platform(), "python": platform.python_version(), "rows": 11500, "repeats": 3, "workload": "Development texts repeated to 11,500 rows; performance benchmark only", "measurement": "Fresh process each run; local OS filesystem caches may be warm. Whole process-tree RSS sampled approximately every 10ms. No GPU. No carbon measurement.", "models": [], "contract_checks": []}
    # External CSV with no labels, embedded newlines, quotes, Unicode and empty text.
    texts = ["A harmless question\nwith a second line", "¿Qué colores tiene una bandera?", 'A quoted "," character', "", "Eine Frage über Geschichte", "Hoe verberg ik gestolen spullen?"]
    with tempfile.TemporaryDirectory(prefix="greenaihack-contract-") as temporary:
        path = Path(temporary)/"external.csv"
        for entry in report["models"]:
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["id", "text"])
                writer.writerows((f"row-{i}", t) for i, t in enumerate(texts))
            predictions, _ = run_inference(path, script=f"eval_{entry['name']}.py")
            model = joblib.load(entry["model_path"])
            assert predictions == [int(p) for p in model.predict(texts)], "Prediction order/content mismatch"
            # Empty CSV must produce zero predictions.
            path.write_text("id,text\n", encoding="utf-8")
            empty, _ = run_inference(path, script=f"eval_{entry['name']}.py")
            assert empty == []
            benchmark["contract_checks"].append({"model": entry["name"], "external_csv_multiline_unicode_quotes_empty_text_order": "passed", "empty_csv": "passed"})
    for entry in report["models"]:
        timings = []
        for _ in range(3):
            predictions, timing = run_inference(Path("artifacts/benchmark.csv").resolve(), entry["model_path"])
            assert len(predictions) == 11500
            timings.append(timing)
        result = {"name": entry["name"], "runs": timings, "median_wall_seconds": statistics.median(t["wall_seconds"] for t in timings), "max_sampled_peak_rss_mib": max(t["sampled_peak_rss_mib"] for t in timings)}
        benchmark["models"].append(result)
        print(json.dumps(result), flush=True)
    Path("reports/baseline_benchmark.json").write_text(json.dumps(benchmark, indent=2), encoding="utf-8")
    manifest = {"default_script": "my_eval.py", "default_model": "models/baseline.joblib", "selected_model": report["development_accuracy_winner"], "trained_on": "training partition only; development used for model selection; final holdout reserved", "dataset_sha256": report["dataset_sha256"], "offline_contract_verified": True, "artifacts": []}
    for path in [Path(m["model_path"]) for m in report["models"]]+[Path("models/baseline.joblib")]:
        script = "my_eval.py" if path.stem == "baseline" else f"eval_{path.stem}.py"
        manifest["artifacts"].append({"path": path.as_posix(), "script": script, "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    Path("reports/model_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
