"""Local CodeCarbon comparison. Never imported by evaluation entry points.

French-mix usage estimates on local hardware are not evaluator total GWP.
Run only after training finishes: uv run --locked python measure_impact.py
"""
import argparse
import csv
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path


def unit_values(data):
    return {"energy_wh": float(data["energy_consumed"])*1000,
            "cpu_energy_wh": float(data["cpu_energy"])*1000,
            "ram_energy_wh": float(data["ram_energy"])*1000,
            "gpu_energy_wh": float(data["gpu_energy"])*1000,
            "usage_g_co2eq_french_mix": float(data["emissions"])*1000}


def worker(args):
    from dataclasses import asdict
    from codecarbon import OfflineEmissionsTracker
    from codecarbon.output_methods.base_output import OutputMethod
    import psutil
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, GREENAIHACK_TEST_DATA=str(Path(args.data).resolve()), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    environment.pop("GREENAIHACK_MODEL", None)
    tracker = OfflineEmissionsTracker(country_iso_code="FRA", project_name=args.script,
        measure_power_secs=.5, tracking_mode="process", gpu_ids=[],
        force_mode_cpu_load=True, force_mode_constant=False,
        force_cpu_power=None, force_ram_power=None,
        output_methods=[OutputMethod.CSV], emissions_endpoint="",
        output_dir=str(output.parent), output_file=output.stem+"_emissions.csv",
        log_level="warning")
    tracker.start()
    start = time.perf_counter()
    peak_rss = 0
    try:
        process = subprocess.Popen([sys.executable, args.script], env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        monitor = psutil.Process(process.pid)
        while process.poll() is None:
            try:
                tree = [monitor]+monitor.children(recursive=True)
                resident = 0
                for member in tree:
                    try:
                        resident += member.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                peak_rss = max(peak_rss, resident)
            except psutil.NoSuchProcess:
                pass
            time.sleep(.05)
        stdout, stderr = process.communicate()
        elapsed = time.perf_counter()-start
        if process.returncode:
            raise RuntimeError(stderr.decode(errors="replace"))
        if stdout or stderr:
            raise AssertionError("Inference entry point must not log inputs or predictions")
    finally:
        emissions = tracker.stop()
    if emissions is None or not hasattr(tracker, "final_emissions_data"):
        raise RuntimeError("CodeCarbon produced no measurement; check its logs/lock")
    data = asdict(tracker.final_emissions_data)
    values = unit_values(data)
    assert values["gpu_energy_wh"] == 0, "CPU-only measurement unexpectedly includes GPU energy"
    assert values["energy_wh"] > 0 and values["usage_g_co2eq_french_mix"] > 0
    predictions = json.loads(Path("predictions.json").read_text(encoding="utf-8"))["predictions"]
    with Path(args.data).open(newline="", encoding="utf-8-sig") as file:
        rows = sum(1 for _ in csv.DictReader(file))
    assert len(predictions) == rows and all(type(p) is int and p in (0, 1) for p in predictions)
    measurement = {"script": args.script, "rows": rows, "inference_wall_seconds": elapsed,
        "tracked_duration_seconds": float(data["duration"]), "peak_process_tree_rss_mib": peak_rss/2**20, **values,
        "codecarbon_version": data["codecarbon_version"], "cpu_model": data["cpu_model"],
        "tracking_mode": data["tracking_mode"], "country_iso_code": data["country_iso_code"],
        "gpu_ids_tracked": [], "hardware_tracking_modes": [{"kind": type(h).__name__, "mode": getattr(h, "_mode", None)} for h in tracker._hardware],
        "raw_csv": (output.parent/(output.stem+"_emissions.csv")).as_posix()}
    output.write_text(json.dumps(measurement, indent=2), encoding="utf-8")


def main(args):
    if not Path("reports/lstm_cv_results.json").exists() or not json.loads(Path("reports/lstm_cv_results.json").read_text()).get("complete"):
        raise ValueError("Complete LSTM training before measuring comparative inference impact")
    directory = Path("artifacts/impact")/uuid.uuid4().hex[:12]
    directory.mkdir(parents=True)
    candidates = [("cv_selected", "eval_cv_selected.py"), ("nb16_audited", "eval_nb16_audited.py"), ("lstm", "eval_lstm.py")]
    decision_path = Path("reports/decision_cv_results.json")
    if decision_path.exists():
        if not json.loads(decision_path.read_text()).get("complete"):
            raise ValueError("Finish decision-model training before measuring comparative impact")
        candidates += [("decision_"+name, "eval_decision_"+name+".py") for name in ("selected", "ensemble", "cascade", "stack")]
    if not Path("models/nb16_audited.joblib").exists():
        raise ValueError("Run compare_lstm.py first to prepare the audited classical control")
    if args.models:
        if "transformer" in args.models:
            verification = json.loads(Path("reports/transformer_verification.json").read_text())
            if not verification.get("complete"):
                raise ValueError("Verify the quantized transformer before impact comparison")
            candidates.append(("transformer", "eval_transformer.py"))
        unknown = set(args.models)-{name for name,_ in candidates}
        if unknown: raise ValueError(f"Unknown comparison models: {sorted(unknown)}")
        candidates = [(name,script) for name,script in candidates if name in args.models]
    runs = {name: [] for name, _ in candidates}
    rng = random.Random(20261207)
    for repeat in range(3):
        order = candidates.copy()
        rng.shuffle(order)
        for name, script in order:
            output = directory/f"{name}_{repeat+1}.json"
            logs = directory/f"{name}_{repeat+1}.log"
            with logs.open("w", encoding="utf-8") as file:
                result = subprocess.run([sys.executable, __file__, "--worker", "--script", script,
                    "--data", args.data, "--output", str(output)], stdout=file, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"CodeCarbon run failed; inspect {logs}")
            data = json.loads(output.read_text(encoding="utf-8"))
            runs[name].append(data)
            print(json.dumps({"model": name, "repeat": repeat+1, **unit_values_from_record(data)}), flush=True)
    report = {"workload_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        "rows_per_run": next(iter(runs.values()))[0]["rows"],
        "workload_note": "Default workload is label-free old-development text, unseen by current fitted models because cross-boundary duplicate groups were purged. No safety accuracy or threshold tuning is performed on this workload. See separate 11,500-row familiar-training throughput profile and cascade routing fractions.",
        "scope": "CodeCarbon process mode: instrumentation process and complete inference subprocess tree, including interpreter startup, imports, loading, text processing and output. Instrumentation overhead is included.",
        "power_method": "Automatic detected-CPU TDP/load estimate and process-tree RAM estimate; no manually assigned watts. Sampling interval 0.5 seconds.",
        "electricity_mix": "FRA for standardized comparison; not a claim about actual local electricity or identical evaluator factors.",
        "limitations": "Local usage estimates only. No embodied footprint, evaluator hardware profile or official ranking. Short runs, instrumentation, model estimates, OS caches and other machine activity introduce uncertainty. All comparison runs occur after training.",
        "gpu_policy": "No inference model uses GPU; explicit empty GPU list and zero recorded GPU energy checked.",
        "models": []}
    for name, _ in candidates:
        report["models"].append({"name": name, "runs": runs[name],
            **{f"median_{key}": statistics.median(r[key] for r in runs[name]) for key in ("inference_wall_seconds", "energy_wh", "usage_g_co2eq_french_mix")},
            "energy_wh_range": [min(r["energy_wh"] for r in runs[name]), max(r["energy_wh"] for r in runs[name])],
            "peak_process_tree_rss_mib": max(r["peak_process_tree_rss_mib"] for r in runs[name])})
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")


def unit_values_from_record(data):
    return {key: data[key] for key in ("inference_wall_seconds", "energy_wh", "usage_g_co2eq_french_mix")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--script", default="eval_cv_selected.py")
    parser.add_argument("--data", default="artifacts/unseen_benchmark.csv")
    parser.add_argument("--models", nargs="+", help="Optional model names to compare; transformer requires completed verification")
    parser.add_argument("--report", default="reports/local_impact_comparison.json")
    parser.add_argument("--output", default="artifacts/impact/probe.json")
    options = parser.parse_args()
    worker(options) if options.worker else main(options)
