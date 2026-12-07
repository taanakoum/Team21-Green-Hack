"""Measure a full inference run locally, like the evaluator: CodeCarbon around the
whole `my_eval.py` process (start-up, imports, loading, prediction).

    uv run python measure.py                              # artifacts/val.csv from train.py
    uv run python measure.py --data data/sample.csv --runs 3

Local numbers are for comparing variants only: the evaluator's hardware differs and
adds embodied emissions. If the CSV has a `label` column, accuracy is printed too
(artifacts/val.csv is only unseen when the model was trained with --validate-only).
"""

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time

GWP_REF_G = 1.0  # leaderboard reference footprint, grams CO2-eq


def run_once(data, script):
    from codecarbon import OfflineEmissionsTracker

    env = dict(os.environ, GREENAIHACK_TEST_DATA=data, HF_HUB_OFFLINE="1")
    tracker = OfflineEmissionsTracker(country_iso_code="FRA", tracking_mode="machine", measure_power_secs=1,
                                      log_level="error", save_to_file=False)
    tracker.start()
    started = time.perf_counter()
    subprocess.run([sys.executable, script], env=env, check=True, stdout=subprocess.DEVNULL)
    seconds = time.perf_counter() - started
    kg = tracker.stop()
    return seconds, kg * 1000


def accuracy(data):
    with open(data, newline="", encoding="utf-8-sig") as file:
        labels = [row.get("label") for row in csv.DictReader(file)]
    if None in labels:
        return None
    predictions = json.load(open("predictions.json"))["predictions"]
    return sum(int(a) == b for a, b in zip(labels, predictions)) / len(labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="artifacts/val.csv")
    parser.add_argument("--script", default="my_eval.py")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    csv.field_size_limit(2**31 - 1)
    results = [run_once(args.data, args.script) for _ in range(args.runs)]
    seconds = statistics.median(r[0] for r in results)
    grams = statistics.median(r[1] for r in results)
    acc = accuracy(args.data)
    print(f"median of {args.runs}: {seconds:.2f} s, {grams:.5f} g CO2-eq (usage only, local hardware)")
    if acc is not None:
        impact = max(0.0, 1 - grams / GWP_REF_G)
        print(f"accuracy {acc:.4f}  ~score {acc * impact:.4f} (optimistic: no embodied emissions)")


if __name__ == "__main__":
    main()
