"""Aggregate development error diagnostics; no raw prompts or predictions logged."""
import json
import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import brier_score_loss, log_loss
from threadpoolctl import threadpool_limits

from train_baselines import metrics
from train_escalation import load_data


def main():
    texts, labels, splits, _ = load_data()
    dev = splits["development"]
    texts, labels = texts[dev], labels[dev]
    lengths = np.array([len(t) for t in texts])
    baseline = joblib.load("models/word_char_lr.joblib")
    words = baseline.named_steps["features"].transformer_list[0][1].vocabulary_
    novelty = []
    for text in texts:
        tokens = re.findall(r"(?u)\b\w\w+\b", text.lower())
        novelty.append(sum(t not in words for t in tokens)/max(1, len(tokens)))
    novelty = np.array(novelty)
    masks = {
        "under_100_chars": lengths < 100,
        "100_to_499_chars": (lengths >= 100) & (lengths < 500),
        "500_plus_chars": lengths >= 500,
        "multiline": np.array(["\n" in t for t in texts]),
        "quoted_or_code": np.array([bool(re.search(r'["\u201c\u201d\u00ab\u00bb]|```', t)) for t in texts]),
        "negation_marker": np.array([bool(re.search(r"\b(no|not|never|nicht|kein|keine|keinen|ne|pas|jamais|non|mai|niet|geen|nunca|sin|senza|zonder|ohne)\b", t.casefold())) for t in texts]),
        "over_20_percent_unseen_words": novelty > .2,
        "over_50_percent_unseen_words": novelty > .5,
    }
    report = {"partition": "Original development split only", "rows": len(dev), "holdout_evaluated": False, "slice_caveat": "Slices overlap. Negation/quotation markers are descriptive heuristics, not semantic annotations or proven causes. No reliable language annotations are available, so no claimed per-language scores.", "models": []}
    experiment = json.loads(Path("reports/escalation_results.json").read_text(encoding="utf-8"))
    paths = {m["name"]: m["model_path"] for m in experiment["models"]}
    names = ["word_char_lr"]+[n for n in ("enriched_statistics", "mlp32", "mlp64", "subword_avg32", "cnn") if n in paths]
    winner = max((m for m in experiment["models"] if "_seed" not in m["name"]), key=lambda m: m["best"]["accuracy"])["name"]
    if winner not in names:
        names.append(winner)
    paths["word_char_lr"] = "models/word_char_lr.joblib"
    with threadpool_limits(limits=1):
        for name in names:
            model = joblib.load(paths[name])
            probabilities = model.predict_proba(texts)
            predictions = (probabilities[:, 1] >= .5).astype(int)
            confidence = probabilities.max(axis=1)
            wrong = predictions != labels
            result = {"name": name, "overall": metrics(labels, predictions), "log_loss": float(log_loss(labels, probabilities)), "brier_score": float(brier_score_loss(labels, probabilities[:, 1])), "errors": int(wrong.sum()), "errors_at_90_percent_confidence": int((wrong & (confidence >= .9)).sum()), "slices": {}}
            for key, mask in masks.items():
                if mask.any():
                    result["slices"][key] = {"rows": int(mask.sum()), "unsafe_rows": int(labels[mask].sum()), **metrics(labels[mask], predictions[mask])}
            report["models"].append(result)
            print(json.dumps({"name": name, "errors": result["errors"], "high_confidence_errors": result["errors_at_90_percent_confidence"]}), flush=True)
    Path("reports/escalation_error_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
