"""Prepare offline server artifacts and manifests without Git or submissions."""
import hashlib
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
from sklearn.neural_network import MLPClassifier


def strip_training_state(model):
    classifier = model.named_steps.get("classifier")
    if isinstance(classifier, MLPClassifier):
        # These arrays are never referenced by the inference forward pass.
        for key in ("_optimizer", "_best_coefs", "_best_intercepts"):
            classifier.__dict__.pop(key, None)
    return model


def main():
    path = Path("reports/escalation_results.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    original = json.loads(Path("reports/baseline_results.json").read_text(encoding="utf-8"))
    probes = ["", "A question\nwith two lines", "A quoted request about historical events", "¿Qué colores tiene una bandera?", "Eine Frage über Geschichte"]
    for entry in report["models"]:
        if not entry["name"].startswith(("mlp32", "mlp64", "subword_avg32")):
            continue
        if entry.get("deployment_cleanup"):
            continue
        model = joblib.load(entry["model_path"])
        before = model.predict_proba(probes)
        strip_training_state(model)
        np.testing.assert_array_equal(before, model.predict_proba(probes))
        joblib.dump(model, entry["model_path"], compress=0)
        entry["model_size_mib"] = Path(entry["model_path"]).stat().st_size/2**20
        entry["deployment_cleanup"] = "Removed optimizer and unused early-stopping weight copies; exact probe probabilities preserved. Artifact is for inference; use trainer to retrain."
    # Summarize all seed repetitions, but never choose a deployment seed by score.
    for family in ("mlp", "subword_avg"):
        base = [m for m in report["models"] if m["name"] in (f"{family}32", f"{family}64")]
        if not base:
            continue
        chosen = max(base, key=lambda m: m["best"]["accuracy"])
        repeats = [m for m in report["models"] if m["name"] == chosen["name"] or m["name"].startswith(chosen["name"]+"_seed")]
        values = [m["best"]["accuracy"] for m in repeats]
        report[f"{family}_seed_robustness"] = {"configuration": chosen["name"], "runs": len(values), "mean_accuracy": float(np.mean(values)), "sample_std_accuracy": float(np.std(values, ddof=1)) if len(values)>1 else None, "deployment_seed_policy": "Original fixed seed; seed repetitions are uncertainty checks, not candidates to cherry-pick."}
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    candidates = [m for m in report["models"] if "_seed" not in m["name"]]+original["models"]
    families = {
        "refined": [m for m in candidates if m["name"].startswith("compact_")],
        "compact_char34": [m for m in candidates if m["name"] == "compact_char34"],
        "enriched": [m for m in candidates if m["name"].startswith(("enriched_", "nb_ratio_"))],
        "neural": [m for m in candidates if m["name"] in ("mlp32", "mlp64")],
        "subword": [m for m in candidates if m["name"] in ("subword_avg32", "subword_avg64")],
        "cnn": [m for m in candidates if m["name"] == "cnn"],
        "escalated": candidates,
    }
    artifacts = []
    for family, options in families.items():
        if not options:
            continue
        winner = max(options, key=lambda m: m["best"]["accuracy"])
        target = Path("models")/f"{family}.joblib"
        if Path(winner["model_path"]).resolve() != target.resolve():
            shutil.copyfile(winner["model_path"], target)
        artifacts.append({"family": family, "source_experiment": winner["name"], "development_accuracy": winner["best"]["accuracy"], "script": f"eval_{family}.py", "model_path": target.as_posix(), "bytes": target.stat().st_size, "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
    manifest = {"dataset_sha256": report["dataset_sha256"], "holdout_evaluated": False, "trained_on": "Original training partition only", "selection": "Development accuracy within each family, original seed for neural models; official ranking/GWP unmeasured", "required_source_modules": ["my_eval.py", "safety_features.py", "sequence_models.py"], "artifacts": artifacts}
    Path("reports/escalation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(artifacts, indent=2), flush=True)


if __name__ == "__main__":
    main()
