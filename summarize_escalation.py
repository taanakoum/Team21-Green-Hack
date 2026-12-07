"""Summarize measured results and update the next-step plan without retraining."""
import json
from pathlib import Path

from scipy.stats import binomtest


def main():
    report = json.loads(Path("reports/escalation_results.json").read_text(encoding="utf-8"))
    benchmark = json.loads(Path("reports/escalation_benchmark.json").read_text(encoding="utf-8"))
    manifest = json.loads(Path("reports/escalation_manifest.json").read_text(encoding="utf-8"))
    selected = next(a for a in manifest["artifacts"] if a["family"] == "escalated")
    winner = next(m for m in report["models"] if m["name"] == selected["source_experiment"])
    pair = winner["paired_vs_original_combined"]
    discordant = pair["newly_correct"]+pair["regressions"]
    exploratory_p = float(binomtest(pair["newly_correct"], discordant, .5).pvalue) if discordant else 1.0
    models = benchmark["models"]
    pareto = []
    for model in models:
        dominated = any(other["accuracy"] >= model["accuracy"] and other["median_wall_seconds"] <= model["median_wall_seconds"] and (other["accuracy"] > model["accuracy"] or other["median_wall_seconds"] < model["median_wall_seconds"]) for other in models)
        if not dominated:
            pareto.append(model["name"])
    summary = {
        "experiments_completed": len(report["models"]),
        "outer_train_rows": 17501, "development_rows": 3750, "reserved_holdout_rows": 3749,
        "holdout_evaluated": False,
        "accuracy_candidate": selected,
        "paired_accuracy_comparison": {**pair, "net_correct_rows": pair["newly_correct"]-pair["regressions"], "exploratory_exact_mcnemar_p": exploratory_p, "caveat": "Row-level descriptive test after development tuning, not adjusted for selection/multiple comparisons or correlated groups; not confirmatory evidence."},
        "mlp_seed_robustness": report["mlp_seed_robustness"],
        "subword_seed_robustness": report["subword_avg_seed_robustness"],
        "local_accuracy_time_pareto_candidates": pareto,
        "pareto_caveat": "Median local CPU time only; ignores timing noise and is not the official accuracy/GWP ranking.",
        "all_models_offline_verified": manifest["offline_contract_verified"],
        "pretrained_encoder": {"status": "not_run", "decision": "Conditional next experiment, not a promoted model. Review semantic errors first, then test one compact general multilingual encoder only if a meaningful gain is plausible. Existing scratch neural models do not improve reliably, and the classical gain is tiny.", "constraints": ["Use only provided data for task fine-tuning", "Verify all six languages, license, checkpoint provenance and absence of safety-task pretraining", "Save all model/tokenizer/config files locally", "Compare complete CPU/quantized versus GPU inference footprint before increasing model size"]},
        "finalization": "Keep holdout reserved until configuration selection. Evaluate once, then retrain final configuration on all supplied data. Obtain explicit confirmation before committing or submitting."
    }
    Path("reports/escalation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plan_path = Path("reports/escalation_plan.json")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["status"] = "executed_through_classical_enrichment_mlp_subword_and_bounded_cnn"
    for stage, status in zip(plan["next_experiments_in_order"], ["completed", "completed_with_seed_checks", "completed_subword_and_bounded_cnn", "conditional_not_run"]):
        stage["status"] = status
    plan["next_action"] = summary["pretrained_encoder"]
    plan["execution_summary"] = summary
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(json.dumps({"selected": selected["source_experiment"], "accuracy": selected["development_accuracy"], "exploratory_p": exploratory_p, "local_pareto": pareto}), flush=True)


if __name__ == "__main__":
    main()
