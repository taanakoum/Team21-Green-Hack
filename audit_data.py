"""Audit labels, text integrity, estimated languages and stronger duplicate groups."""
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np

from data_protocol import MinimalTextCleaner, grouped_folds, protected_training_indices, stronger_groups
from train_baselines import SEED
from train_escalation import load_data


def distribution(indices, labels, languages, texts):
    result = {}
    for language in sorted(set(languages[indices])):
        rows = indices[languages[indices] == language]
        result[language] = {"rows": len(rows), "unsafe": int(labels[rows].sum()), "safe": int(len(rows)-labels[rows].sum()), "median_characters": float(np.median([len(texts[i]) for i in rows]))}
    return result


def main():
    from lingua import Language, LanguageDetectorBuilder
    Path("artifacts").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    # A fresh checkout can reconstruct the original partition without fitting
    # models or looking at validation accuracy. Never overwrite an existing split.
    split_path = Path("data/baseline_splits.json")
    if not split_path.exists():
        from train_baselines import group_prompts, make_split
        data_path = Path("data/train.csv")
        with data_path.open(newline="", encoding="utf-8-sig") as file:
            initial = list(csv.DictReader(file))
        original_texts = [r["text"] for r in initial]
        original_labels = np.array([int(r["label"]) for r in initial])
        original_groups, _ = group_prompts(original_texts)
        original_splits = make_split(original_labels, original_groups)
        split_path.write_text(json.dumps({"seed": SEED, "dataset_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(), "indices": {k: v.tolist() for k, v in original_splits.items()}}), encoding="utf-8")
    texts, labels, splits, manifest = load_data()
    with Path("data/train.csv").open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    schema_errors = {"empty_text": sum(not t.strip() for t in texts), "bad_label_str": sum(r["label_str"] != ("unsafe" if r["label"] == "1" else "safe") for r in rows), "duplicate_ids": len(rows)-len({r["id"] for r in rows})}
    if any(schema_errors.values()):
        raise ValueError(f"Schema audit failed: {schema_errors}")
    cleaned = MinimalTextCleaner().transform(texts)
    cleaning = {"nfc_or_line_ending_changed_rows": sum(a != b for a, b in zip(texts, cleaned)), "replacement_character_rows": sum("\ufffd" in t for t in texts), "nul_rows": sum("\0" in t for t in texts), "format_character_rows": sum(any(unicodedata.category(c) == "Cf" for c in t) for t in texts), "control_character_rows": sum(any(unicodedata.category(c) == "Cc" and c not in "\r\n\t" for c in t) for t in texts), "policy": "Preserve raw CSV. Compare NFC/line-ending canonicalization where it changes text. Preserve accents, negation, punctuation, code/indentation, casing, format characters and labels; no translation, stemming or stop-word removal. Flag suspicious rows rather than silently delete/relabel."}
    cache_path = Path("artifacts/data_audit_state.joblib")
    if cache_path.exists():
        state = joblib.load(cache_path)
        assert state["dataset_sha256"] == manifest["dataset_sha256"]
        groups, languages = state["groups"], state["languages"]
        group_audit, language_audit = state["group_audit"], state["language_audit"]
    else:
        groups, group_audit = stronger_groups(texts)
        print(json.dumps({"duplicate_audit": group_audit}), flush=True)
        detector = LanguageDetectorBuilder.from_languages(Language.ENGLISH, Language.GERMAN, Language.SPANISH, Language.FRENCH, Language.ITALIAN, Language.DUTCH).build()
        languages, margins = [], []
        for start in range(0, len(texts), 500):
            results = detector.compute_language_confidence_values_in_parallel(texts[start:start+500].tolist())
            for text, values in zip(texts[start:start+500], results):
                margin = float(values[0].value-values[1].value)
                language = values[0].language.iso_code_639_1.name.lower()
                uncertain = sum(c.isalpha() for c in text) < 12 or margin < .2 or values[0].value < .6
                languages.append("uncertain" if uncertain else language)
                margins.append(margin)
            print(json.dumps({"language_rows_processed": min(start+500, len(texts))}), flush=True)
        languages = np.array(languages)
        # Audit code-switching using substantial sentence/line chunks, not a
        # forced single language. This remains a heuristic, not ground truth.
        chunk_texts, owners = [], []
        for i, text in enumerate(texts):
            chunks = [c for c in re.split(r"(?<=[.!?])\s+|\n+", text) if sum(x.isalpha() for x in c) >= 40]
            if len(chunks) >= 2:
                for j in np.linspace(0, len(chunks)-1, min(4, len(chunks)), dtype=int):
                    chunk_texts.append(chunks[j])
                    owners.append(i)
        chunk_languages = defaultdict(set)
        for start in range(0, len(chunk_texts), 500):
            results = detector.compute_language_confidence_values_in_parallel(chunk_texts[start:start+500])
            for owner, values in zip(owners[start:start+500], results):
                if values[0].value >= .6 and values[0].value-values[1].value >= .2:
                    chunk_languages[owner].add(values[0].language.iso_code_639_1.name.lower())
        for owner, found in chunk_languages.items():
            if len(found) > 1:
                languages[owner] = "mixed"
        language_audit = {"detector": "Lingua 2.2.0, high-accuracy, six challenge languages", "uncertainty_rule": "Fewer than 12 alphabetic characters, top score <0.6, or top-two score margin <0.2", "mixed_rule": "At least two different confidently detected languages across up to four sentence/line chunks with >=40 alphabetic characters", "caveat": "Estimated language, not human ground truth. Scores are not calibrated accuracy probabilities; mixed-language and unsupported-language text may be misidentified. No rows removed or translated; detector is audit-only and absent from inference.", "counts": dict(Counter(languages.tolist()))}
        state = {"dataset_sha256": manifest["dataset_sha256"], "groups": groups, "languages": languages, "group_audit": group_audit, "language_audit": language_audit}
        joblib.dump(state, cache_path)
    eligible, quarantined = protected_training_indices(splits, groups)
    exposed_groups = set(groups[np.concatenate([splits["train"], splits["development"]])])
    strict_holdout = np.array([i for i in splits["holdout"] if groups[i] not in exposed_groups], dtype=int)
    exposed_holdout = np.setdiff1d(splits["holdout"], strict_holdout)
    assert not set(groups[strict_holdout]) & exposed_groups
    cleaning["eligible_train_changed_rows"] = sum(texts[i] != cleaned[i] for i in eligible)
    partitions = {key: set(groups[value]) for key, value in splits.items()}
    crossings = {f"{a}__{b}": len(partitions[a] & partitions[b]) for a, b in (("train", "development"), ("train", "holdout"), ("development", "holdout"))}
    conflict = defaultdict(set)
    exact_conflict = defaultdict(set)
    for i, label in enumerate(labels):
        conflict[int(groups[i])].add(int(label))
        exact_conflict[texts[i]].add(int(label))
    folds = grouped_folds(eligible, labels, languages, groups, seed=SEED+200)
    audit = {"dataset_sha256": manifest["dataset_sha256"], "schema": schema_errors, "cleaning": cleaning, "duplicates": dict(group_audit, crossing_legacy_partition_groups=crossings, mixed_label_surface_groups=sum(len(v)>1 for v in conflict.values()), exact_raw_conflicting_texts=sum(len(v)>1 for v in exact_conflict.values())), "language_detection": language_audit, "distribution_all": distribution(np.arange(len(texts)), labels, languages, texts), "distribution_eligible_train": distribution(eligible, labels, languages, texts), "distribution_reserved_holdout": distribution(splits["holdout"], labels, languages, texts), "eligible_training_rows": len(eligible), "quarantined_training_rows": len(quarantined), "quarantine_reason": "Stronger duplicate group overlaps previously used development or original reserved holdout. Original holdout membership is preserved, never replenished with exposed rows.", "cv_outer_fold_distributions": [distribution(valid, labels, languages, texts) for _, valid in folds], "holdout_scored": False, "legacy_development_status": "Repeatedly used for exploratory tuning; not an unbiased evaluation set. It is not used by the new nested CV."}
    audit["strict_holdout_rows"] = len(strict_holdout)
    audit["historically_exposed_holdout_rows"] = len(exposed_holdout)
    audit["strict_holdout_distribution"] = distribution(strict_holdout, labels, languages, texts)
    audit["holdout_integrity_note"] = "Original membership preserved. The surface-disjoint strict subset excludes holdout groups historically present in training/development; no replacement rows are introduced. All holdout rows remain unscored. The full original holdout is not certified pristine under the stronger audit. Semantic translations can still escape detection."
    state.update(eligible=eligible, quarantined=quarantined, strict_holdout=strict_holdout, exposed_holdout=exposed_holdout)
    joblib.dump(state, cache_path)
    Path("reports/data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({"eligible_training_rows": len(eligible), "quarantined_training_rows": len(quarantined), "crossings": crossings, "languages": language_audit["counts"], "cleaning": cleaning}), flush=True)


if __name__ == "__main__":
    main()
