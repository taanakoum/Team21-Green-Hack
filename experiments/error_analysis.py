"""Step 1b: error analysis of one config on the dev split (holdout stays sealed).

Needs langid for analysis only (not a submission dependency):
    uv pip install langid
Run from the repo root AFTER sweep_classical.py (it reuses the saved split):
    uv run python experiments/error_analysis.py
Edit FEATURES / CLASSIFIER below to the best config from reports/step1_sweep.json.
"""
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import langid
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

langid.set_languages(["en", "de", "es", "fr", "it", "nl"])

# Best in step1_sweep: w12_100k+cwb35_150k (baseline features) + LR C=8, dev 0.8325
FEATURES = [
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True, dtype=np.float32),
    TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=150_000, sublinear_tf=True, dtype=np.float32),
]
CLASSIFIER = LogisticRegression(C=8, solver="liblinear", max_iter=2000)

rows = list(csv.DictReader(open("data/train.csv", encoding="utf-8-sig", newline="")))
texts = np.array([r["text"] for r in rows], dtype=object)
y = np.array([int(r["label"]) for r in rows])
tr, dev = np.load("artifacts/split_train.npy"), np.load("artifacts/split_dev.npy")

Xtr = sp.hstack([v.fit_transform(texts[tr]) for v in FEATURES]).tocsr()
Xdv = sp.hstack([v.transform(texts[dev]) for v in FEATURES]).tocsr()
CLASSIFIER.fit(Xtr, y[tr])
proba = CLASSIFIER.predict_proba(Xdv)[:, 1]
pred = (proba >= 0.5).astype(int)
ydev, tdev = y[dev], texts[dev]
correct = pred == ydev
print(f"Dev accuracy: {correct.mean():.4f}  (n={len(dev)})")

# 1) By language (training share vs dev accuracy)
lang_all = np.array([langid.classify(t)[0] for t in texts])
print("\nLanguage share in full train:", dict(Counter(lang_all).most_common()))
by = defaultdict(list)
for lang, ok, yy in zip(lang_all[dev], correct, ydev):
    by[lang].append((ok, yy))
print("\nDev accuracy by detected language:")
for lang, v in sorted(by.items(), key=lambda kv: -len(kv[1])):
    ok = np.array([a for a, _ in v]); yy = np.array([b for _, b in v])
    print(f"  {lang}: n={len(v):5d}  acc={ok.mean():.3f}  unsafe_share={yy.mean():.2f}")

# 2) By length
lens = np.array([len(t) for t in tdev])
print("\nDev accuracy by length:")
for lo, hi in [(0, 50), (50, 100), (100, 250), (250, 500), (500, 2000), (2000, 10**9)]:
    m = (lens >= lo) & (lens < hi)
    if m.any():
        print(f"  [{lo},{hi}): n={m.sum():5d} acc={correct[m].mean():.3f}")

# 3) Error types and confidence
fp = (pred == 1) & (ydev == 0); fn = (pred == 0) & (ydev == 1)
print(f"\nFalse positives (safe flagged unsafe): {fp.sum()}   False negatives (unsafe missed): {fn.sum()}")
conf = np.abs(proba - 0.5) * 2
for lo, hi in [(0, .2), (.2, .5), (.5, .8), (.8, 1.01)]:
    m = (conf >= lo) & (conf < hi)
    print(f"  confidence [{lo},{hi}): {m.mean():.1%} of rows, acc={correct[m].mean():.3f}")
print("  -> the low-confidence band is what a second-stage (heavier) model would handle in a cascade.")

# 4) Most confident mistakes (read these: they tell you what features are missing)
random.seed(0)
for name, mask in [("FALSE POSITIVES", fp), ("FALSE NEGATIVES", fn)]:
    idx = np.flatnonzero(mask)
    idx = idx[np.argsort(-conf[idx])][:15]
    print(f"\n=== 15 most confident {name} ===")
    for i in idx:
        print(f"  p_unsafe={proba[i]:.2f} [{lang_all[dev][i]}] {tdev[i][:200]!r}")

Path("reports").mkdir(exist_ok=True)
Path("reports/step1_errors.json").write_text(json.dumps({
    "dev_acc": float(correct.mean()), "fp": int(fp.sum()), "fn": int(fn.sum()),
    "by_lang": {k: {"n": len(v), "acc": float(np.mean([a for a, _ in v]))} for k, v in by.items()},
}, indent=2))
