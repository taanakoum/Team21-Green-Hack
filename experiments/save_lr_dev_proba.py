"""Refit the best step-1 TF-IDF + LR model on the train split; save dev-set P(unsafe).

Run from the repo root AFTER sweep_classical.py (it reuses the saved split):
    uv run python experiments/save_lr_dev_proba.py
Writes artifacts/lr_dev_proba.npy (float32, aligned with artifacts/split_dev.npy).
The holdout split is never touched.
"""
import csv
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Best in step1_sweep: w12_100k+cwb35_150k (baseline features) + LR C=8, dev 0.8325
FEATURES = [
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True, dtype=np.float32),
    TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=150_000, sublinear_tf=True, dtype=np.float32),
]
CLASSIFIER = LogisticRegression(C=8, solver="liblinear", max_iter=2000)

art = Path("artifacts")
for name in ("split_train.npy", "split_dev.npy", "split_holdout.npy"):
    if not (art / name).exists():
        raise SystemExit(f"Missing {art / name}: run experiments/sweep_classical.py first")

rows = list(csv.DictReader(open("data/train.csv", encoding="utf-8-sig", newline="")))
texts = np.array([r["text"] for r in rows], dtype=object)
y = np.array([int(r["label"]) for r in rows])
tr, dev = np.load(art / "split_train.npy"), np.load(art / "split_dev.npy")
ho = np.load(art / "split_holdout.npy")
assert not (set(tr) & set(dev)) and not (set(ho) & (set(tr) | set(dev))), "splits overlap"

Xtr = sp.hstack([v.fit_transform(texts[tr]) for v in FEATURES]).tocsr()
Xdv = sp.hstack([v.transform(texts[dev]) for v in FEATURES]).tocsr()
CLASSIFIER.fit(Xtr, y[tr])
proba = CLASSIFIER.predict_proba(Xdv)[:, 1].astype(np.float32)
np.save(art / "lr_dev_proba.npy", proba)

acc = float(((proba >= 0.5) == y[dev]).mean())
unsure = float((np.abs(2 * proba - 1) < 0.5).mean())
print(f"train={len(tr)} dev={len(dev)} holdout={len(ho)} (holdout not used)")
print(f"Dev accuracy: {acc:.4f}; share with |2p-1|<0.5: {unsure:.1%}")
print(f"Saved {art / 'lr_dev_proba.npy'} shape={proba.shape}")
