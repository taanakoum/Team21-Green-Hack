"""Step 1 sweep: classical models on the existing grouped split (dev only, holdout sealed).

uv run python experiments/sweep_classical.py
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from train_baselines import group_prompts, make_split  # noqa: E402

rows = list(csv.DictReader(open("data/train.csv", encoding="utf-8-sig", newline="")))
texts = np.array([r["text"] for r in rows], dtype=object)
y = np.array([int(r["label"]) for r in rows])
groups, _ = group_prompts(texts)
splits = make_split(y, groups)
tr, dev = splits["train"], splits["development"]
Path("artifacts").mkdir(exist_ok=True)
np.save("artifacts/split_train.npy", tr); np.save("artifacts/split_dev.npy", dev); np.save("artifacts/split_holdout.npy", splits["holdout"])

def word(cap=100_000, ngr=(1, 2)):
    return TfidfVectorizer(ngram_range=ngr, min_df=2, max_features=cap, sublinear_tf=True, dtype=np.float32)

def char(an="char_wb", ngr=(3, 5), cap=150_000, min_df=3):
    return TfidfVectorizer(analyzer=an, ngram_range=ngr, min_df=min_df, max_features=cap, sublinear_tf=True, dtype=np.float32)

feature_sets = {
    "w12_100k+cwb35_150k (baseline)": [word(), char()],
    "w12_200k+cwb25_300k": [word(200_000), char(ngr=(2, 5), cap=300_000)],
    "w13_nocap+cwb15_nocap": [word(None, (1, 3)), char(ngr=(1, 5), cap=None, min_df=2)],
    "w12_50k+cwb34_75k (cheap)": [word(50_000), char(ngr=(3, 4), cap=75_000)],
    "w12_100k+char15_200k": [word(), char("char", (1, 5), 200_000)],
}

results = []
cache = {}
for fname, vecs in feature_sets.items():
    t0 = time.perf_counter()
    Xtr = sp.hstack([v.fit_transform(texts[tr]) for v in vecs]).tocsr()
    t1 = time.perf_counter()
    Xdv = sp.hstack([v.transform(texts[dev]) for v in vecs]).tocsr()
    tx = time.perf_counter() - t1
    cache[fname] = (Xtr, Xdv)
    clfs = [(f"LR C={c}", LogisticRegression(C=c, solver="liblinear", max_iter=2000)) for c in (8, 16, 32, 64)]
    clfs += [(f"SVM C={c}", LinearSVC(C=c, max_iter=10000)) for c in (0.3, 1.0)]
    clfs += [("SGD modhuber", SGDClassifier(loss="modified_huber", alpha=2e-5, max_iter=50, random_state=0))]
    for cname, clf in clfs:
        clf.fit(Xtr, y[tr])
        acc = float((clf.predict(Xdv) == y[dev]).mean())
        results.append({"features": fname, "clf": cname, "dev_acc": round(acc, 4), "n_feat": Xtr.shape[1], "dev_transform_s_per_1k": round(tx / len(dev) * 1000, 3)})
        print(json.dumps(results[-1]), flush=True)

# NB-SVM (log-count ratio scaling) on baseline features
Xtr, Xdv = cache["w12_200k+cwb25_300k"]
def nb_ratio(X, yy, a=1.0):
    p = np.asarray(X[yy == 1].sum(0)).ravel() + a
    q = np.asarray(X[yy == 0].sum(0)).ravel() + a
    return np.log((p / p.sum()) / (q / q.sum()))
r = nb_ratio(Xtr, y[tr])
for c in (4, 16, 64):
    clf = LogisticRegression(C=c, solver="liblinear", max_iter=2000).fit(Xtr.multiply(r).tocsr(), y[tr])
    acc = float((clf.predict(Xdv.multiply(r).tocsr()) == y[dev]).mean())
    results.append({"features": "w12_200k+cwb25_300k", "clf": f"NBSVM-LR C={c}", "dev_acc": round(acc, 4)})
    print(json.dumps(results[-1]), flush=True)

Path("reports/step1_sweep.json").write_text(json.dumps(results, indent=2))
