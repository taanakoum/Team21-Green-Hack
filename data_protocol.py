"""Conservative text handling and split-integrity utilities. No language model imports."""
import hashlib
import re
import unicodedata
from collections import defaultdict

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedGroupKFold

SEED = 20261207


class MinimalTextCleaner(TransformerMixin, BaseEstimator):
    """Canonical Unicode and line endings only; preserve linguistic evidence."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n")) for text in X]


def surface_form(text):
    # More aggressive normalization is for grouping ONLY, never model input.
    text = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    return " ".join(re.findall(r"\w+", text))


def stronger_groups(texts):
    from train_baselines import group_prompts
    original, old_audit = group_prompts(texts)
    parent = list(range(len(texts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        parent[find(b)] = find(a)

    seen_original, seen_surface, seen_template = {}, {}, {}
    representatives = []
    for i, text in enumerate(texts):
        key = int(original[i])
        if key in seen_original:
            union(i, seen_original[key])
        else:
            seen_original[key] = i
        surface = surface_form(text)
        if surface in seen_surface:
            union(i, seen_surface[surface])
        else:
            seen_surface[surface] = i
            representatives.append((i, surface))
        template = re.sub(r"\d+", "#", surface)
        if len(surface) >= 40:
            if template in seen_template:
                union(i, seen_template[template])
            else:
                seen_template[template] = i
    rng = np.random.default_rng(SEED+22)
    multipliers = rng.integers(1, 2**32, 64, dtype=np.uint64) | np.uint64(1)
    offsets = rng.integers(0, 2**32, 64, dtype=np.uint64)
    buckets, shingles, near_pairs = defaultdict(list), {}, 0
    for i, text in representatives:
        if len(text) < 30:
            continue
        tokens = {text[j:j+5] for j in range(len(text)-4)}
        values = np.array([int.from_bytes(hashlib.blake2b(t.encode(), digest_size=4).digest(), "little") for t in sorted(tokens)], dtype=np.uint64)
        signature = ((values[:, None]*multipliers+offsets) & np.uint64(0xFFFFFFFF)).min(axis=0)
        keys = [(b, signature[b*4:b*4+4].tobytes()) for b in range(16)]
        for j in sorted({j for key in keys for j in buckets[key]}):
            other = shingles[j]
            if min(len(tokens), len(other))/max(len(tokens), len(other)) >= .85 and len(tokens & other)/len(tokens | other) >= .85:
                union(i, j)
                near_pairs += 1
        shingles[i] = tokens
        for key in keys:
            buckets[key].append(i)
    groups = np.array([find(i) for i in range(len(texts))])
    return groups, {"legacy_word_trigram_audit": old_audit, "character_5gram_near_pairs": near_pairs, "surface_unique": len(seen_surface), "groups": len(np.unique(groups)), "limitation": "Approximate surface LSH, not exhaustive semantic/translation deduplication. Numerical templates may conservatively group distinct intents; labels are never changed."}


def protected_training_indices(splits, groups):
    """Never move exposed rows into the old holdout; purge cross-boundary matches."""
    protected = set(groups[np.concatenate([splits["development"], splits["holdout"]])])
    train = np.array([i for i in splits["train"] if groups[i] not in protected], dtype=int)
    quarantined = np.setdiff1d(splits["train"], train)
    assert not set(groups[train]) & protected
    return train, quarantined


def grouped_folds(indices, labels, languages, groups, n_splits=3, seed=SEED):
    indices = np.asarray(indices)
    strata = np.array([f"{labels[i]}:{languages[i]}" for i in indices])
    # Rare language buckets remain label-stratified rather than silently discarded.
    group_support = {s: len(set(groups[indices[strata == s]])) for s in set(strata)}
    fallback = {}
    for label in np.unique(labels[indices]):
        choices = [s for s in group_support if s.startswith(f"{label}:") and group_support[s] >= n_splits]
        if not choices:
            raise ValueError("Too few independent groups for label-preserving CV")
        fallback[int(label)] = max(choices, key=lambda s: group_support[s])
    strata = np.array([s if group_support[s] >= n_splits else fallback[int(labels[i])] for s, i in zip(strata, indices)])
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    result = []
    for fit, valid in splitter.split(np.zeros(len(indices)), strata, groups[indices]):
        a, b = indices[fit], indices[valid]
        assert not set(groups[a]) & set(groups[b])
        result.append((a, b))
    assert sorted(np.concatenate([v for _, v in result]).tolist()) == sorted(indices.tolist())
    return result
