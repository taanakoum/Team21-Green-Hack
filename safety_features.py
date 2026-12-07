"""Portable feature transforms; definitions must ship with saved pipelines."""
import re

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def skip_bigrams(text):
    """Pairs separated by one or two tokens, preserving order and accents."""
    words = re.findall(r"\b\w\w+\b", text.casefold())
    return [f"gap{gap}:{words[i]} {words[i+gap]}" for gap in (2, 3) for i in range(len(words)-gap)]


class TextStatistics(TransformerMixin, BaseEstimator):
    """Language-independent, nonlinear counts/ratios; no safety word lists."""
    names = ("log_chars", "log_words", "log_lines", "log_question_marks", "log_exclamations", "log_quotes", "log_brackets", "log_urls", "code_marker", "uppercase_fraction", "digit_fraction", "non_ascii_fraction", "whitespace_fraction", "word_diversity", "mean_word_length", "log_max_word_length", "log_repeated_punctuation", "log_colons")

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for text in X:
            words = re.findall(r"\w+", text.casefold())
            n, w = max(1, len(text)), max(1, len(words))
            rows.append([
                np.log1p(len(text)), np.log1p(len(words)), np.log1p(text.count("\n")),
                np.log1p(text.count("?")), np.log1p(text.count("!")),
                np.log1p(sum(text.count(c) for c in '\"\u201c\u201d\u00ab\u00bb')),
                np.log1p(sum(text.count(c) for c in "()[]{}")),
                np.log1p(len(re.findall(r"https?://|www\.", text))), float("```" in text),
                sum(c.isupper() for c in text)/n, sum(c.isdigit() for c in text)/n,
                sum(ord(c)>127 for c in text)/n, sum(c.isspace() for c in text)/n,
                len(set(words))/w, sum(map(len, words))/w,
                np.log1p(max(map(len, words), default=0)),
                np.log1p(len(re.findall(r"[!?.,:;]{2,}", text))), np.log1p(text.count(":")),
            ])
        return sparse.csr_matrix(np.asarray(rows, dtype=np.float32).reshape(-1, len(self.names)))


class NBLogRatio(TransformerMixin, BaseEstimator):
    """Supervised log class-frequency ratios, learned from fit rows only."""
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        if self.alpha <= 0:
            raise ValueError("alpha must be positive")
        if X.data.size and X.data.min() < 0:
            raise ValueError("NB reweighting requires nonnegative input")
        y = np.asarray(y)
        positive = np.asarray(X[y == 1].sum(axis=0)).ravel()+self.alpha
        negative = np.asarray(X[y == 0].sum(axis=0)).ravel()+self.alpha
        self.ratio_ = np.log(positive/positive.sum())-np.log(negative/negative.sum())
        return self

    def transform(self, X):
        check_is_fitted(self, "ratio_")
        return X.multiply(self.ratio_).tocsr()
