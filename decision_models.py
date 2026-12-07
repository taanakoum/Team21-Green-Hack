"""Thresholded/calibrated classifiers and shared-feature ensembles for offline CPU use."""
import numpy as np
from scipy import sparse
from scipy.special import expit, logit
from sklearn.preprocessing import normalize


def clipped(p):
    return np.clip(p, 1e-6, 1-1e-6)


def stack_features(p):
    return np.column_stack([logit(clipped(p)), np.abs(p[:, 1]-p[:, 2])])


class CalibratedDecision:
    def __init__(self, base, threshold=.5, method=None, calibrator=None):
        self.base, self.threshold = base, threshold
        self.method, self.calibrator = method, calibrator
        self.classes_ = np.array([0, 1])

    def predict_proba(self, texts):
        p = self.base.predict_proba(texts)[:, 1]
        if self.method == "sigmoid":
            p = self.calibrator.predict_proba(logit(clipped(p)).reshape(-1, 1))[:, 1]
        elif self.method == "isotonic":
            p = self.calibrator.predict(p)
        p = clipped(p)
        return np.column_stack([1-p, p])

    def predict(self, texts):
        return (self.predict_proba(texts)[:, 1] >= self.threshold).astype(int)


class SharedLinearExperts:
    """One word tokenization and one character pass for three linear experts."""
    def __init__(self, word_model, plain_model, nb_model):
        self.cleaner = word_model.named_steps["representation"].named_steps["clean"]
        self.word_vectorizer = word_model.named_steps["representation"].named_steps["features"]
        parts = dict(plain_model.named_steps["representation"].named_steps["features"].transformer_list)
        small = parts["word"]
        self.char_vectorizer = parts["char"]
        features = sorted(small.vocabulary_, key=small.vocabulary_.get)
        self.small_word_indices = np.array([self.word_vectorizer.vocabulary_[f] for f in features])
        np.testing.assert_allclose(small.idf_, self.word_vectorizer.idf_[self.small_word_indices], rtol=0, atol=0)
        self.word_coef = word_model.named_steps["classifier"].coef_[0]
        self.word_bias = word_model.named_steps["classifier"].intercept_[0]
        plain, nb = plain_model.named_steps["classifier"], nb_model.named_steps["classifier"]
        self.slow_coef = np.stack([plain.coef_[0], nb.coef_[0]*nb_model.named_steps["nb_ratio"].ratio_])
        self.slow_bias = np.array([plain.intercept_[0], nb.intercept_[0]])

    def fast(self, texts):
        clean = self.cleaner.transform(texts)
        xword = self.word_vectorizer.transform(clean)
        return clean, xword, expit(np.asarray(xword @ self.word_coef+self.word_bias).ravel())

    def slow(self, clean, xword):
        small = normalize(xword[:, self.small_word_indices], norm="l2", copy=True)
        chars = self.char_vectorizer.transform(clean)
        x = sparse.hstack([small, chars], format="csr")
        return expit(np.asarray(x @ self.slow_coef.T+self.slow_bias))

    def probabilities(self, texts):
        clean, word, pfast = self.fast(texts)
        return np.column_stack([pfast, self.slow(clean, word)])


class ExpertDecision:
    def __init__(self, experts, kind="ensemble", alpha=.5, threshold=.5, fast_threshold=.5, margin=1, meta=None):
        self.experts, self.kind, self.alpha = experts, kind, alpha
        self.threshold, self.fast_threshold, self.margin = threshold, fast_threshold, margin
        self.meta = meta
        self.classes_ = np.array([0, 1])

    def _values(self, texts):
        if self.kind != "cascade":
            p = self.experts.probabilities(texts)
            if self.kind == "stack":
                result = self.meta.predict_proba(stack_features(p))[:, 1]
            else:
                result = self.alpha*p[:, 1]+(1-self.alpha)*p[:, 2]
            return result, np.ones(len(texts), dtype=bool)
        clean, word, result = self.experts.fast(texts)
        routed = np.abs(result-self.fast_threshold) < self.margin
        if routed.any():
            slow = self.experts.slow([text for text, keep in zip(clean, routed) if keep], word[routed])
            result[routed] = self.alpha*slow[:, 0]+(1-self.alpha)*slow[:, 1]
        return result, routed

    def predict_proba(self, texts):
        p, _ = self._values(texts)
        return np.column_stack([1-p, p])

    def predict(self, texts):
        p, routed = self._values(texts)
        thresholds = np.where(routed, self.threshold, self.fast_threshold) if self.kind == "cascade" else self.threshold
        return (p >= thresholds).astype(int)
