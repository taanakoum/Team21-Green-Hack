import unittest

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from data_protocol import MinimalTextCleaner
from decision_models import CalibratedDecision, ExpertDecision, SharedLinearExperts
from safety_features import NBLogRatio
from train_decisions_cv import best_threshold


class DecisionTests(unittest.TestCase):
    def test_threshold_tie_prefers_default(self):
        threshold, accuracy = best_threshold(np.array([0, 0, 1, 1]), np.array([.1, .2, .8, .9]))
        self.assertEqual(threshold, .5)
        self.assertEqual(accuracy, 1)

    def test_shared_projection_and_cascade_equal_reference_predictions(self):
        texts = ["a harmless normal question", "a normal question about history", "a harmless example", "a dangerous harmful request", "a harmful example request", "a dangerous question"]*3
        labels = [0, 0, 0, 1, 1, 1]*3
        def features(cap, char=False):
            word = TfidfVectorizer(max_features=cap, min_df=1, ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32)
            value = FeatureUnion([("word", word), ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, dtype=np.float32))]) if char else word
            return Pipeline([("clean", MinimalTextCleaner()), ("features", value)])
        word = Pipeline([("representation", features(25)), ("classifier", LogisticRegression())]).fit(texts, labels)
        plain = Pipeline([("representation", features(8, True)), ("classifier", LogisticRegression(C=2))]).fit(texts, labels)
        nb = Pipeline([("representation", features(8, True)), ("nb_ratio", NBLogRatio()), ("classifier", LogisticRegression(C=16))]).fit(texts, labels)
        experts = SharedLinearExperts(word, plain, nb)
        probes = ["", "a normal question", "a dangerous request", "an unseen question\nwith Unicode café"]
        expected = np.column_stack([m.predict_proba(probes)[:, 1] for m in (word, plain, nb)])
        np.testing.assert_allclose(experts.probabilities(probes), expected, atol=2e-6, rtol=2e-6)
        fast = ExpertDecision(experts, kind="cascade", margin=0)
        np.testing.assert_array_equal(fast.predict(probes), word.predict(probes))
        slow = ExpertDecision(experts, kind="cascade", margin=1, alpha=.25, threshold=.53)
        np.testing.assert_array_equal(slow.predict(probes), (.25*expected[:, 1]+.75*expected[:, 2] >= .53).astype(int))
        tuned = CalibratedDecision(nb, threshold=.53)
        np.testing.assert_array_equal(tuned.predict(probes), (expected[:, 2] >= .53).astype(int))


if __name__ == "__main__":
    unittest.main()
