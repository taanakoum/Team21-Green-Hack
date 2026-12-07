"""Meaningful checks for enriched features and supervised feature isolation."""
import unittest

import numpy as np
from scipy import sparse
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from safety_features import NBLogRatio, TextStatistics, skip_bigrams
from train_escalation import make_subword_features
from prepare_escalation import strip_training_state
from sklearn.neural_network import MLPClassifier


class FeatureTests(unittest.TestCase):
    def test_statistics_empty_and_unicode_are_finite(self):
        values = TextStatistics().fit_transform(["", "¿Qué?\nÄÖÜ 123", "```x``` https://example.com!!!"])
        self.assertEqual(values.shape, (3, len(TextStatistics.names)))
        self.assertTrue(np.isfinite(values.data).all())
        self.assertTrue((values.toarray()[0] == 0).all())
        self.assertEqual(TextStatistics().transform([]).shape, (0, len(TextStatistics.names)))

    def test_ratio_uses_fit_labels_only_and_does_not_mutate_input(self):
        x = sparse.csr_matrix([[4, 0], [3, 0], [0, 3], [0, 4]], dtype=np.float32)
        original = x.copy()
        a = NBLogRatio().fit(x, [0, 0, 1, 1])
        b = NBLogRatio().fit(x, [1, 1, 0, 0])
        np.testing.assert_allclose(a.ratio_, -b.ratio_)
        before = a.ratio_.copy()
        a.transform(sparse.csr_matrix([[100, 1]], dtype=np.float32))
        np.testing.assert_array_equal(before, a.ratio_)
        np.testing.assert_array_equal(x.toarray(), original.toarray())
        self.assertTrue(a.ratio_[0] < 0 < a.ratio_[1])

    def test_skip_features_keep_order_and_gaps(self):
        values = skip_bigrams("this is a simple example")
        self.assertIn("gap2:this simple", values)  # one-letter token is omitted
        self.assertIn("gap3:this example", values)
        self.assertNotIn("gap2:example this", values)

    def test_custom_transform_can_be_cloned_in_a_pipeline(self):
        pipe = Pipeline([("ratio", NBLogRatio(alpha=.5)), ("classifier", LogisticRegression())])
        copied = clone(pipe)
        self.assertEqual(copied.named_steps["ratio"].alpha, .5)

    def test_subword_first_layer_is_an_average_of_embeddings(self):
        vec = make_subword_features()
        texts = ["a simple example", "a simple example", "a simple example", "an unseen extension"]
        x = vec.fit_transform(texts)
        embedding = np.random.default_rng(42).normal(size=(x.shape[1], 4)).astype(np.float32)
        analyzer = vec.build_analyzer()
        indices = [vec.vocabulary_[t] for t in analyzer(texts[3]) if t in vec.vocabulary_]
        np.testing.assert_allclose((x[3] @ embedding).ravel(), embedding[indices].mean(axis=0), atol=1e-6)

    def test_deployment_cleanup_preserves_neural_probabilities(self):
        x = sparse.csr_matrix([[0, 1], [1, 0], [1, 1], [0, 0]], dtype=np.float32)
        clf = MLPClassifier(hidden_layer_sizes=(4,), random_state=42)
        clf.partial_fit(x, [0, 1, 1, 0], classes=[0, 1])
        pipe = Pipeline([("classifier", clf)])
        before = pipe.predict_proba(x)
        strip_training_state(pipe)
        np.testing.assert_array_equal(before, pipe.predict_proba(x))


if __name__ == "__main__":
    unittest.main()
