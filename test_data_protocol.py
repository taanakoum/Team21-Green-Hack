"""Checks cleaning semantics, cross-boundary quarantine and fold-local learning."""
import unittest
import warnings

import numpy as np

from data_protocol import MinimalTextCleaner, grouped_folds, protected_training_indices, stronger_groups
from train_nested_cv import fit_on_split, select_one_se


class ProtocolTests(unittest.TestCase):
    def test_cleaning_preserves_semantics_and_indentation(self):
        raw = "  nicht café cafe\u0301\r\n\t```no``` Ａ\u200b"
        clean = MinimalTextCleaner().transform([raw])[0]
        self.assertEqual(clean, "  nicht café café\n\t```no``` Ａ\u200b")
        self.assertEqual(MinimalTextCleaner().transform([clean])[0], clean)

    def test_stronger_groups_catch_punctuation_format_and_number_variants(self):
        texts = ["A question about the history of a country?", "A question about the history of a country!", "A\u200b question about the history of a country?", "An example containing enough shared words and the number 12345 for a template", "An example containing enough shared words and the number 98765 for a template", "Completely different"]
        groups, _ = stronger_groups(texts)
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(groups[0], groups[2])
        self.assertEqual(groups[3], groups[4])
        self.assertNotEqual(groups[0], groups[5])

    def test_quarantine_does_not_replace_or_move_holdout_rows(self):
        splits = {"train": np.array([0, 1, 2, 3]), "development": np.array([4]), "holdout": np.array([5])}
        groups = np.array([0, 1, 2, 3, 1, 2])
        keep, quarantine = protected_training_indices(splits, groups)
        self.assertEqual(keep.tolist(), [0, 3])
        self.assertEqual(quarantine.tolist(), [1, 2])
        self.assertEqual(splits["holdout"].tolist(), [5])

    def test_folds_cover_rows_once_and_keep_groups_together(self):
        groups = np.repeat(np.arange(60), 2)
        labels = np.tile([0, 1], 60)
        languages = np.repeat(["en", "de", "es"], 40)
        rows = np.arange(120)
        folds = grouped_folds(rows, labels, languages, groups)
        self.assertEqual(sorted(np.concatenate([v for _, v in folds]).tolist()), rows.tolist())
        for fit, valid in folds:
            self.assertFalse(set(groups[fit]) & set(groups[valid]))
            self.assertEqual(set(languages[valid]), {"en", "de", "es"})

    def test_validation_vocabulary_and_labels_cannot_change_training(self):
        texts = np.array(["red normal question", "blue normal question"]*4+["secretvalidationtoken unseen text", "secretvalidationtoken other text"])
        labels = np.array([0, 1]*4+[0, 1])
        fit, valid = np.arange(8), np.array([8, 9])
        config = {"family": "word", "C": 2, "clean": True, "nb": True}
        a, pa = fit_on_split(texts, labels, fit, valid, config, {})
        changed = labels.copy()
        changed[valid] = 1-changed[valid]
        b, pb = fit_on_split(texts, changed, fit, valid, config, {})
        vocab = a.named_steps["representation"].named_steps["features"].vocabulary_
        self.assertNotIn("secretvalidationtoken", vocab)
        np.testing.assert_array_equal(a.named_steps["classifier"].coef_, b.named_steps["classifier"].coef_)
        np.testing.assert_array_equal(a.named_steps["nb_ratio"].ratio_, b.named_steps["nb_ratio"].ratio_)
        np.testing.assert_array_equal(pa, pb)

    def test_rare_language_cell_keeps_rows_without_invalid_stratification(self):
        rows = np.arange(60)
        labels = rows % 2
        languages = np.array(["en"]*60, dtype="<U10")
        languages[1] = "mixed"
        original = languages.copy()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            folds = grouped_folds(rows, labels, languages, rows)
        self.assertEqual(sum(1 in valid for _, valid in folds), 1)
        np.testing.assert_array_equal(languages, original)

    def test_one_se_selects_simpler_model_without_using_outer_scores(self):
        trials = [{"config": {"family": "full", "nb": True, "C": 16, "clean": True}, "mean_accuracy": .83, "standard_error_heuristic": .01}, {"config": {"family": "small", "nb": False, "C": 2, "clean": True}, "mean_accuracy": .825, "standard_error_heuristic": .01}]
        selected, _ = select_one_se(trials)
        self.assertEqual(selected["config"]["family"], "small")


if __name__ == "__main__":
    unittest.main()
