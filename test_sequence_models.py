"""Checks export parity and masks that protect sequence semantics."""
import unittest

import numpy as np
import torch

from sequence_models import WordSubwordEncoder
from train_cnn import TinyCNN, export, probabilities


class SequenceTests(unittest.TestCase):
    def test_head_tail_gap_is_masked(self):
        encoder = WordSubwordEncoder(max_tokens=8).fit(["hello world example"]*3)
        encoded = encoder.encode([" ".join(f"word{i}" for i in range(20))])[0]
        self.assertTrue((encoded[3] == 0).all())
        self.assertEqual(int((encoded != 0).any(axis=1).sum()), 7)

    def test_numpy_export_matches_torch_on_padding_unicode_and_truncation(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        encoder = WordSubwordEncoder(max_tokens=8).fit(["hello world example", "¿Qué colores tiene?", "Eine Frage über Geschichte"]*3)
        probes = ["", "hello", "unknown", "¿Qué?\nüber", " ".join(["hello world"]*20)]
        ids = torch.from_numpy(encoder.encode(probes))
        model = TinyCNN(encoder.size_).eval()
        expected = probabilities(model, ids)
        actual = export(model, encoder).predict_proba(probes)
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
        self.assertEqual(actual.shape, (len(probes), 2))


if __name__ == "__main__":
    unittest.main()
