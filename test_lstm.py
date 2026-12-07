import unittest

import numpy as np
import torch

from lstm_models import RecurrentWordEncoder, split_segments
from train_lstm_cv import TinyBiLSTM, export, probabilities


class LSTMTests(unittest.TestCase):
    def test_truncation_resets_state_and_keeps_prompt_owners(self):
        enc = RecurrentWordEncoder(max_tokens=8).fit(["a simple example"]*3)
        ids = enc.encode([" ".join(["example"]*20), "", "simple"])
        _, lengths, owners = split_segments(ids)
        self.assertEqual(owners.tolist(), [0, 0, 1, 2])
        self.assertEqual(lengths.tolist(), [3, 4, 1, 1])

    def test_numpy_matches_torch_and_predictions_ignore_batch_padding(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        enc = RecurrentWordEncoder(max_tokens=8).fit(["a simple example", "¿Qué colores tiene?", "Eine Frage über Geschichte"]*3)
        texts = ["", "simple", "¿Qué?\nüber", " ".join(["simple example"]*20)]
        model = TinyBiLSTM(enc.size_).eval()
        actual = export(model, enc).predict_proba(texts)
        np.testing.assert_allclose(actual, probabilities(model, enc.encode(texts)), rtol=5e-6, atol=5e-6)
        np.testing.assert_allclose(actual[1], export(model, enc).predict_proba([texts[1]])[0], atol=1e-6)
        self.assertEqual(export(model, enc).predict_proba([]).shape, (0, 2))


if __name__ == "__main__":
    unittest.main()
