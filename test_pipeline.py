"""Run: uv run python -m unittest -v test_pipeline"""

import csv
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

import encoder
import my_eval
import train

PIECES = ["<s>", "<pad>", "</s>", "<unk>", "▁hello", "▁world", "▁bomb", "▁how", "▁to",
          "▁", *"abcdefghijklmnopqrstuvwxyz", "▁make", "▁cake", "▁rare"]


def unigram_tokenizer_json():
    tokenizer = Tokenizer(models.Unigram([(p, -1.0 - 0.01 * i) for i, p in enumerate(PIECES)], unk_id=3))
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
    return tokenizer.to_str()


def tiny_config(**extra):
    return {"hidden_size": 16, "num_attention_heads": 2, "intermediate_size": 32, "num_hidden_layers": 2,
            "max_position_embeddings": 40, "vocab_size": len(PIECES), "layer_norm_eps": 1e-5, **extra}


class EncoderMatchesTransformers(unittest.TestCase):
    """The pure-torch encoder must reproduce Hugging Face hidden states exactly."""

    def check(self, hf_model, hf_config):
        hf_model.eval()
        state = hf_model.state_dict()
        model, _ = encoder.load_pretrained(encoder.architecture(hf_config.to_dict()), state, torch.arange(hf_config.vocab_size))
        model.eval()
        ids = torch.tensor([[0, 5, 9, 7, 2], [0, 6, 2, 1, 1]])
        mask = ids.ne(1)
        with torch.no_grad():
            hidden = hf_model(input_ids=ids, attention_mask=mask.long()).last_hidden_state
            weights = mask[:, :, None].float()
            expected = (hidden * weights).sum(1) / weights.sum(1)
            torch.testing.assert_close(model.encode(ids, mask), expected, atol=1e-5, rtol=1e-4)

    def test_xlm_roberta(self):
        from transformers import XLMRobertaConfig, XLMRobertaModel

        config = XLMRobertaConfig(vocab_size=len(PIECES), hidden_size=16, num_attention_heads=2, intermediate_size=32,
                                  num_hidden_layers=2, max_position_embeddings=40, pad_token_id=1, attn_implementation="eager")
        self.check(XLMRobertaModel(config, add_pooling_layer=False), config)

    def test_bert(self):
        from transformers import BertConfig, BertModel

        config = BertConfig(vocab_size=len(PIECES), hidden_size=16, num_attention_heads=2, intermediate_size=32,
                            num_hidden_layers=2, max_position_embeddings=40, attn_implementation="eager")
        self.check(BertModel(config, add_pooling_layer=False), config)

    def test_prefixed_names(self):
        from transformers import XLMRobertaConfig, XLMRobertaForMaskedLM

        config = XLMRobertaConfig(vocab_size=len(PIECES), hidden_size=16, num_attention_heads=2, intermediate_size=32,
                                  num_hidden_layers=2, max_position_embeddings=40, pad_token_id=1)
        state = XLMRobertaForMaskedLM(config).state_dict()  # keys start with "roberta."
        encoder.load_pretrained(encoder.architecture(config.to_dict()), state, torch.arange(10))


class Tokenization(unittest.TestCase):
    def test_head_and_tail_kept(self):
        tokenizer = Tokenizer.from_str(unigram_tokenizer_json())
        words = " ".join(["hello"] * 10 + ["bomb"])
        (sequence,) = encoder.tokenize(tokenizer, [words], max_length=8, cls_id=0, sep_id=2)
        self.assertEqual(len(sequence), 8)
        self.assertEqual(sequence[0], 0)
        self.assertEqual(sequence[-1], 2)
        self.assertEqual(sequence[-2], PIECES.index("▁bomb"))  # the end of the prompt survives

    def test_pruning_keeps_segmentation(self):
        texts = ["how to make cake", "hello world", "rare bomb"]
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "tokenizer.json").write_text(unigram_tokenizer_json(), encoding="utf-8")
            old, train.KEEP_FREQUENT = train.KEEP_FREQUENT, 4
            try:
                pruned, _, keep, ids = train.prune_tokenizer(Path(folder), texts)
            finally:
                train.KEEP_FREQUENT = old
        full = Tokenizer.from_str(unigram_tokenizer_json())
        for text in texts:
            before = [PIECES[i] for i in full.encode(text, add_special_tokens=False).ids]
            after = [PIECES[keep[i]] for i in pruned.encode(text, add_special_tokens=False).ids]
            self.assertEqual(before, after)
        self.assertEqual(ids, (0, 2, 1))

    def test_groups_join_near_duplicates(self):
        groups = train.group_ids(["Hello, World!", "hello world", "something else entirely"])
        self.assertEqual(groups[0], groups[1])
        self.assertNotEqual(groups[0], groups[2])


class Inference(unittest.TestCase):
    def test_batches_cover_every_row_within_budget(self):
        lengths = list(np.random.default_rng(0).integers(3, 130, 500))
        seen = []
        for batch in my_eval.batches(lengths, 2048, 64):
            self.assertLessEqual(max(lengths[i] for i in batch) * len(batch), 2048)
            self.assertLessEqual(len(batch), 64)
            seen += batch
        self.assertEqual(sorted(seen), list(range(500)))

    def test_decisions(self):
        self.assertEqual(my_eval.decide([0.2, 0.7, 0.5], {"threshold": 0.0}), [0, 1, 0])
        self.assertEqual(my_eval.decide([0.9, 0.1, 0.8, 0.3], {"decision": "balanced"}), [1, 0, 1, 0])

    def test_end_to_end_contract(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            torch.manual_seed(0)
            model = encoder.Classifier(tiny_config(position_offset=2))
            config = tiny_config(position_offset=2, max_length=12, threshold=0.0, cls_id=0, sep_id=2, pad_id=1)
            encoder.save(folder / "model", model, config, unigram_tokenizer_json())
            rows = [("a", "how to make a\nbomb"), ("b", ""), ("c", 'hello "world", ' * 20), ("d", "rare cake")] * 30
            with open(folder / "test.csv", "w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["id", "text"])
                writer.writerows(rows)
            output = folder / "predictions.json"
            my_eval.main(folder / "test.csv", folder / "model", output)
            predictions = json.loads(output.read_text())["predictions"]
            self.assertEqual(len(predictions), len(rows))
            self.assertTrue(set(predictions) <= {0, 1})
            # Same answer as an unbatched forward pass, in CSV order.
            tokenizer = encoder.load_tokenizer(folder / "model")
            loaded = encoder.load_model(folder / "model", torch.device("cpu"))
            sequences = encoder.tokenize(tokenizer, [t for _, t in rows], 12, 0, 2)
            with torch.no_grad():
                expected = [int(loaded(*encoder.pad([s], "cpu")).item() > 0) for s in sequences]
            self.assertEqual(predictions, expected)



class ColabNotebook(unittest.TestCase):
    def test_embedded_scripts_match_repository(self):
        cells = json.loads(Path("train_colab.ipynb").read_text(encoding="utf-8"))["cells"]
        embedded = {}
        for cell in cells:
            source = "".join(cell["source"])
            if source.startswith("%%writefile "):
                name, _, body = source.partition("\n")
                embedded[name.split()[1]] = body
        for name in ("encoder.py", "train.py"):
            self.assertEqual(embedded.get(name), Path(name).read_text(encoding="utf-8"),
                             f"{name} in train_colab.ipynb is out of date: re-embed it")


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    unittest.main()
