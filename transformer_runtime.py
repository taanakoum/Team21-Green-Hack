"""Offline tokenization and CPU ONNX inference; no torch/transformers imports."""
import json
import os
import unicodedata
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


def tokenize_texts(tokenizer, texts, maximum=128, bos=0, eos=2):
    clean = [unicodedata.normalize("NFC", t.replace("\r\n", "\n").replace("\r", "\n")) for t in texts]
    encoded = tokenizer.encode_batch(clean, add_special_tokens=False)
    output = []
    for item in encoded:
        tokens = item.ids
        if len(tokens) <= maximum-2:
            output.append([bos]+tokens+[eos])
        else:
            head = (maximum-3)//2
            tail = maximum-3-head
            output.append([bos]+tokens[:head]+[eos]+tokens[-tail:]+[eos])
    return output


def padded_batch(sequences, pad=1):
    width = max(map(len, sequences))
    ids = np.full((len(sequences), width), pad, dtype=np.int64)
    mask = np.zeros_like(ids)
    for row, tokens in enumerate(sequences):
        ids[row, :len(tokens)] = tokens
        mask[row, :len(tokens)] = 1
    return ids, mask


class OnnxSafetyTransformer:
    def __init__(self, directory):
        import onnxruntime as ort
        directory = Path(directory)
        self.metadata = json.loads((directory/"metadata.json").read_text(encoding="utf-8"))
        self.tokenizer = Tokenizer.from_file(str(directory/"tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(os.environ.get("GREENAIHACK_ORT_THREADS", "4"))
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(directory/self.metadata["onnx_file"]), sess_options=options, providers=["CPUExecutionProvider"])

    def predict_proba(self, texts):
        if not len(texts):
            return np.empty((0, 2))
        sequences = tokenize_texts(self.tokenizer, texts, self.metadata["max_length"], self.metadata["bos_id"], self.metadata["eos_id"])
        order = np.argsort([len(x) for x in sequences], kind="stable")
        p = np.empty(len(sequences), dtype=np.float64)
        for start in range(0, len(order), self.metadata["batch_size"]):
            indices = order[start:start+self.metadata["batch_size"]]
            ids, mask = padded_batch([sequences[i] for i in indices], self.metadata["pad_id"])
            logits = self.session.run(None, {"input_ids": ids, "attention_mask": mask})[0].reshape(-1)
            p[indices] = 1/(1+np.exp(-np.clip(logits, -50, 50)))
        return np.column_stack([1-p, p])

    def predict(self, texts):
        return (self.predict_proba(texts)[:, 1] >= self.metadata.get("threshold", .5)).astype(int)
