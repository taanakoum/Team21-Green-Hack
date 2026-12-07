"""One controlled word-order CNN experiment, with NumPy-only server inference."""
import json
import os
import time
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import joblib
import numpy as np
import torch
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits
from torch import nn

from sequence_models import SubwordCNNClassifier, WordSubwordEncoder
from train_baselines import SEED
from train_escalation import REPORT, add_result, inner_partition, load_data, persist


class TinyCNN(nn.Module):
    def __init__(self, vocabulary):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary, 32, padding_idx=0)
        nn.init.normal_(self.embedding.weight, std=.1)
        with torch.no_grad():
            self.embedding.weight[0].zero_()
        self.convs = nn.ModuleList([nn.Conv1d(32, 24, k) for k in (2, 3, 5)])
        self.dropout = nn.Dropout(.3)
        self.output = nn.Linear(32+3*24, 1)

    def forward(self, ids):
        valid = ids.ne(0).any(dim=2)
        counts = ids.ne(0).sum(dim=2).clamp(min=1).unsqueeze(-1)
        words = self.embedding(ids).sum(dim=2)/counts
        average = words.sum(dim=1)/valid.sum(dim=1).clamp(min=1).unsqueeze(-1)
        pooled = [average]
        for conv in self.convs:
            kernel = conv.kernel_size[0]
            mask = valid.unfold(1, kernel, 1).all(dim=2).unsqueeze(1)
            activations = torch.relu(conv(words.transpose(1, 2)))
            pooled.append(activations.masked_fill(~mask, 0).amax(dim=2))
        return self.output(self.dropout(torch.cat(pooled, dim=1))).squeeze(-1)


def probabilities(model, ids):
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(ids), 128):
            outputs.extend(torch.sigmoid(model(ids[start:start+128])).numpy())
    p = np.array(outputs, dtype=np.float32)
    return np.column_stack([1-p, p])


def train_epoch(model, optimizer, ids, labels):
    model.train()
    order = torch.randperm(len(ids))
    total = 0.0
    for batch in order.split(64):
        optimizer.zero_grad(set_to_none=True)
        logits = model(ids[batch])
        loss = nn.functional.binary_cross_entropy_with_logits(logits, labels[batch])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        total += float(loss.detach())*len(batch)
    return total/len(ids)


def export(model, encoder):
    model.eval()
    array = lambda value: value.detach().cpu().numpy().copy()
    return SubwordCNNClassifier(encoder, array(model.embedding.weight), [(array(conv.weight), array(conv.bias)) for conv in model.convs], array(model.output.weight), array(model.output.bias))


def main():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    if report.get("cnn_complete"):
        print("CNN experiment already complete.")
        return
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    texts, labels, splits, _ = load_data()
    train, dev = splits["train"], splits["development"]
    fit, stop, _ = inner_partition(texts, labels, train)
    start = time.perf_counter()
    inner_encoder = WordSubwordEncoder().fit(texts[fit])
    xi = torch.from_numpy(inner_encoder.encode(texts[fit]))
    xs = torch.from_numpy(inner_encoder.encode(texts[stop]))
    yi = torch.tensor(labels[fit], dtype=torch.float32)
    net = TinyCNN(inner_encoder.size_)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    history, best_loss, best_epoch, patience = [], float("inf"), 1, 0
    for epoch in range(1, 17):
        train_loss = train_epoch(net, optimizer, xi, yi)
        loss = float(log_loss(labels[stop], probabilities(net, xs)))
        history.append({"epoch": epoch, "training_bce": train_loss, "inner_stop_log_loss": loss})
        print(json.dumps({"stage": "inner_cnn", **history[-1]}), flush=True)
        if loss < best_loss-1e-4:
            best_loss, best_epoch, patience = loss, epoch, 0
        else:
            patience += 1
        if patience >= 3:
            break
    search_seconds = time.perf_counter()-start
    del xi, xs, inner_encoder, net, optimizer
    encoder = WordSubwordEncoder().fit(texts[train])
    xt = torch.from_numpy(encoder.encode(texts[train]))
    xd = torch.from_numpy(encoder.encode(texts[dev]))
    yt = torch.tensor(labels[train], dtype=torch.float32)
    torch.manual_seed(SEED)
    net = TinyCNN(encoder.size_)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    start = time.perf_counter()
    for epoch in range(1, best_epoch+1):
        loss = train_epoch(net, optimizer, xt, yt)
        print(json.dumps({"stage": "refit_cnn", "epoch": epoch, "training_bce": loss}), flush=True)
    seconds = time.perf_counter()-start
    expected = probabilities(net, xd)
    deployed = export(net, encoder)
    with threadpool_limits(limits=1):
        actual = deployed.predict_proba(texts[dev])
    max_error = float(np.max(np.abs(expected-actual)))
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)
    np.testing.assert_array_equal(actual[:, 1] >= .5, expected[:, 1] >= .5)
    baseline_predictions = joblib.load("models/word_char_lr.joblib").predict(texts[dev])
    config = {"seed": SEED, "embedding_dim": 32, "conv_channels": 24, "kernel_widths_words": [2, 3, 5], "dropout": .3, "learning_rate": .003, "weight_decay": .01, "batch_size": 64, "max_tokens": 128, "truncation": "first 63 tokens, masked gap, last 64 tokens", "subwords_per_token": 16, "character_ngram_range": [3, 5], "subword_vocabulary_cap": 12000, "epochs": best_epoch, "parameters": sum(p.numel() for p in net.parameters()), "training_backend": f"torch {torch.__version__}, CPU only", "inference_backend": "NumPy only, no PyTorch import or GPU use"}
    add_result(report, "cnn", deployed, labels[dev], (actual[:, 1] >= .5).astype(int), config, seconds, baseline_predictions, {"inner_search_seconds": search_seconds, "inner_search": history, "export_max_probability_difference_on_development": max_error, "export_development_labels_identical": True, "development_truncated_rows": sum(len(encoder.tokens(t))>128 for t in texts[dev])})
    report["cnn_complete"] = True
    report["cnn_gate_reason"] = "One bounded test of ordered local word patterns after bag-based neural models failed to improve reliably and error diagnostics exposed vocabulary/negation weaknesses. No pretrained data used."
    persist(report)


if __name__ == "__main__":
    main()
