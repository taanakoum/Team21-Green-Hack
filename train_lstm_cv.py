"""Train a preregistered small BiLSTM on the same audited 3x3 CV partitions."""
import hashlib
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
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from threadpoolctl import threadpool_limits

from data_protocol import grouped_folds
from lstm_models import RecurrentWordEncoder, SubwordBiLSTMClassifier, split_segments
from train_baselines import SEED, metrics
from train_escalation import load_data
from train_nested_cv import grouped_bootstrap_accuracy

REPORT = Path("reports/lstm_cv_results.json")


class TinyBiLSTM(nn.Module):
    def __init__(self, vocabulary):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary, 32, padding_idx=0)
        nn.init.normal_(self.embedding.weight, std=.1)
        with torch.no_grad():
            self.embedding.weight[0].zero_()
        self.input_dropout = nn.Dropout(.2)
        self.lstm = nn.LSTM(32, 32, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(.3)
        self.output = nn.Linear(128, 1)

    def forward(self, ids, lengths, owners, texts):
        counts = ids.ne(0).sum(dim=2).clamp(min=1).unsqueeze(-1)
        words = self.input_dropout(self.embedding(ids).sum(dim=2)/counts)
        packed = pack_padded_sequence(words, lengths.cpu(), batch_first=True, enforce_sorted=False)
        sequence, _ = self.lstm(packed)
        states, _ = pad_packed_sequence(sequence, batch_first=True)
        mask = torch.arange(states.shape[1])[None, :] < lengths[:, None]
        sums = states.sum(dim=1)
        maxima = states.masked_fill(~mask[:, :, None], -torch.inf).amax(dim=1)
        total = torch.zeros(texts, 64).index_add(0, owners, sums)
        count = torch.zeros(texts).index_add(0, owners, lengths.float())
        maximum = torch.full((texts, 64), -torch.inf).scatter_reduce(0, owners[:, None].expand(-1, 64), maxima, reduce="amax", include_self=True)
        pooled = torch.cat([total/count[:, None], maximum], dim=1)
        return self.output(self.dropout(pooled)).squeeze(-1)


def batch_tensors(ids):
    segments, lengths, owners = split_segments(ids)
    return torch.from_numpy(segments), torch.from_numpy(lengths), torch.from_numpy(owners), len(ids)


def probabilities(model, ids):
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(ids), 128):
            outputs.extend(torch.sigmoid(model(*batch_tensors(ids[start:start+128]))).numpy())
    p = np.array(outputs, dtype=np.float32)
    return np.column_stack([1-p, p])


def train_epoch(model, optimizer, ids, labels):
    model.train()
    total = 0.0
    order = torch.randperm(len(ids)).numpy()
    for start in range(0, len(order), 64):
        batch = order[start:start+64]
        optimizer.zero_grad(set_to_none=True)
        logits = model(*batch_tensors(ids[batch]))
        loss = nn.functional.binary_cross_entropy_with_logits(logits, labels[batch])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        total += float(loss.detach())*len(batch)
    return total/len(ids)


def encoder():
    return RecurrentWordEncoder(max_tokens=192, max_subwords=16, vocab_size=12000)


def choose_epochs(texts, labels, languages, groups, rows, context):
    histories = []
    for fold, (fit, valid) in enumerate(grouped_folds(rows, labels, languages, groups, seed=SEED+201)):
        enc = encoder().fit(texts[fit])
        xfit, xvalid = enc.encode(texts[fit]), enc.encode(texts[valid])
        yfit = torch.tensor(labels[fit], dtype=torch.float32)
        torch.manual_seed(SEED)
        model = TinyBiLSTM(enc.size_)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
        history, best, patience = [], float("inf"), 0
        for epoch in range(1, 13):
            start = time.perf_counter()
            loss = train_epoch(model, optimizer, xfit, yfit)
            valid_loss = float(log_loss(labels[valid], probabilities(model, xvalid)))
            history.append({"epoch": epoch, "training_bce": loss, "inner_validation_log_loss": valid_loss})
            print(json.dumps({"context": context, "inner_fold": fold+1, **history[-1], "seconds": time.perf_counter()-start}), flush=True)
            if valid_loss < best-1e-4:
                best, patience = valid_loss, 0
            else:
                patience += 1
            if patience >= 3:
                break
        histories.append(history)
    common = min(map(len, histories))
    mean_losses = [float(np.mean([h[epoch]["inner_validation_log_loss"] for h in histories])) for epoch in range(common)]
    chosen = int(np.argmin(mean_losses))+1
    return chosen, {"fold_histories": histories, "common_epoch_mean_log_losses": mean_losses, "selected_epochs": chosen, "selection_note": "Only inner folds select epochs. Inner tuning loss is not reported as generalization accuracy."}


def export(model, enc):
    array = lambda value: value.detach().cpu().numpy().copy()
    weights = []
    for suffix in ("", "_reverse"):
        weights.append((array(getattr(model.lstm, "weight_ih_l0"+suffix)), array(getattr(model.lstm, "weight_hh_l0"+suffix)), array(getattr(model.lstm, "bias_ih_l0"+suffix)+getattr(model.lstm, "bias_hh_l0"+suffix))))
    return SubwordBiLSTMClassifier(enc, array(model.embedding.weight), weights, array(model.output.weight), array(model.output.bias))


def fit_final(texts, labels, rows, epochs, context):
    enc = encoder().fit(texts[rows])
    ids = enc.encode(texts[rows])
    targets = torch.tensor(labels[rows], dtype=torch.float32)
    torch.manual_seed(SEED)
    model = TinyBiLSTM(enc.size_)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    for epoch in range(1, epochs+1):
        loss = train_epoch(model, optimizer, ids, targets)
        print(json.dumps({"context": context, "refit_epoch": epoch, "training_bce": loss}), flush=True)
    return model.eval(), enc


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    texts, labels, _, dataset = load_data()
    state = joblib.load("artifacts/data_audit_state.joblib")
    assert state["dataset_sha256"] == dataset["dataset_sha256"]
    rows, languages, groups = state["eligible"], state["languages"], state["groups"]
    protocol = {"dataset_sha256": dataset["dataset_sha256"], "classical_protocol_sha256": json.loads(Path("reports/validation_protocol.json").read_text())["protocol_sha256"], "architecture": "32-dimensional learned character subword embeddings; 1-layer bidirectional LSTM, 32 units/direction; masked mean/max pooling; binary head", "seed": SEED, "learning_rate": .003, "weight_decay": .01, "input_dropout": .2, "output_dropout": .3, "batch_size": 64, "max_tokens": 192, "truncation": "Head/tail encoded as separate sequences, recurrent state reset across omitted text", "inner_folds": 3, "outer_folds": 3, "epoch_selection": "Mean log loss across common evaluated epochs in 3 inner folds; max 12, patience 3 per fold", "caveat": "Same outer folds as prior research; comparison is internal and adaptive research history remains. No holdout scoring. Fixed architecture and learning rate are not changed from outer results.", "training_backend": f"torch {torch.__version__}, CPU", "deployment_backend": "NumPy, no PyTorch import"}
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    protocol["protocol_sha256"] = fingerprint
    path = Path("reports/lstm_protocol.json")
    if path.exists():
        assert json.loads(path.read_text())["protocol_sha256"] == fingerprint
    else:
        path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    report = json.loads(REPORT.read_text()) if REPORT.exists() else {"protocol_sha256": fingerprint, "outer_folds": [], "holdout_scored": False, "development_scored": False}
    assert report["protocol_sha256"] == fingerprint
    if report.get("complete"):
        print("LSTM comparison already complete.")
        return
    oof = np.full(len(texts), -1, dtype=int)
    for fold, (fit, valid) in enumerate(grouped_folds(rows, labels, languages, groups, seed=SEED+200)):
        checkpoint = Path(f"artifacts/lstm_outer_{fingerprint[:12]}_{fold}.joblib")
        if len(report["outer_folds"]) > fold:
            saved = joblib.load(checkpoint)
            np.testing.assert_array_equal(saved["validation_indices"], valid)
            oof[valid] = saved["predictions"]
            continue
        epochs, tuning = choose_epochs(texts, labels, languages, groups, fit, f"outer_{fold+1}")
        model, enc = fit_final(texts, labels, fit, epochs, f"outer_{fold+1}")
        expected = probabilities(model, enc.encode(texts[valid]))
        deployed = export(model, enc)
        with threadpool_limits(limits=1):
            actual = deployed.predict_proba(texts[valid])
        np.testing.assert_allclose(actual, expected, rtol=5e-6, atol=5e-6)
        np.testing.assert_array_equal(actual[:, 1] >= .5, expected[:, 1] >= .5)
        predictions = (actual[:, 1] >= .5).astype(int)
        oof[valid] = predictions
        joblib.dump({"validation_indices": valid, "predictions": predictions}, checkpoint)
        controls = joblib.load(f"artifacts/cv_outer_{fold}.joblib")
        paired = {}
        for name in ("fixed_legacy_nb16", "nested_selected"):
            a, b = predictions == labels[valid], controls[name] == labels[valid]
            paired[name] = {"lstm_only_correct": int((a & ~b).sum()), "control_only_correct": int((b & ~a).sum())}
        report["outer_folds"].append({"fold": fold+1, "fit_rows": len(fit), "valid_rows": len(valid), "inner_tuning": tuning, "scores": metrics(labels[valid], predictions), "paired": paired, "export_max_probability_error": float(np.max(np.abs(actual-expected)))})
        REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"outer_fold_complete": fold+1, "accuracy": report["outer_folds"][-1]["scores"]["accuracy"]}), flush=True)
    assert (oof[rows] >= 0).all()
    by_language = {lang: {"rows": int((languages[rows] == lang).sum()), **metrics(labels[rows[languages[rows] == lang]], oof[rows[languages[rows] == lang]])} for lang in sorted(set(languages[rows]))}
    report["out_of_fold"] = {**metrics(labels[rows], oof[rows]), "by_estimated_language": by_language, "macro_six_language_accuracy": float(np.mean([by_language[lang]["accuracy"] for lang in ("en", "de", "es", "fr", "it", "nl")])), "group_bootstrap_95_accuracy": grouped_bootstrap_accuracy(labels[rows], oof[rows], groups[rows]), "fold_accuracy_std": float(np.std([f["scores"]["accuracy"] for f in report["outer_folds"]], ddof=1))}
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report.get("final_tuning"):
        epochs, tuning = choose_epochs(texts, labels, languages, groups, rows, "final_training_selection")
        report["final_tuning"] = tuning
        REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    model, enc = fit_final(texts, labels, rows, report["final_tuning"]["selected_epochs"], "deployment")
    deployed = export(model, enc)
    probes = ["", "A question\nwith two lines", "¿Qué colores tiene?", "Eine Frage über Geschichte", " ".join(["A longer example"]*100)]
    with threadpool_limits(limits=1):
        np.testing.assert_allclose(deployed.predict_proba(probes), probabilities(model, enc.encode(probes)), rtol=5e-6, atol=5e-6)
    target = Path("models/lstm.joblib")
    joblib.dump(deployed, target)
    report["deployment"] = {"script": "eval_lstm.py", "model_path": target.as_posix(), "sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "trained_rows": len(rows), "parameters": sum(p.numel() for p in model.parameters()), "model_size_mib": target.stat().st_size/2**20, "epochs": report["final_tuning"]["selected_epochs"]}
    report["complete"] = True
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"lstm_oof_accuracy": report["out_of_fold"]["accuracy"], "deployment": report["deployment"]}), flush=True)


if __name__ == "__main__":
    main()
