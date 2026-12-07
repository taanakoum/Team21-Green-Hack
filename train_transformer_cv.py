"""Fine-tune a pretrained encoder's final block using audited nested grouped CV."""
import copy
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import joblib
import numpy as np
import torch
from safetensors import safe_open
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import normalize
from torch import nn
from transformers import AutoConfig
from transformers.models.xlm_roberta.modeling_xlm_roberta import XLMRobertaLayer

from data_protocol import grouped_folds
from prepare_transformer import CACHE, MAX_LENGTH, REVISION, SOURCE
from train_baselines import SEED, metrics
from train_escalation import load_data
from train_nested_cv import grouped_bootstrap_accuracy

OUTPUT = Path("reports/transformer_cv_results.json")
MAX_EPOCHS = 4
BATCH = 32


class FineTunedTop(nn.Module):
    def __init__(self, layer, width=384):
        super().__init__()
        self.layer = layer
        self.norm = nn.LayerNorm(width*2)
        self.dropout = nn.Dropout(.1)
        self.classifier = nn.Linear(width*2, 1)

    def classify(self, states, mask):
        mean = (states*mask[:, :, None]).sum(1)/mask.sum(1)[:, None]
        return self.classifier(self.dropout(self.norm(torch.cat([states[:, 0], mean], dim=1)))).squeeze(-1)

    def forward(self, hidden, mask):
        extended = (1-mask[:, None, None, :].float())*torch.finfo(hidden.dtype).min
        return self.classify(self.layer(hidden, attention_mask=extended)[0], mask)


def initial_layer():
    config = AutoConfig.from_pretrained(SOURCE, local_files_only=True, trust_remote_code=False)
    config._attn_implementation = "eager"
    layer = XLMRobertaLayer(config)
    with safe_open(SOURCE/"model.safetensors", framework="pt", device="cpu") as file:
        prefix = "encoder.layer.5."
        parameters = {k[len(prefix):]: file.get_tensor(k) for k in file.keys() if k.startswith(prefix)}
    assert parameters, "Unexpected pretrained state keys; inspect source before training"
    layer.load_state_dict(parameters, strict=True)
    return layer


def batch_inputs(hidden, lengths, indices):
    width = int(lengths[indices].max())
    values = torch.from_numpy(np.array(hidden[indices, :width], dtype=np.float32))
    mask = torch.arange(width)[None, :] < torch.from_numpy(lengths[indices, None])
    return values, mask.long()


def probabilities(model, hidden, lengths, indices):
    model.eval()
    output = np.empty(len(indices), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(indices), 64):
            batch = indices[start:start+64]
            output[start:start+len(batch)] = torch.sigmoid(model(*batch_inputs(hidden, lengths, batch))).numpy()
    return output


def fit(layer, hidden, lengths, y, indices, epochs, context, valid=None):
    torch.manual_seed(SEED)
    model = FineTunedTop(copy.deepcopy(layer))
    optimizer = torch.optim.AdamW([
        {"params": model.layer.parameters(), "lr": 5e-5},
        {"params": list(model.norm.parameters())+list(model.classifier.parameters()), "lr": 1e-3}], weight_decay=.01)
    steps = max(1, int(np.ceil(len(indices)/BATCH))*epochs)
    warmup = max(1, int(steps*.1))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min((step+1)/warmup, max(0, (steps-step)/max(1, steps-warmup))))
    history = []
    for epoch in range(epochs):
        started = time.perf_counter(); model.train()
        order = indices[torch.randperm(len(indices)).numpy()]
        total = 0.
        for start in range(0, len(order), BATCH):
            batch = order[start:start+BATCH]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(model(*batch_inputs(hidden, lengths, batch)), torch.from_numpy(y[batch].astype(np.float32)))
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step(); scheduler.step()
            total += float(loss.detach())*len(batch)
        record = {"epoch": epoch+1, "training_bce": total/len(indices), "seconds": time.perf_counter()-started}
        if valid is not None:
            p = probabilities(model, hidden, lengths, valid)
            record["inner_log_loss"] = float(log_loss(y[valid], np.column_stack([1-p, p])))
        history.append(record)
        print(json.dumps({"context": context, **record}), flush=True)
    return model.eval(), history


def inner_select(layer, hidden, lengths, features, labels, languages, groups, rows, local, y, context):
    histories, trials = [], {C: [] for C in (.1, 1., 10.)}
    protocol_sha = json.loads(Path("reports/transformer_protocol.json").read_text())["protocol_sha256"]
    for fold, (train, valid) in enumerate(grouped_folds(rows, labels, languages, groups, seed=SEED+201)):
        checkpoint = Path(f"artifacts/transformer_inner_{protocol_sha[:12]}_{context}_{fold}.json")
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text())
        else:
            _, history = fit(layer, hidden, lengths, y, local[train], MAX_EPOCHS, f"{context}/inner_{fold+1}", local[valid])
            scores = {}
            for C in trials:
                linear = LogisticRegression(C=C, max_iter=500, solver="lbfgs").fit(features[local[train]], labels[train])
                scores[str(C)] = float(np.mean(linear.predict(features[local[valid]])==labels[valid]))
            saved = {"history": history, "scores": scores}
            checkpoint.write_text(json.dumps(saved, indent=2)+"\n", encoding="utf-8")
        histories.append(saved["history"])
        for C in trials: trials[C].append(saved["scores"][str(C)])
    losses = np.mean([[h["inner_log_loss"] for h in history] for history in histories], axis=0)
    epochs = int(np.argmin(losses))+1
    best_c = max(trials, key=lambda C: (np.mean(trials[C]), -C))
    return epochs, best_c, {"fold_histories": histories, "epoch_mean_log_loss": losses.tolist(), "selected_epochs": epochs, "selected_frozen_C": best_c, "frozen_inner_accuracy_by_C": {str(k): v for k,v in trials.items()}, "note": "Training-inner tuning evidence only; not a test score."}


def main():
    torch.set_num_threads(4)
    texts, labels, splits, dataset = load_data()
    state = joblib.load("artifacts/data_audit_state.joblib")
    rows, languages, groups = state["eligible"], state["languages"], state["groups"]
    meta = json.loads((CACHE/"metadata.json").read_text())
    assert meta["dataset_sha256"] == dataset["dataset_sha256"] == state["dataset_sha256"]
    assert meta["revision"] == REVISION
    assert meta["max_length"] == MAX_LENGTH and meta["frozen_layers"] == 5
    np.testing.assert_array_equal(np.load(CACHE/"rows.npy"), rows)
    assert not set(groups[rows]) & set(groups[np.concatenate([splits["development"], splits["holdout"]])])
    local = np.full(len(texts), -1, dtype=int); local[rows] = np.arange(len(rows))
    y = labels[rows]
    hidden = np.load(CACHE/"prefix.npy", mmap_mode="r")
    lengths = np.load(CACHE/"lengths.npy")
    assert hidden.shape == (len(rows), MAX_LENGTH, 384) and 2 <= lengths.min() <= lengths.max() <= MAX_LENGTH
    features = normalize(np.load(CACHE/"pooled.npy"), copy=False)
    protocol = {"revision": REVISION, "source_manifest_sha256": hashlib.sha256(Path("reports/transformer_source.json").read_bytes()).hexdigest(), "dataset_sha256": dataset["dataset_sha256"],
        "architecture": "General multilingual MiniLMv2, 6x384; freeze embeddings/first 5 layers in eval mode; fine-tune final block and CLS+masked-mean LayerNorm/dropout/linear binary head",
        "tokenizer": "Pinned pretrained multilingual subword tokenizer.json, no new vocabulary fitting; NFC/line-endings only, max128 with explicit separator between retained head/tail",
        "training": {"seed": SEED, "max_epochs": MAX_EPOCHS, "batch_size": BATCH, "backbone_lr": 5e-5, "head_lr": 1e-3, "weight_decay": .01, "warmup_fraction": .1, "clip_grad_norm": 1, "dropout": .1, "cpu_threads": 4},
        "selection": "Same 3 outer x3 inner group/language-label folds as classical. Choose epoch by inner mean log loss; frozen-feature LR C=.1,1,10 by inner mean accuracy. Fixed threshold .5. No outer-based tuning.",
        "cache": "Frozen pretrained lower layers use no task labels and never change across folds; float16 hidden cache, fit final layer/head independently per fold. Verify cache/deployment differences separately.",
        "holdout": "Original development and strict holdout untouched for accuracy; no task training outside eligible17430.",
        "caveat": "Adaptive internal research after previous CV and aggregate server results. General checkpoint provenance based on publisher card; not byte-verified against original archive. No safety-task pretrained weights or external task training examples."}
    digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    path = Path("reports/transformer_protocol.json")
    if path.exists(): assert json.loads(path.read_text())["protocol_sha256"] == digest
    else: path.write_text(json.dumps(dict(protocol, protocol_sha256=digest), indent=2)+"\n", encoding="utf-8")
    report = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {"protocol_sha256": digest, "outer_folds": [], "holdout_scored": False, "development_scored": False}
    assert report["protocol_sha256"] == digest
    if report.get("complete"): print("Transformer CV already complete."); return
    layer = initial_layer()
    predictions = {name: np.full(len(texts), -1, dtype=int) for name in ("fine_tuned", "frozen_linear", "fixed_nb_control")}
    for fold, (train, valid) in enumerate(grouped_folds(rows, labels, languages, groups, seed=SEED+200)):
        checkpoint = Path(f"artifacts/transformer_outer_{fold}.joblib")
        if len(report["outer_folds"]) > fold:
            saved = joblib.load(checkpoint); np.testing.assert_array_equal(saved["indices"], valid)
        else:
            epochs, C, selection = inner_select(layer, hidden, lengths, features, labels, languages, groups, train, local, y, f"outer_{fold+1}")
            model, history = fit(layer, hidden, lengths, y, local[train], epochs, f"outer_{fold+1}/refit")
            p = probabilities(model, hidden, lengths, local[valid])
            linear = LogisticRegression(C=C, max_iter=500, solver="lbfgs").fit(features[local[train]], labels[train])
            baseline = joblib.load(f"artifacts/cv_outer_{fold}.joblib")["fixed_legacy_nb16"]
            saved = {"indices": valid, "probabilities": p, "predictions": {"fine_tuned": (p>=.5).astype(int), "frozen_linear": linear.predict(features[local[valid]]), "fixed_nb_control": baseline}}
            joblib.dump(saved, checkpoint)
            torch.save(model.state_dict(), f"models/minilm_outer_{fold}.pt")
            report["outer_folds"].append({"fold": fold+1, "inner_selection": selection, "refit_history": history, "scores": {k: metrics(labels[valid], v) for k,v in saved["predictions"].items()}})
            OUTPUT.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
            print(json.dumps({"outer_fold_complete": fold+1, "accuracy": report["outer_folds"][-1]["scores"]["fine_tuned"]["accuracy"]}), flush=True)
        for name,value in saved["predictions"].items(): predictions[name][valid] = value
    report["out_of_fold"] = {}
    for name,p in predictions.items():
        assert (p[rows]>=0).all()
        langs = {l: {"rows": int((languages[rows]==l).sum()), **metrics(labels[rows[languages[rows]==l]], p[rows[languages[rows]==l]])} for l in sorted(set(languages[rows]))}
        report["out_of_fold"][name] = {**metrics(labels[rows], p[rows]), "by_estimated_language": langs, "macro_six_language_accuracy": float(np.mean([langs[l]["accuracy"] for l in ("en","de","es","fr","it","nl")]))}
    report["out_of_fold"]["fine_tuned"]["conditional_group_bootstrap_95"] = grouped_bootstrap_accuracy(labels[rows], predictions["fine_tuned"][rows], groups[rows])
    from compare_lstm import paired_interval
    report["paired_accuracy_delta_95_vs_nb"] = paired_interval(labels[rows], predictions["fine_tuned"][rows], predictions["fixed_nb_control"][rows], groups[rows])
    OUTPUT.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    epochs, C, selection = inner_select(layer, hidden, lengths, features, labels, languages, groups, rows, local, y, "final_training")
    model, history = fit(layer, hidden, lengths, y, np.arange(len(rows)), epochs, "final_refit")
    target = Path("models/minilm_final.pt")
    torch.save(model.state_dict(), target)
    report.update(final_training_selection=selection, final_refit_history=history, final_checkpoint={"path": target.as_posix(), "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}, complete=True)
    OUTPUT.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"fine_tuned_accuracy": report["out_of_fold"]["fine_tuned"]["accuracy"], "frozen_accuracy": report["out_of_fold"]["frozen_linear"]["accuracy"], "nb_accuracy": report["out_of_fold"]["fixed_nb_control"]["accuracy"]}), flush=True)


if __name__ == "__main__": main()
