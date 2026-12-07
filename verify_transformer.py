"""Measure actual quantized OOF accuracy and verify offline deployment contracts."""
import gc
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import joblib
import numpy as np
import torch
from tokenizers import Tokenizer

from compare_lstm import paired_interval
from data_protocol import grouped_folds
from export_transformer import build
from prepare_transformer import CACHE, SOURCE
from train_baselines import SEED, metrics
from train_escalation import load_data
from train_nested_cv import grouped_bootstrap_accuracy
from train_transformer_cv import FineTunedTop, initial_layer, probabilities
from transformer_runtime import OnnxSafetyTransformer, padded_batch, tokenize_texts
from verify_baselines import run_inference


def main():
    torch.set_num_threads(4)
    report = json.loads(Path("reports/transformer_cv_results.json").read_text())
    exports = json.loads(Path("reports/transformer_exports.json").read_text())
    assert report["complete"] and not report["holdout_scored"] and not report["development_scored"]
    texts, labels, splits, dataset = load_data()
    state = joblib.load("artifacts/data_audit_state.joblib")
    rows, languages, groups = state["eligible"], state["languages"], state["groups"]
    assert state["dataset_sha256"] == dataset["dataset_sha256"]
    assert not set(groups[rows]) & set(groups[np.concatenate([splits["development"], splits["holdout"]])])
    hidden = np.load(CACHE/"prefix.npy", mmap_mode="r"); lengths = np.load(CACHE/"lengths.npy")
    local = np.full(len(texts), -1, dtype=int); local[rows] = np.arange(len(rows))
    oof = np.full(len(texts), -1, dtype=int); nb = oof.copy(); folds=[]
    tokenizer = Tokenizer.from_file(str(SOURCE/"tokenizer.json")); tokenizer.no_padding(); tokenizer.no_truncation()
    for fold, (_, valid) in enumerate(grouped_folds(rows, labels, languages, groups, seed=SEED+200)):
        saved = joblib.load(f"artifacts/transformer_outer_{fold}.joblib")
        np.testing.assert_array_equal(saved["indices"], valid)
        artifact = exports[f"outer_{fold}"]
        path = Path(artifact["directory"])/"model.onnx"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == artifact["onnx_sha256"]
        model = OnnxSafetyTransformer(artifact["directory"])
        p = model.predict_proba(texts[valid])[:, 1]
        oof[valid]=(p>=.5).astype(int); nb[valid]=saved["predictions"]["fixed_nb_control"]
        sample = valid[np.linspace(0,len(valid)-1,12,dtype=int)]
        ids, mask = padded_batch(tokenize_texts(tokenizer, texts[sample]))
        with torch.inference_mode():
            full = build(f"models/minilm_outer_{fold}.pt", quantize_embedding=False)
            full_p = torch.sigmoid(full(torch.from_numpy(ids),torch.from_numpy(mask))).numpy()
            del full; gc.collect()
            top = FineTunedTop(initial_layer()).eval()
            top.load_state_dict(torch.load(f"models/minilm_outer_{fold}.pt",weights_only=True,map_location="cpu"))
            cached_p = probabilities(top,hidden,lengths,local[sample])
            cache_delta = float(np.max(np.abs(full_p-cached_p)))
            assert cache_delta < .003, "Cached frozen prefix does not reproduce full floating encoder"
            del top
        quantized_sample = model.predict_proba(texts[sample])[:,1]
        fold_report={"fold":fold+1,"actual_quantized_accuracy":float(np.mean(oof[valid]==labels[valid])),
            "float_to_quantized_label_disagreements":int((oof[valid]!=saved["predictions"]["fine_tuned"]).sum()),
            "max_cached_float_probability_delta":cache_delta,
            "quantized_vs_full_sample_max_probability_delta":float(np.max(np.abs(quantized_sample-full_p))),
            "scores":metrics(labels[valid],oof[valid])}
        assert fold_report["quantized_vs_full_sample_max_probability_delta"] < .15, "Quantization drift too large to promote without investigation"
        folds.append(fold_report)
        joblib.dump({"indices":valid,"probabilities":p,"predictions":oof[valid]},f"artifacts/transformer_quantized_outer_{fold}.joblib")
        del model; gc.collect()
        print(json.dumps({"quantized_fold_complete":fold+1,**fold_report}),flush=True)
    assert (oof[rows]>=0).all()
    language_metrics={l:{"rows":int((languages[rows]==l).sum()),**metrics(labels[rows[languages[rows]==l]],oof[rows[languages[rows]==l]])} for l in sorted(set(languages[rows]))}
    verification={"complete":True,"protocol_sha256":report["protocol_sha256"],"outer_folds":folds,
        "quantized_out_of_fold":{**metrics(labels[rows],oof[rows]),"by_estimated_language":language_metrics,"macro_six_language_accuracy":float(np.mean([language_metrics[l]["accuracy"] for l in ("en","de","es","fr","it","nl")])),"conditional_group_bootstrap_95":grouped_bootstrap_accuracy(labels[rows],oof[rows],groups[rows])},
        "paired_delta_vs_nb":float(np.mean(oof[rows]==labels[rows])-np.mean(nb[rows]==labels[rows])),
        "paired_delta_group_bootstrap_95_vs_nb":paired_interval(labels[rows],oof[rows],nb[rows],groups[rows]),
        "holdout_scored":False,"development_scored":False,
        "caveat":"Quantized deployment measured on all same outer rows. Internal adaptive research; not a new independent hidden-test estimate. No holdout labels used."}
    # External CSV contract test uses fixtures only, never actual test data.
    import csv,tempfile
    probes=["", "A short\nquestion, with a comma", "\u00bfQu\u00e9 colores tiene?", "Eine Frage \u00fcber Geschichte", "no cafe\u0301\r\n\t```example```", "word "*400]
    with tempfile.TemporaryDirectory(prefix="greenaihack-transformer-") as temporary:
        external=Path(temporary)/"external.csv"
        with external.open("w",newline="",encoding="utf-8") as file:
            writer=csv.writer(file);writer.writerow(["id","text"]);writer.writerows(enumerate(probes))
        actual,_=run_inference(external,script="eval_transformer.py")
        deployed=OnnxSafetyTransformer(exports['final']['directory'])
        assert actual==deployed.predict(probes).tolist()
        external.write_text("id,text\n",encoding="utf-8")
        actual,_=run_inference(external,script="eval_transformer.py");assert actual==[]
    subprocess.run([sys.executable,"-c","import sys; from transformer_runtime import OnnxSafetyTransformer; m=OnnxSafetyTransformer('models/minilm_int8'); m.predict(['A simple question']); assert not {'torch','transformers','codecarbon','lingua'} & sys.modules.keys()"],check=True)
    verification["offline_csv_unicode_multiline_order_empty_contract"]="passed"
    verification["runtime_imports_torch_transformers_codecarbon_lingua"]=False
    verification["deployment"]={"script":"eval_transformer.py","model_directory":"models/minilm_int8",**exports['final']}
    Path("reports/transformer_verification.json").write_text(json.dumps(verification,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"quantized_oof_accuracy":verification['quantized_out_of_fold']['accuracy'],"delta_vs_nb":verification['paired_delta_vs_nb']}),flush=True)


if __name__=='__main__':main()
