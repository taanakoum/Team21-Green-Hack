"""Download a pinned general pretrained encoder, then cache frozen representations."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HOME", str(Path("artifacts/hf-cache").resolve()))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

REPO = "hotchpotch/mMiniLMv2-L6-H384"
REVISION = "f5eaf12462a07081253de2d468b7d135b30e5a57"
SOURCE = Path("artifacts/pretrained_minilm")
CACHE = Path("artifacts/transformer_cache")
MAX_LENGTH = 128


def download(verify_local=False):
    SOURCE.mkdir(parents=True, exist_ok=True)
    for name in ("README.md", "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if verify_local:
            assert (SOURCE/name).is_file(), name
        else:
            from huggingface_hub import hf_hub_download
            hf_hub_download(REPO, name, revision=REVISION, local_dir=SOURCE, token=False)
            print(json.dumps({"downloaded": name}), flush=True)
    assert hashlib.sha256((SOURCE/"model.safetensors").read_bytes()).hexdigest() == "8b5bf38a647f8089e5950f8c03335942534a50fc910895bbcaff6871163432e5", "Pretrained weight digest differs from pinned Hub ETag"
    manifest = {"repo": REPO, "revision": REVISION,
        "provenance": "Publisher describes re-upload of Microsoft's general multilingual MiniLMv2; no safety/moderation task fine-tuning. Community re-upload, not a byte-verified comparison to the original OneDrive archive.",
        "card_url": "https://huggingface.co/"+REPO,
        "paper_url": "https://arxiv.org/abs/2012.15828",
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCE.iterdir() if p.is_file()}}
    Path("reports/transformer_source.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")


def cache():
    import joblib
    import numpy as np
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModel
    from train_escalation import load_data
    from transformer_runtime import padded_batch, tokenize_texts
    torch.set_num_threads(4)
    state = joblib.load("artifacts/data_audit_state.joblib")
    texts, _, _, dataset = load_data()
    assert dataset["dataset_sha256"] == state["dataset_sha256"]
    rows = state["eligible"]
    CACHE.mkdir(parents=True, exist_ok=True)
    meta = CACHE/"metadata.json"
    if meta.exists():
        saved = json.loads(meta.read_text())
        assert saved["dataset_sha256"] == dataset["dataset_sha256"] and saved["revision"] == REVISION
        print("Frozen cache already complete."); return
    tokenizer = Tokenizer.from_file(str(SOURCE/"tokenizer.json"))
    tokenizer.no_padding(); tokenizer.no_truncation()
    sequences = tokenize_texts(tokenizer, texts[rows], MAX_LENGTH)
    lengths = np.array([len(x) for x in sequences])
    model = AutoModel.from_pretrained(SOURCE, local_files_only=True, trust_remote_code=False, attn_implementation="eager").eval()
    assert model.config.num_hidden_layers == 6 and model.config.hidden_size == 384
    for parameter in model.parameters(): parameter.requires_grad_(False)
    hidden = np.lib.format.open_memmap(CACHE/"prefix.npy", mode="w+", dtype=np.float16, shape=(len(rows), MAX_LENGTH, 384))
    pooled = np.lib.format.open_memmap(CACHE/"pooled.npy", mode="w+", dtype=np.float32, shape=(len(rows), 768))
    order = np.argsort(lengths, kind="stable")
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(order), 16):
            indices = order[start:start+16]
            ids, mask = padded_batch([sequences[i] for i in indices])
            inputs = {"input_ids": torch.from_numpy(ids), "attention_mask": torch.from_numpy(mask)}
            result = model(**inputs, output_hidden_states=True)
            prefix, final = result.hidden_states[-2], result.last_hidden_state
            hidden[indices, :ids.shape[1]] = prefix.numpy().astype(np.float16)
            mean = (final*inputs["attention_mask"][:, :, None]).sum(1)/inputs["attention_mask"].sum(1)[:, None]
            pooled[indices] = torch.cat([final[:, 0], mean], dim=1).numpy()
            if start % 512 == 0:
                print(json.dumps({"cached_rows": min(start+16, len(rows)), "total": len(rows), "seconds": time.perf_counter()-started}), flush=True)
    hidden.flush(); pooled.flush()
    np.save(CACHE/"lengths.npy", lengths)
    np.save(CACHE/"rows.npy", rows)
    meta.write_text(json.dumps({"dataset_sha256": dataset["dataset_sha256"], "revision": REVISION, "max_length": MAX_LENGTH,
        "rows": len(rows), "hidden_dtype": "float16", "frozen_layers": 5, "frozen_eval_mode": True,
        "caveat": "Cache uses no task labels. All embeddings and first five blocks stay frozen/eval in every fold. Final block/head are reinitialized from the same pretrained weights/seed for each fit. Float16 cache introduces rounding; deployment parity is checked separately.",
        "cache_seconds": time.perf_counter()-started, "length_quantiles": np.quantile(lengths, [.5,.9,.95,1]).tolist()}, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--verify-local", action="store_true", help="Verify pinned files downloaded with another HTTP client")
    args = parser.parse_args()
    download(args.verify_local) if args.download or args.verify_local else cache()
