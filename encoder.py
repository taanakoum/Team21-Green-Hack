"""Minimal BERT / XLM-R encoder classifier shared by training and inference.

Only torch, tokenizers and safetensors are needed: skipping `transformers` keeps the
measured inference start-up short. Works with BERT-style checkpoints (e.g.
paraphrase-multilingual-MiniLM-L12-v2) and RoBERTa-style ones (xlm-roberta-base/large,
multilingual-e5), which only differ in position offset and LayerNorm epsilon.
"""

import json
import re
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class Layer(nn.Module):
    def __init__(self, hidden, heads, intermediate, dropout, eps):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.value = nn.Linear(hidden, hidden)
        self.attention_out = nn.Linear(hidden, hidden)
        self.attention_norm = nn.LayerNorm(hidden, eps=eps)
        self.up = nn.Linear(hidden, intermediate)
        self.down = nn.Linear(intermediate, hidden)
        self.norm = nn.LayerNorm(hidden, eps=eps)

    def forward(self, x, mask):
        batch, length, hidden = x.shape
        q, k, v = (f(x).view(batch, length, self.heads, -1).transpose(1, 2) for f in (self.query, self.key, self.value))
        p = self.dropout if self.training else 0.0
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p)
        attended = attended.transpose(1, 2).reshape(batch, length, hidden)
        x = self.attention_norm(x + F.dropout(self.attention_out(attended), p, self.training))
        return self.norm(x + F.dropout(self.down(F.gelu(self.up(x))), p, self.training))


class Classifier(nn.Module):
    """Encoder, masked mean pooling and one unsafe-vs-safe logit."""

    def __init__(self, config):
        super().__init__()
        hidden, eps = config["hidden_size"], config.get("layer_norm_eps", 1e-12)
        self.dropout = config.get("dropout", 0.1)
        self.offset = config.get("position_offset", 0)
        self.words = nn.Embedding(config["vocab_size"], hidden)
        self.positions = nn.Embedding(config["max_position_embeddings"], hidden)
        self.token_type = nn.Parameter(torch.zeros(hidden))
        self.embedding_norm = nn.LayerNorm(hidden, eps=eps)
        self.layers = nn.ModuleList(
            Layer(hidden, config["num_attention_heads"], config["intermediate_size"], self.dropout, eps)
            for _ in range(config["num_hidden_layers"]))
        self.head = nn.Linear(hidden, 1)

    def encode(self, ids, mask):
        positions = self.positions.weight[self.offset:self.offset + ids.shape[1]]
        x = self.words(ids) + positions + self.token_type
        x = F.dropout(self.embedding_norm(x), self.dropout, self.training)
        attention = mask[:, None, None, :]
        for layer in self.layers:
            x = layer(x, attention)
        weights = mask[:, :, None].to(x.dtype)
        return (x * weights).sum(1) / weights.sum(1).clamp(min=1)

    def forward(self, ids, mask):
        pooled = F.dropout(self.encode(ids, mask), self.dropout, self.training)
        return self.head(pooled).squeeze(-1)


ARCHITECTURE_KEYS = ("hidden_size", "num_attention_heads", "intermediate_size", "num_hidden_layers",
                     "max_position_embeddings", "layer_norm_eps")


def architecture(hf_config):
    """Our config from a Hugging Face config.json (BERT or RoBERTa family)."""
    config = {k: hf_config[k] for k in ARCHITECTURE_KEYS if k in hf_config}
    if hf_config.get("hidden_act", "gelu") not in ("gelu", "gelu_python"):
        raise ValueError(f"unsupported activation {hf_config.get('hidden_act')}")
    roberta = hf_config.get("model_type") in ("xlm-roberta", "roberta", "camembert")
    config["position_offset"] = hf_config.get("pad_token_id", 1) + 1 if roberta else 0
    return config


def load_pretrained(config, state, keep_ids):
    """Map Hugging Face BERT/RoBERTa weight names onto Classifier, keeping selected word rows."""
    state = {re.sub(r"^(roberta|bert|xlm_roberta|model)\.", "", k): v for k, v in state.items()}
    config = dict(config, vocab_size=len(keep_ids))
    model = Classifier(config)
    own = {
        "words.weight": state["embeddings.word_embeddings.weight"][keep_ids],
        "positions.weight": state["embeddings.position_embeddings.weight"],
        "token_type": state["embeddings.token_type_embeddings.weight"][0],
    }
    names = {"query": "attention.self.query", "key": "attention.self.key", "value": "attention.self.value",
             "attention_out": "attention.output.dense", "attention_norm": "attention.output.LayerNorm",
             "up": "intermediate.dense", "down": "output.dense", "norm": "output.LayerNorm"}
    for part in ("weight", "bias"):
        own[f"embedding_norm.{part}"] = state[f"embeddings.LayerNorm.{part}"]
        for i in range(config["num_hidden_layers"]):
            for ours, theirs in names.items():
                own[f"layers.{i}.{ours}.{part}"] = state[f"encoder.layer.{i}.{theirs}.{part}"]
    own["head.weight"], own["head.bias"] = model.head.weight.detach(), torch.zeros(1)
    model.load_state_dict({k: v.float().clone() for k, v in own.items()})
    return model, config


def clean(text):
    return (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def tokenize(tokenizer, texts, max_length, cls_id, sep_id):
    """Token ids per text with special tokens; long inputs keep their beginning and their end."""
    encoded = tokenizer.encode_batch_fast([clean(t) for t in texts], add_special_tokens=False)
    room = max_length - 2
    head = room // 2
    result = []
    for item in encoded:
        ids = item.ids
        if len(ids) > room:
            ids = ids[:head] + ids[len(ids) - (room - head):]
        result.append([cls_id, *ids, sep_id])
    return result


def pad(sequences, device, pad_id=1):
    length = (max(map(len, sequences)) + 7) // 8 * 8  # multiples of 8 suit fp16 tensor cores
    ids = torch.full((len(sequences), length), pad_id, dtype=torch.long)
    mask = torch.zeros((len(sequences), length), dtype=torch.bool)
    for row, sequence in enumerate(sequences):
        ids[row, :len(sequence)] = torch.tensor(sequence)
        mask[row, :len(sequence)] = True
    return ids.to(device, non_blocking=True), mask.to(device, non_blocking=True)


def save(directory, model, config, tokenizer_json):
    from safetensors.torch import save_file

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().half().contiguous() for k, v in model.state_dict().items()}, str(directory / "model.safetensors"))
    (directory / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    (directory / "tokenizer.json").write_text(tokenizer_json, encoding="utf-8")


@contextmanager
def skip_init():
    """Build modules without random initialisation (weights are overwritten right after).
    Faster than the meta device, whose first use costs seconds of one-off set-up."""
    saved = {cls: cls.reset_parameters for cls in (nn.Linear, nn.Embedding, nn.LayerNorm)}
    for cls in saved:
        cls.reset_parameters = lambda self: None
    try:
        yield
    finally:
        for cls, method in saved.items():
            cls.reset_parameters = method


def load_model(directory, device):
    """Classifier from a saved folder: fp16 weights straight onto the GPU, fp32 on CPU."""
    from safetensors.torch import load_file

    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    with skip_init():
        model = Classifier(config)
    state = load_file(str(directory / "model.safetensors"), device=str(device))
    if device.type == "cpu":
        state = {k: v.float() for k, v in state.items()}
    model.load_state_dict(state, assign=True)
    return model.eval()


def load_tokenizer(directory):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(Path(directory) / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer
