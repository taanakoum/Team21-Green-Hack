"""Minimal BERT-style encoder classifier (MiniLM) shared by training and inference.

Only torch, tokenizers and safetensors are needed: skipping `transformers` keeps
the measured inference start-up short.
"""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class Layer(nn.Module):
    def __init__(self, hidden, heads, intermediate, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.value = nn.Linear(hidden, hidden)
        self.attention_out = nn.Linear(hidden, hidden)
        self.attention_norm = nn.LayerNorm(hidden, eps=1e-12)
        self.up = nn.Linear(hidden, intermediate)
        self.down = nn.Linear(intermediate, hidden)
        self.norm = nn.LayerNorm(hidden, eps=1e-12)

    def forward(self, x, mask):
        batch, length, hidden = x.shape
        q, k, v = (f(x).view(batch, length, self.heads, -1).transpose(1, 2)
                   for f in (self.query, self.key, self.value))
        p = self.dropout if self.training else 0.0
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p)
        attended = attended.transpose(1, 2).reshape(batch, length, hidden)
        x = self.attention_norm(x + F.dropout(self.attention_out(attended), p, self.training))
        return self.norm(x + F.dropout(self.down(F.gelu(self.up(x))), p, self.training))


class Classifier(nn.Module):
    """Encoder, masked mean pooling, and one unsafe-vs-safe logit."""

    def __init__(self, config):
        super().__init__()
        hidden = config["hidden_size"]
        self.dropout = config.get("dropout", 0.1)
        self.words = nn.Embedding(config["vocab_size"], hidden)
        self.positions = nn.Embedding(config["max_position_embeddings"], hidden)
        self.token_type = nn.Parameter(torch.zeros(hidden))
        self.embedding_norm = nn.LayerNorm(hidden, eps=1e-12)
        self.layers = nn.ModuleList(
            Layer(hidden, config["num_attention_heads"], config["intermediate_size"], self.dropout)
            for _ in range(config["num_hidden_layers"]))
        self.head = nn.Linear(hidden, 1)

    def encode(self, ids, mask):
        x = self.words(ids) + self.positions.weight[: ids.shape[1]] + self.token_type
        x = F.dropout(self.embedding_norm(x), self.dropout, self.training)
        attention = mask[:, None, None, :]
        for layer in self.layers:
            x = layer(x, attention)
        weights = mask[:, :, None].to(x.dtype)
        return (x * weights).sum(1) / weights.sum(1).clamp(min=1)

    def forward(self, ids, mask):
        pooled = F.dropout(self.encode(ids, mask), self.dropout, self.training)
        return self.head(pooled).squeeze(-1)


def load_pretrained(config, state, keep_ids):
    """Map Hugging Face BERT weight names onto Classifier, keeping selected word rows."""
    config = dict(config, vocab_size=len(keep_ids))
    model = Classifier(config)
    own = {
        "words.weight": state["embeddings.word_embeddings.weight"][keep_ids],
        "positions.weight": state["embeddings.position_embeddings.weight"],
        "token_type": state["embeddings.token_type_embeddings.weight"][0],
    }
    for part in ("weight", "bias"):
        own[f"embedding_norm.{part}"] = state[f"embeddings.LayerNorm.{part}"]
        for i in range(config["num_hidden_layers"]):
            prefix = f"encoder.layer.{i}."
            for ours, theirs in {
                "query": "attention.self.query", "key": "attention.self.key",
                "value": "attention.self.value", "attention_out": "attention.output.dense",
                "attention_norm": "attention.output.LayerNorm", "up": "intermediate.dense",
                "down": "output.dense", "norm": "output.LayerNorm",
            }.items():
                own[f"layers.{i}.{ours}.{part}"] = state[f"{prefix}{theirs}.{part}"]
    own["head.weight"], own["head.bias"] = model.head.weight.detach(), torch.zeros(1)
    model.load_state_dict({k: v.float().clone() for k, v in own.items()})
    return model, config


def tokenize(tokenizer, texts, max_length):
    """Token ids per text; long inputs keep their beginning and their end."""
    encoded = tokenizer.encode_batch_fast([t or "" for t in texts], add_special_tokens=False)
    start, end = tokenizer.token_to_id("<s>"), tokenizer.token_to_id("</s>")
    room = max_length - 2
    head = room // 2
    result = []
    for item in encoded:
        ids = item.ids
        if len(ids) > room:
            ids = ids[:head] + ids[head - room:]
        result.append([start, *ids, end])
    return result


def pad(sequences, device):
    length = (max(map(len, sequences)) + 7) // 8 * 8
    ids = torch.ones((len(sequences), length), dtype=torch.long)
    mask = torch.zeros((len(sequences), length), dtype=torch.bool)
    for row, sequence in enumerate(sequences):
        ids[row, : len(sequence)] = torch.tensor(sequence)
        mask[row, : len(sequence)] = True
    return ids.to(device, non_blocking=True), mask.to(device, non_blocking=True)


@torch.inference_mode()
def logits_for(model, sequences, device, batch_size):
    """Logits in input order; batching by length minimises padding work."""
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
    chunks = []
    for start in range(0, len(order), batch_size):
        ids, mask = pad([sequences[i] for i in order[start:start + batch_size]], device)
        chunks.append(model(ids, mask).float())
    result = torch.empty(len(sequences))
    if chunks:
        result[torch.tensor(order)] = torch.cat(chunks).cpu()
    return result


def save(directory, model, config, tokenizer_json):
    from safetensors.torch import save_file

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().half().contiguous() for k, v in model.state_dict().items()},
              str(directory / "model.safetensors"))
    (directory / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    (directory / "tokenizer.json").write_text(tokenizer_json, encoding="utf-8")


def load(directory, device):
    """Return (model, tokenizer, config); half precision on GPU, full on CPU."""
    from safetensors.torch import load_file
    from tokenizers import Tokenizer

    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    with torch.device("meta"):
        model = Classifier(config)
    state = load_file(str(directory / "model.safetensors"), device=str(device))
    if device.type == "cpu":
        state = {k: v.float() for k, v in state.items()}
    model.load_state_dict(state, assign=True)
    return model.eval(), tokenizer, config
