"""Torch-free tokenisation, shared by training and inference.

Keeping it free of torch lets inference tokenise while torch and weights load.
"""


def encode(tokenizer, texts):
    """Token ids per text, without sentence markers or truncation."""
    items = tokenizer.encode_batch_fast([t or "" for t in texts], add_special_tokens=False)
    return [item.ids for item in items]


def specials(tokenizer):
    return tokenizer.token_to_id("<s>"), tokenizer.token_to_id("</s>")


def frame(sequences, markers, max_length):
    """Add the sentence markers; long inputs keep their beginning and their end."""
    start, end = markers
    room = max_length - 2
    head = room // 2
    return [[start, *(ids if len(ids) <= room else ids[:head] + ids[head - room:]), end]
            for ids in sequences]
