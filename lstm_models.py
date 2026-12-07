"""Subword BiLSTM data handling and NumPy-only offline inference."""
import re
import unicodedata

import numpy as np

from sequence_models import WordSubwordEncoder


class RecurrentWordEncoder(WordSubwordEncoder):
    @staticmethod
    def tokens(text):
        return re.findall(r"\w+|[!?.,:;]", unicodedata.normalize("NFC", text).casefold())

    def fit(self, texts):
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=self.vocab_size, min_df=3, dtype=np.float32)
        vec.fit([unicodedata.normalize("NFC", t).casefold() for t in texts])
        self.vocabulary_ = {token: index+2 for token, index in vec.vocabulary_.items()}
        self.size_ = len(self.vocabulary_)+2
        self.cache_ = {}
        return self


def split_segments(ids):
    """Split at masked truncation gaps so recurrent state cannot cross them."""
    segments, owners = [], []
    for owner, row in enumerate(ids):
        positions = np.flatnonzero((row != 0).any(axis=1))
        if not len(positions):
            segments.append(np.zeros((1, row.shape[1]), dtype=np.int32))
            owners.append(owner)
            continue
        boundaries = np.flatnonzero(np.diff(positions) > 1)+1
        for piece in np.split(positions, boundaries):
            segments.append(row[piece])
            owners.append(owner)
    lengths = np.array([len(s) for s in segments], dtype=np.int64)
    result = np.zeros((len(segments), int(lengths.max()), ids.shape[2]), dtype=np.int32)
    for i, segment in enumerate(segments):
        result[i, :len(segment)] = segment
    return result, lengths, np.array(owners, dtype=np.int64)


def sigmoid(values):
    return 1/(1+np.exp(-np.clip(values, -50, 50)))


class SubwordBiLSTMClassifier:
    def __init__(self, encoder, embedding, recurrent_weights, output_weight, output_bias):
        self.encoder = encoder
        self.embedding = embedding
        self.recurrent_weights = recurrent_weights
        self.output_weight = output_weight
        self.output_bias = output_bias
        self.classes_ = np.array([0, 1])

    def segment_states(self, ids, lengths):
        counts = np.maximum(1, (ids != 0).sum(axis=2)).astype(np.float32)
        words = self.embedding[ids].sum(axis=2)/counts[:, :, None]
        directions = []
        for reverse, (weight_x, weight_h, bias) in enumerate(self.recurrent_weights):
            hidden = weight_h.shape[1]
            h = np.zeros((len(ids), hidden), dtype=np.float32)
            c = np.zeros_like(h)
            states = np.zeros((len(ids), ids.shape[1], hidden), dtype=np.float32)
            projected = words @ weight_x.T+bias
            for step in range(int(lengths.max())):
                # Segments are sorted by descending length: active rows are a prefix.
                active = int(np.sum(lengths > step))
                positions = lengths[:active]-1-step if reverse else np.full(active, step)
                gates = projected[np.arange(active), positions]+h[:active] @ weight_h.T
                i, f, g, o = np.split(gates, 4, axis=1)
                c[:active] = sigmoid(f)*c[:active]+sigmoid(i)*np.tanh(g)
                h[:active] = sigmoid(o)*np.tanh(c[:active])
                states[np.arange(active), positions] = h[:active]
            directions.append(states)
        return np.concatenate(directions, axis=2)

    def predict_proba(self, texts):
        results = []
        hidden_twice = self.recurrent_weights[0][1].shape[1]*2
        for start in range(0, len(texts), 256):
            chunk = texts[start:start+256]
            ids, lengths, owners = split_segments(self.encoder.encode(chunk))
            order = np.argsort(-lengths, kind="stable")
            total = np.zeros((len(chunk), hidden_twice), dtype=np.float32)
            maximum = np.full_like(total, -np.inf)
            denominators = np.zeros(len(chunk), dtype=np.float32)
            for batch_start in range(0, len(order), 64):
                selected = order[batch_start:batch_start+64]
                lens = lengths[selected]
                states = self.segment_states(ids[selected, :int(lens.max())], lens)
                mask = np.arange(states.shape[1])[None, :] < lens[:, None]
                segment_sum = (states*mask[:, :, None]).sum(axis=1)
                segment_max = np.where(mask[:, :, None], states, -np.inf).max(axis=1)
                np.add.at(total, owners[selected], segment_sum)
                np.add.at(denominators, owners[selected], lens)
                np.maximum.at(maximum, owners[selected], segment_max)
            pooled = np.concatenate([total/denominators[:, None], maximum], axis=1)
            logits = (pooled @ self.output_weight.T+self.output_bias).ravel()
            results.extend(sigmoid(logits))
        p = np.array(results, dtype=np.float32)
        return np.column_stack([1-p, p])

    def predict(self, texts):
        return (self.predict_proba(texts)[:, 1] >= .5).astype(int)
