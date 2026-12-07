"""Portable subword CNN inference. This module never imports PyTorch."""
import re
import unicodedata

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class WordSubwordEncoder:
    def __init__(self, max_tokens=128, max_subwords=16, vocab_size=12000):
        self.max_tokens = max_tokens
        self.max_subwords = max_subwords
        self.vocab_size = vocab_size
        self.cache_ = {}

    @staticmethod
    def tokens(text):
        return re.findall(r"\w+|[!?.,:;]", unicodedata.normalize("NFKC", text).casefold())

    def fit(self, texts):
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=self.vocab_size, min_df=3, dtype=np.float32)
        vectorizer.fit([unicodedata.normalize("NFKC", t).casefold() for t in texts])
        self.vocabulary_ = {token: index+2 for token, index in vectorizer.vocabulary_.items()}
        self.size_ = len(self.vocabulary_)+2  # 0 padding; 1 unknown word
        self.cache_ = {}
        return self

    def word_ids(self, word):
        if word in self.cache_:
            return self.cache_[word]
        padded = " "+word+" "
        indices = [self.vocabulary_[padded[i:i+n]] for n in range(3, min(5, len(padded))+1) for i in range(len(padded)-n+1) if padded[i:i+n] in self.vocabulary_]
        if len(indices) > self.max_subwords:
            indices = [indices[i] for i in np.linspace(0, len(indices)-1, self.max_subwords, dtype=int)]
        values = np.zeros(self.max_subwords, dtype=np.int32)
        values[:len(indices)] = indices
        if not indices:
            values[0] = 1
        if len(self.cache_) < 50000:
            self.cache_[word] = values
        return values

    def encode(self, texts):
        output = np.zeros((len(texts), self.max_tokens, self.max_subwords), dtype=np.int32)
        for i, text in enumerate(texts):
            words = self.tokens(text)
            if len(words) > self.max_tokens:
                # An explicit masked gap prevents fictitious phrases across cuts.
                head = (self.max_tokens-1)//2
                words = words[:head]+[None]+words[-(self.max_tokens-head-1):]
            for j, word in enumerate(words):
                if word is not None:
                    output[i, j] = self.word_ids(word)
        return output

    def __getstate__(self):
        return dict(self.__dict__, cache_={})


class SubwordCNNClassifier:
    """NumPy forward pass exported from the trained CPU PyTorch network."""
    def __init__(self, encoder, embedding, convolutions, output_weight, output_bias):
        self.encoder = encoder
        self.embedding = embedding
        self.convolutions = convolutions
        self.output_weight = output_weight
        self.output_bias = output_bias
        self.classes_ = np.array([0, 1])

    def logits_from_ids(self, ids):
        valid = (ids != 0).any(axis=2)
        counts = np.maximum(1, (ids != 0).sum(axis=2)).astype(np.float32)
        words = self.embedding[ids].sum(axis=2)/counts[:, :, None]
        average = words.sum(axis=1)/np.maximum(1, valid.sum(axis=1)).astype(np.float32)[:, None]
        pooled = [average]
        for weight, bias in self.convolutions:
            kernel = weight.shape[2]
            windows = sliding_window_view(words, kernel, axis=1)
            values = np.einsum("btck,ock->bto", windows, weight, optimize=True)+bias
            mask = sliding_window_view(valid, kernel, axis=1).all(axis=2)
            pooled.append(np.where(mask[:, :, None], np.maximum(values, 0), 0).max(axis=1))
        return (np.concatenate(pooled, axis=1) @ self.output_weight.T+self.output_bias).ravel()

    def predict_proba(self, texts):
        probabilities = []
        for start in range(0, len(texts), 64):
            ids = self.encoder.encode(texts[start:start+64])
            logits = self.logits_from_ids(ids)
            probabilities.extend(1/(1+np.exp(-np.clip(logits, -50, 50))))
        p = np.array(probabilities, dtype=np.float32)
        return np.column_stack([1-p, p])

    def predict(self, texts):
        return (self.predict_proba(texts)[:, 1] >= .5).astype(int)
