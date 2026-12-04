"""Input pipelines: token-ID sequences for TextCNN and TF-IDF vectors for the MLP."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

PAD, UNK = 0, 1
TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]")


def tokenize(text: str) -> list[str]:
    """Lower-case a review and split it into word and punctuation tokens."""
    return TOKEN_RE.findall(text.lower())


class Vocab:
    """Word vocabulary built from training texts only."""

    def __init__(self, min_freq: int = 2, max_size: int = 30000):
        self.min_freq, self.max_size = min_freq, max_size
        self.itos = ["<pad>", "<unk>"]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def build(self, texts) -> "Vocab":
        """Add the most frequent training tokens (at least min_freq occurrences) to the vocabulary."""
        counts = Counter(tok for t in texts for tok in tokenize(t))
        for word, c in counts.most_common(self.max_size):
            if c < self.min_freq:
                break
            self.stoi[word] = len(self.itos)
            self.itos.append(word)
        return self

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str, max_len: int) -> list[int]:
        """Convert a review to token ids, truncated to max_len; unknown words map to UNK."""
        ids = [self.stoi.get(tok, UNK) for tok in tokenize(text)[:max_len]]
        return ids or [UNK]


class SequenceBatches:
    """Iterable of (padded token-ID tensor, label tensor) batches with per-batch dynamic padding."""

    def __init__(self, seqs, labels, batch_size: int, shuffle: bool, min_len: int = 5, seed: int = 0,
                 sort_by_length: bool = False):
        self.seqs, self.labels = seqs, np.asarray(labels)
        self.batch_size, self.shuffle, self.min_len = batch_size, shuffle, min_len
        self.rng = np.random.default_rng(seed)
        # Evaluation only: visit examples shortest-first (much less padding). Outputs then come back in
        # `self.order`; callers that need the original order must invert it (see experiments._finish_run).
        self.order = np.argsort([len(s) for s in seqs], kind="stable") if sort_by_length else None

    def __len__(self):
        return (len(self.seqs) + self.batch_size - 1) // self.batch_size

    def _batches(self):
        if not self.shuffle:
            idx = self.order if self.order is not None else np.arange(len(self.seqs))
            return [idx[s:s + self.batch_size] for s in range(0, len(idx), self.batch_size)]
        # Bucketed shuffling: sort random pools of ~50 batches by length so each batch needs little
        # padding (much faster on CPU), then shuffle the order of the batches.
        idx = self.rng.permutation(len(self.seqs))
        pool = self.batch_size * 50
        batches = []
        for p in range(0, len(idx), pool):
            chunk = sorted(idx[p:p + pool], key=lambda i: len(self.seqs[i]))
            batches += [np.array(chunk[s:s + self.batch_size]) for s in range(0, len(chunk), self.batch_size)]
        self.rng.shuffle(batches)
        return batches

    def __iter__(self):
        for b in self._batches():
            L = max(self.min_len, max(len(self.seqs[i]) for i in b))
            x = torch.full((len(b), L), PAD, dtype=torch.long)
            for row, i in enumerate(b):
                seq = self.seqs[i]
                x[row, :len(seq)] = torch.tensor(seq, dtype=torch.long)
            yield x, torch.as_tensor(self.labels[b], dtype=torch.long)


def build_tfidf(max_features: int = 20000) -> TfidfVectorizer:
    """Return the TF-IDF vectoriser used by the baseline (unigrams and bigrams, sublinear TF)."""
    return TfidfVectorizer(ngram_range=(1, 2), max_features=max_features, min_df=2,
                           sublinear_tf=True, lowercase=True)


class SparseBatches:
    """Iterable of dense (TF-IDF batch, label) tensors from a scipy sparse matrix."""

    def __init__(self, X, labels, batch_size: int, shuffle: bool, seed: int = 0):
        self.X, self.labels = X.tocsr(), np.asarray(labels)
        self.batch_size, self.shuffle = batch_size, shuffle
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return (self.X.shape[0] + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = self.X.shape[0]
        idx = self.rng.permutation(n) if self.shuffle else np.arange(n)
        for s in range(0, n, self.batch_size):
            b = idx[s:s + self.batch_size]
            x = torch.from_numpy(self.X[b].toarray().astype(np.float32))
            yield x, torch.as_tensor(self.labels[b], dtype=torch.long)
