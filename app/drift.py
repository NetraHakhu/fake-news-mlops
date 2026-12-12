"""Lightweight input-drift monitoring for the fake news API."""
import math
import re
from collections import deque

TOKEN_RE = re.compile(r"\b\w\w+\b")  # same tokenizer rule TfidfVectorizer uses


def tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def vocab_coverage(toks: list[str], vocab) -> float:
    """Share of words that the trained TF-IDF vocabulary knows."""
    if not toks:
        return 0.0
    return sum(t in vocab for t in toks) / len(toks)


class DriftMonitor:
    """Compares a rolling window of live requests with training statistics."""

    def __init__(self, reference: dict, vocab, window: int = 100, min_samples: int = 20):
        self.ref = reference
        self.vocab = vocab
        self.min_samples = min_samples
        self.words = deque(maxlen=window)
        self.coverage = deque(maxlen=window)

    def update(self, text: str):
        toks = tokens(text)
        self.words.append(len(toks))
        self.coverage.append(vocab_coverage(toks, self.vocab))
        if len(self.words) < self.min_samples:
            return None
        mean_words = sum(self.words) / len(self.words)
        mean_cov = sum(self.coverage) / len(self.coverage)
        std = max(self.ref["std_words"], 1.0)
        length_shift = abs(mean_words - self.ref["mean_words"]) / std
        coverage_drop = max(0.0, self.ref["vocab_coverage"] - mean_cov)
        # 1.0 means "at the alert threshold" for either signal.
        score = max(length_shift / 1.0, coverage_drop / 0.15)
        return {
            "length_shift": length_shift,
            "coverage_drop": coverage_drop,
            "score": score if math.isfinite(score) else 0.0,
        }