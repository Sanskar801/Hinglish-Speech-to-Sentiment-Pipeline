"""Token-level language identification for romanized Hinglish text.

Two-stage design:
  1. Dictionary fast path over curated high-frequency romanized-Hindi and
     English words (deterministic; gets the common/ambiguous function
     words -- "hai", "is", "kya" -- right every time).
  2. A char n-gram logistic-regression classifier, trained on the same
     wordlists, for tokens outside the dictionary -- so unseen Hindi/
     English words still get classified instead of falling back to
     "other" the way a pure dictionary lookup would.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from .wordlists import ENGLISH_WORDS, HINDI_ROMAN_WORDS

_ALPHA_RE = re.compile(r"^[a-zA-Z]+$")
_STRIP_CHARS = ".,!?\"'():;"


@dataclass
class LidEvalResult:
    accuracy: float
    macro_f1: float
    n_train: int
    n_test: int


def _vectorizer() -> CountVectorizer:
    return CountVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=1)


class LanguageIdentifier:
    def __init__(self) -> None:
        self._fast_hi = {w.lower() for w in HINDI_ROMAN_WORDS}
        self._fast_en = {w.lower() for w in ENGLISH_WORDS}
        self._vectorizer = _vectorizer()
        self._clf = LogisticRegression(max_iter=1000)
        self._fit_production_model()

    def _fit_production_model(self) -> None:
        words = list(HINDI_ROMAN_WORDS) + list(ENGLISH_WORDS)
        labels = ["hi"] * len(HINDI_ROMAN_WORDS) + ["en"] * len(ENGLISH_WORDS)
        X = self._vectorizer.fit_transform(words)
        self._clf.fit(X, labels)

    def detect_token(self, token: str) -> str:
        """Classify a single token as "hi", "en", or "other"."""
        t = token.lower().strip(_STRIP_CHARS)
        if not t:
            return "other"
        if t in self._fast_hi:
            return "hi"
        if t in self._fast_en:
            return "en"
        if not _ALPHA_RE.match(t):
            return "other"
        X = self._vectorizer.transform([t])
        return str(self._clf.predict(X)[0])

    def tag_sentence(self, text: str) -> list[tuple[str, str]]:
        """Tag every whitespace-delimited token in `text` with its language."""
        return [(tok, self.detect_token(tok)) for tok in text.split()]

    @staticmethod
    def evaluate(seed: int = 42, test_size: float = 0.2) -> LidEvalResult:
        """Held-out accuracy/macro-F1 of the char n-gram classifier alone
        (fast-path dictionary excluded) on a stratified split of the
        wordlists -- the real, reportable number for how well the
        classifier generalizes to tokens it wasn't fitted on.
        """
        words = list(HINDI_ROMAN_WORDS) + list(ENGLISH_WORDS)
        labels = ["hi"] * len(HINDI_ROMAN_WORDS) + ["en"] * len(ENGLISH_WORDS)
        X_train, X_test, y_train, y_test = train_test_split(
            words, labels, test_size=test_size, random_state=seed, stratify=labels
        )
        vec = _vectorizer()
        X_train_vec = vec.fit_transform(X_train)
        X_test_vec = vec.transform(X_test)
        clf = LogisticRegression(max_iter=1000)
        clf.fit(X_train_vec, y_train)
        preds = clf.predict(X_test_vec)
        return LidEvalResult(
            accuracy=round(float(accuracy_score(y_test, preds)), 4),
            macro_f1=round(float(f1_score(y_test, preds, average="macro")), 4),
            n_train=len(y_train),
            n_test=len(y_test),
        )
