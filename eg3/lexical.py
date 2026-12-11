"""Lexical baselines: TF-IDF and Okapi BM25 over accent-folded Vietnamese syllables and syllable bigrams."""
from __future__ import annotations

import unicodedata

import numpy as np


def fold(text: str) -> str:
    """Lowercase, strip diacritics and map đ to d. A lookup key only: má, mà, mã and mạ all become ``ma``."""
    s = unicodedata.normalize("NFD", text.lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return s.replace("đ", "d")


def _pre(t: str) -> str:
    return fold(t).lower()


TOKEN_PATTERN = r"(?u)\b\w+\b"


def tfidf_scores(queries: list[str], docs: list[str], fit_on_queries: bool = True) -> np.ndarray:
    """Cosine of sublinear TF-IDF vectors (unigrams + bigrams). ``fit_on_queries`` fits the vocabulary on docs + queries."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    v = TfidfVectorizer(preprocessor=_pre, token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), sublinear_tf=True)
    if fit_on_queries:
        D = v.fit_transform(docs + queries)[: len(docs)]
    else:
        D = v.fit_transform(docs)
    return (v.transform(queries) @ D.T).toarray()


def bm25_scores(queries: list[str], docs: list[str], k1: float = 1.2, b: float = 0.75) -> np.ndarray:
    """Okapi BM25 (k1 = 1.2, b = 0.75) with the tokenizer of :func:`tfidf_scores`; IDF is computed on the candidate set only,
    and each query term counts once."""
    from sklearn.feature_extraction.text import CountVectorizer
    v = CountVectorizer(preprocessor=_pre, token_pattern=TOKEN_PATTERN, ngram_range=(1, 2))
    tf = v.fit_transform(docs).tocsc().astype(np.float64)
    n = tf.shape[0]
    df = np.diff(tf.indptr)
    idf = np.log((n - df + 0.5) / (df + 0.5) + 1.0)
    dl = np.asarray(tf.sum(1)).ravel()
    tf = tf.tocsr()
    norm = k1 * (1 - b + b * dl / max(dl.mean(), 1e-9))
    w = tf.copy()
    rows = np.repeat(np.arange(n), np.diff(tf.indptr))
    w.data = tf.data * (k1 + 1) / (tf.data + norm[rows])
    w = w.multiply(idf).tocsr()
    q = v.transform(queries)
    q.data[:] = 1.0
    return (q @ w.T).toarray()
