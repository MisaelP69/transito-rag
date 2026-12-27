"""Lexical retrieval over the law.

BM25 on word stems is the default. TF-IDF on character n-grams and a hybrid of
both (reciprocal rank fusion) are kept as baselines: on the dev questions the
hybrid found no more evidence than BM25 and ranked it lower.
"""
import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache

import numpy as np
import snowballstemmer
from sklearn.feature_extraction.text import TfidfVectorizer

from .ingest import Chunk, load_chunks

STEM = snowballstemmer.stemmer("spanish")
STOP = set("a al algo ante bajo como con cual cuales cuando cuanto cuanta cuantos de del desde donde el ella en "
           "entre es esta este esto ha hay la las le les lo los me mi mis muy no o para pero por porque puede "
           "puedo que quien quienes se ser si sin sobre son su sus tengo tiene un una uno y ya".split())


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


@lru_cache(maxsize=50_000)
def _stem(word: str) -> str:
    return normalise(STEM.stemWord(word))


def tokenise(text: str) -> list[str]:
    words = re.findall(r"[a-zñáéíóúü0-9]+", text.lower())
    return [_stem(w) for w in words if normalise(w) not in STOP]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs])
        df = Counter(t for d in docs for t in set(d))
        self.idf = {t: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        norm = self.k1 * (1 - self.b + self.b * self.len / self.len.mean())
        total = np.zeros(len(self.tf))
        for t in set(query) & self.idf.keys():
            tf = np.array([d[t] for d in self.tf])
            total += self.idf[t] * tf * (self.k1 + 1) / (tf + norm)
        return total


class Retriever:
    MODES = ("bm25", "tfidf", "hybrid")

    def __init__(self, chunks: list[Chunk] | None = None):
        self.chunks = chunks or load_chunks()
        texts = [f"{c.title}\n{c.text}" for c in self.chunks]
        self.bm25 = BM25([tokenise(t) for t in texts])
        self.vectoriser = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                          preprocessor=normalise, sublinear_tf=True)
        self.matrix = self.vectoriser.fit_transform(texts)

    def _ranking(self, scores: np.ndarray) -> list[int]:
        order = np.argsort(-scores, kind="stable")
        return [int(i) for i in order if scores[i] > 0]

    def search(self, query: str, k: int = 6, mode: str = "bm25") -> list[Chunk]:
        rankings = []
        if mode in ("bm25", "hybrid"):
            rankings.append(self._ranking(self.bm25.scores(tokenise(query))))
        if mode in ("tfidf", "hybrid"):
            sims = (self.matrix @ self.vectoriser.transform([query]).T).toarray().ravel()
            rankings.append(self._ranking(sims))
        if not rankings:
            raise ValueError(f"mode must be one of {self.MODES}")
        fused: Counter = Counter()
        for ranking in rankings:
            for rank, i in enumerate(ranking[:100]):
                fused[i] += 1 / (60 + rank)
        return [self.chunks[i] for i, _ in fused.most_common(k)]
