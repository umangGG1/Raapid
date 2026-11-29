"""Local embeddings (Groq has no embeddings endpoint, and keeping embeddings local also
means chart text never leaves the box for the retrieval step).

- `fastembed` (default): BAAI/bge-small-en-v1.5 via ONNX, 384-dim, CPU, ~130MB download.
- `tfidf`: zero-dependency fallback so tests / offline runs still work.
Embeddings are cached on disk keyed by content hash.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class FastEmbedder:
    name = "fastembed"

    def __init__(self, model_name: str, cache_dir: Path):
        from fastembed import TextEmbedding

        self.model_name = model_name
        self.cache_dir = cache_dir / "emb"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = TextEmbedding(model_name=model_name, cache_dir=str(cache_dir / "models"))

    def _embed(self, texts: list[str]) -> np.ndarray:
        return np.array(list(self._model.embed(texts)), dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        key = hashlib.sha256(("\x00".join(texts) + self.model_name).encode()).hexdigest()[:16]
        path = self.cache_dir / f"{key}.npy"
        if path.exists():
            return np.load(path)
        vecs = _normalize(self._embed(texts))
        np.save(path, vecs)
        return vecs

    def embed_query(self, text: str) -> np.ndarray:
        # bge models recommend an instruction prefix for queries
        q = "Represent this sentence for searching relevant passages: " + text
        return _normalize(self._embed([q]))[0]


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self):
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(len(self.vocab), dtype=np.float32)
        for tok, c in Counter(tokenize(text)).items():
            if tok in self.vocab:
                v[self.vocab[tok]] = (1 + math.log(c)) * self.idf[self.vocab[tok]]
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        df = Counter(t for text in texts for t in set(tokenize(text)))
        self.vocab = {t: i for i, t in enumerate(sorted(df))}
        n = len(texts)
        self.idf = np.array([math.log((1 + n) / (1 + df[t])) + 1 for t in sorted(df)], dtype=np.float32)
        return _normalize(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(self._vec(text)[None, :])[0]


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


def make_embedder(kind: str, model_name: str, cache_dir: Path):
    if kind == "fastembed":
        try:
            return FastEmbedder(model_name, cache_dir)
        except Exception as e:  # model download failure, no network, etc.
            print(f"[embeddings] fastembed unavailable ({e!r}); falling back to TF-IDF")
    return TfidfEmbedder()
