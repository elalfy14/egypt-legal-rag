#!/usr/bin/env python3
"""Build and query a hybrid (BM25 + dense) index over article JSONL.

Two retrievers, fused with Reciprocal Rank Fusion (RRF):

* **BM25** -- lexical. Excellent for Arabic legal text because the query
  usually contains the exact statutory wording ("مادة", "الاخطار", "فترة
  الاختبار"). Uses ``rank_bm25`` when installed, otherwise a small built-in
  implementation with the same scoring formula.
* **Dense** -- semantic. Uses ``sentence-transformers`` with a multilingual
  model (default ``intfloat/multilingual-e5-small``). e5 models expect the
  ``query:`` / ``passage:`` prefixes, which are added here. If
  ``sentence-transformers`` is not installed, a deterministic hashing
  "embedding" keeps the demo runnable -- it is *not* semantic, and the index
  metadata records which backend was used so nobody mistakes one for the other.

On disk:

    <index-dir>/articles.jsonl    the exact records that were indexed
    <index-dir>/embeddings.npy    float32 matrix, L2-normalised
    <index-dir>/meta.json         backend, model, dimension, counts, hash

BM25 is rebuilt in memory when the index is loaded: it is fast (seconds for
tens of thousands of articles) and avoids pickling a third-party object.

Examples
--------
    python src/index.py build --articles data/processed/demo_articles.jsonl \
        --out index/demo --embed-backend hash
    python src/index.py build --articles data/processed/articles.jsonl \
        --out index/full --embed-backend st
    python src/index.py search --index index/demo --query "فترة الاختبار" --k 5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from typing import Sequence

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from legal_text import tokenize  # noqa: E402

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

ID_FIELD = "article_id"
TEXT_FIELD = "text"
LAW_FIELD = "law_name"
NUMBER_FIELD = "article_number"
REPEALED_FIELD = "is_repealed"

DEFAULT_MODEL = "intfloat/multilingual-e5-small"
E5_QUERY_PREFIX = "query: "
E5_PASSAGE_PREFIX = "passage: "
HASH_DIM = 512
RRF_K = 60          # standard RRF constant
BM25_K1 = 1.5
BM25_B = 0.75


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------

class _SimpleBM25:
    """Small BM25Okapi-compatible scorer, used when rank_bm25 is missing."""

    def __init__(self, corpus: list[list[str]], k1: float = BM25_K1, b: float = BM25_B):
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.n_docs = len(corpus)
        self.doc_len = [len(doc) for doc in corpus]
        self.avg_len = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0
        df: Counter[str] = Counter()
        for doc in corpus:
            df.update(set(doc))
        self.idf = {
            term: math.log(1 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        self.term_freqs = [Counter(doc) for doc in corpus]

    def get_scores(self, query: list[str]) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for term in query:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc_index, freqs in enumerate(self.term_freqs):
                tf = freqs.get(term, 0)
                if not tf:
                    continue
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[doc_index] / (self.avg_len or 1))
                scores[doc_index] += idf * (tf * (self.k1 + 1)) / (tf + norm)
        return scores


def build_bm25(corpus_tokens: list[list[str]]) -> tuple[object, str]:
    try:
        from rank_bm25 import BM25Okapi

        return BM25Okapi(corpus_tokens, k1=BM25_K1, b=BM25_B), "rank_bm25"
    except Exception:  # ImportError, or a broken install
        return _SimpleBM25(corpus_tokens), "builtin"


# ---------------------------------------------------------------------------
# Dense
# ---------------------------------------------------------------------------

def _hash_embed(texts: list[str], dim: int = HASH_DIM) -> np.ndarray:
    """Deterministic feature-hashing vectors. Not semantic; keeps demos offline."""
    matrix = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        for token in tokenize(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
            matrix[row, int.from_bytes(digest, "big") % dim] += 1.0
        norm = np.linalg.norm(matrix[row])
        if norm:
            matrix[row] /= norm
    return matrix


class DenseEncoder:
    """Wraps either sentence-transformers or the hashing fallback."""

    def __init__(self, backend: str = "auto", model_name: str = DEFAULT_MODEL, dim: int = HASH_DIM):
        self.model_name = model_name
        self.dim = dim
        self.model = None
        if backend == "auto":
            backend = "st" if self._st_available() else "hash"
        if backend == "st":
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(model_name)
            self.dim = int(self.model.get_sentence_embedding_dimension())
            self.backend = "st"
        elif backend == "hash":
            self.backend = "hash"
        else:
            raise SystemExit("unknown embed backend: %s (use st, hash or auto)" % backend)

    @staticmethod
    def _st_available() -> bool:
        try:
            import sentence_transformers  # noqa: F401
        except Exception:
            return False
        return True

    def encode_passages(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if self.backend == "st":
            vectors = self.model.encode(
                [E5_PASSAGE_PREFIX + t for t in texts],
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=len(texts) > 500,
            )
            return np.asarray(vectors, dtype=np.float32)
        return _hash_embed(texts, self.dim)

    def encode_query(self, text: str) -> np.ndarray:
        if self.backend == "st":
            vector = self.model.encode([E5_QUERY_PREFIX + text], normalize_embeddings=True)
            return np.asarray(vector, dtype=np.float32)[0]
        return _hash_embed([text], self.dim)[0]


# ---------------------------------------------------------------------------
# Index build / load
# ---------------------------------------------------------------------------

def load_articles(path: str) -> list[dict]:
    articles: list[dict] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                articles.append(json.loads(line))
    if not articles:
        raise SystemExit("no articles found in %s" % path)
    return articles


def build_index(
    articles_path: str,
    out_dir: str,
    embed_backend: str = "auto",
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 32,
) -> dict:
    started = time.time()
    articles = load_articles(articles_path)
    texts = [a.get(TEXT_FIELD, "") for a in articles]
    corpus_tokens = [tokenize(t) for t in texts]

    _, bm25_backend = build_bm25(corpus_tokens)  # smoke-test the scorer once
    encoder = DenseEncoder(embed_backend, model_name)
    embeddings = encoder.encode_passages(texts, batch_size=batch_size)

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "articles.jsonl"), "w", encoding="utf-8") as handle:
        for article in articles:
            handle.write(json.dumps(article, ensure_ascii=False) + "\n")
    np.save(os.path.join(out_dir, "embeddings.npy"), embeddings)

    with open(articles_path, "rb") as handle:
        source_hash = hashlib.sha1(handle.read()).hexdigest()[:12]

    meta = {
        "count": len(articles),
        "dim": int(embeddings.shape[1]),
        "embed_backend": encoder.backend,
        "model_name": encoder.model_name if encoder.backend == "st" else "feature-hashing",
        "bm25_backend": bm25_backend,
        "bm25_k1": BM25_K1,
        "bm25_b": BM25_B,
        "rrf_k": RRF_K,
        "source_articles": os.path.basename(articles_path),
        "source_sha1": source_hash,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "build_seconds": round(time.time() - started, 2),
        "repealed_articles": sum(1 for a in articles if a.get(REPEALED_FIELD)),
        "document_level_chunks": sum(1 for a in articles if a.get("is_document_level")),
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)
    return meta


def rrf_fuse(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> dict[int, float]:
    """Reciprocal Rank Fusion: score = sum(1 / (k + rank))."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_index in enumerate(ranking, start=1):
            fused[doc_index] = fused.get(doc_index, 0.0) + 1.0 / (k + rank)
    return fused


class HybridIndex:
    """Loaded index: BM25 + dense vectors + the article records."""

    def __init__(self, index_dir: str):
        self.dir = index_dir
        with open(os.path.join(index_dir, "meta.json"), encoding="utf-8") as handle:
            self.meta = json.load(handle)
        self.articles = load_articles(os.path.join(index_dir, "articles.jsonl"))
        self.embeddings = np.load(os.path.join(index_dir, "embeddings.npy"))
        self.corpus_tokens = [tokenize(a.get(TEXT_FIELD, "")) for a in self.articles]
        self.bm25, self.bm25_backend = build_bm25(self.corpus_tokens)
        self._encoder: DenseEncoder | None = None

    @property
    def encoder(self) -> DenseEncoder:
        if self._encoder is None:
            backend = self.meta.get("embed_backend", "hash")
            self._encoder = DenseEncoder(backend, self.meta.get("model_name", DEFAULT_MODEL), self.meta["dim"])
        return self._encoder

    def bm25_search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = np.asarray(self.bm25.get_scores(tokens), dtype=np.float32)
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def dense_search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        vector = self.encoder.encode_query(query)
        scores = self.embeddings @ vector
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order]

    def search(self, query: str, k: int = 5, mode: str = "hybrid", pool: int = 50) -> list[dict]:
        """Return the top-k articles with per-retriever scores attached."""
        if mode == "bm25":
            ranked = self.bm25_search(query, k)
        elif mode == "dense":
            ranked = self.dense_search(query, k)
        elif mode == "hybrid":
            bm25_hits = self.bm25_search(query, max(k, pool))
            dense_hits = self.dense_search(query, max(k, pool))
            fused = rrf_fuse([[i for i, _ in bm25_hits], [i for i, _ in dense_hits]], self.meta.get("rrf_k", RRF_K))
            order = sorted(fused.items(), key=lambda item: -item[1])[:k]
            bm25_scores = dict(bm25_hits)
            dense_scores = dict(dense_hits)
            return [
                self._hit(i, score, bm25_scores.get(i), dense_scores.get(i))
                for i, score in order
            ]
        else:
            raise SystemExit("unknown search mode: %s (use bm25, dense or hybrid)" % mode)

        return [self._hit(i, score, score if mode == "bm25" else None, score if mode == "dense" else None)
                for i, score in ranked]

    def _hit(self, index: int, score: float, bm25_score: float | None, dense_score: float | None) -> dict:
        article = self.articles[index]
        return {
            "article_id": article.get(ID_FIELD),
            "law_name": article.get(LAW_FIELD),
            "article_number": article.get(NUMBER_FIELD),
            "is_repealed": bool(article.get(REPEALED_FIELD)),
            "is_document_level": bool(article.get("is_document_level")),
            "score": round(float(score), 6),
            "bm25_score": None if bm25_score is None else round(float(bm25_score), 4),
            "dense_score": None if dense_score is None else round(float(dense_score), 4),
            "text": article.get(TEXT_FIELD, ""),
        }

    def by_id(self) -> dict[str, dict]:
        """article_id -> record, built once and cached."""
        if getattr(self, "_by_id_cache", None) is None:
            self._by_id_cache = {a.get(ID_FIELD): a for a in self.articles}
        return self._by_id_cache

    def get(self, article_id: str) -> dict | None:
        return self.by_id().get(article_id)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="build an index from article JSONL")
    build.add_argument("--articles", required=True)
    build.add_argument("--out", required=True, help="index directory")
    build.add_argument("--embed-backend", default="auto", choices=["auto", "st", "hash"])
    build.add_argument("--model", default=DEFAULT_MODEL)
    build.add_argument("--batch-size", type=int, default=32)

    search = sub.add_parser("search", help="query a built index")
    search.add_argument("--index", required=True)
    search.add_argument("--query", required=True)
    search.add_argument("--k", type=int, default=5)
    search.add_argument("--mode", default="hybrid", choices=["hybrid", "bm25", "dense"])

    args = parser.parse_args(argv)

    if args.command == "build":
        meta = build_index(args.articles, args.out, args.embed_backend, args.model, args.batch_size)
        print(json.dumps(meta, ensure_ascii=False, indent=2))
        if meta["embed_backend"] == "hash":
            print(
                "\nWARNING: dense side used the hashing fallback (sentence-transformers "
                "not installed). Retrieval quality is lexical only; install "
                "sentence-transformers and rebuild for real semantic search."
            )
        return 0

    index = HybridIndex(args.index)
    hits = index.search(args.query, k=args.k, mode=args.mode)
    print("query: %s   (mode=%s, backend=%s)" % (args.query, args.mode, index.meta.get("embed_backend")))
    for rank, hit in enumerate(hits, start=1):
        flag = " [REPEALED]" if hit["is_repealed"] else ""
        print(
            "%2d. %-45s %s art.%s  score=%.5f%s"
            % (rank, hit["article_id"], hit["law_name"], hit["article_number"], hit["score"], flag)
        )
        print("     %s" % hit["text"][:160].replace("\n", " "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
