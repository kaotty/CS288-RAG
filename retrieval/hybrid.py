"""
hybrid retrieval combining dense and sparse results via reciprocal rank fusion (rrf).
"""
from pathlib import Path

from retrieval.dense import DenseRetriever
from retrieval.sparse import SparseRetriever


def _rrf(rankings: list[list[tuple[int, float]]], k: int = 60) -> list[tuple[int, float]]:
    """
    reciprocal rank fusion over multiple ranked lists of (index, score).
    returns combined ranking as (index, rrf_score) sorted descending.
    k: rrf smoothing constant (default 60 per the original paper).
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, (idx, _) in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class HybridRetriever:
    def __init__(self, corpus: list, index_dir: Path | None = None):
        """
        corpus: list of {"url", "title", "text"} dicts.
        index_dir: directory containing pre-built faiss.index and bm25.pkl.
        """
        self.corpus = corpus
        self.dense = DenseRetriever(corpus, index_dir)
        self.sparse = SparseRetriever(corpus, index_dir)

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """
        retrieve top_k chunks using rrf-fused dense + sparse results.
        returns list of corpus dicts.
        """
        # fetch more candidates from each ranker before fusion
        candidates = top_k * 4
        dense_results = self.dense.search(query, candidates)
        sparse_results = self.sparse.search(query, candidates)
        fused = _rrf([dense_results, sparse_results])
        return [self.corpus[idx] for idx, _ in fused[:top_k]]
