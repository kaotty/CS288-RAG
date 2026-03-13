"""
bm25-based sparse retrieval using rank-bm25.
supports pre-built tokenized corpus loading for fast startup.
"""
import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> list[str]:
    """lowercase, split on non-alphanumeric, remove empty tokens."""
    return [t for t in re.split(r'\W+', text.lower()) if t]


class SparseRetriever:
    def __init__(self, corpus: list, index_dir: Path | None = None):
        """
        corpus: list of {"url", "title", "text"} dicts.
        index_dir: if provided, load pre-built bm25 from disk.
        """
        self.corpus = corpus
        bm25_path = index_dir / 'bm25.pkl' if index_dir else None
        if bm25_path and bm25_path.exists():
            with open(bm25_path, 'rb') as f:
                self.bm25 = pickle.load(f)
        else:
            tokenized = [_tokenize(c['text']) for c in corpus]
            self.bm25 = BM25Okapi(tokenized)

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        """returns list of (corpus_index, score) sorted descending."""
        tokens = _tokenize(query)
        scores = self.bm25.get_scores(tokens)
        # get top_k indices by score
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [(idx, float(scores[idx])) for idx in top_indices if scores[idx] > 0]

    def save_index(self, index_dir: Path):
        index_dir.mkdir(parents=True, exist_ok=True)
        with open(index_dir / 'bm25.pkl', 'wb') as f:
            pickle.dump(self.bm25, f)
