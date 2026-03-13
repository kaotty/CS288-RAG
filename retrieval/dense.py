"""
faiss-based dense retrieval using sentence-transformers.
supports pre-built index loading for fast startup.
"""
import json
import pickle
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

EMBEDDER_NAME = 'BAAI/bge-small-en-v1.5'


class DenseRetriever:
    def __init__(self, corpus: list, index_dir: Path | None = None):
        """
        corpus: list of {"url", "title", "text"} dicts.
        index_dir: if provided, load pre-built index from disk.
        """
        self.corpus = corpus
        self.embedder = SentenceTransformer(EMBEDDER_NAME)

        index_path = index_dir / 'faiss.index' if index_dir else None
        if index_path and index_path.exists():
            self.index = faiss.read_index(str(index_path))
        else:
            embeddings = self._encode([c['text'] for c in corpus])
            dim = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dim)
            # normalize for cosine similarity
            faiss.normalize_L2(embeddings)
            self.index.add(embeddings)

    def _encode(self, texts: list) -> np.ndarray:
        embs = self.embedder.encode(texts, batch_size=64, show_progress_bar=True,
                                    normalize_embeddings=True)
        return np.array(embs, dtype='float32')

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        """returns list of (corpus_index, score) sorted descending."""
        q_emb = self.embedder.encode([query], normalize_embeddings=True)
        q_emb = np.array(q_emb, dtype='float32')
        scores, indices = self.index.search(q_emb, top_k)
        return [(int(idx), float(score)) for idx, score in zip(indices[0], scores[0]) if idx >= 0]

    def save_index(self, index_dir: Path):
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_dir / 'faiss.index'))
