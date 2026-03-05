import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

class VectorRetriever:
    def __init__(self, corpus_path: str, embedder_name: str):

        with open(corpus_path, 'r', encoding='utf-8') as f:
            self.corpus = json.load(f)
        self.texts = [chunk["text"] for chunk in self.corpus]
        self.embedder = SentenceTransformer(embedder_name)
        
        embeddings = self.embedder.encode(self.texts, show_progress_bar=True)
        embeddings = np.array(embeddings).astype("float32")
        dim = embeddings.shape[1]
        self.library = faiss.IndexFlatL2(dim)
        self.library.add(embeddings)

    def search(self, query: str, top_k: int) -> list:
        """
        Transform the text query into an embedding and search for the closest embeddings in the library.
        query: a text-based question.
        top_k: the number of the neighbors that this function should return
        Output a list of the indices of the top_k candidates from the library.
        """

        results = []
        query_embed = self.embedder.encode([query]).astype("float32")
        _, indices = self.library.search(query_embed, top_k)
        for idx in indices[0]:
            results.append(self.corpus[idx])
            
        return results