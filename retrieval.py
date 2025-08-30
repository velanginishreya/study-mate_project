from typing import List, Dict
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap if end - overlap > start else end
    return chunks

class VectorIndex:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatIP(self.dim)  # cosine similarity if normalized
        self.chunks: List[Dict] = []
        self._embs: np.ndarray | None = None

    def add_document(self, name: str, text: str):
        parts = chunk_text(text)
        if not parts:
            return
        embs = self.model.encode(parts, convert_to_numpy=True, normalize_embeddings=True)
        if self._embs is None:
            self._embs = embs
        else:
            self._embs = np.vstack([self._embs, embs])
        self.index.add(embs)
        for p in parts:
            self.chunks.append({"source": name, "text": p})

    def search(self, query: str, k: int = 5) -> List[Dict]:
        q = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        D, I = self.index.search(q, min(k, len(self.chunks)))
        results = []
        for score, idx in zip(D[0], I[0]):
            if idx == -1:
                continue
            c = self.chunks[idx]
            results.append({"score": float(score), "source": c["source"], "text": c["text"]})
        return results
