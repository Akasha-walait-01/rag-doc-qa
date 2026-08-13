import faiss
import numpy as np
import pickle
import os

class VectorStore:
    def __init__(self, dim: int = 768):
        self.index = faiss.IndexFlatL2(dim)
        self.chunks = []  # Stores the original text chunks

    def add(self, embeddings: list[list[float]], chunks: list[str]):
        """Stores embeddings and their corresponding text chunks."""
        vectors = np.array(embeddings).astype("float32")
        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(self, query_embedding: list[float], top_k: int = 3) -> list[str]:
        """Finds the top-k most relevant chunks for the query."""
        query_vector = np.array([query_embedding]).astype("float32")
        distances, indices = self.index.search(query_vector, top_k)
        return [self.chunks[i] for i in indices[0] if i != -1]

    def save(self, path: str = "data/vectorstore"):
        os.makedirs(path, exist_ok=True)
        faiss.write_index(self.index, f"{path}/index.faiss")
        with open(f"{path}/chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)

    def load(self, path: str = "data/vectorstore"):
        self.index = faiss.read_index(f"{path}/index.faiss")
        with open(f"{path}/chunks.pkl", "rb") as f:
            self.chunks = pickle.load(f)