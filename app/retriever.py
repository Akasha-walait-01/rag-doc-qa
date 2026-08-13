from app.embeddings import get_embedding
from app.vectorstore import VectorStore

def retrieve_relevant_chunks(query: str, store: VectorStore, top_k: int = 3) -> list[str]:
    """Embeds the user query and retrieves the top-k relevant chunks."""
    query_embedding = get_embedding(query, task_type="retrieval_query")
    return store.search(query_embedding, top_k=top_k)