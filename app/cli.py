import os
from app.ingest import load_document, chunk_text
from app.embeddings import get_embeddings_batch, get_embedding
from app.vectorstore import VectorStore
from app.retriever import retrieve_relevant_chunks
from app.generator import generate_answer


def build_index(file_path: str) -> VectorStore:
    print("Loading document...")
    text = load_document(file_path)

    print("Creating chunks...")
    chunks = chunk_text(text)
    print(f"Total chunks: {len(chunks)}")

    print("Generating embeddings...")
    embeddings = get_embeddings_batch(chunks)

    store = VectorStore(dim=len(embeddings[0]))
    store.add(embeddings, chunks)
    store.save()
    print("Vector store is ready and saved!\n")
    return store


def run_cli():
    file_path = input("Enter the document path (PDF/TXT): ").strip()
    store = build_index(file_path)

    print("Ask your questions (type 'exit' to quit)\n")
    while True:
        question = input("Your question: ").strip()
        if question.lower() == "exit":
            break

        relevant_chunks = retrieve_relevant_chunks(question, store)
        answer = generate_answer(question, relevant_chunks)
        print(f"\nAnswer: {answer}\n")


if __name__ == "__main__":
    run_cli()