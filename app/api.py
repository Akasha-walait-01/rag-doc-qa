from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import shutil
import os

from app.ingest import load_document, chunk_text
from app.embeddings import get_embeddings_batch
from app.vectorstore import VectorStore
from app.retriever import retrieve_relevant_chunks
from app.generator import generate_answer

app = FastAPI(title="RAG Document Q&A API")

# Global store — holds the vector store in memory while the server is running
current_store: VectorStore | None = None


class QuestionRequest(BaseModel):
    question: str
    top_k: int = 3


class AnswerResponse(BaseModel):
    answer: str
    sources: list[str]


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a document — it will be chunked, embedded, and indexed"""
    global current_store

    if not (file.filename.endswith(".pdf") or file.filename.endswith(".txt")):
        raise HTTPException(status_code=400, detail="Only PDF or TXT files are allowed")

    # Save the uploaded file temporarily
    save_path = f"data/{file.filename}"
    os.makedirs("data", exist_ok=True)
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Run the pipeline
    text = load_document(save_path)
    chunks = chunk_text(text)
    embeddings = get_embeddings_batch(chunks)

    current_store = VectorStore(dim=len(embeddings[0]))
    current_store.add(embeddings, chunks)
    current_store.save()

    return {
        "message": "Document indexed successfully",
        "filename": file.filename,
        "total_chunks": len(chunks)
    }


@app.post("/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    """Ask a question — answer comes from the indexed document"""
    global current_store

    if current_store is None:
        raise HTTPException(status_code=400, detail="Please upload a document first via /upload")

    relevant_chunks = retrieve_relevant_chunks(
        request.question, current_store, top_k=request.top_k
    )
    answer = generate_answer(request.question, relevant_chunks)

    return AnswerResponse(answer=answer, sources=relevant_chunks)


@app.get("/health")
async def health_check():
    """Check whether the server is running and a document is loaded"""
    return {"status": "ok", "document_loaded": current_store is not None}