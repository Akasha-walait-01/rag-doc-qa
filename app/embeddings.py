import os
import time
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

EMBEDDING_MODEL = "gemini-embedding-001"


def get_embedding(text: str, task_type: str = "retrieval_document") -> list[float]:
    """Returns the embedding vector for a text with rate-limit retry."""
    max_retries = 5
    delay = 2

    for attempt in range(max_retries):
        try:
            result = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=text,
                config=types.EmbedContentConfig(task_type=task_type)
            )
            return result.embeddings[0].values
        except Exception as e:
            if "429" in str(e) or "rate" in str(e).lower():
                print(f"Rate limit reached. Waiting {delay} seconds... (attempt {attempt + 1})")
                time.sleep(delay)
                delay *= 2
            else:
                raise e
    raise RuntimeError("Embedding failed after maximum retries.")


def get_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """Generates embeddings for multiple text chunks one by one."""
    embeddings = []
    for i, text in enumerate(texts):
        emb = get_embedding(text, task_type="retrieval_document")
        embeddings.append(emb)
        print(f"Embedded chunk {i + 1}/{len(texts)}")
        time.sleep(0.5)
    return embeddings