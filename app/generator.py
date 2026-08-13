import os
import time
from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

GENERATION_MODEL = "gemini-2.5-flash"

PROMPT_TEMPLATE = """Answer using only the context below. If the answer is not found in the context, say you don't know.

Context:
{context}

Question: {question}

Answer:"""


def generate_answer(question: str, context_chunks: list[str]) -> str:
    """Generates an answer using the retrieved chunks and the user's question."""
    context = "\n\n---\n\n".join(context_chunks)
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)

    max_retries = 5
    delay = 2
    last_error = None

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=GENERATION_MODEL,
                contents=prompt
            )
            return response.text
        except Exception as e:
            last_error = e
            error_str = str(e)
            print(f"\n[DEBUG] Actual error: {error_str}\n")  # Check this line in the console

            if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                print(f"Rate limit reached. Waiting {delay} seconds... (attempt {attempt + 1})")
                time.sleep(delay)
                delay *= 2
            elif "503" in error_str or "UNAVAILABLE" in error_str:
                print(f"Model is overloaded. Waiting {delay} seconds... (attempt {attempt + 1})")
                time.sleep(delay)
                delay *= 2
            else:
                # Raise any other errors immediately (authentication, invalid request, etc.)
                raise e

    raise RuntimeError(f"Answer generation failed after maximum retries. Last error: {last_error}")