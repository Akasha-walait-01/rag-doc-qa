import pypdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_document(file_path: str) -> str:
    """Extracts text from a PDF or TXT file."""
    if file_path.endswith(".pdf"):
        text = ""
        reader = pypdf.PdfReader(file_path)
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text
    elif file_path.endswith(".txt"):
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    else:
        raise ValueError("Only PDF (.pdf) and text (.txt) files are supported.")


def chunk_text(text: str, chunk_size: int = 700, chunk_overlap: int = 100) -> list[str]:
    """Splits text into smaller chunks with overlap."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    return splitter.split_text(text)