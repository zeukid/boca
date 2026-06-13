import io
import re
from pathlib import Path

from fastapi import HTTPException

MAX_CONTEXT_TOKENS = 1500
MAX_DOCUMENT_BYTES = 10 * 1024 * 1024
SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}
TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def extract_document_text(name: str, content: bytes) -> str:
    extension = Path(name).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(400, "Only PDF, MD, and TXT context files are supported.")
    if len(content) > MAX_DOCUMENT_BYTES:
        raise HTTPException(400, "Context files must be 10 MB or smaller.")

    if extension == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(content))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            raise HTTPException(400, f"Could not extract text from PDF: {exc}") from exc
    else:
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(400, "Text context files must be UTF-8 encoded.") from exc

    text = text.strip()
    if not text:
        raise HTTPException(400, "The context document contains no readable text.")
    return text


def build_reference_documents(documents: list[dict] | None) -> str:
    if not documents:
        return ""

    combined = "\n\n".join(
        f"[{document.get('name', 'Reference')}]\n{document.get('text', '')}"
        for document in documents
        if document.get("text")
    )
    if not combined:
        return ""

    matches = list(TOKEN_PATTERN.finditer(combined))
    if len(matches) > MAX_CONTEXT_TOKENS:
        combined = combined[:matches[MAX_CONTEXT_TOKENS - 1].end()].rstrip()

    return (
        "\n\nREFERENCE DOCUMENTS (use these for domain context):\n"
        f"{combined}"
    )
