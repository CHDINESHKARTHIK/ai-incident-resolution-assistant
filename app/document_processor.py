from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError


def extract_text_from_pdf(file_path: str) -> list[dict[str, int | str]]:
    """Extract text from each page of a PDF file.

    Args:
        file_path: Path to the PDF file as a string.

    Returns:
        A list of dictionaries, one per page, each containing:
            - "page": 1-based page number (int)
            - "text": extracted text content for that page (str)

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the path is not a file or the PDF cannot be read.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")
    if not path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")

    try:
        reader = PdfReader(path)
        pages: list[dict[str, int | str]] = []
        for page_number, page in enumerate(reader.pages, start=1):
            extracted_text = page.extract_text() or ""
            pages.append(
                {
                    "page": page_number,
                    "text": extracted_text,
                }
            )
    except PyPdfError as exc:
        raise ValueError(f"Invalid or unreadable PDF file '{file_path}': {exc}") from exc

    return pages


def chunk_documents(
    pages: list[dict[str, int | str]],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[dict[str, int | str]]:
    """Split extracted PDF pages into overlapping character-based chunks.

    Args:
        pages: List of page dictionaries produced by ``extract_text_from_pdf()``,
            each containing ``"page"`` (int) and ``"text"`` (str).
        chunk_size: Maximum number of characters per chunk. Must be > 0.
        chunk_overlap: Number of overlapping characters between consecutive chunks
            on the same page. Must be >= 0 and < chunk_size.

    Returns:
        A list of chunk dictionaries, each containing:
            - "chunk_id": sequential 1-based chunk identifier across all pages (int)
            - "page": original 1-based page number (int)
            - "text": chunk text content (str)

    Raises:
        ValueError: If ``chunk_size`` or ``chunk_overlap`` violates validation rules.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    chunks: list[dict[str, int | str]] = []
    chunk_id = 1
    step = chunk_size - chunk_overlap

    for page_data in pages:
        raw_text = page_data.get("text", "")
        if not isinstance(raw_text, str) or not raw_text.strip():
            continue

        page_number = int(page_data["page"])
        text = raw_text.strip()
        text_length = len(text)
        start = 0

        while start < text_length:
            end = min(start + chunk_size, text_length)
            chunk_text = text[start:end]

            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "page": page_number,
                    "text": chunk_text,
                }
            )
            chunk_id += 1

            if end >= text_length:
                break
            start += step

    return chunks
