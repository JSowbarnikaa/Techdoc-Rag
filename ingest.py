"""
WHAT:
    Loads technical support documents (.pdf, .md, .txt), cleans extra
    whitespace, and splits text into overlapping chunks with metadata.

WHY:
    LLMs and embedding models have input size limits, and searching small,
    focused chunks gives much higher accuracy than searching whole documents.
    Splitting near paragraph or sentence boundaries keeps ideas intact.

HOW:
    Reads CHUNK_SIZE and CHUNK_OVERLAP from config.py and passes prepared chunk
    dictionaries to retriever.py for indexing. Demonstrates Week 5 (RAG data
    preparation and chunking).
"""

from pathlib import Path
import re
import warnings
from pypdf import PdfReader

import config


def clean_whitespace(text: str) -> str:
    """
    Normalize messy spaces and blank lines while preserving paragraph breaks.

    Inputs:
        text (str): Raw extracted text from a PDF, Markdown, or text file.
    Outputs:
        str: Cleaned text with normalized spaces and at most double newlines.
    Example:
        >>> clean_whitespace("Hello   world\\n\\n\\nNext  line")
        'Hello world\\n\\nNext line'
    """
    # Step 1: Convert Windows/old-Mac line endings into standard '\n' newlines.
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")

    # Step 2: Collapse multiple spaces/tabs inside each line without erasing newlines.
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.split("\n")]
    joined = "\n".join(lines)

    # Step 3: Collapse 3+ consecutive newlines into one blank line (paragraph break).
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def find_split_point(text: str, start: int, max_end: int) -> int:
    """
    Find a natural boundary (paragraph, newline, sentence, or space) near max_end.

    Inputs:
        text (str): Full document text.
        start (int): Starting index of the current chunk.
        max_end (int): Hard upper limit (start + chunk_size) for this chunk.
    Outputs:
        int: Index where the current chunk should end.
    Example:
        >>> find_split_point("First sentence. Second sentence.", 0, 22)
        16
    """
    # Step 1: Require the split to fall in the second half so chunks stay substantial.
    min_split = start + (max_end - start) // 2

    # Step 2: Try separators from cleanest (paragraph) to smallest (single space).
    # rfind searches backwards from max_end so we keep chunks as full as possible.
    for separator in ("\n\n", "\n", ". ", "? ", "! ", " "):
        pos = text.rfind(separator, min_split, max_end)
        if pos != -1:
            return pos + len(separator)

    # Step 3: Fall back to max_end only if a single long token has no spaces at all.
    return max_end


def chunk_text(
    text: str,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> list[str]:
    """
    Split text into overlapping character chunks aligned to natural boundaries.

    Inputs:
        text (str): Cleaned text to split.
        chunk_size (int): Maximum target characters per chunk.
        chunk_overlap (int): Characters repeated between consecutive chunks.
    Outputs:
        list[str]: Non-empty text chunks in original reading order.
    Example:
        >>> len(chunk_text("word " * 60, chunk_size=100, chunk_overlap=20)) >= 3
        True
    """
    if not text or not text.strip():
        return []

    # Step 1: Clamp overlap so the sliding window always moves forward.
    safe_overlap = min(max(chunk_overlap, 0), max(chunk_size - 1, 0))
    chunks: list[str] = []
    start = 0

    # Step 2: Slide through the text, snapping ends to natural boundaries.
    while start < len(text):
        max_end = min(start + chunk_size, len(text))
        end = len(text) if max_end == len(text) else find_split_point(text, start, max_end)

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break

        # Step 3: Step back by safe_overlap so ideas at boundaries appear in both chunks.
        # Move forward to the next space if stepping back landed mid-word.
        next_start = max(end - safe_overlap, start + 1)
        if not text[next_start - 1].isspace():
            next_space = text.find(" ", next_start, end)
            if next_space != -1:
                next_start = next_space + 1
        start = next_start

    return chunks


def load_pdf_pages(file_path: Path) -> list[tuple[int, str]]:
    """
    Extract cleaned text page by page from a PDF, skipping empty pages safely.

    Inputs:
        file_path (Path): Path to a .pdf file.
    Outputs:
        list[tuple[int, str]]: List of (1-based page_number, cleaned_text) pairs.
    Example:
        >>> isinstance(load_pdf_pages(Path("missing.pdf")), list)
        True
    """
    # Step 1: Open the PDF inside try/except so corrupt or locked files warn instead of crashing.
    try:
        reader = PdfReader(str(file_path))
    except Exception as exc:
        warnings.warn(f"Could not read PDF '{file_path.name}': {exc}")
        return []

    # Step 2: Extract text from each page, skipping blank pages.
    pages: list[tuple[int, str]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:
            warnings.warn(f"Skipping unreadable page {page_num} in '{file_path.name}': {exc}")
            continue
        cleaned = clean_whitespace(raw_text)
        if cleaned:
            pages.append((page_num, cleaned))

    # Step 3: Warn when a PDF has pages but no text layer (common for scanned image PDFs).
    if len(reader.pages) > 0 and not pages:
        warnings.warn(
            f"No extractable text found in '{file_path.name}'. "
            "It may be a scanned/image-only PDF without OCR."
        )
    return pages


def load_text_pages(file_path: Path) -> list[tuple[int, str]]:
    """
    Read a Markdown (.md) or plain text (.txt) file as a single page (page 1).

    Inputs:
        file_path (Path): Path to a .md or .txt file.
    Outputs:
        list[tuple[int, str]]: Either [(1, cleaned_text)] or [] if empty/unreadable.
    Example:
        >>> isinstance(load_text_pages(Path("missing.md")), list)
        True
    """
    # Step 1: Read UTF-8 text safely, replacing invalid byte sequences rather than crashing.
    try:
        raw_text = file_path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        warnings.warn(f"Could not read text file '{file_path.name}': {exc}")
        return []

    # Step 2: Clean whitespace and skip completely empty files.
    cleaned = clean_whitespace(raw_text)
    if not cleaned:
        warnings.warn(f"Skipping empty file '{file_path.name}'.")
        return []
    return [(1, cleaned)]


def ingest_file(
    file_path: str | Path,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> list[dict]:
    """
    Load one supported document and convert it into chunk metadata dictionaries.

    Inputs:
        file_path (str | Path): Path to a .pdf, .md, or .txt file.
        chunk_size (int): Maximum target characters per chunk.
        chunk_overlap (int): Overlap characters between adjacent chunks.
    Outputs:
        list[dict]: Chunk dicts with keys {'id', 'text', 'filename', 'page'}.
    Example:
        >>> chunks = ingest_file("data/sample/netpulse_gateway_guide.md")
        >>> {"id", "text", "filename", "page"}.issubset(chunks[0].keys())
        True
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    # Step 1: Validate file existence and supported extension before parsing.
    if not path.is_file():
        warnings.warn(f"File not found: '{path}'.")
        return []
    if ext not in config.ALLOWED_EXTENSIONS:
        warnings.warn(f"Unsupported file type '{ext}' for '{path.name}'.")
        return []

    # Step 2: Extract (page_number, cleaned_text) pairs using the matching loader.
    pages = load_pdf_pages(path) if ext == ".pdf" else load_text_pages(path)

    # Step 3: Split each page into overlapping chunks and attach source metadata.
    results: list[dict] = []
    for page_num, page_text in pages:
        for idx, piece in enumerate(chunk_text(page_text, chunk_size, chunk_overlap)):
            results.append(
                {
                    "id": f"{path.name}::p{page_num}::c{idx}",
                    "text": piece,
                    "filename": path.name,
                    "page": page_num,
                }
            )
    return results


def ingest_directory(
    directory: str | Path = config.SAMPLE_DATA_DIR,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> list[dict]:
    """
    Ingest all supported documents inside a folder in sorted filename order.

    Inputs:
        directory (str | Path): Folder containing .pdf, .md, or .txt files.
        chunk_size (int): Maximum target characters per chunk.
        chunk_overlap (int): Overlap characters between adjacent chunks.
    Outputs:
        list[dict]: Combined list of chunk dicts across all files in the folder.
    Example:
        >>> len(ingest_directory("data/sample")) > 0
        True
    """
    folder = Path(directory)
    if not folder.is_dir():
        warnings.warn(f"Directory not found: '{folder}'.")
        return []

    # Step 1: Collect supported files in deterministic alphabetical order.
    files = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in config.ALLOWED_EXTENSIONS
    )

    # Step 2: Ingest each file and flatten all chunks into one list.
    all_chunks: list[dict] = []
    for file_path in files:
        all_chunks.extend(ingest_file(file_path, chunk_size, chunk_overlap))
    return all_chunks


if __name__ == "__main__":
    sample_chunks = ingest_directory(config.SAMPLE_DATA_DIR)
    print(f"Total chunks created: {len(sample_chunks)}")
    if sample_chunks:
        print("First chunk:", sample_chunks[0])
