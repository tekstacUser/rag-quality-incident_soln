"""
ingestion.py
============
Loads the raw support documents (data/documents/*.txt) and splits them
into overlapping chunks that will be embedded and stored in ChromaDB.

BEGINNER NOTE:
  "Chunking" means breaking a long document into smaller pieces so the
  retrieval step can find the specific paragraph that answers a question,
  instead of trying to match against an entire multi-topic document.

  chunk_size   = how many characters go into each chunk.
  chunk_overlap = how many characters are repeated between consecutive
                  chunks, so a sentence that falls on a chunk boundary
                  isn't cut in half and lost.
"""

from pathlib import Path

from src.config import project_path


def load_documents(documents_dir="data/documents"):
    """
    Read every .txt file in the documents directory.

    Returns a list of dicts: [{"source": "products.txt", "text": "..."}, ...]
    """
    docs_path = project_path(documents_dir)
    if not docs_path.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_path}")

    documents = []
    for file_path in sorted(docs_path.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8")
        documents.append({"source": file_path.name, "text": text})

    if not documents:
        raise RuntimeError(f"No .txt documents found in {docs_path}")

    return documents


def chunk_text(text, chunk_size, chunk_overlap):
    """
    Split a single string into overlapping chunks of `chunk_size` characters.

    A sliding window is used: after each chunk, we step forward by
    (chunk_size - chunk_overlap) characters so the next chunk overlaps
    the tail of the previous one.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    text = text.strip()
    if not text:
        return []

    chunks = []
    step = chunk_size - chunk_overlap
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += step

    return chunks


def build_chunks(config):
    """
    Load all documents and chunk them according to the config.

    Returns a list of dicts:
      [{"id": "products.txt-0", "source": "products.txt", "text": "..."}, ...]
    """
    chunk_size = config["chunking"]["chunk_size"]
    chunk_overlap = config["chunking"]["chunk_overlap"]

    documents = load_documents()
    all_chunks = []
    for doc in documents:
        pieces = chunk_text(doc["text"], chunk_size, chunk_overlap)
        for i, piece in enumerate(pieces):
            all_chunks.append(
                {
                    "id": f"{doc['source']}-{i}",
                    "source": doc["source"],
                    "text": piece,
                }
            )

    return all_chunks


if __name__ == "__main__":
    # Quick manual check: python -m src.ingestion
    from src.config import load_config

    cfg = load_config()
    result = build_chunks(cfg)
    print(f"Loaded {len(result)} chunks from data/documents/")
    for c in result[:3]:
        print("-", c["id"], "->", c["text"][:60].replace("\n", " "), "...")
