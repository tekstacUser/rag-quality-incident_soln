"""
src/vector_store.py
====================
Wraps a local, persistent ChromaDB collection plus the local embedding
model (src/embeddings.py) so the rest of the pipeline can just call
build_index() and retrieve().

The vector store is persisted to disk at
config["vector_store"]["persist_directory"] (data/vector_store/ by
default) so it survives between runs and processes.
"""

import logging
from typing import List, Optional

import chromadb

from src.config import project_path
from src.embeddings import embed_texts

logger = logging.getLogger(__name__)

# Maps a source document filename to a human-readable category, shown
# in the Retrieval Evidence panel of the web UI.
_SOURCE_TO_CATEGORY = {
    "products.txt": "products",
    "shipping.txt": "shipping",
    "returns.txt": "returns",
    "warranty.txt": "warranty",
}


def _persist_dir(config):
    persist_dir = project_path(config["vector_store"]["persist_directory"])
    persist_dir.mkdir(parents=True, exist_ok=True)
    return persist_dir


def get_chroma_client(config):
    # Disable Chroma's anonymized usage telemetry. This only silences
    # the noisy "Failed to send telemetry event ..." warning some
    # ChromaDB/posthog version combinations print to the console; it
    # does not change retrieval behavior and is not related to RAG
    # correctness.
    settings = chromadb.config.Settings(anonymized_telemetry=False)
    return chromadb.PersistentClient(path=str(_persist_dir(config)), settings=settings)


def get_chroma_collection(config):
    client = get_chroma_client(config)
    return client.get_or_create_collection(name=config["vector_store"]["collection_name"])


def build_index(config, chunks: List[dict], force_rebuild: bool = False):
    """
    Embed every chunk locally (src/embeddings.py) and store it in
    ChromaDB, persisted to disk.

    Duplicate-safety: chunk IDs are deterministic
    (f"{source}-{chunk_index}", e.g. "returns.txt-0", "returns.txt-1"
    -- see src/ingestion.py::build_chunks), and this function always
    either (a) reuses an existing collection untouched when it already
    has the same number of chunks (a true no-op -- nothing is
    inserted, so nothing can duplicate), or (b) fully deletes and
    recreates the collection before writing any chunks. Writes also
    use collection.upsert() rather than collection.add() as a second,
    independent safeguard: even in the hypothetical case of a
    duplicate ID being written twice in one call, upsert() replaces
    the existing record with that ID instead of erroring or duplicating
    it. Running `python scripts/setup.py` any number of times in a row
    therefore never grows the collection past one entry per chunk ID.

    If force_rebuild is False and a collection already exists with the
    same number of chunks, indexing is skipped -- this avoids
    re-embedding every document on every setup run. Pass
    force_rebuild=True (or delete data/vector_store/) to always rebuild
    from scratch, e.g. after changing chunk_size/chunk_overlap.
    """
    client = get_chroma_client(config)
    collection_name = config["vector_store"]["collection_name"]

    if not force_rebuild:
        try:
            existing = client.get_collection(collection_name)
            if existing.count() == len(chunks) and existing.count() > 0:
                logger.info(
                    "Vector store already has %d chunks matching the current "
                    "documents/config -- skipping re-embedding.",
                    existing.count(),
                )
                return existing
        except Exception:
            pass

    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    collection = client.create_collection(name=collection_name)

    texts = [c["text"] for c in chunks]
    ids = [c["id"] for c in chunks]
    metadatas = [
        {"source": c["source"], "category": _SOURCE_TO_CATEGORY.get(c["source"], "general")}
        for c in chunks
    ]

    embeddings = embed_texts(texts, config)
    collection.upsert(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=[list(map(float, e)) for e in embeddings],
    )
    return collection


def is_index_empty(config) -> bool:
    try:
        collection = get_chroma_collection(config)
        return collection.count() == 0
    except Exception:
        return True


def retrieve(config, question: str, top_k: Optional[int] = None) -> List[dict]:
    """
    Retrieve the top_k most relevant chunks for a question, using the
    local embedding model for the query embedding.

    Returns a list of dicts:
      [{"id", "text", "source", "category", "distance"}, ...]

    `distance` is ChromaDB's raw vector distance for that match (lower
    is more similar) -- shown as-is in the Retrieval Evidence panel,
    never fabricated.
    """
    if top_k is None:
        top_k = config["retrieval"]["top_k"]

    collection = get_chroma_collection(config)
    if collection.count() == 0:
        raise RuntimeError(
            "Vector store is empty.\n"
            "Run the setup/indexing command before running the RAG pipeline.\n"
            "    python scripts/setup.py"
        )

    query_embedding = list(map(float, embed_texts([question], config)[0]))
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []
    ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for chunk_id, text, meta, dist in zip(ids, documents, metadatas, distances):
        retrieved.append(
            {
                "id": chunk_id,
                "text": text,
                "source": meta.get("source", "unknown"),
                "category": meta.get("category", "general"),
                "distance": round(float(dist), 4),
            }
        )

    return retrieved
