"""
src/embeddings.py
==================
Local-only embedding model loader/encoder.

Loads BAAI/bge-small-en-v1.5 from a LOCAL directory
(models/bge-small-en-v1.5/) using sentence-transformers -- never an
API, never a remote embedding service. The model is loaded once and
reused (cached) across every call. This module is shared by:

  - src/vector_store.py  (document indexing + query embeddings)
  - src/evaluate.py      (Faithfulness / Answer Relevance / Context
                           Relevance similarity calculations)
"""

import logging
from pathlib import Path
from typing import List

from sentence_transformers import SentenceTransformer

from src.config import resolve_model_path

logger = logging.getLogger(__name__)

# Cache keyed by resolved local path, so the model is loaded once per
# process and reused for every embed_texts() call (no reload per request).
_model_cache = {}


class LocalModelNotFoundError(RuntimeError):
    """Raised when the local embedding model directory is missing/empty."""


def _check_local_dir(path: Path) -> None:
    if not path.exists() or not any(path.iterdir()):
        raise LocalModelNotFoundError(
            "Local model not found.\n"
            f"Expected files under: {path}\n"
            "Run: python scripts/download_models.py"
        )


def get_embedding_model(config) -> SentenceTransformer:
    """Load (once) and return the local sentence-transformers embedding model."""
    local_path = resolve_model_path(config["embedding"]["local_path"])
    key = str(local_path)

    if key not in _model_cache:
        _check_local_dir(local_path)
        logger.info("Loading local embedding model from %s (first call only)...", local_path)
        _model_cache[key] = SentenceTransformer(str(local_path))

    return _model_cache[key]


def embed_texts(texts: List[str], config):
    """Embed a list of strings. Returns a list/array of vectors, one per input string."""
    model = get_embedding_model(config)
    return model.encode(list(texts), show_progress_bar=False)


def embed_text(text: str, config):
    """Embed a single string. Convenience wrapper around embed_texts()."""
    return embed_texts([text], config)[0]
