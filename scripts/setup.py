"""
scripts/setup.py
=================
One-time (per config change) setup for the rag-quality-incident lab:

  1. Verify required Python dependencies are importable.
  2. Load configuration.
  3. Verify the local models were downloaded (scripts/download_models.py).
  4. Verify the source documents exist.
  5. Chunk the documents.
  6. Build/verify the persistent ChromaDB vector store.

No API key is required at any step.

Run AFTER python scripts/download_models.py:
    python scripts/setup.py

To force a full re-index (e.g. after changing chunk_size/chunk_overlap):
    python scripts/setup.py --force-rebuild
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path, resolve_model_path  # noqa: E402
from src.ingestion import build_chunks, load_documents  # noqa: E402
from src.vector_store import build_index  # noqa: E402

REQUIRED_MODULES = [
    "fastapi", "uvicorn", "chromadb", "sentence_transformers",
    "transformers", "torch", "yaml", "mlflow",
]


def check_dependencies() -> None:
    missing = []
    for module in REQUIRED_MODULES:
        try:
            __import__(module)
        except ImportError:
            missing.append(module)
    if missing:
        raise RuntimeError(
            "Missing Python dependencies: " + ", ".join(missing) + "\n"
            "Run: pip install -r requirements.txt"
        )


def check_local_models(config) -> None:
    embedding_path = resolve_model_path(config["embedding"]["local_path"])
    llm_path = resolve_model_path(config["llm"]["local_path"])

    problems = []
    if not embedding_path.exists() or not any(embedding_path.iterdir()):
        problems.append(f"Embedding model missing at {embedding_path}")
    if not llm_path.exists() or not any(llm_path.iterdir()):
        problems.append(f"LLM model missing at {llm_path}")

    if problems:
        raise RuntimeError(
            "Local model not found.\n" + "\n".join(problems) + "\n"
            "Run: python scripts/download_models.py"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Set up the rag-quality-incident lab (local models).")
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Force a full ChromaDB re-index even if a matching vector store already exists.",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("rag-quality-incident : Setup")
    print("=" * 60)

    print("\nStep 1: Checking Python dependencies...")
    check_dependencies()
    print("[OK] Required packages are importable.")

    print("\nStep 2: Loading configuration...")
    config = load_config()
    print(f"[OK] Loaded config from {project_path('config/rag_config.yaml')}")

    print("\nStep 3: Checking local models...")
    check_local_models(config)
    print("[OK] Local embedding model and local LLM are present. No API key required.")

    print("\nStep 4: Checking source documents...")
    documents = load_documents()
    print(f"[OK] Found {len(documents)} documents in data/documents/")

    print("\nStep 5: Chunking documents...")
    chunks = build_chunks(config)
    print(f"[OK] Created {len(chunks)} chunks "
          f"(chunk_size={config['chunking']['chunk_size']}, "
          f"chunk_overlap={config['chunking']['chunk_overlap']})")

    print("\nStep 6: Building/verifying the ChromaDB vector store...")
    collection = build_index(config, chunks, force_rebuild=args.force_rebuild)
    print("[OK] Vector store ready at "
          f"{project_path(config['vector_store']['persist_directory'])}")
    print(f"[OK] Vector store contains {collection.count()} unique chunks")

    print("\n" + "=" * 60)
    print("Setup complete. No API key was required. You can now run:")
    print("    python scripts/run_baseline.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
