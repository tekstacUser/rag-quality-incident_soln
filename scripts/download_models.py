"""
scripts/download_models.py
============================
One-time model provisioning.

Downloads the two public Hugging Face models this lab uses to local
folders under models/. This is the ONLY step in the entire project
that talks to huggingface.co, and it never requires HF_TOKEN or
`huggingface-cli login` -- both models are public.

Run once, with internet access:
    python scripts/download_models.py

After this finishes, the rest of the lab (setup, RAG pipeline,
evaluation, web UI) never needs the network again for models -- you
can even run:
    export HF_HUB_OFFLINE=1
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from huggingface_hub import snapshot_download  # noqa: E402

from src.config import load_config, model_root  # noqa: E402


def _dir_size_mb(path: Path) -> float:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024 * 1024), 1)


def _download(repo_id: str, local_dir: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, local_dir=str(local_dir))


def main() -> None:
    print("=" * 60)
    print("Local Model Provisioning")
    print("=" * 60)

    config = load_config()
    root = model_root()
    root.mkdir(parents=True, exist_ok=True)

    embedding_repo = config["embedding"]["model"]
    llm_repo = config["llm"]["model"]
    embedding_dir = root / Path(config["embedding"]["local_path"]).name
    llm_dir = root / Path(config["llm"]["local_path"]).name

    print(f"\n[1/2] Downloading embedding model...\n{embedding_repo}")
    try:
        _download(embedding_repo, embedding_dir)
    except Exception as exc:
        print(f"\n[FAILED] Could not download {embedding_repo}.")
        print(f"         Details: {exc}")
        print("         Check your internet connection and try again.")
        print("         No HF_TOKEN or login is required for this public model.")
        sys.exit(1)

    print(f"\n[2/2] Downloading local LLM...\n{llm_repo}")
    try:
        _download(llm_repo, llm_dir)
    except Exception as exc:
        print(f"\n[FAILED] Could not download {llm_repo}.")
        print(f"         Details: {exc}")
        print("         Check your internet connection and try again.")
        print("         No HF_TOKEN or login is required for this public model.")
        sys.exit(1)

    print("\nVerifying local model files...")

    embedding_ok = embedding_dir.exists() and any(embedding_dir.iterdir())
    llm_ok = llm_dir.exists() and any(llm_dir.iterdir())

    if not embedding_ok:
        print(f"\n[FAILED] Embedding model files not found at {embedding_dir}")
        sys.exit(1)
    if not llm_ok:
        print(f"\n[FAILED] LLM model files not found at {llm_dir}")
        sys.exit(1)

    print(f"\n[OK] Embedding model ready ({_dir_size_mb(embedding_dir)} MB) -> {embedding_dir}")
    print(f"[OK] LLM model ready ({_dir_size_mb(llm_dir)} MB) -> {llm_dir}")

    print("\nNo API key is required.")
    print("You can now run: python scripts/setup.py")


if __name__ == "__main__":
    main()
