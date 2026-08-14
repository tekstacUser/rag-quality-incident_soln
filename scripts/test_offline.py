"""
scripts/test_offline.py
=========================
Verifies the whole local-model stack works with ZERO network access.

Run this AFTER python scripts/download_models.py and
python scripts/setup.py:

    export HF_HUB_OFFLINE=1        # Linux/macOS
    $env:HF_HUB_OFFLINE="1"        # Windows PowerShell
    python scripts/test_offline.py

If any model tries to reach the network in offline mode, transformers/
huggingface_hub will raise an error and this script will report FAIL.
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Enforce offline mode for this test even if the student forgot to
# export it first, so a silent network fallback can never happen here.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def main() -> None:
    from src.config import load_config  # noqa: E402
    from src.embeddings import embed_texts  # noqa: E402
    from src.local_llm import generate, get_local_llm  # noqa: E402
    from src.vector_store import is_index_empty, retrieve  # noqa: E402

    print(f"HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE')}\n")

    config = load_config()
    results = {}

    # 1. Local embedding model
    try:
        vector = embed_texts(["What is the return policy?"], config)[0]
        results["Embedding model"] = "PASS" if len(vector) > 0 else "FAIL"
    except Exception as exc:
        results["Embedding model"] = f"FAIL ({exc})"

    # 2. Local LLM (load only)
    try:
        _, model = get_local_llm(config)
        results["LLM model"] = "PASS" if model is not None else "FAIL"
    except Exception as exc:
        results["LLM model"] = f"FAIL ({exc})"

    # 3. ChromaDB retrieval
    try:
        if is_index_empty(config):
            results["ChromaDB"] = "SKIPPED (vector store empty -- run python scripts/setup.py first)"
        else:
            chunks = retrieve(config, "What is the return policy?", top_k=1)
            results["ChromaDB"] = "PASS" if chunks else "FAIL"
    except Exception as exc:
        results["ChromaDB"] = f"FAIL ({exc})"

    # 4. Local generation (end-to-end)
    try:
        text = generate("The Nimbus Retail Group return policy is:", config)
        results["Local generation"] = "PASS" if isinstance(text, str) else "FAIL"
    except Exception as exc:
        results["Local generation"] = f"FAIL ({exc})"

    for name, outcome in results.items():
        print(f"{name}: {outcome}")

    all_pass = all(v == "PASS" or v.startswith("SKIPPED") for v in results.values())
    print()
    if all_pass:
        print("OFFLINE MODEL TEST: PASS")
    else:
        print("OFFLINE MODEL TEST: FAIL")
        sys.exit(1)


if __name__ == "__main__":
    main()
