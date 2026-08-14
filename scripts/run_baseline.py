"""
scripts/run_baseline.py
========================
Runs the local RAG pipeline + custom evaluation harness against the
CURRENT configuration (which still contains the seeded incident at
this point in the lab) and saves results to
results/baseline_results.json. No API key is required.

Run:
    python scripts/run_baseline.py
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path  # noqa: E402
from src.evaluate import print_report_summary, run_evaluation  # noqa: E402
from src.vector_store import is_index_empty  # noqa: E402
from tracking.experiment import log_run  # noqa: E402


def main() -> None:
    print("=" * 60)
    print("rag-quality-incident : Baseline Evaluation")
    print("=" * 60)

    config = load_config()

    if is_index_empty(config):
        raise RuntimeError(
            "Vector store is empty.\n"
            "Run the setup/indexing command before running the RAG pipeline.\n"
            "    python scripts/setup.py"
        )

    print(f"\nUsing top_k = {config['retrieval']['top_k']}  "
          f"(configured in config/rag_config.yaml)")
    print(f"Using prompt version = {config['prompt']['active_version']}")
    print(f"Using local LLM = {config['llm']['model']}")
    print(f"Using local embedding model = {config['embedding']['model']}\n")

    print("Running local RAG pipeline + evaluation across the test question set...")
    report = run_evaluation(config)

    output_path = project_path("results/baseline_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved baseline results to {output_path}")

    print("\n# Baseline Evaluation")
    print_report_summary(report)

    print("Logging this run to MLflow...")
    log_run(config, report, run_name="baseline")


if __name__ == "__main__":
    main()
