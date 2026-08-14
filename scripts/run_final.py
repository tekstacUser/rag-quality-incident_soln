"""
scripts/run_final.py
=====================
Runs the local RAG pipeline + custom evaluation harness AFTER you've
fixed the seeded incident in config/rag_config.yaml (and/or
prompts/), and saves results to results/final_results.json. No API
key is required.

If the vector store happens to be empty (e.g. a fresh checkout), it is
rebuilt automatically before evaluating.

Run:
    python scripts/run_final.py
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path  # noqa: E402
from src.evaluate import print_report_summary, run_evaluation  # noqa: E402
from src.ingestion import build_chunks  # noqa: E402
from src.vector_store import build_index, is_index_empty  # noqa: E402
from tracking.experiment import log_run  # noqa: E402


def main() -> None:
    print("=" * 60)
    print("rag-quality-incident : Final Evaluation")
    print("=" * 60)

    config = load_config()

    if is_index_empty(config):
        print("\nVector store is empty -- rebuilding it before evaluating...")
        chunks = build_chunks(config)
        build_index(config, chunks)
        print("[OK] Vector store rebuilt.")

    print(f"\nUsing top_k = {config['retrieval']['top_k']}  "
          f"(configured in config/rag_config.yaml)")
    print(f"Using prompt version = {config['prompt']['active_version']}")
    print(f"Using local LLM = {config['llm']['model']}")
    print(f"Using local embedding model = {config['embedding']['model']}\n")

    print("Running local RAG pipeline + evaluation across the test question set...")
    report = run_evaluation(config)

    output_path = project_path("results/final_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved final results to {output_path}")

    print("\n# Final Evaluation")
    print_report_summary(report)

    print("Logging this run to MLflow...")
    log_run(config, report, run_name="final")

    baseline_path = project_path("results/baseline_results.json")
    if baseline_path.exists():
        with open(baseline_path, "r", encoding="utf-8") as f:
            baseline = json.load(f)

        print("\n# Before vs After")
        for key, label in [
            ("faithfulness", "Faithfulness"),
            ("answer_relevance", "Answer Relevance"),
            ("context_relevance", "Context Relevance"),
        ]:
            before = baseline["aggregate_metrics"][key]
            after = report["aggregate_metrics"][key]
            change = round(after - before, 4)
            arrow = "UP" if change > 0 else ("DOWN" if change < 0 else "FLAT")
            print(f"  {label:<18} {before:.4f} -> {after:.4f}  ({arrow} {change:+.4f})")
    else:
        print("\nNo results/baseline_results.json found yet -- "
              "run python scripts/run_baseline.py first to see a before/after comparison.")


if __name__ == "__main__":
    main()
