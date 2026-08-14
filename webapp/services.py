"""
webapp/services.py
===================
Thin orchestration layer used by the FastAPI routes in webapp/main.py.

This module does NOT reimplement any RAG or evaluation logic. It only
wires together the SAME functions that scripts/setup.py,
scripts/run_baseline.py, and scripts/run_final.py already use:

    src.config          -> load_config, project_path, resolve_model_path
    src.ingestion        -> build_chunks
    src.vector_store     -> build_index, is_index_empty, retrieve
    src.rag_pipeline     -> answer_question
    src.evaluate         -> run_evaluation
    tracking.experiment  -> log_run

Nothing in this project (or this file) requires an API key -- both
models run locally, and the only thing ever reported about them is
whether their local files are present.
"""

import json
import time

from src.config import load_config, project_path, resolve_model_path
from src.evaluate import run_evaluation
from src.ingestion import build_chunks
from src.rag_pipeline import answer_question, is_relevant
from src.vector_store import build_index, is_index_empty, retrieve
from tracking.experiment import log_run

BASELINE_PATH = "results/baseline_results.json"
FINAL_PATH = "results/final_results.json"


def read_json_if_exists(relative_path):
    path = project_path(relative_path)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _local_model_ready(local_path) -> bool:
    path = resolve_model_path(local_path)
    return path.exists() and any(path.iterdir())


def _vector_store_ready(config) -> bool:
    try:
        return not is_index_empty(config)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Dashboard / status
# ---------------------------------------------------------------------------

def get_status():
    """Everything the Dashboard screen needs, read from real project state."""
    config = load_config()
    baseline = read_json_if_exists(BASELINE_PATH)
    final = read_json_if_exists(FINAL_PATH)

    return {
        "lab_title": "RAG Quality Incident Lab",
        "incident_status": "ACTIVE" if final is None else "UNDER REVIEW",
        "baseline_available": baseline is not None,
        "final_available": final is not None,
        "baseline_metrics": baseline["aggregate_metrics"] if baseline else None,
        "final_metrics": final["aggregate_metrics"] if final else None,
        "prompt_version": config["prompt"]["active_version"],
        "top_k": config["retrieval"]["top_k"],
        "max_distance": config["retrieval"]["max_distance"],
        "llm_model": config["llm"]["model"],
        "llm_source": "Local Hugging Face model",
        "embedding_model": config["embedding"]["model"],
        "embedding_source": "Local Hugging Face model",
        "api_key_required": False,
        "local_llm_ready": _local_model_ready(config["llm"]["local_path"]),
        "local_embedding_model_ready": _local_model_ready(config["embedding"]["local_path"]),
        "vector_store_ready": _vector_store_ready(config),
    }


def get_config_summary():
    """Read-only configuration summary. There is no secret to withhold -- no API key exists."""
    config = load_config()
    return {
        "llm_model": config["llm"]["model"],
        "llm_local_path": config["llm"]["local_path"],
        "embedding_model": config["embedding"]["model"],
        "embedding_local_path": config["embedding"]["local_path"],
        "chunk_size": config["chunking"]["chunk_size"],
        "chunk_overlap": config["chunking"]["chunk_overlap"],
        "top_k": config["retrieval"]["top_k"],
        "max_distance": config["retrieval"]["max_distance"],
        "prompt_active_version": config["prompt"]["active_version"],
        "vector_store_provider": config["vector_store"]["provider"],
        "vector_store_persist_directory": config["vector_store"]["persist_directory"],
        "mlflow_experiment_name": config["mlflow"]["experiment_name"],
        "mlflow_tracking_uri": config["mlflow"]["tracking_uri"],
        "api_key_required": False,
    }


def get_health():
    config_ok = True
    config_error = None
    config = None
    try:
        config = load_config()
    except Exception as exc:
        config_ok = False
        config_error = str(exc)

    return {
        "status": "ok" if config_ok else "error",
        "config_loaded": config_ok,
        "config_error": config_error,
        "local_llm_ready": _local_model_ready(config["llm"]["local_path"]) if config_ok else False,
        "local_embedding_model_ready": _local_model_ready(config["embedding"]["local_path"]) if config_ok else False,
        "vector_store_ready": _vector_store_ready(config) if config_ok else False,
        "hf_api_required": False,
    }


# ---------------------------------------------------------------------------
# RAG Test screen
# ---------------------------------------------------------------------------

def rag_query(question: str, top_k=None, prompt_version=None):
    config = load_config()
    if is_index_empty(config):
        raise RuntimeError(
            "Vector store is empty. Run setup first: python scripts/setup.py"
        )
    return answer_question(question, config, top_k=top_k, prompt_version=prompt_version)


def retrieval_preview(question: str, top_k=None):
    """
    Retrieval-only preview (no LLM call) for the Retrieval Evidence
    panel. Also reports whether each retrieved chunk passes the
    configured relevance threshold (config["retrieval"]["max_distance"])
    so students can see WHY a query would be accepted or rejected
    before any LLM call happens -- retrieving a chunk is not the same
    as that chunk being relevant.
    """
    config = load_config()
    if is_index_empty(config):
        raise RuntimeError(
            "Vector store is empty. Run setup first: python scripts/setup.py"
        )
    chunks = retrieve(config, question, top_k=top_k)
    for chunk in chunks:
        chunk["relevant"] = is_relevant(chunk["distance"], config)

    return {
        "question": question,
        "top_k_used": top_k if top_k is not None else config["retrieval"]["top_k"],
        "max_distance": config["retrieval"]["max_distance"],
        "retrieved_chunk_count": len(chunks),
        "overall_relevant": chunks[0]["relevant"] if chunks else False,
        "chunks": chunks,
    }


# ---------------------------------------------------------------------------
# Evaluation screen
# ---------------------------------------------------------------------------

def run_baseline():
    """Same steps as scripts/run_baseline.py, callable from the API."""
    config = load_config()
    if is_index_empty(config):
        raise RuntimeError(
            "Vector store is empty. Run setup first: python scripts/setup.py"
        )

    start = time.time()
    report = run_evaluation(config, verbose=False)
    report["execution_time_seconds"] = round(time.time() - start, 2)

    output_path = project_path(BASELINE_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    report["mlflow_run_id"] = log_run(config, report, run_name="baseline")
    return report


def run_final():
    """Same steps as scripts/run_final.py, callable from the API."""
    config = load_config()
    if is_index_empty(config):
        chunks = build_chunks(config)
        build_index(config, chunks)

    start = time.time()
    report = run_evaluation(config, verbose=False)
    report["execution_time_seconds"] = round(time.time() - start, 2)

    output_path = project_path(FINAL_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    report["mlflow_run_id"] = log_run(config, report, run_name="final")
    return report


# ---------------------------------------------------------------------------
# Results / Before-vs-After screen
# ---------------------------------------------------------------------------

def get_comparison():
    baseline = read_json_if_exists(BASELINE_PATH)
    final = read_json_if_exists(FINAL_PATH)

    if baseline is None or final is None:
        return {
            "baseline_available": baseline is not None,
            "final_available": final is not None,
            "metrics": [],
            "overall_improved": None,
        }

    metrics = []
    improved_count = 0
    for key, label in [
        ("faithfulness", "Faithfulness"),
        ("answer_relevance", "Answer Relevance"),
        ("context_relevance", "Context Relevance"),
    ]:
        before = baseline["aggregate_metrics"][key]
        after = final["aggregate_metrics"][key]
        change = round(after - before, 4)
        if change > 0:
            improved_count += 1
        metrics.append({"metric": label, "baseline": before, "final": after, "change": change})

    return {
        "baseline_available": True,
        "final_available": True,
        "metrics": metrics,
        "overall_improved": improved_count == len(metrics),
    }


# ---------------------------------------------------------------------------
# MLflow summary
# ---------------------------------------------------------------------------

def get_mlflow_summary():
    config = load_config()
    baseline = read_json_if_exists(BASELINE_PATH)
    final = read_json_if_exists(FINAL_PATH)
    return {
        "experiment_name": config["mlflow"]["experiment_name"],
        "tracking_uri": config["mlflow"]["tracking_uri"],
        "baseline_logged": baseline is not None,
        "final_logged": final is not None,
        "mlflow_url": "http://localhost:5000",
    }
