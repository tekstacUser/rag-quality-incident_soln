"""
tracking/experiment.py
=======================
Logs a RAG evaluation run to local MLflow, using a SQLite tracking
backend (sqlite:///mlflow.db by default -- see
config/rag_config.yaml -> mlflow.tracking_uri) -- no cloud MLflow
account, no API key of any kind.

The RAG application (this module) and the MLflow UI MUST point at the
exact same tracking_uri, or runs logged by one will not be visible to
the other. That value comes from ONE place -- config/rag_config.yaml
-- so there is never more than one MLflow backend in play.
"""

import json
import tempfile
from pathlib import Path

import mlflow

from src.config import project_path


def resolve_tracking_uri(config) -> str:
    """
    Resolve config["mlflow"]["tracking_uri"] to the URI MLflow should
    actually use.

    A proper MLflow tracking URI (e.g. "sqlite:///mlflow.db",
    "sqlite:////absolute/path/mlflow.db", or "http://...") is used
    as-is -- it already has its own scheme and must NOT be run through
    project_path() (which is only meant for plain filesystem paths and
    would otherwise mangle a "sqlite:///..." string).

    A bare filesystem-looking value (no "://") is still supported for
    backward compatibility and is resolved relative to the project
    root, same as before.
    """
    tracking_uri = config["mlflow"]["tracking_uri"]

    if "://" in tracking_uri:
        if tracking_uri.startswith("sqlite:///") and not tracking_uri.startswith("sqlite:////"):
            # Relative sqlite path (e.g. "sqlite:///mlflow.db") -- anchor
            # it to the project root so it resolves to the same file no
            # matter what directory the app/scripts/mlflow ui are
            # launched from.
            relative_part = tracking_uri[len("sqlite:///"):]
            absolute_path = project_path(relative_part).resolve()
            return f"sqlite:///{absolute_path.as_posix()}"
        return tracking_uri

    # Bare path, e.g. "./mlruns" -- resolve relative to project root.
    return str(project_path(tracking_uri))


def log_run(config, report: dict, run_name: str) -> str:
    """Log one evaluation report to MLflow as a run named 'baseline' or 'final'."""
    tracking_uri = resolve_tracking_uri(config)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("run_type", run_name)

        mlflow.log_param("prompt_version", report["prompt_version"])
        mlflow.log_param("dataset_version", "test_questions_v1")
        mlflow.log_param("llm_model", report["llm_model"])
        mlflow.log_param("embedding_model", report["embedding_model"])
        mlflow.log_param("chunk_size", config["chunking"]["chunk_size"])
        mlflow.log_param("chunk_overlap", config["chunking"]["chunk_overlap"])
        mlflow.log_param("top_k", report["top_k"])
        mlflow.log_param("max_distance", report.get("max_distance", config["retrieval"].get("max_distance")))
        mlflow.log_param("max_new_tokens", config["llm"].get("max_new_tokens"))
        mlflow.log_param("temperature", config["llm"].get("temperature"))
        mlflow.log_param("num_questions", report["num_questions"])
        mlflow.log_param("vector_store", config["vector_store"]["provider"])
        mlflow.log_param("evaluation_harness", report["evaluation_harness"])

        mlflow.log_metric("faithfulness", report["aggregate_metrics"]["faithfulness"])
        mlflow.log_metric("answer_relevance", report["aggregate_metrics"]["answer_relevance"])
        mlflow.log_metric("context_relevance", report["aggregate_metrics"]["context_relevance"])
        mlflow.log_metric("overall_score", report["aggregate_metrics"]["overall_score"])
        mlflow.log_metric("num_questions", report["num_questions"])
        for key, value in report.get("avg_latency_metrics", {}).items():
            mlflow.log_metric(key, value)
        relevance_metrics = report.get("relevance_metrics", {})
        if relevance_metrics.get("successful_answers") is not None:
            mlflow.log_metric("successful_answers", relevance_metrics["successful_answers"])
        if relevance_metrics.get("rejected_out_of_domain") is not None:
            mlflow.log_metric("rejected_out_of_domain", relevance_metrics["rejected_out_of_domain"])
        if relevance_metrics.get("retrieval_relevance_rate") is not None:
            mlflow.log_metric("retrieval_relevance_rate", relevance_metrics["retrieval_relevance_rate"])

        # Log the full evaluation report (including every per-question
        # answer/context/metric) as an MLflow artifact so it is
        # available from the MLflow UI, not just from results/*.json.
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_path = Path(tmp_dir) / f"{run_name}_results.json"
            with open(artifact_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            mlflow.log_artifact(str(artifact_path))

        run_id = run.info.run_id

    print(f"MLflow run logged: '{run_name}' (run_id={run_id})")
    print(f"To view results, run:  mlflow ui --backend-store-uri {tracking_uri}")
    return run_id
