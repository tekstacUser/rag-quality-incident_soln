"""
src/evaluate.py
================
Custom, local-only evaluation harness. NOT RAGAS, NOT DeepEval.

Uses the SAME local embedding model as retrieval (src/embeddings.py,
BAAI/bge-small-en-v1.5) to score each answer against the question and
the retrieved context via cosine similarity -- no external LLM judge,
no API calls of any kind.

Three metrics are computed per question, then averaged:

  Faithfulness      -- similarity between the generated answer and the
                        retrieved context (is the answer grounded in
                        what was retrieved?)
  Answer Relevance   -- similarity between the generated answer and the
                        original question (does the answer address
                        what was asked?)
  Context Relevance  -- average similarity between the question and
                        each retrieved chunk (did retrieval find
                        relevant material at all?)
"""

import json
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from src.config import project_path
from src.embeddings import embed_texts
from src.rag_pipeline import answer_question


def _cosine_similarity(vec_a, vec_b) -> float:
    a = np.array(vec_a)
    b = np.array(vec_b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    raw = float(np.dot(a, b) / denom)
    # Rescale from [-1, 1] to [0, 1] so metrics read like "quality scores".
    return max(0.0, min(1.0, (raw + 1) / 2))


def load_test_questions(path: str = "data/evaluation/test_questions.json"):
    test_path = project_path(path)
    with open(test_path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_single(pipeline_result: dict, config) -> dict:
    """Compute the three metrics for one already-generated pipeline result."""
    context_text = "\n\n".join(pipeline_result["retrieved_contexts"])
    texts = [pipeline_result["question"], pipeline_result["answer"], context_text or ""]

    vectors = embed_texts(texts, config)
    question_vec, answer_vec, context_vec = vectors[0], vectors[1], vectors[2]

    if pipeline_result["retrieved_contexts"]:
        chunk_vectors = embed_texts(pipeline_result["retrieved_contexts"], config)
        context_relevance = float(
            np.mean([_cosine_similarity(question_vec, cv) for cv in chunk_vectors])
        )
    else:
        context_relevance = 0.0

    faithfulness = _cosine_similarity(answer_vec, context_vec)
    answer_relevance = _cosine_similarity(answer_vec, question_vec)

    return {
        "faithfulness": round(faithfulness, 4),
        "answer_relevance": round(answer_relevance, 4),
        "context_relevance": round(context_relevance, 4),
    }


def run_evaluation(config, top_k: Optional[int] = None, prompt_version: Optional[str] = None, verbose: bool = True):
    """
    Run every question in data/evaluation/test_questions.json through
    the full local RAG pipeline, score each one, and return a complete
    report (also written to results/*.json by the calling script).
    """
    questions = load_test_questions()

    per_question_results = []
    for item in questions:
        if verbose:
            print(f"  -> Answering {item['id']}: {item['question']}")

        pipeline_result = answer_question(
            item["question"], config, top_k=top_k, prompt_version=prompt_version
        )
        metrics = evaluate_single(pipeline_result, config)

        per_question_results.append(
            {
                "id": item["id"],
                "category": item.get("category"),
                "question": item["question"],
                "answer": pipeline_result["answer"],
                "retrieved_sources": pipeline_result["retrieved_sources"],
                "retrieved_contexts": pipeline_result["retrieved_contexts"],
                "best_distance": pipeline_result.get("best_distance"),
                "relevant": pipeline_result.get("relevant"),
                "top_k_used": pipeline_result["top_k_used"],
                "prompt_version": pipeline_result["prompt_version"],
                "retrieval_latency_ms": pipeline_result["retrieval_latency_ms"],
                "generation_latency_ms": pipeline_result["generation_latency_ms"],
                "total_latency_ms": pipeline_result["total_latency_ms"],
                "metrics": metrics,
            }
        )

    aggregate_metrics = {
        "faithfulness": round(float(np.mean([r["metrics"]["faithfulness"] for r in per_question_results])), 4),
        "answer_relevance": round(float(np.mean([r["metrics"]["answer_relevance"] for r in per_question_results])), 4),
        "context_relevance": round(float(np.mean([r["metrics"]["context_relevance"] for r in per_question_results])), 4),
    }
    aggregate_metrics["overall_score"] = round(
        float(np.mean(list(aggregate_metrics.values()))), 4
    )

    # Retrieval-relevance bookkeeping: how many questions had a
    # retrieved chunk that passed the relevance threshold (and
    # therefore got an LLM-generated, grounded answer) vs. were
    # rejected as out-of-domain (and got the fixed "not available"
    # fallback without ever calling the LLM). Purely a count of the
    # `relevant` flag src/rag_pipeline.py already computed per
    # question -- never inferred from question text.
    relevant_flags = [r["relevant"] for r in per_question_results if r["relevant"] is not None]
    successful_answers = sum(1 for r in relevant_flags if r)
    rejected_out_of_domain = sum(1 for r in relevant_flags if not r)
    retrieval_relevance_rate = (
        round(successful_answers / len(relevant_flags), 4) if relevant_flags else None
    )

    avg_latency_metrics = {
        "avg_retrieval_latency_ms": round(float(np.mean([r["retrieval_latency_ms"] for r in per_question_results])), 2),
        "avg_generation_latency_ms": round(float(np.mean([r["generation_latency_ms"] for r in per_question_results])), 2),
        "avg_total_latency_ms": round(float(np.mean([r["total_latency_ms"] for r in per_question_results])), 2),
    }

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "evaluation_harness": "custom (local embedding-based cosine similarity) -- not RAGAS, not DeepEval",
        "num_questions": len(questions),
        "model_configuration": {
            "llm_model": config["llm"]["model"],
            "llm_local_path": config["llm"]["local_path"],
            "embedding_model": config["embedding"]["model"],
            "embedding_local_path": config["embedding"]["local_path"],
        },
        "llm_model": config["llm"]["model"],
        "embedding_model": config["embedding"]["model"],
        "prompt_version": prompt_version or config["prompt"]["active_version"],
        "top_k": top_k if top_k is not None else config["retrieval"]["top_k"],
        "max_distance": config["retrieval"]["max_distance"],
        "chunk_configuration": {
            "chunk_size": config["chunking"]["chunk_size"],
            "chunk_overlap": config["chunking"]["chunk_overlap"],
        },
        "aggregate_metrics": aggregate_metrics,
        "relevance_metrics": {
            "successful_answers": successful_answers,
            "rejected_out_of_domain": rejected_out_of_domain,
            "retrieval_relevance_rate": retrieval_relevance_rate,
        },
        "avg_latency_metrics": avg_latency_metrics,
        "per_question_results": per_question_results,
    }

    return report


def print_report_summary(report: dict) -> None:
    print("\n" + "=" * 50)
    print("Evaluation Summary")
    print("=" * 50)
    print(f"Faithfulness:      {report['aggregate_metrics']['faithfulness']}")
    print(f"Answer Relevance:  {report['aggregate_metrics']['answer_relevance']}")
    print(f"Context Relevance: {report['aggregate_metrics']['context_relevance']}")
    rel = report.get("relevance_metrics", {})
    if rel:
        print(f"Successful (grounded) answers: {rel['successful_answers']}")
        print(f"Rejected as out-of-domain:     {rel['rejected_out_of_domain']}")
    print("=" * 50 + "\n")
