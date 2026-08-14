"""
webapp/main.py
===============
FastAPI web layer for the rag-quality-incident lab.

This file contains NO RAG or evaluation logic. Every route is a thin
wrapper around webapp/services.py, which in turn calls the same
src/ and tracking/ functions used by scripts/run_baseline.py and
scripts/run_final.py.

    Browser --> FastAPI route --> webapp/services.py --> src/*.py, tracking/*.py

Both models run locally -- this app never calls an external LLM API
and never reads or exposes an API key.

Run with:
    uvicorn webapp.main:app --host 0.0.0.0 --port 8000

MLflow (separate process, unchanged) still runs on its own port, using
the SAME SQLite tracking backend as this web app and the baseline/final
scripts (config/rag_config.yaml -> mlflow.tracking_uri):
    mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000
"""

import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, HTTPException, Query  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from webapp import services  # noqa: E402

app = FastAPI(
    title="RAG Quality Incident Lab",
    description="Local-model Web UI + API layer around the rag-quality-incident CLI lab. No API key required.",
    version="1.0.0",
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class RagQueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Customer question to ask the RAG assistant")
    top_k: Optional[int] = Field(None, ge=1, le=20, description="Override retrieval top_k for this query only")
    prompt_version: Optional[str] = Field(None, description="Override the prompt version for this query only")


# ---------------------------------------------------------------------------
# Web UI
# ---------------------------------------------------------------------------

@app.get("/")
def serve_ui():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=500, detail="UI file not found at webapp/static/index.html")
    return FileResponse(str(index_path))


# ---------------------------------------------------------------------------
# Health / status / config
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health():
    return services.get_health()


@app.get("/api/status")
def status():
    try:
        return services.get_status()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/config")
def config_summary():
    """Read-only configuration summary. No API key exists in this project."""
    try:
        return services.get_config_summary()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# RAG Test screen
# ---------------------------------------------------------------------------

@app.post("/api/rag/query")
def rag_query(payload: RagQueryRequest):
    try:
        return services.rag_query(
            question=payload.question,
            top_k=payload.top_k,
            prompt_version=payload.prompt_version,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG query failed: {exc}")


@app.get("/api/retrieval")
def retrieval(
    question: str = Query(..., min_length=1, description="Question to test retrieval for"),
    top_k: Optional[int] = Query(None, ge=1, le=20),
):
    try:
        return services.retrieval_preview(question=question, top_k=top_k)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {exc}")


# ---------------------------------------------------------------------------
# Evaluation screen
# ---------------------------------------------------------------------------

@app.post("/api/evaluation/baseline")
def evaluation_baseline():
    try:
        return services.run_baseline()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Baseline evaluation failed: {exc}")


@app.post("/api/evaluation/final")
def evaluation_final():
    try:
        return services.run_final()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Final evaluation failed: {exc}")


# ---------------------------------------------------------------------------
# Results / comparison
# ---------------------------------------------------------------------------

@app.get("/api/results/baseline")
def results_baseline():
    result = services.read_json_if_exists(services.BASELINE_PATH)
    if result is None:
        raise HTTPException(
            status_code=404,
            detail="Baseline results not found. Run baseline evaluation first.",
        )
    return result


@app.get("/api/results/final")
def results_final():
    result = services.read_json_if_exists(services.FINAL_PATH)
    if result is None:
        raise HTTPException(
            status_code=404,
            detail="Final results not found. Run final evaluation first.",
        )
    return result


@app.get("/api/results/comparison")
def results_comparison():
    try:
        return services.get_comparison()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# MLflow summary (the detailed UI itself stays in MLflow, port 5000)
# ---------------------------------------------------------------------------

@app.get("/api/mlflow")
def mlflow_summary():
    try:
        return services.get_mlflow_summary()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
