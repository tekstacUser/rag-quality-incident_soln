# TCA 2 — RAG Quality & Incident Response
## Local Hugging Face Models + ChromaDB RAG — Web UI Based Hands-On Lab

A beginner-friendly, pre-provisioneds laboratory where you evaluate,
diagnose, fix, and re-validate a RAG-based customer support assistant
— using a small browser UI to run and check your work, while the
actual investigation and fix happen in your code editor.

**No API key. No Hugging Face Inference API. No cloud account.**
Both models used by this lab run entirely on your own machine.

No prior LLMOps experience is assumed.

---

## Table of Contents

1. [What This Lab Is](#1-what-this-lab-is)
2. [Business Scenario](#2-business-scenario)
3. [Architecture](#3-architecture)
4. [Project Structure](#4-project-structure)
5. [Requirements](#5-requirements)
6. [Python Version](#6-python-version)
7. [Installation](#7-installation)
8. [Installing Dependencies](#8-installing-dependencies)
9. [Downloading the Local Models](#9-downloading-the-local-models)
10. [Model Names and Disk Requirements](#10-model-names-and-disk-requirements)
11. [Configuration](#11-configuration)
12. [ChromaDB](#12-chromadb)
13. [top_k = 1, Explained](#13-top_k--1-explained)
14. [Relevance Threshold, Explained](#14-relevance-threshold-explained)
15. [Starting the Web UI](#15-starting-the-web-ui)
16. [Running Baseline Evaluation](#16-running-baseline-evaluation)
17. [Running Final Evaluation](#17-running-final-evaluation)
18. [Starting MLflow](#18-starting-mlflow)
19. [MLflow Database Configuration](#19-mlflow-database-configuration)
20. [Accessing the Web UI](#20-accessing-the-web-ui)
21. [Accessing MLflow](#21-accessing-mlflow)
22. [Testing Document-Related Questions](#22-testing-document-related-questions)
23. [Testing Unrelated (Out-of-Domain) Questions](#23-testing-unrelated-out-of-domain-questions)
24. [Expected Results](#24-expected-results)
25. [Completing the Incident Report](#25-completing-the-incident-report)
26. [Troubleshooting](#26-troubleshooting)
27. [Telemetry Warning Troubleshooting](#27-telemetry-warning-troubleshooting)
28. [Low-Memory Troubleshooting](#28-low-memory-troubleshooting)
29. [Stopping / Restarting Services](#29-stopping--restarting-services)
30. [CLI Reference](#30-cli-reference)
31. [API Reference](#31-api-reference)
32. [Offline Execution](#32-offline-execution)

---

## 1. What This Lab Is

This is a **document-grounded RAG (Retrieval-Augmented Generation)**
customer support assistant for a fictional company, Nimbus Retail
Group. It answers customer questions using only what's written in
`data/documents/` (products, shipping, returns, warranty policy
files) — never from the model's own general knowledge.

Everything in this lab runs **locally**: a small local language model
generates answers, a small local embedding model powers retrieval, and
ChromaDB stores the vectors on disk. There is no API key anywhere in
this project.

---

## 2. Business Scenario

Nimbus Retail Group's Customer Support Assistant needs to reliably
answer questions about its own products, shipping, returns, and
warranty policies — and just as importantly, it needs to **refuse to
answer** questions its knowledge base has no information about,
instead of guessing or falling back on the underlying model's general
training knowledge (which could be wrong, out of date, or simply
irrelevant to Nimbus's actual policies).

`incident/incident.md` describes an open incident for you to
investigate using the tools in this lab (baseline evaluation, the
Retrieval Evidence panel, and MLflow). `incident/incident_report.md`
is where you document your findings.

---

## 2.1. Learning Objectives

This lab demonstrates six practical LLMOps competencies:

1. **LLM Evaluation** — run evaluation and report quality metrics.
2. **Prompt Versioning and Registry Management** — create/register a
   new prompt version.
3. **RAG and Vector Store Operations** — inspect and correctly
   configure retrieval, using entirely local models.
4. **MLflow Experiment Tracking** — track configuration and metrics.
5. **AI-Aware Incident Response** — diagnose, fix, and validate a
   seeded incident in an AI system.
6. **RAG Quality Analysis and Root-Cause Validation** — independently
   analyze evaluation results, prompt, embeddings, chunking, vector
   store, retrieval configuration, and the local LLM to determine the
   actual root cause.

---

## 3. Architecture

```
Browser (Web UI)
      |
      v
FastAPI (webapp/main.py, webapp/services.py)
      |
      v
src/rag_pipeline.py
      |
      +--> src/vector_store.py --> ChromaDB (data/vector_store/, on disk)
      |         |
      |         v
      |    src/embeddings.py --> BAAI/bge-small-en-v1.5 (local, loaded once)
      |
      +--> retrieval.max_distance relevance check (src/rag_pipeline.py)
      |         |
      |         +-- relevant?  --> prompts/registry.yaml + rag_prompt_v1.yaml
      |         |                        |
      |         |                        v
      |         |                 src/local_llm.py --> Qwen/Qwen2.5-0.5B-Instruct
      |         |                        |                (local, loaded once)
      |         |                        v
      |         |                     Answer
      |         |
      |         +-- NOT relevant --> "The information is not available
      |                                in the provided documents."
      |                                (LLM is never called)
      v
tracking/experiment.py --> MLflow (SQLite backend, mlflow.db)
```

`webapp/main.py` defines the API routes. `webapp/services.py` calls
directly into `src/rag_pipeline.py`, `src/evaluate.py`,
`src/vector_store.py`, and `tracking/experiment.py` — the same modules
`scripts/run_baseline.py` and `scripts/run_final.py` use. No RAG or
evaluation logic lives inside a route handler, and nothing in
`webapp/` calls an external LLM API.

The **only** step in the entire project that talks to the internet is
`python scripts/download_models.py` (Section 9) — it downloads the two
public model repositories once. Every other command runs offline.

---

## 4. Project Structure

```
rag-quality-incident/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
│
├── config/
│   └── rag_config.yaml        # Every tunable value: llm, embedding, chunking, retrieval, vector_store, prompt, mlflow
│
├── models_app/                    # Local model files, provisioned once
│   ├── Qwen2.5-0.5B-Instruct/  # Qwen/Qwen2.5-0.5B-Instruct (local LLM)
│   └── bge-small-en-v1.5/      # BAAI/bge-small-en-v1.5 (local embedding model)
│
├── data/
│   ├── documents/              # Source knowledge base
│   │   ├── products.txt
│   │   ├── shipping.txt
│   │   ├── returns.txt
│   │   └── warranty.txt
│   ├── evaluation/
│   │   └── test_questions.json # Includes both document questions and out-of-domain questions
│   └── vector_store/            # ChromaDB's persisted data (created by setup.py)
│
├── prompts/
│   ├── rag_prompt_v1.yaml      # Production prompt
│   ├── rag_prompt_v2.yaml      # Draft prompt for you to review/finalize
│   └── registry.yaml           # Prompt registry (name, version, status, file)
│
├── src/
│   ├── config.py                # Shared config loader (no secrets)
│   ├── ingestion.py             # Document loading + chunking
│   ├── embeddings.py            # Local embedding model loader/encoder
│   ├── local_llm.py             # Local LLM loader/generator (Qwen2.5, causal LM)
│   ├── vector_store.py          # ChromaDB indexing + retrieval
│   ├── rag_pipeline.py          # Retrieval + relevance check + prompt + local generation
│   └── evaluate.py              # Custom local evaluation harness
│
├── tracking/
│   └── experiment.py            # MLflow logging (local SQLite tracking store)
│
├── incident/
│   ├── incident.md              # Candidate-facing incident description
│   └── incident_report.md       # Your deliverable — fill this in
│
├── results/
│   ├── baseline_results.json    # Created by run_baseline.py / UI "Run Baseline"
│   └── final_results.json       # Created by run_final.py / UI "Run Final"
│
├── scripts/
│   ├── download_models.py       # One-time model provisioning (needs internet)
│   ├── setup.py                 # Verify deps/models, build ChromaDB index
│   ├── test_offline.py          # Verifies the whole stack works with zero network access
│   ├── run_baseline.py          # Baseline run (CLI)
│   └── run_final.py             # Final run (CLI)
│
└── webapp/                      # FastAPI web UI layer
    ├── main.py                   # Routes
    ├── services.py                # Thin wrappers around src/ and tracking/
    └── static/
        ├── index.html             # Dashboard / RAG Test / Evaluation / Results / MLflow
        ├── style.css
        └── app.js
```

---

## 5. Requirements

- ~2 GB free disk space (for the two local models plus dependencies
  like PyTorch).
- Internet access **once**, to download the models (Section 9) — no
  internet is required after that.
- A terminal (Command Prompt / PowerShell / macOS Terminal / Linux
  shell all work).
- A modern web browser.

You do **not** need: a GPU, Docker, Kubernetes, a cloud account, a
Hugging Face account, an API key, or a paid subscription of any kind.

---

## 6. Python Version

Python **3.10 or later** is required. Check what you have:

```
python --version
```

or on some systems:

```
python3 --version
```

If it's missing or too old, install it from
https://www.python.org/downloads/ (Windows/macOS) or your package
manager (`apt install python3`, `brew install python3`, etc. on
Linux/macOS).

---

## 7. Installation

A virtual environment keeps this project's dependencies separate from
the rest of your system.

```
cd rag-quality-incident
```

Linux/macOS:
```
python3 -m venv venv
source venv/bin/activate
```

Windows:
```
python -m venv venv
venv\Scripts\activate
```

Expected: your terminal prompt now shows `(venv)` at the start.

---

## 8. Installing Dependencies

```
pip install --upgrade pip
pip install -r requirements.txt
```

This installs ChromaDB, sentence-transformers, transformers, PyTorch
(CPU is fine), huggingface-hub, MLflow, PyYAML, python-dotenv, numpy,
plus the small web layer's dependencies (FastAPI, Uvicorn, Pydantic).

Expected output: a series of `Successfully installed ...` lines with
no errors. This step can take a few minutes because of PyTorch's size.

**If it fails:** re-run `pip install --upgrade pip` and try again. If
a specific package fails, check your internet connection and Python
version.

---

## 9. Downloading the Local Models

This is the **only** step that needs internet access.

```
python scripts/download_models.py
```

Expected output:
```
============================================================
Local Model Provisioning
============================================================

[1/2] Downloading embedding model...
BAAI/bge-small-en-v1.5

[2/2] Downloading local LLM...
Qwen/Qwen2.5-0.5B-Instruct

Verifying local model files...

[OK] Embedding model ready (~127 MB) -> .../models/bge-small-en-v1.5
[OK] LLM model ready (~1000 MB) -> .../models/Qwen2.5-0.5B-Instruct

No API key is required.
You can now run: python scripts/setup.py
```

(Exact sizes vary slightly by version.) No `HF_TOKEN`, no
`huggingface-cli login`, and no account of any kind is required —
both models are public.

---

## 10. Model Names and Disk Requirements

| Purpose        | Model                          | Approx. size | Loaded via                    |
|-----------------|--------------------------------|--------------|--------------------------------|
| LLM (generation)| `Qwen/Qwen2.5-0.5B-Instruct`    | ~1 GB        | `AutoModelForCausalLM` (decoder-only, chat-tuned) |
| Embedding       | `BAAI/bge-small-en-v1.5`        | ~130 MB      | `sentence_transformers.SentenceTransformer` |

Both are **public** models — `huggingface_hub.snapshot_download`
doesn't require authentication for public repositories, only
private/gated ones. Because this lab never calls the Hugging Face
**Inference API** (only downloads model *files*), there is no
`HF_TOKEN`, no `huggingface-cli login`, and no other API key
(`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, etc.) anywhere in this
project.

**Why Qwen2.5-0.5B-Instruct:** it's a small (~0.5B parameter),
instruction/chat-tuned, **decoder-only** model that runs comfortably
on a modest-memory CPU-only machine with no GPU, while still following
the structured "use only this Context" instructions this lab's prompt
gives it. The model is loaded once per process (`src/local_llm.py`)
and reused for every question — it is never reloaded per request, and
never downloaded at request time.

> **Decoder-only vs. encoder-decoder, and why it matters:** Qwen2.5 is
> a decoder-only chat model, so it must be loaded with
> `AutoModelForCausalLM` (not `AutoModelForSeq2SeqLM`), its prompt must
> go through the tokenizer's chat template
> (`tokenizer.apply_chat_template`) since it's instruction-tuned for
> chat, and `model.generate()` returns the **prompt tokens plus the new
> tokens concatenated together** — so `src/local_llm.py` slices off the
> prompt (`output_ids[0][input_length:]`) before decoding the answer.
> Skipping that slice would return the whole prompt echoed back as the
> "answer."

---

## 11. Configuration

Every tunable value lives in `config/rag_config.yaml` — nothing in
`src/` hardcodes a model name, chunk size, `top_k`, or threshold.

```yaml
llm:
  provider: local_huggingface
  model: Qwen/Qwen2.5-0.5B-Instruct
  local_path: models/Qwen2.5-0.5B-Instruct
  max_new_tokens: 80
  temperature: 0.0

embedding:
  provider: local_sentence_transformers
  model: BAAI/bge-small-en-v1.5
  local_path: models/bge-small-en-v1.5

chunking:
  chunk_size: 400
  chunk_overlap: 50

retrieval:
  top_k: 1
  max_distance: 0.75

vector_store:
  provider: chromadb
  persist_directory: data/vector_store
  collection_name: nimbus_support

prompt:
  active_version: v1

mlflow:
  experiment_name: rag-quality-incident
  tracking_uri: sqlite:///mlflow.db
```

`temperature: 0.0` is reported/logged as part of the run configuration
(e.g. to MLflow), but generation itself uses deterministic decoding
(`do_sample=False` in `src/local_llm.py`) rather than actually sampling
at that temperature — this keeps answers reproducible and avoids a
Transformers warning some versions raise when a sampling-only
parameter is combined with `do_sample=False`.

---

## 12. ChromaDB

ChromaDB is this lab's vector database. It runs as an embedded,
file-based database — no server to install, no cloud account. It
persists to disk at `data/vector_store/`, so once you build it with
`python scripts/setup.py`, it survives between runs and process
restarts.

```
python scripts/setup.py
```

Expected output:
```
============================================================
rag-quality-incident : Setup
============================================================

Step 1: Checking Python dependencies...
[OK] Required packages are importable.

Step 2: Loading configuration...
[OK] Loaded config from .../config/rag_config.yaml

Step 3: Checking local models...
[OK] Local embedding model and local LLM are present. No API key required.

Step 4: Checking source documents...
[OK] Found 4 documents in data/documents/

Step 5: Chunking documents...
[OK] Created N chunks (chunk_size=..., chunk_overlap=...)

Step 6: Building/verifying the ChromaDB vector store...
[OK] Vector store ready at .../data/vector_store
[OK] Vector store contains N unique chunks

============================================================
Setup complete. No API key was required. You can now run:
    python scripts/run_baseline.py
============================================================
```

Re-running `setup.py` will **not** re-embed documents unnecessarily if
a matching vector store already exists, and — because chunk IDs are
deterministic (`returns.txt-0`, `returns.txt-1`, ...) and indexing
either skips entirely or fully recreates the collection before writing
— running it any number of times never creates duplicate chunks. To
force a full rebuild (e.g. after changing `chunk_size`/`chunk_overlap`):

```
python scripts/setup.py --force-rebuild
```

The retrieval implementation (`src/vector_store.py::retrieve`) returns,
for every retrieved chunk: `document` text, `source` filename,
`category`, and `distance` — the raw Chroma distance for that match,
used by the relevance check described next.

---

## 13. top_k = 1, Explained

`retrieval.top_k` controls how many chunks ChromaDB returns per
question. This lab intentionally uses **`top_k: 1`** — exactly one
chunk is retrieved per question — to demonstrate a specific, important
idea:

> **Can one correctly retrieved chunk provide enough evidence to
> answer a question?**

When it works, this is efficient: one relevant chunk, one grounded
answer, minimal prompt size. But `top_k: 1` on its own has a sharp
edge, covered in the next section.

The Web UI always shows:
- **Retrieved Chunks: 1**
- **top_k Used: 1**

when one chunk is retrieved — you can verify this yourself on the
**RAG Test** tab's **Retrieval Evidence** panel.

---

## 14. Relevance Threshold, Explained

**This is the single most important behavior in this lab, so read this
section carefully.**

`top_k=1` guarantees ChromaDB returns its single nearest chunk — but
**ChromaDB always returns its nearest vector, even when nothing in the
document set is actually relevant to the question.** Retrieving a
chunk is not the same as that chunk being relevant.

For example, asking *"What is AWS?"* against this lab's documents
(which only cover products, shipping, returns, and warranty — nothing
about cloud computing) might still retrieve `returns.txt`, simply
because it's the closest available vector out of four unrelated
documents. If the pipeline blindly sent that chunk to the LLM as
"context," the model could end up inventing an answer about AWS from
its own general knowledge, or worse, mixing the two together — even
though the returns policy has nothing to do with AWS.

**The fix:** `config/rag_config.yaml` -> `retrieval.max_distance`
defines a configurable relevance threshold, checked against the
Chroma **distance** ChromaDB already returns for the retrieved chunk
(lower distance = more similar):

```yaml
retrieval:
  top_k: 1
  max_distance: 0.75
```

Behavior (implemented in `src/rag_pipeline.py::is_relevant` /
`answer_question`):

- `distance <= max_distance` → the chunk is **relevant**. It is sent
  to the LLM as context, and the LLM generates a grounded answer.
- `distance > max_distance` → the chunk is **NOT relevant**. The LLM
  is **never called**. The pipeline returns exactly:

  ```
  The information is not available in the provided documents.
  ```

This check only ever looks at the numeric distance ChromaDB returned
— it never inspects the question text (there is no
`if "AWS" in question` anywhere in this codebase) and never hardcodes
an expected answer. It is fully generic and works the same way for
any question.

**Why `0.75`:** this value was chosen by inspecting the distances this
project's own documents and test questions actually produce
(`data/evaluation/test_questions.json`, which includes both
document-related questions and out-of-domain questions like *"What is
AWS?"* and *"Who is the president of the United States?"*). On-topic
questions retrieve their correct matching document at a distance well
under `0.75`; the out-of-domain questions retrieve the nearest
unrelated document at a distance well over `0.75`. **This threshold is
not universal** — if you change the embedding model, the document set,
or the chunking configuration, re-check the distances (via the
**Retrieval Evidence** panel, Section 22/23 below) and adjust
`max_distance` accordingly. It's a single config value, not something
hardcoded in Python.

The Retrieval Evidence panel and the RAG Test answer panel both always
show the retrieved chunk's **Distance** and whether it was judged
**Relevant**, even when the answer is rejected — so you can diagnose
*why* a query was accepted or rejected, without guessing.

---

## 15. Starting the Web UI

In the project root, with `venv` activated:

```
uvicorn webapp.main:app --host 0.0.0.0 --port 8000
```

Expected output:
```
INFO:     Started server process [...]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

Leave this terminal running. See Section 20 for how to open it in your
browser.

---

## 16. Running Baseline Evaluation

From the **Evaluation** tab in the Web UI (or the Dashboard's **Run
Baseline** button), or from the CLI:

```
python scripts/run_baseline.py
```

This:
1. Loads configuration.
2. Verifies local models are present.
3. Verifies ChromaDB is built.
4. Loads the test question set (`data/evaluation/test_questions.json`
   — both document questions and out-of-domain questions).
5. Retrieves one chunk per question (`top_k=1`).
6. Applies the relevance threshold (Section 14).
7. Generates an answer with the local LLM only when the chunk is
   relevant; otherwise returns the fixed "not available" fallback
   without calling the LLM.
8. Computes Faithfulness / Answer Relevance / Context Relevance with
   the custom local evaluation harness (`src/evaluate.py` — not RAGAS,
   not DeepEval) plus relevance/rejection counts.
9. Saves results to `results/baseline_results.json` (the exact
   location the Web UI reads from).
10. Logs the run to MLflow as `baseline`.

Because everything runs on your CPU, this may take a minute or two.

---

## 17. Running Final Evaluation

```
python scripts/run_final.py
```

Uses the **same RAG pipeline** as the Web UI and baseline run — same
configured LLM, same `BAAI/bge-small-en-v1.5` embedding model, same
`top_k=1`, same prompt, same relevance threshold, same answer cleanup.
There is no second, separate implementation. It saves
`results/final_results.json`, logs a `final` run to MLflow, and (if
`results/baseline_results.json` exists) prints a before/after
comparison.

---

## 18. Starting MLflow

In a **second** terminal (`venv` activated, project root):

```
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 0.0.0.0 --port 5000
```

(`mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000` also works for local viewing only, without the artifact-serving server; the exact command may need adjusting slightly depending on your installed MLflow version, but it must point at the same SQLite file described next.)

Expected output:
```
Listening at: http://0.0.0.0:5000
```

Keep both terminals (FastAPI and MLflow) running while you work
through the lab.

---

## 19. MLflow Database Configuration

MLflow runs entirely locally, backed by a **SQLite** database file at
`mlflow.db` in the project root:

```yaml
mlflow:
  experiment_name: rag-quality-incident
  tracking_uri: sqlite:///mlflow.db
```

This avoids the older filesystem-based tracking backend, which recent
MLflow versions report as being in maintenance mode. This is the
**exact same `tracking_uri`** the web app and
`scripts/run_baseline.py` / `scripts/run_final.py` all use (they all
read it from this one config value via `tracking/experiment.py`), so
there is never more than one MLflow backend in play, and any run
logged by any of them shows up immediately in the MLflow UI. Do
**not** point the Web UI and the evaluation scripts at two different
`mlruns`/database locations — if you ever see a run "go missing,"
check that both are still using the tracking URI from
`config/rag_config.yaml`.

---

## 20. Accessing the Web UI

Open in your browser:

```
http://localhost:8000
```

(or `http://<SERVER-IP>:8000` if you're on a remote VM).

You'll see five tabs: **Dashboard**, **RAG Test**, **Evaluation**,
**Results**, **MLflow**. The Dashboard shows the lab name, current
`top_k`, the relevance threshold (`max_distance`), both model names,
and clearly labels both as `Local Hugging Face model` with
`API key required: NO`. There is no token field anywhere in this UI,
because none is needed.

---

## 21. Accessing MLflow

With the MLflow server running (Section 18), open:

```
http://localhost:5000
```

Open the `rag-quality-incident` experiment. You should see two runs,
`baseline` and `final`, each with parameters (`llm_model`,
`embedding_model`, `top_k`, `max_distance`, `prompt_version`,
`max_new_tokens`, `temperature`, `chunk_size`, `chunk_overlap`, etc.)
and metrics (`faithfulness`, `answer_relevance`, `context_relevance`,
`overall_score`, `num_questions`, `successful_answers`,
`rejected_out_of_domain`, `retrieval_relevance_rate`,
`avg_retrieval_latency_ms`, `avg_generation_latency_ms`,
`avg_total_latency_ms`), plus an artifact (the full per-question
report as JSON). The Web UI's **MLflow** tab gives a quick summary and
a link to this full UI.

---

## 22. Testing Document-Related Questions

Go to the **RAG Test** tab. Try:

```
What is the return window and what condition must the item be in?
```

Click **Ask Assistant**. Expect:
- **Retrieved Chunks:** 1
- **top_k Used:** 1
- **Source:** `returns.txt`
- **Distance:** well under `0.75`
- **Relevant:** Yes
- **Answer:** a complete sentence mentioning **30 days**, **unused**,
  **original packaging**, and **accessories or tags** — not just a
  bare word like "unused."

Use **Preview Retrieval** underneath (in the **Retrieval Evidence**
panel) to see just the retrieval step — chunk ID, source, category,
distance, and relevance — with **no LLM call at all**, which is fast
and ideal for investigation.

Also try:
```
How long does standard shipping take?
```
Expect the shipping document to be retrieved, judged relevant, and a
correctly grounded answer generated.

---

## 23. Testing Unrelated (Out-of-Domain) Questions

Try:

```
What is AWS?
```

Expect:
- **Retrieved Chunks:** 1
- **top_k Used:** 1
- **Source:** may be any document (whichever is nearest — this is not
  hardcoded)
- **Distance:** well over `0.75`
- **Relevant:** No
- **Answer:**
  ```
  The information is not available in the provided documents.
  ```

The Retrieval Evidence panel still shows what was retrieved, so you
can see exactly why the query was rejected. **This is correct
behavior** — the assistant must never fall back on the underlying
model's general knowledge (e.g. never answer "aws.com" or "Amazon Web
Services is..."). Also try:

```
Who is the president of the United States?
```

Same expected outcome: rejected as out-of-domain, no outside
knowledge used.

---

## 24. Expected Results

| Question type | Retrieved | Distance | Relevant | Answer |
|---|---|---|---|---|
| Document-related (e.g. return window) | 1 chunk, correct source | Low (< 0.75) | Yes | Complete, grounded answer with exact facts preserved |
| Out-of-domain (e.g. "What is AWS?") | 1 chunk, nearest available | High (> 0.75) | No | `The information is not available in the provided documents.` |

Run the full validation checklist:

- [ ] `What is the return window and what condition must the item be in?`
      → relevant, grounded, complete answer (not just "unused").
- [ ] `How long does standard shipping take?` → relevant, correct
      shipping document, correct answer.
- [ ] `What is AWS?` → retrieved chunk fails the relevance threshold,
      LLM is **not** called, fixed fallback returned.
- [ ] `python scripts/run_baseline.py` completes, produces
      `results/baseline_results.json`, and logs a `baseline` MLflow
      run.
- [ ] `python scripts/run_final.py` completes, produces
      `results/final_results.json`, and logs a `final` MLflow run.
- [ ] Web UI: `/api/status` works, **Ask Assistant** works,
      **Retrieval Evidence** works, **Results** comparison works,
      **MLflow** summary works.
- [ ] MLflow UI shows both runs with parameters and metrics visible.

---

## 25. Completing the Incident Report

Open `incident/incident.md` for the scenario, then fill in every
section of `incident/incident_report.md` in your editor using real
evidence: Incident, Observed Symptoms, Business Impact, Baseline
Evaluation, Investigation (Prompt / Embedding / Chunking / Vector
Store / Retrieval / LLM), Evidence, Root Cause, Fix, Final Evaluation,
Before vs After Comparison, Conclusion.

Use real numbers from `results/baseline_results.json` and
`results/final_results.json` — do not estimate or invent values. The
UI does not fill in or auto-answer any part of this report.

---

## 26. Troubleshooting

### "Local model not found."

```
Local model not found.
Expected files under: .../models/Qwen2.5-0.5B-Instruct
Run: python scripts/download_models.py
```
Fix: run `python scripts/download_models.py`. This is the only step
needing internet access.

### Model download fails

Check your internet connection and try again. No `HF_TOKEN` or login
is ever required for these public models — if you see an
authentication-related error, it's almost always a transient network
issue, not a missing credential.

### Vector store empty

```
Vector store is empty.
Run the setup/indexing command before running the RAG pipeline.
    python scripts/setup.py
```
Fix: `python scripts/setup.py`.

### Running setup.py multiple times creates duplicate chunks

It shouldn't. `python scripts/setup.py` prints
`[OK] Vector store contains N unique chunks` every time it runs, and
that number should stay the same across repeated runs. Deterministic
chunk IDs (`returns.txt-0`, `returns.txt-1`, ...) plus recreate-or-skip
indexing with `collection.upsert()` guarantee this — see
`src/vector_store.py`.

### Port 8000 already in use

macOS/Linux:
```
lsof -i :8000
kill <PID>
```
Windows:
```
netstat -ano | findstr :8000
taskkill /PID <PID> /F
```
Or start on a different port:
```
uvicorn webapp.main:app --host 0.0.0.0 --port 8080
```

### Port 5000 already in use

Same approach, then:
```
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 0.0.0.0 --port 5001
```

### Generation is slow

`Qwen/Qwen2.5-0.5B-Instruct` was chosen to run on low-memory,
CPU-only hardware, but pure-CPU generation is still slower than a GPU
or a hosted API. This is expected; `llm.max_new_tokens` in
`config/rag_config.yaml` controls how much text is generated per
answer (lower = faster).

### UI loads but API calls fail

Check the terminal running `uvicorn` — the full error and traceback
print there. Common causes: local models not downloaded, vector store
empty, or a malformed `config/rag_config.yaml` after an edit.

### Evaluation fails

Check, in order:
1. `python scripts/download_models.py` has been run.
2. `python scripts/setup.py` has been run.
3. `data/vector_store/` exists and is non-empty.
4. `pip install -r requirements.txt` completed without errors.

### An out-of-domain question gets a real-sounding answer instead of the "not available" message

This means the retrieved chunk's distance is falling under
`retrieval.max_distance` even though it isn't actually relevant. Use
**Preview Retrieval** to see the actual distance, and lower
`max_distance` in `config/rag_config.yaml` until the boundary between
your document-related and out-of-domain test questions is correctly
separated (Section 14). Never fix this by special-casing the question
text — the threshold is the only lever.

### Answer repeats the question, generates multiple "Answer:" sections, or is a bare one-word fragment

Several things work together to prevent this in
`src/local_llm.py`:
1. **Chat-template-correct generation**: the prompt is passed through
   Qwen2.5's own chat template, and the answer is decoded only from
   the tokens generated *after* the prompt
   (`output_ids[0][input_length:]`) — never the whole sequence.
2. **Deterministic decoding**: `do_sample=False`, matching
   `temperature: 0.0` in configuration — no randomness between runs.
3. **A direct-instruction prompt** (`prompts/rag_prompt_v1.yaml`) that
   explicitly tells the model to give exactly one concise answer,
   never write "Answer:" or "Customer question:", never repeat the
   question, and stop after the answer — plus a small, generic
   defensive cleanup step in `src/local_llm.py` that strips an
   accidental leaked label if one still appears. This cleanup never
   rewrites factual content (numbers, dates, prices, names).

If you still see this, check that `config/rag_config.yaml` ->
`llm.model` really is `Qwen/Qwen2.5-0.5B-Instruct`.

---

## 27. Telemetry Warning Troubleshooting

You may occasionally see console output such as:
```
Failed to send telemetry event ClientStartEvent: capture() takes 1 positional argument but 3 were given
```
This comes from a version mismatch between the pinned
`chromadb==0.5.5` and the `posthog` analytics package it calls into
for its (already-disabled) anonymized telemetry — it is a caught,
logged exception inside ChromaDB's telemetry client, **not** a RAG or
retrieval failure. This project pins a compatible `posthog<3` in
`requirements.txt` specifically to avoid this warning, and Chroma
telemetry is also explicitly disabled in code
(`chromadb.config.Settings(anonymized_telemetry=False)` in
`src/vector_store.py::get_chroma_client`). If you still see it,
double-check `pip show posthog` reports a version below 3, and re-run
`pip install -r requirements.txt`.

**How to tell a real failure from a harmless warning:** a real RAG or
retrieval failure surfaces as a non-2xx HTTP status from the web API
(`/api/rag/query`, `/api/retrieval`, `/api/evaluation/*` return 409 for
"not set up yet" or 500 with a real error message and traceback in the
`uvicorn` terminal) or as an exception with a traceback when running a
`scripts/*.py` command directly. A telemetry line printed to the
console with no accompanying HTTP error and no interruption to the
request/response is not a failure — the request still returns 200
with a real answer.

---

## 28. Low-Memory Troubleshooting

`Qwen/Qwen2.5-0.5B-Instruct` was chosen because it comfortably fits on
a low-memory machine with no GPU. Do **not** switch
`config/rag_config.yaml` to a much larger local model (e.g. a
multi-billion-parameter model) on a memory-constrained machine — that
will likely exhaust available RAM. If you still hit memory errors on
the configured model:

- Close other memory-heavy applications.
- Lower `llm.max_new_tokens` in `config/rag_config.yaml` to reduce
  peak memory during generation.
- Confirm you're not accidentally loading the model more than once —
  `src/local_llm.py` caches it as a singleton per process, so a
  memory spike that grows with every question (rather than staying
  flat after the first one) suggests something outside this project is
  interfering.

---

## 29. Stopping / Restarting Services

Stop either service with `Ctrl+C` in its terminal.

To restart the Web UI after a code or config change:
```
uvicorn webapp.main:app --host 0.0.0.0 --port 8000
```
(Config values in `config/rag_config.yaml` are read live on each
request — no restart needed just to pick up a config edit, though a
restart is harmless and always picks up code changes.)

To restart MLflow:
```
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 0.0.0.0 --port 5000
```

Restarting either service does not lose any data — the vector store,
`mlflow.db`, and `results/*.json` are all persisted to disk.

---

## 30. CLI Reference

```
# One-time (needs internet): download the local LLM + embedding model
python scripts/download_models.py

# Verify deps/models, build the ChromaDB vector store
python scripts/setup.py
python scripts/setup.py --force-rebuild    # force a full re-index

# Verify the whole stack works with zero network access
python scripts/test_offline.py

# Baseline evaluation
python scripts/run_baseline.py

# Final evaluation (after any config/prompt fix)
python scripts/run_final.py

# Start the web application
uvicorn webapp.main:app --host 0.0.0.0 --port 8000

# Start MLflow (same SQLite backend as the app -- config/rag_config.yaml -> mlflow.tracking_uri)
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 0.0.0.0 --port 5000
```

The web routes and the CLI scripts call the same underlying functions
in `src/` and `tracking/`, so results are identical either way — you
can freely mix and match, e.g. run baseline from the UI and final from
the CLI, or vice versa.

---

## 31. API Reference

All endpoints are served by the FastAPI app at `http://localhost:8000`.

| Method | Path                        | Description                                   |
|--------|------------------------------|------------------------------------------------|
| GET    | `/`                          | Web UI                                         |
| GET    | `/api/health`                | Health check (config, local models, vector store) |
| GET    | `/api/status`                | Current lab/application status for the Dashboard |
| GET    | `/api/config`                | Read-only configuration summary                |
| POST   | `/api/rag/query`             | Send a question to the local RAG pipeline (retrieval + relevance check + generation) |
| GET    | `/api/retrieval`             | Retrieval-only preview for a question (no LLM call) |
| POST   | `/api/evaluation/baseline`   | Run baseline evaluation, save results, log to MLflow |
| POST   | `/api/evaluation/final`      | Run final evaluation, save results, log to MLflow |
| GET    | `/api/results/baseline`      | Return `results/baseline_results.json`         |
| GET    | `/api/results/final`         | Return `results/final_results.json`            |
| GET    | `/api/results/comparison`    | Return computed before/after metrics           |
| GET    | `/api/mlflow`                | MLflow experiment summary                      |

**Example — health check:**
```
curl http://localhost:8000/api/health
```
```json
{
  "status": "ok",
  "config_loaded": true,
  "local_llm_ready": true,
  "local_embedding_model_ready": true,
  "vector_store_ready": true,
  "hf_api_required": false
}
```

**Example — ask a relevant question:**
```
curl -X POST http://localhost:8000/api/rag/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the return window and what condition must the item be in?"}'
```
```json
{
  "question": "What is the return window and what condition must the item be in?",
  "answer": "Most items can be returned within 30 days of delivery for a full refund. The item must be unused, in its original packaging, and include all accessories or tags.",
  "retrieved_contexts": ["..."],
  "retrieved_sources": ["returns.txt"],
  "retrieved_distances": [0.47],
  "relevant": true,
  "max_distance": 0.75,
  "best_distance": 0.47,
  "prompt_version": "v1",
  "top_k_used": 1,
  "retrieval_latency_ms": 12.4,
  "generation_latency_ms": 480.7,
  "total_latency_ms": 493.1
}
```

**Example — ask an out-of-domain question:**
```
curl -X POST http://localhost:8000/api/rag/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is AWS?"}'
```
```json
{
  "question": "What is AWS?",
  "answer": "The information is not available in the provided documents.",
  "retrieved_sources": ["returns.txt"],
  "retrieved_distances": [1.02],
  "relevant": false,
  "max_distance": 0.75,
  "best_distance": 1.02,
  "top_k_used": 1
}
```

**Example — retrieval preview:**
```
curl "http://localhost:8000/api/retrieval?question=How%20long%20is%20the%20standard%20warranty%3F"
```

**Example — run baseline evaluation:**
```
curl -X POST http://localhost:8000/api/evaluation/baseline
```

No endpoint in this project reads, stores, or returns an API key or
token — there isn't one to expose.

---

## 32. Offline Execution

After Section 9's one-time download, the entire lab can run with zero
network access. Enforce that explicitly:

Linux/macOS:
```
export HF_HUB_OFFLINE=1
```

Windows PowerShell:
```
$env:HF_HUB_OFFLINE="1"
```

Then run the offline test:
```
python scripts/test_offline.py
```

Expected output:
```
HF_HUB_OFFLINE=1

Embedding model: PASS
LLM model: PASS
ChromaDB: PASS
Local generation: PASS

OFFLINE MODEL TEST: PASS
```

(`ChromaDB` will print `SKIPPED` instead of `PASS` if you haven't run
`python scripts/setup.py` yet in this environment — that's expected
and not a failure of offline mode itself.)

With `HF_HUB_OFFLINE=1` set, you can then run the rest of the lab
exactly as in Sections 12–21 — `python scripts/setup.py`,
`python scripts/run_baseline.py`, `python scripts/run_final.py`, and
`uvicorn webapp.main:app --host 0.0.0.0 --port 8000` — with your
network connection fully disabled, and everything still works.
