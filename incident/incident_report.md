# Incident Report

> Candidate deliverable. Fill in every section below during the lab.
> Use real numbers from `results/baseline_results.json` and
> `results/final_results.json` — do not estimate or invent values.

## Incident
(Incident ID, one-paragraph summary of what happened.)


## Observed Symptoms
(What you directly observed: which metrics changed, what kinds of
answers the assistant produced, etc.)


## Business Impact
(Who/what is affected and how severe the impact is.)


## Baseline Evaluation
(Report the baseline Faithfulness / Answer Relevance / Context
Relevance scores from `results/baseline_results.json`.)


## Investigation

### Prompt
(Did you check `prompts/registry.yaml` and the active prompt template?
What did you find?)

### Embedding
(Did you check the embedding model / local_path in
`config/rag_config.yaml`? What did you find?)

### Chunking
(Did you check `chunk_size` and `chunk_overlap`? What did you find?)

### Vector Store
(Did you check the ChromaDB collection / persisted data at
`data/vector_store/`? What did you find?)

### Retrieval
(Did you check `retrieval.top_k`? What did you find, and how did you
confirm it using the Retrieval Evidence panel?)

### LLM
(Did you check the local LLM configuration — model, local_path,
max_new_tokens, temperature? What did you find?)


## Evidence
(List the specific evidence that led you to the root cause — config
values, retrieved context examples, evaluation numbers, etc.)


## Root Cause
(State the root cause in one or two sentences.)


## Fix
(Exactly what you changed, and where.)


## Final Evaluation
(Report the final Faithfulness / Answer Relevance / Context Relevance
scores from `results/final_results.json`.)


## Before vs After Comparison

| Metric             | Baseline | Final | Change |
|---------------------|----------|-------|--------|
| Faithfulness         |          |       |        |
| Answer Relevance     |          |       |        |
| Context Relevance    |          |       |        |


## Conclusion
(Was the incident resolved? How confident are you, and why?

Sign-off — Name: ______________________  Date: ______________________)
