# INCIDENT-001 — RAG Quality Degradation

## Status
Open — assigned to LLMOps Engineer (candidate)

## Summary
Nimbus Retail Group's Customer Support Assistant has experienced a
noticeable drop in answer quality. A configuration change was made to
the RAG pipeline recently, and shortly afterward, evaluation scores and
user-reported answer quality both declined.

## Previously Observed (Healthy) Behavior
Before the change, the assistant reliably answered questions about
products, shipping, returns, and warranty using specific, correct
details pulled from the internal knowledge base. Evaluation scores were
consistently high across all three tracked quality metrics.

## Currently Observed Behavior
- Faithfulness, Answer Relevance, and Context Relevance scores have all
  dropped substantially in the baseline evaluation run.
- The assistant sometimes gives vague, generic, or incomplete answers
  even though the required information clearly exists somewhere in the
  knowledge base (`data/documents/`).
- The issue is consistent and reproducible — it is not random noise.

## Impact
- Customer support quality has degraded.
- Automated evaluation no longer meets the expected quality bar.

## Your Task
You are the LLMOps Engineer on call. Using the tools and evidence
available in this repository:

1. Run the baseline evaluation and review the results.
2. Investigate the RAG pipeline end-to-end: prompt, embedding model,
   chunking, vector store, retrieval configuration, and the local LLM.
3. Identify the root cause with supporting evidence.
4. Apply a fix.
5. Re-run the evaluation and confirm the scores recover.
6. Document your findings in `incident/incident_report.md`.

This incident file intentionally does NOT reveal the root cause — you
are expected to find it yourself through investigation, the same way
you would on the job.
