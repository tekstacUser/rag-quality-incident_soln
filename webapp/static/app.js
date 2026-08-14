/*
 * webapp/static/app.js
 * =====================
 * Plain JS front end for the RAG Quality Incident Lab console.
 * Calls the FastAPI backend under /api/*. No build step required.
 */

const METRIC_LABELS = {
  faithfulness: "Faithfulness",
  answer_relevance: "Answer Relevance",
  context_relevance: "Context Relevance",
};

// ---------------------------------------------------------------------
// Tab navigation
// ---------------------------------------------------------------------
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("view-" + btn.dataset.view).classList.add("active");

    if (btn.dataset.view === "evaluation") loadEvaluationScreen();
    if (btn.dataset.view === "results") loadResultsScreen();
    if (btn.dataset.view === "mlflow") loadMlflowScreen();
  });
});

// ---------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------
async function apiGet(path) {
  const res = await fetch(path);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
  return data;
}

async function apiPost(path, body) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
  return data;
}

function setMsg(el, text, kind) {
  if (!text) { el.innerHTML = ""; return; }
  el.innerHTML = `<div class="status-msg ${kind}">${escapeHtml(text)}</div>`;
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

function pct(v) {
  return Math.max(0, Math.min(100, Math.round(v * 100)));
}

function fmtMs(ms) {
  if (ms === undefined || ms === null) return "—";
  return ms < 1000 ? `${ms.toFixed(0)} ms` : `${(ms / 1000).toFixed(2)} s`;
}

function metricBarsHtml(metrics) {
  return Object.entries(METRIC_LABELS)
    .map(([key, label]) => {
      const v = metrics[key];
      return `
        <div class="metric-box" style="margin-bottom:10px;">
          <div class="label">${label}</div>
          <div class="value">${v.toFixed(4)}</div>
          <div class="bar-track"><div class="bar-fill" style="width:${pct(v)}%"></div></div>
        </div>`;
    })
    .join("");
}

function setButtonLoading(btn, loadingText) {
  btn.dataset.originalText = btn.dataset.originalText || btn.textContent;
  btn.disabled = true;
  btn.innerHTML = `<span class="spin"></span>${loadingText}`;
}

function resetButton(btn) {
  btn.disabled = false;
  btn.textContent = btn.dataset.originalText || btn.textContent;
}

// ---------------------------------------------------------------------
// Dashboard
// ---------------------------------------------------------------------
async function loadDashboard() {
  const msgEl = document.getElementById("dash-status-msg");
  try {
    const status = await apiGet("/api/status");

    const incidentBadge = document.getElementById("incident-badge");
    if (status.incident_status === "ACTIVE") {
      incidentBadge.innerHTML = `<span class="badge badge-red">INCIDENT ACTIVE</span>`;
    } else {
      incidentBadge.innerHTML = `<span class="badge badge-amber">UNDER REVIEW</span>`;
    }

    document.getElementById("dash-incident").innerHTML = status.incident_status === "ACTIVE"
      ? `<span class="badge badge-red">ACTIVE</span>`
      : `<span class="badge badge-amber">REVIEW</span>`;

    document.getElementById("dash-baseline-status").innerHTML = status.baseline_available
      ? `<span class="badge badge-green">DONE</span>`
      : `<span class="badge badge-gray">PENDING</span>`;

    document.getElementById("dash-final-status").innerHTML = status.final_available
      ? `<span class="badge badge-green">DONE</span>`
      : `<span class="badge badge-gray">PENDING</span>`;

    document.getElementById("dash-prompt").textContent = status.prompt_version;
    document.getElementById("dash-topk").textContent = status.top_k;
    document.getElementById("dash-max-distance").textContent = status.max_distance;
    document.getElementById("dash-vs").innerHTML = status.vector_store_ready
      ? `<span class="badge badge-green">READY</span>`
      : `<span class="badge badge-amber">EMPTY</span>`;

    document.getElementById("dash-llm-model").textContent = status.llm_model;
    document.getElementById("dash-llm-source").textContent = status.llm_source;
    document.getElementById("dash-embedding-model").textContent = status.embedding_model;
    document.getElementById("dash-embedding-source").textContent = status.embedding_source;

    document.getElementById("dash-llm-ready").innerHTML = status.local_llm_ready
      ? `<span class="badge badge-green">READY</span>`
      : `<span class="badge badge-amber">NOT DOWNLOADED</span>`;
    document.getElementById("dash-embed-ready").innerHTML = status.local_embedding_model_ready
      ? `<span class="badge badge-green">READY</span>`
      : `<span class="badge badge-amber">NOT DOWNLOADED</span>`;

    const metricsEl = document.getElementById("dash-metrics");
    if (status.baseline_metrics) {
      metricsEl.innerHTML = metricBarsHtml(status.baseline_metrics);
    } else {
      metricsEl.innerHTML = `<p class="muted">No baseline run yet. Click "Run Baseline" to evaluate the current configuration.</p>`;
    }

    if (!status.local_llm_ready || !status.local_embedding_model_ready) {
      setMsg(msgEl, "Local models are not downloaded yet. Run: python scripts/download_models.py", "error");
    } else {
      setMsg(msgEl, "", "info");
    }
  } catch (err) {
    setMsg(msgEl, err.message, "error");
  }
}

document.getElementById("btn-refresh-status").addEventListener("click", loadDashboard);

document.getElementById("btn-run-baseline").addEventListener("click", async () => {
  const btn = document.getElementById("btn-run-baseline");
  const msgEl = document.getElementById("dash-status-msg");
  setButtonLoading(btn, "Running baseline…");
  setMsg(msgEl, "Running the local RAG pipeline + evaluation across the test question set. This runs entirely on your CPU and may take a minute…", "info");
  try {
    await apiPost("/api/evaluation/baseline");
    setMsg(msgEl, "Baseline evaluation complete.", "success");
    await loadDashboard();
  } catch (err) {
    setMsg(msgEl, err.message, "error");
  } finally {
    resetButton(btn);
  }
});

// ---------------------------------------------------------------------
// RAG Test screen
// ---------------------------------------------------------------------
document.getElementById("btn-ask").addEventListener("click", async () => {
  const btn = document.getElementById("btn-ask");
  const msgEl = document.getElementById("rag-msg");
  const question = document.getElementById("rag-question").value.trim();
  if (!question) { setMsg(msgEl, "Enter a question first.", "error"); return; }

  setButtonLoading(btn, "Asking…");
  setMsg(msgEl, "", "info");
  document.getElementById("rag-answer-wrap").style.display = "none";

  try {
    const result = await apiPost("/api/rag/query", { question });
    document.getElementById("rag-answer").textContent = result.answer;

    const sourcesHtml = result.retrieved_sources.length
      ? result.retrieved_sources.map((s) => `<span class="source-chip">${escapeHtml(s)}</span>`).join(" ")
      : `<span class="muted">No sources retrieved.</span>`;
    document.getElementById("rag-sources").innerHTML = sourcesHtml;

    document.getElementById("rag-chunk-count").textContent = result.retrieved_contexts.length;
    document.getElementById("rag-prompt-version").textContent = result.prompt_version;
    document.getElementById("rag-topk-used").textContent = result.top_k_used;

    document.getElementById("rag-distance").textContent = result.best_distance ?? "—";
    document.getElementById("rag-relevant").textContent = result.relevant ? "Yes" : "No";
    document.getElementById("rag-max-distance").textContent = result.max_distance ?? "—";

    document.getElementById("rag-retrieval-latency").textContent = fmtMs(result.retrieval_latency_ms);
    document.getElementById("rag-generation-latency").textContent = fmtMs(result.generation_latency_ms);
    document.getElementById("rag-total-latency").textContent = fmtMs(result.total_latency_ms);

    document.getElementById("rag-answer-wrap").style.display = "block";
  } catch (err) {
    setMsg(msgEl, err.message, "error");
  } finally {
    resetButton(btn);
  }
});

document.getElementById("btn-retrieve").addEventListener("click", async () => {
  const btn = document.getElementById("btn-retrieve");
  const msgEl = document.getElementById("retrieval-msg");
  const question = document.getElementById("retrieval-question").value.trim();
  const resultEl = document.getElementById("retrieval-result");
  if (!question) { setMsg(msgEl, "Enter a question first.", "error"); return; }

  setButtonLoading(btn, "Retrieving…");
  setMsg(msgEl, "", "info");
  resultEl.innerHTML = "";

  try {
    const result = await apiGet(`/api/retrieval?question=${encodeURIComponent(question)}`);
    const summary = `
      <div class="grid-3" style="margin-top:10px;">
        <div class="metric-box"><div class="label">Retrieved Chunks</div><div class="value">${result.retrieved_chunk_count}</div></div>
        <div class="metric-box"><div class="label">top_k Used</div><div class="value">${result.top_k_used}</div></div>
        <div class="metric-box"><div class="label">Sources</div><div class="value" style="font-size:14px;">${[...new Set(result.chunks.map(c => c.source))].join(", ") || "—"}</div></div>
      </div>
      <div class="grid-2" style="margin-top:10px;">
        <div class="metric-box"><div class="label">Overall Relevant</div><div class="value">${result.overall_relevant ? "Yes" : "No"}</div></div>
        <div class="metric-box"><div class="label">Max Distance</div><div class="value">${result.max_distance}</div></div>
      </div>`;
    const chunksHtml = result.chunks
      .map((c, i) => `
        <h3 style="margin-top:14px;">Chunk ${i + 1} — <span class="source-chip">${escapeHtml(c.id)}</span></h3>
        <table style="margin-bottom:6px;">
          <tr><th>Source</th><th>Category</th><th>Distance</th><th>Relevant</th></tr>
          <tr><td>${escapeHtml(c.source)}</td><td>${escapeHtml(c.category)}</td><td>${c.distance}</td><td>${c.relevant ? "Yes" : "No"}</td></tr>
        </table>
        <div class="chunk-block">${escapeHtml(c.text)}</div>
      `)
      .join("");
    resultEl.innerHTML = summary + chunksHtml;
  } catch (err) {
    setMsg(msgEl, err.message, "error");
  } finally {
    resetButton(btn);
  }
});

// ---------------------------------------------------------------------
// Evaluation screen
// ---------------------------------------------------------------------
async function loadEvaluationScreen() {
  try {
    const baseline = await apiGet("/api/results/baseline").catch(() => null);
    document.getElementById("eval-baseline-metrics").innerHTML = baseline
      ? metricBarsHtml(baseline.aggregate_metrics) + `<p class="muted">${baseline.num_questions} questions evaluated.${relevanceSummaryText(baseline)}</p>`
      : `<p class="muted">Not run yet.</p>`;
  } catch (err) { /* ignore */ }

  try {
    const final = await apiGet("/api/results/final").catch(() => null);
    document.getElementById("eval-final-metrics").innerHTML = final
      ? metricBarsHtml(final.aggregate_metrics) + `<p class="muted">${final.num_questions} questions evaluated.${relevanceSummaryText(final)}</p>`
      : `<p class="muted">Not run yet.</p>`;
  } catch (err) { /* ignore */ }
}

function relevanceSummaryText(report) {
  const rel = report.relevance_metrics;
  if (!rel) return "";
  return ` ${rel.successful_answers} grounded / ${rel.rejected_out_of_domain} rejected as out-of-domain.`;
}

document.getElementById("btn-eval-baseline").addEventListener("click", async () => {
  const btn = document.getElementById("btn-eval-baseline");
  const msgEl = document.getElementById("eval-baseline-msg");
  setButtonLoading(btn, "Running…");
  setMsg(msgEl, "Running baseline evaluation (local CPU inference — this may take a minute)…", "info");
  try {
    const report = await apiPost("/api/evaluation/baseline");
    setMsg(msgEl, `Baseline evaluation complete in ${report.execution_time_seconds}s. Logged to MLflow (run_id=${report.mlflow_run_id}).`, "success");
    await loadEvaluationScreen();
  } catch (err) {
    setMsg(msgEl, err.message, "error");
  } finally {
    resetButton(btn);
  }
});

document.getElementById("btn-eval-final").addEventListener("click", async () => {
  const btn = document.getElementById("btn-eval-final");
  const msgEl = document.getElementById("eval-final-msg");
  setButtonLoading(btn, "Running…");
  setMsg(msgEl, "Running final evaluation (local CPU inference — this may take a minute)…", "info");
  try {
    const report = await apiPost("/api/evaluation/final");
    setMsg(msgEl, `Final evaluation complete in ${report.execution_time_seconds}s. Logged to MLflow (run_id=${report.mlflow_run_id}).`, "success");
    await loadEvaluationScreen();
  } catch (err) {
    setMsg(msgEl, err.message, "error");
  } finally {
    resetButton(btn);
  }
});

// ---------------------------------------------------------------------
// Results screen
// ---------------------------------------------------------------------
async function loadResultsScreen() {
  const el = document.getElementById("results-comparison");
  try {
    const comp = await apiGet("/api/results/comparison");
    if (!comp.baseline_available || !comp.final_available) {
      el.innerHTML = `<p class="muted">Run both baseline and final evaluation to see a comparison.</p>`;
      return;
    }

    const rows = comp.metrics
      .map((m) => {
        const changeColor = m.change > 0 ? "var(--color-green)" : (m.change < 0 ? "var(--color-red)" : "var(--color-gray)");
        return `
          <tr>
            <td>${m.metric}</td>
            <td>${m.baseline.toFixed(4)}</td>
            <td>${m.final.toFixed(4)}</td>
            <td style="color:${changeColor}; font-weight:600;">${m.change > 0 ? "+" : ""}${m.change.toFixed(4)}</td>
          </tr>`;
      })
      .join("");

    const bars = comp.metrics
      .map((m) => `
        <div style="margin-bottom:14px;">
          <div class="label" style="font-size:12px;color:var(--color-text-muted);margin-bottom:4px;">${m.metric}</div>
          <div class="bar-track"><div class="bar-fill" style="width:${pct(m.baseline)}%; background: var(--color-gray);"></div></div>
          <div class="bar-track" style="margin-top:4px;"><div class="bar-fill" style="width:${pct(m.final)}%;"></div></div>
        </div>`)
      .join("");

    const banner = comp.overall_improved
      ? `<div class="status-msg success"><strong>QUALITY IMPROVED</strong> — all three metrics increased from baseline to final.</div>`
      : `<div class="status-msg error">Not all metrics improved. Review the numbers below before concluding the fix worked.</div>`;

    el.innerHTML = `
      ${banner}
      <table style="margin-top:14px;">
        <thead><tr><th>Metric</th><th>Baseline</th><th>Final</th><th>Change</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
      <h3 style="margin-top:18px;">Visual (top bar = baseline, bottom bar = final)</h3>
      ${bars}
    `;
  } catch (err) {
    el.innerHTML = `<div class="status-msg error">${escapeHtml(err.message)}</div>`;
  }
}

// ---------------------------------------------------------------------
// MLflow screen
// ---------------------------------------------------------------------
async function loadMlflowScreen() {
  try {
    const data = await apiGet("/api/mlflow");
    document.getElementById("mlflow-experiment").textContent = data.experiment_name;
    document.getElementById("mlflow-baseline").innerHTML = data.baseline_logged
      ? `<span class="badge badge-green">AVAILABLE</span>` : `<span class="badge badge-gray">NOT AVAILABLE</span>`;
    document.getElementById("mlflow-final").innerHTML = data.final_logged
      ? `<span class="badge badge-green">AVAILABLE</span>` : `<span class="badge badge-gray">NOT AVAILABLE</span>`;
  } catch (err) { /* ignore */ }
}

document.getElementById("btn-mlflow-refresh").addEventListener("click", loadMlflowScreen);

// ---------------------------------------------------------------------
// Initial load
// ---------------------------------------------------------------------
loadDashboard();
