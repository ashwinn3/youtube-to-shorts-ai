const apiBase = "/api/v1";

const state = {
  selectedRunId: null,
  resultCache: new Map(),
  runs: [],
};

const el = {
  form: document.getElementById("run-form"),
  submitBtn: document.getElementById("submit-btn"),
  formStatus: document.getElementById("form-status"),
  runsList: document.getElementById("runs-list"),
  details: document.getElementById("run-details"),
  resultArea: document.getElementById("result-area"),
  selectedId: document.getElementById("selected-id"),
  healthPill: document.getElementById("health-pill"),
};

const nav = {
  links: Array.from(document.querySelectorAll(".nav-link")),
  sections: Array.from(document.querySelectorAll("[data-nav-section]")),
};

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function setFormStatus(message, tone = "muted") {
  el.formStatus.textContent = message;
  el.formStatus.className = `status-line ${tone}`;
}

function humanizeStatus(status) {
  const raw = String(status || "unknown");
  return raw
    .split("_")
    .filter(Boolean)
    .map((part) => part[0].toUpperCase() + part.slice(1))
    .join(" ");
}

function statusClass(status) {
  const key = String(status || "unknown").toLowerCase();
  const known = ["queued", "running", "completed", "failed", "canceled"];
  return known.includes(key) ? key : "unknown";
}

function formatNumber(value, fallback = "-") {
  const num = Number(value);
  return Number.isFinite(num) ? String(num) : fallback;
}

function setActiveNavSection(sectionId) {
  let hasMatch = false;

  nav.links.forEach((link) => {
    const isActive = link.dataset.target === sectionId;
    link.classList.toggle("active", isActive);
    link.setAttribute("aria-current", isActive ? "page" : "false");
    hasMatch = hasMatch || isActive;
  });

  nav.sections.forEach((section) => {
    const isActive = section.id === sectionId;
    section.classList.toggle("active", isActive);
    hasMatch = hasMatch || isActive;
  });

  if (!hasMatch && nav.sections.length > 0) {
    setActiveNavSection(nav.sections[0].id);
  }
}

function initSectionNavigation() {
  if (!nav.links.length || !nav.sections.length) return;

  const defaultSection =
    nav.links.find((link) => link.classList.contains("active"))?.dataset.target || nav.sections[0].id;
  setActiveNavSection(defaultSection);

  nav.links.forEach((link) => {
    link.addEventListener("click", () => {
      const targetId = link.dataset.target;
      if (!targetId) return;
      const section = document.getElementById(targetId);
      if (!section) return;
      setActiveNavSection(targetId);
      section.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  });
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });

  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (body?.detail) {
        detail = body.detail;
      }
    } catch {
      // no-op
    }
    throw new Error(detail);
  }

  return response.json();
}

function updateQueuePill() {
  const queued = state.runs.filter((run) => run.status === "queued").length;
  const running = state.runs.filter((run) => run.status === "running").length;
  const active = queued + running;

  if (active > 0) {
    el.healthPill.className = "pill busy";
    el.healthPill.textContent = `${queued} queued · ${running} running`;
    return;
  }

  el.healthPill.className = "pill idle";
  el.healthPill.textContent = "Idle";
}

function formatDate(ts) {
  if (!ts) return "-";
  const date = new Date(ts);
  if (Number.isNaN(date.getTime())) return ts;
  return date.toLocaleString();
}

function truncateMiddle(value, maxLen = 58) {
  const text = String(value ?? "");
  if (text.length <= maxLen) return text;
  return `${text.slice(0, maxLen - 18)}...${text.slice(-15)}`;
}

function renderRuns() {
  const items = state.runs;
  if (!items.length) {
    el.runsList.innerHTML = `<div class="details-empty">No runs yet. Start one from the form.</div>`;
    return;
  }

  el.runsList.innerHTML = items
    .map((run) => {
      const active = run.id === state.selectedRunId ? "active" : "";
      const runStatusClass = statusClass(run.status);
      const progress = formatNumber(run.progress, "0");
      const message = escapeHtml(run.message || "Queued and waiting for workers.");
      return `
        <article class="run-item ${active}" data-run-id="${run.id}">
          <div class="top">
            <strong class="run-title">${escapeHtml(truncateMiddle(run.url, 80))}</strong>
            <span class="badge ${runStatusClass}">${escapeHtml(humanizeStatus(run.status))}</span>
          </div>
          <div class="run-meta">
            <span>${escapeHtml(formatDate(run.created_at))}</span>
            <span>${escapeHtml(progress)}%</span>
          </div>
          <div class="run-progress">
            <div class="run-progress-fill" style="width:${escapeHtml(progress)}%"></div>
          </div>
          <div class="run-message">${message}</div>
        </article>
      `;
    })
    .join("");

  el.runsList.querySelectorAll(".run-item").forEach((item) => {
    item.addEventListener("click", () => {
      const runId = item.getAttribute("data-run-id");
      if (!runId) return;
      state.selectedRunId = runId;
      renderRuns();
      setActiveNavSection("section-details");
      refreshSelectedRun().catch((error) => {
        el.details.innerHTML = `<div class="error">${escapeHtml(error.message)}</div>`;
      });
    });
  });
}

function renderRunDetails(run) {
  el.selectedId.textContent = run.id;

  const progress = Math.max(0, Math.min(100, Number(run.progress) || 0));
  const runStatusClass = statusClass(run.status);

  const detailRows = [
    {
      label: "Status",
      value: `<span class="badge ${runStatusClass}">${escapeHtml(humanizeStatus(run.status))}</span>`,
    },
    { label: "Current Step", value: escapeHtml(run.current_step || "-") },
    { label: "Message", value: escapeHtml(run.message || "-") },
    { label: "Created", value: escapeHtml(formatDate(run.created_at)) },
    { label: "Started", value: escapeHtml(formatDate(run.started_at)) },
    { label: "Finished", value: escapeHtml(formatDate(run.finished_at)) },
    { label: "Output", value: `<span class="mono">${escapeHtml(run.output_dir || "-")}</span>` },
  ];

  const detailsHtml = detailRows
    .map(
      (row) => `
        <article class="detail-item">
          <p class="detail-label">${row.label}</p>
          <p class="detail-value">${row.value}</p>
        </article>
      `,
    )
    .join("");

  const errorBlock = run.error ? `<div class="error">${escapeHtml(run.error)}</div>` : "";

  el.details.innerHTML = `
    <div class="details-grid">${detailsHtml}</div>
    <div class="progress-wrap">
      <div class="progress-meta">
        <span>Progress</span>
        <span>${progress}%</span>
      </div>
      <div class="progress-bar"><div class="progress-fill" style="width:${progress}%"></div></div>
    </div>
    ${errorBlock}
  `;
}

function renderResult(result) {
  const videoInfo = result.video_info || {};
  const clips = Array.isArray(result.clips) ? result.clips : [];
  const clipCount = Number(result.clip_count ?? clips.length) || 0;
  const successfulClips = Number(result.successful_clips ?? clips.filter((clip) => !clip.error).length) || 0;
  const analysisNotes = result.analysis_notes || "No analysis notes were generated.";

  const clipsHtml = clips
    .map((clip) => {
      const tags = Array.isArray(clip.tags) ? clip.tags.filter(Boolean) : [];
      const mediaUrl = clip.media_url ? escapeHtml(clip.media_url) : "";
      const videoTag = mediaUrl
        ? `<video controls preload="metadata" src="${mediaUrl}"></video>`
        : `<div class="details-empty">No video URL for this clip.</div>`;
      const errorText = clip.error ? `<div class="error">${escapeHtml(clip.error)}</div>` : "";
      const tagsHtml = tags.length
        ? `<div class="tag-row">${tags.map((tag) => `<span class="tag">${escapeHtml(tag)}</span>`).join("")}</div>`
        : "";

      return `
        <article class="clip-card">
          ${videoTag}
          <div class="clip-head">
            <strong>Clip ${escapeHtml(clip.clip_number || "-")}</strong>
            <span class="score-pill">Score ${escapeHtml(formatNumber(clip.virality_score))}</span>
          </div>
          <div class="clip-meta">
            <span>${escapeHtml(clip.start_time || "-")} → ${escapeHtml(clip.end_time || "-")}</span>
          </div>
          ${tagsHtml}
          <div class="clip-hook">${escapeHtml(clip.hook || "No hook text available.")}</div>
          ${errorText}
        </article>
      `;
    })
    .join("");

  el.resultArea.innerHTML = `
    <section class="result-head">
      <header class="result-top">
        <h3>${escapeHtml(videoInfo.title || "Run Result")}</h3>
        <div class="muted">Channel: ${escapeHtml(videoInfo.channel || "Unknown")}</div>
        <p class="result-notes">${escapeHtml(analysisNotes)}</p>
      </header>

      <div class="result-summary">
        <article class="metric-card">
          <p class="metric-label">Clips Generated</p>
          <p class="metric-value">${escapeHtml(String(successfulClips))}</p>
        </article>
        <article class="metric-card">
          <p class="metric-label">Requested Clips</p>
          <p class="metric-value">${escapeHtml(String(clipCount))}</p>
        </article>
      </div>

      <div class="artifacts">
        <div class="artifact-row mono">manifest: ${escapeHtml(result.artifacts?.manifest_path || "-")}</div>
        <div class="artifact-row mono">summary: ${escapeHtml(result.artifacts?.summary_path || "-")}</div>
      </div>

      <div class="clips-grid">${clipsHtml || '<div class="details-empty">No clips available for this run.</div>'}</div>
    </section>
  `;
}

async function refreshRuns() {
  const data = await fetchJson(`${apiBase}/runs?limit=30`);
  state.runs = data.items || [];

  if (state.selectedRunId && !state.runs.some((run) => run.id === state.selectedRunId)) {
    state.selectedRunId = state.runs[0]?.id || null;
  }

  if (!state.selectedRunId && state.runs.length > 0) {
    state.selectedRunId = state.runs[0].id;
  }

  renderRuns();
  updateQueuePill();
}

async function refreshSelectedRun() {
  if (!state.selectedRunId) {
    el.selectedId.textContent = "";
    el.details.innerHTML = '<div class="details-empty">Select a run to inspect progress and output.</div>';
    el.resultArea.innerHTML = "";
    return;
  }

  const run = await fetchJson(`${apiBase}/runs/${state.selectedRunId}`);
  renderRunDetails(run);

  if (run.status === "completed") {
    if (!state.resultCache.has(run.id)) {
      const result = await fetchJson(`${apiBase}/runs/${run.id}/result`);
      state.resultCache.set(run.id, result);
    }
    renderResult(state.resultCache.get(run.id));
    return;
  }

  if (run.status === "failed") {
    el.resultArea.innerHTML = '<div class="details-empty">No result package was generated for this failed run.</div>';
    return;
  }

  el.resultArea.innerHTML = '<div class="details-empty">Result preview will appear when this run completes.</div>';
}

async function refreshAll() {
  await refreshRuns();
  await refreshSelectedRun();
}

function hasActiveRuns() {
  return state.runs.some((run) => run.status === "queued" || run.status === "running");
}

let pollTimer = null;
function schedulePolling() {
  const nextDelayMs = hasActiveRuns() ? 4000 : 15000;
  pollTimer = setTimeout(async () => {
    try {
      await refreshAll();
    } catch {
      el.healthPill.className = "pill";
      el.healthPill.textContent = "API offline";
    } finally {
      schedulePolling();
    }
  }, nextDelayMs);
}

el.form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const payload = {
    url: document.getElementById("url").value.trim(),
    whisper_model: document.getElementById("whisper_model").value,
    llm_model: document.getElementById("llm_model").value.trim(),
    max_clips: Number(document.getElementById("max_clips").value),
    vertical: document.getElementById("vertical").checked,
    add_captions: document.getElementById("add_captions").checked,
  };

  const clipWorkers = document.getElementById("clip_workers").value.trim();
  if (clipWorkers) {
    payload.clip_workers = Number(clipWorkers);
  }

  el.submitBtn.disabled = true;
  setFormStatus("Submitting run...", "muted");

  try {
    const run = await fetchJson(`${apiBase}/runs`, {
      method: "POST",
      body: JSON.stringify(payload),
    });

    state.selectedRunId = run.id;
    state.resultCache.delete(run.id);
    document.getElementById("url").value = "";
    setFormStatus(`Queued run ${run.id}`, "success-text");
    await refreshAll();
    setActiveNavSection("section-runs");
  } catch (error) {
    setFormStatus(`Error: ${error.message}`, "error-text");
  } finally {
    el.submitBtn.disabled = false;
  }
});

refreshAll().catch((error) => {
  setFormStatus(`Startup error: ${error.message}`, "error-text");
  el.healthPill.className = "pill";
  el.healthPill.textContent = "API offline";
});

if (pollTimer) {
  clearTimeout(pollTimer);
}
schedulePolling();
initSectionNavigation();
