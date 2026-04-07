/* =========================================================
   YouTube to Shorts AI — Main Application Logic
   ========================================================= */

const API = "/api/v1";

const state = {
	runs: [],
	resultCache: new Map(), // run_id → result
	expandedRuns: new Set(), // run_id set
	regeneratingRuns: new Set(), // run_id set
	lastSnapshot: "", // fingerprint to skip no-op rerenders
};

/* ── DOM refs ── */
const el = {
	form: document.getElementById("run-form"),
	submitBtn: document.getElementById("submit-btn"),
	formStatus: document.getElementById("form-status"),
	runsList: document.getElementById("runs-list"),
	healthPill: document.getElementById("health-pill"),
};

/* ── Helpers ── */

function esc(v) {
	return String(v ?? "")
		.replaceAll("&", "&amp;")
		.replaceAll("<", "&lt;")
		.replaceAll(">", "&gt;")
		.replaceAll('"', "&quot;")
		.replaceAll("'", "&#39;");
}

function fmtDate(ts) {
	if (!ts) return "—";
	const d = new Date(ts);
	if (Number.isNaN(d.getTime())) return ts;
	return (
		d.toLocaleDateString(undefined, {
			month: "short",
			day: "numeric",
			year: "numeric",
		}) +
		" · " +
		d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" })
	);
}

function fmtDuration(startTs, endTs) {
	if (!startTs || !endTs) return null;
	const ms = new Date(endTs) - new Date(startTs);
	if (!Number.isFinite(ms) || ms < 0) return null;
	const secs = Math.floor(ms / 1000);
	if (secs < 60) return `${secs}s`;
	const mins = Math.floor(secs / 60);
	const rem = secs % 60;
	if (mins < 60) return `${mins}m ${rem}s`;
	const hrs = Math.floor(mins / 60);
	return `${hrs}h ${mins % 60}m`;
}

function humanStatus(s) {
	const raw = String(s || "unknown");
	return raw
		.split("_")
		.filter(Boolean)
		.map((p) => p[0].toUpperCase() + p.slice(1))
		.join(" ");
}

function statusCls(s) {
	const k = String(s || "unknown").toLowerCase();
	return ["queued", "running", "completed", "failed", "canceled"].includes(k)
		? k
		: "unknown";
}

function truncUrl(url, max = 72) {
	const s = String(url ?? "");
	if (s.length <= max) return s;
	return `${s.slice(0, max - 15)}…${s.slice(-12)}`;
}

function setStatus(msg, tone = "") {
	el.formStatus.textContent = msg;
	el.formStatus.className = `form-status ${tone}`;
}

/* ── API ── */

async function api(url, opts = {}) {
	const r = await fetch(url, {
		headers: { "Content-Type": "application/json" },
		credentials: "same-origin",
		...opts,
	});
	if (!r.ok) {
		let detail = `${r.status} ${r.statusText}`;
		try {
			const b = await r.json();
			if (b?.detail) detail = b.detail;
		} catch {}
		throw new Error(detail);
	}
	return r.json();
}

/* ── Health pill ── */

function updateHealth() {
	const q = state.runs.filter((r) => r.status === "queued").length;
	const running = state.runs.filter((r) => r.status === "running").length;
	if (q + running > 0) {
		el.healthPill.className = "health-pill busy";
		el.healthPill.textContent = `${q} queued · ${running} running`;
	} else {
		el.healthPill.className = "health-pill idle";
		el.healthPill.textContent = "Your queue is idle";
	}
}

/* ── Render ── */

function buildSnapshot() {
	// Lightweight fingerprint: run ids + statuses + progress + expanded set + cached result ids
	const parts = state.runs.map(
		(r) =>
			`${r.id}|${r.status}|${r.progress}|${r.current_step}|${r.error || ""}`,
	);
	const expanded = [...state.expandedRuns].sort().join(",");
	const cached = [...state.resultCache.keys()].sort().join(",");
	return `${parts.join(";")}#${expanded}#${cached}`;
}

function tryPatchInPlace() {
	// Surgically update progress bars & status text without a full re-render.
	// Returns true if every active run was patched successfully (no full render needed).
	for (const run of state.runs) {
		if (run.status !== "running" && run.status !== "queued") continue;
		const card = el.runsList.querySelector(`[data-card-id="${run.id}"]`);
		if (!card) return false; // card doesn't exist yet, need full render
		const stepEl = card.querySelector(".run-progress-top span:first-child");
		const pctEl = card.querySelector(".run-progress-top span:last-child");
		const fillEl = card.querySelector(".run-progress-fill");
		const msgEl = card.querySelector(".run-message");
		if (!stepEl || !pctEl || !fillEl) return false;
		const progress = Math.max(0, Math.min(100, Number(run.progress) || 0));
		stepEl.textContent = run.current_step || "Waiting…";
		pctEl.textContent = `${progress}%`;
		fillEl.style.width = `${progress}%`;
		if (msgEl) msgEl.textContent = run.message || "";
	}
	return true;
}

function renderRuns(force = false) {
	const snapshot = buildSnapshot();
	if (!force && snapshot === state.lastSnapshot) return; // nothing changed

	// Check if the only changes are progress updates on active runs
	if (!force && state.lastSnapshot) {
		const oldParts = state.lastSnapshot.split("#");
		const newParts = snapshot.split("#");
		// If expanded set and result cache haven't changed, try patching in-place
		if (oldParts[1] === newParts[1] && oldParts[2] === newParts[2]) {
			// Check if only progress/step changed (no new runs, no status transitions)
			const oldRuns = oldParts[0].split(";").map((s) => {
				const p = s.split("|");
				return { id: p[0], status: p[1] };
			});
			const newRuns = newParts[0].split(";").map((s) => {
				const p = s.split("|");
				return { id: p[0], status: p[1] };
			});
			const sameStructure =
				oldRuns.length === newRuns.length &&
				oldRuns.every(
					(o, i) => o.id === newRuns[i].id && o.status === newRuns[i].status,
				);
			if (sameStructure && tryPatchInPlace()) {
				state.lastSnapshot = snapshot;
				return;
			}
		}
	}

	state.lastSnapshot = snapshot;

	if (!state.runs.length) {
		el.runsList.innerHTML = `<div class="runs-empty">No runs in this browser yet. Paste a URL above to process your first video.</div>`;
		return;
	}

	reconcileCards();
}

function attachCardListeners(container) {
	container.querySelectorAll("[data-expand-btn]").forEach((btn) => {
		btn.addEventListener("click", () => toggleExpand(btn.dataset.expandBtn));
	});
	container.querySelectorAll("[data-regenerate-btn]").forEach((btn) => {
		btn.addEventListener("click", () =>
			regenerateRun(btn.dataset.regenerateBtn),
		);
	});
	container
		.querySelectorAll(".run-card-header[data-card-id]")
		.forEach((hdr) => {
			hdr.addEventListener("click", () => toggleExpand(hdr.dataset.cardId));
		});
}

function reconcileCards() {
	// Build desired cards keyed by run id
	const desiredIds = state.runs.map((r) => r.id);
	const desiredHtml = new Map();
	for (const run of state.runs) {
		desiredHtml.set(run.id, buildRunCard(run));
	}

	// Index existing cards by run id
	const existingCards = new Map();
	el.runsList
		.querySelectorAll("article.run-card[data-run-id]")
		.forEach((card) => {
			existingCards.set(card.dataset.runId, card);
		});

	// Remove cards that are no longer in the list
	for (const [id, card] of existingCards) {
		if (!desiredHtml.has(id)) {
			card.remove();
			existingCards.delete(id);
		}
	}

	// Add / update cards in order
	let prevNode = null;
	for (const runId of desiredIds) {
		const html = desiredHtml.get(runId);
		const existing = existingCards.get(runId);

		if (existing) {
			// Check if the card has a video that's currently playing or has progress
			const activeVideo = existing.querySelector("video");
			const videoIsActive =
				activeVideo && (!activeVideo.paused || activeVideo.currentTime > 0.5);
			const currentStatus = existing.dataset.runStatus;

			if (videoIsActive) {
				if (currentStatus !== run.status) {
					// Allow status transitions to replace stale completed cards, even mid-playback.
				} else {
					// Leave the card completely untouched to preserve video playback.
					prevNode = existing;
					continue;
				}
			}

			// Compare HTML — only swap if content changed
			if (existing.outerHTML !== html) {
				const tmp = document.createElement("div");
				tmp.innerHTML = html;
				const newCard = tmp.firstElementChild;
				existing.replaceWith(newCard);
				attachCardListeners(newCard);
				prevNode = newCard;
			} else {
				prevNode = existing;
			}
		} else {
			// New card — insert in correct position
			const tmp = document.createElement("div");
			tmp.innerHTML = html;
			const newCard = tmp.firstElementChild;
			if (prevNode?.nextSibling) {
				el.runsList.insertBefore(newCard, prevNode.nextSibling);
			} else if (!prevNode) {
				el.runsList.prepend(newCard);
			} else {
				el.runsList.appendChild(newCard);
			}
			attachCardListeners(newCard);
			prevNode = newCard;
		}
	}
}

function buildRunCard(run) {
	const cls = statusCls(run.status);
	const isExpanded = state.expandedRuns.has(run.id);
	const result = state.resultCache.get(run.id);
	const duration = fmtDuration(run.started_at, run.finished_at);
	const progress = Math.max(0, Math.min(100, Number(run.progress) || 0));

	// Progress section (for in-progress / queued runs)
	let progressHtml = "";
	if (run.status === "running" || run.status === "queued") {
		progressHtml = `
      <div class="run-progress-wrap">
        <div class="run-progress-top">
          <span>${esc(run.current_step || "Waiting…")}</span>
          <span>${progress}%</span>
        </div>
        <div class="run-progress-bar"><div class="run-progress-fill" style="width:${progress}%"></div></div>
        <div class="run-message">${esc(run.message || "")}</div>
      </div>
    `;
	}

	// Error block — truncated in collapsed view
	let errorHtml = "";
	if (run.error && !isExpanded) {
		const firstLine = run.error.split("\n").filter(Boolean)[0] || run.error;
		const short =
			firstLine.length > 120 ? `${firstLine.slice(0, 120)}…` : firstLine;
		errorHtml = `<div class="error-block error-collapsed">${esc(short)}</div>`;
	}

	// Thumbnail strip for completed runs with results
	let thumbHtml = "";
	const previewClips = Array.isArray(run.clip_previews)
		? run.clip_previews
		: [];
	if (previewClips.length > 0) {
		const clipCount =
			Number(run.successful_clips ?? run.clip_count ?? previewClips.length) ||
			previewClips.length;
		const thumbItems = previewClips
			.map((clip) => {
				const src = clip.thumbnail_url ? esc(clip.thumbnail_url) : "";
				if (!src) return "";
				return `<div class="thumb-item"><img loading="lazy" decoding="async" src="${src}" alt=""></div>`;
			})
			.join("");

		if (thumbItems) {
			thumbHtml = `
	        <div class="clip-count-label">
	          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="2" width="20" height="20" rx="2.18" ry="2.18"/><line x1="7" y1="2" x2="7" y2="22"/><line x1="17" y1="2" x2="17" y2="22"/><line x1="2" y1="12" x2="22" y2="12"/><line x1="2" y1="7" x2="7" y2="7"/><line x1="2" y1="17" x2="7" y2="17"/><line x1="17" y1="17" x2="22" y2="17"/><line x1="17" y1="7" x2="22" y2="7"/></svg>
	          ${clipCount} clip${clipCount !== 1 ? "s" : ""} generated
	        </div>
	        <div class="thumb-strip">${thumbItems}</div>
	      `;
		}
	}

	// Meta row
	const metaParts = [`<span>${esc(fmtDate(run.created_at))}</span>`];
	if (duration)
		metaParts.push(
			`<span class="separator">·</span><span>⏱ ${esc(duration)}</span>`,
		);

	// Expand button (for completed / failed runs)
	const canExpand = run.status === "completed" || run.status === "failed";
	const canRegenerate = Boolean(run.can_regenerate);
	const isRegenerating = state.regeneratingRuns.has(run.id);
	let footerActionsHtml = "";
	if (canExpand || canRegenerate) {
		const actions = [];
		if (canRegenerate) {
			actions.push(`
      <button class="run-card-action regenerate-action" data-regenerate-btn="${run.id}" ${isRegenerating ? "disabled" : ""}>
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 2v6h-6"/><path d="M3 12a9 9 0 0 1 15.55-6.36L21 8"/><path d="M3 22v-6h6"/><path d="M21 12a9 9 0 0 1-15.55 6.36L3 16"/></svg>
        ${isRegenerating ? "Queueing…" : "Regenerate clips"}
      </button>
    `);
		}
		if (canExpand) {
			actions.push(`
      <button class="run-card-action expand-toggle ${isExpanded ? "open" : ""}" data-expand-btn="${run.id}">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"/></svg>
        ${isExpanded ? "Hide details" : "Show details"}
      </button>
    `);
		}
		footerActionsHtml = `<div class="run-card-actions">${actions.join("")}</div>`;
	}

	// Detail body (expanded)
	let detailBody = "";
	if (isExpanded) {
		detailBody = buildExpandedDetail(run, result);
	}

	return `
    <article class="run-card" data-run-id="${run.id}" data-run-status="${esc(run.status)}">
      <div class="run-card-header" data-card-id="${canExpand ? run.id : ""}">
        <div class="run-top-row">
          <span class="run-title">${esc(truncUrl(run.url, 80))}</span>
          <span class="badge ${cls}">${esc(humanStatus(run.status))}</span>
        </div>
        <div class="run-meta-row">${metaParts.join("")}</div>
        ${progressHtml}
        ${errorHtml}
        ${thumbHtml}
      </div>
      ${footerActionsHtml}
      ${detailBody}
    </article>
  `;
}

function buildExpandedDetail(run, result) {
	const duration = fmtDuration(run.started_at, run.finished_at);

	// Detail grid
	const cells = [
		{
			label: "Status",
			value: `<span class="badge ${statusCls(run.status)}">${esc(humanStatus(run.status))}</span>`,
		},
		{ label: "Created", value: esc(fmtDate(run.created_at)) },
		{ label: "Started", value: esc(fmtDate(run.started_at)) },
		{ label: "Finished", value: esc(fmtDate(run.finished_at)) },
		...(duration ? [{ label: "Time Taken", value: esc(duration) }] : []),
		...(run.output_dir
			? [
					{
						label: "Output",
						value: `<span class="mono">${esc(run.output_dir)}</span>`,
					},
				]
			: []),
	];

	const gridHtml = cells
		.map(
			(c) =>
				`<div class="detail-cell"><div class="detail-cell-label">${c.label}</div><div class="detail-cell-value">${c.value}</div></div>`,
		)
		.join("");

	// Result area
	let resultHtml = "";
	if (result) {
		resultHtml = buildResultSection(result);
	} else if (run.status === "failed") {
		resultHtml = `<div class="runs-empty" style="margin-top:14px">No result available for this failed run.</div>`;
	}

	// Full error (only shown in expanded view)
	const fullErrorHtml = run.error
		? `<div class="error-block">${esc(run.error)}</div>`
		: "";

	return `
    <div class="run-detail-body visible">
      <div class="detail-grid">${gridHtml}</div>
      ${fullErrorHtml}
      ${resultHtml}
    </div>
  `;
}

function buildResultSection(result) {
	const info = result.video_info || {};
	const clips = Array.isArray(result.clips) ? result.clips : [];
	const clipCount = Number(result.clip_count ?? clips.length) || 0;
	const successCount =
		Number(result.successful_clips ?? clips.filter((c) => !c.error).length) ||
		0;
	const notes = result.analysis_notes || "";

	const clipsHtml = clips
		.map((clip) => {
			const tags = Array.isArray(clip.tags) ? clip.tags.filter(Boolean) : [];
			const mediaUrl = clip.media_url ? esc(clip.media_url) : "";
			const thumbnailUrl = clip.thumbnail_url ? esc(clip.thumbnail_url) : "";
			const videoTag = mediaUrl
				? `<video controls preload="none" ${thumbnailUrl ? `poster="${thumbnailUrl}" ` : ""}src="${mediaUrl}"></video>`
				: `<div class="runs-empty">No video</div>`;
			const errorTag = clip.error
				? `<div class="error-block">${esc(clip.error)}</div>`
				: "";
			const tagsHtml = tags.length
				? `<div class="tag-row">${tags.map((t) => `<span class="tag">${esc(t)}</span>`).join("")}</div>`
				: "";

			return `
      <article class="clip-card">
        ${videoTag}
        <div class="clip-card-body">
          <div class="clip-head">
            <span class="clip-number">Clip ${esc(clip.clip_number || "—")}</span>
            <span class="score-pill">Score ${esc(String(clip.virality_score ?? "—"))}</span>
          </div>
          <div class="clip-time">${esc(clip.start_time || "—")} → ${esc(clip.end_time || "—")}</div>
          ${tagsHtml}
          <div class="clip-hook">${esc(clip.hook || "")}</div>
          ${errorTag}
        </div>
      </article>
    `;
		})
		.join("");

	return `
    <div class="result-header">
      <div class="result-title">${esc(info.title || "Run Result")}</div>
      <div class="result-channel">Channel: ${esc(info.channel || "Unknown")}</div>
      ${notes ? `<p class="result-notes">${esc(notes)}</p>` : ""}
      <div class="metrics-row">
        <div class="metric-box">
          <div class="metric-box-label">Clips Generated</div>
          <div class="metric-box-value">${successCount}</div>
        </div>
        <div class="metric-box">
          <div class="metric-box-label">Requested</div>
          <div class="metric-box-value">${clipCount}</div>
        </div>
      </div>
      <div class="clips-grid">${clipsHtml || '<div class="runs-empty">No clips available.</div>'}</div>
    </div>
  `;
}

/* ── Expand / Collapse ── */

async function toggleExpand(runId) {
	if (!runId) return;
	if (state.expandedRuns.has(runId)) {
		state.expandedRuns.delete(runId);
	} else {
		state.expandedRuns.add(runId);
		// Ensure we have the result cached
		if (!state.resultCache.has(runId)) {
			const run = state.runs.find((r) => r.id === runId);
			if (run && run.status === "completed" && run.result_available) {
				try {
					const result = await api(`${API}/runs/${runId}/result`);
					state.resultCache.set(runId, result);
				} catch {
					/* silently fail */
				}
			}
		}
	}
	renderRuns(true); // force render after expand toggle
}

async function regenerateRun(runId) {
	if (!runId || state.regeneratingRuns.has(runId)) return;

	state.regeneratingRuns.add(runId);
	renderRuns(true);

	try {
		const run = await api(`${API}/runs/${runId}/regenerate`, {
			method: "POST",
		});
		state.resultCache.delete(runId);
		state.expandedRuns.delete(runId);
		state.runs = state.runs.map((item) => (item.id === run.id ? run : item));
		updateHealth();
		renderRuns(true);
		setStatus(`Run re-queued (${run.id.slice(0, 8)}…)`, "success-text");
		await refreshAll();
	} catch (err) {
		setStatus(`Error: ${err.message}`, "error-text");
	} finally {
		state.regeneratingRuns.delete(runId);
		renderRuns(true);
	}
}

/* ── Data fetching ── */

async function refreshRuns() {
	const data = await api(`${API}/runs?limit=30`);
	state.runs = data.items || [];
	for (const runId of [...state.resultCache.keys()]) {
		const run = state.runs.find((item) => item.id === runId);
		if (!run || run.status !== "completed" || !run.result_available) {
			state.resultCache.delete(runId);
		}
	}
	updateHealth();
}

async function refreshAll() {
	await refreshRuns();
	renderRuns();
}

function hasActiveRuns() {
	return state.runs.some(
		(r) => r.status === "queued" || r.status === "running",
	);
}

/* ── Polling ── */

let pollTimer = null;
function schedulePoll() {
	const delay = hasActiveRuns() ? 3000 : 12000;
	pollTimer = setTimeout(async () => {
		try {
			await refreshAll();
		} catch {
			el.healthPill.className = "health-pill";
			el.healthPill.textContent = "API offline";
		} finally {
			schedulePoll();
		}
	}, delay);
}

/* ── Form submit ── */

el.form.addEventListener("submit", async (e) => {
	e.preventDefault();

	const payload = {
		url: document.getElementById("url").value.trim(),
		whisper_model: document.getElementById("whisper_model").value,
		llm_model: document.getElementById("llm_model").value.trim(),
		max_clips: Number(document.getElementById("max_clips").value),
		vertical: document.getElementById("vertical").checked,
		add_captions: document.getElementById("add_captions").checked,
	};

	const cw = document.getElementById("clip_workers").value.trim();
	if (cw) payload.clip_workers = Number(cw);

	el.submitBtn.disabled = true;
	setStatus("Submitting…", "");

	try {
		const run = await api(`${API}/runs`, {
			method: "POST",
			body: JSON.stringify(payload),
		});
		state.resultCache.delete(run.id);
		document.getElementById("url").value = "";
		setStatus(`Run queued (${run.id.slice(0, 8)}…)`, "success-text");
		await refreshAll();
	} catch (err) {
		setStatus(`Error: ${err.message}`, "error-text");
	} finally {
		el.submitBtn.disabled = false;
	}
});

/* ── Boot ── */

refreshAll().catch((err) => {
	setStatus(`Startup error: ${err.message}`, "error-text");
	el.healthPill.className = "health-pill";
	el.healthPill.textContent = "API offline";
});

if (pollTimer) clearTimeout(pollTimer);
schedulePoll();
