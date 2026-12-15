"use strict";

const $ = (id) => document.getElementById(id);
const DEV_LOGIN = document.body.dataset.devLogin === "true";
const AGENT_LABELS = {
    supervisor: "🧭 Supervisor", flight_agent: "✈️ Flights", hotel_agent: "🏨 Hotels", weather_agent: "🌦️ Weather",
    policy_agent: "📚 Policy RAG", budget_agent: "💰 Budget", compliance_agent: "📋 Compliance",
    itinerary_agent: "🗺️ Itinerary", human_approval: "👤 Approval", final_agent: "✅ Final", policy_qa: "📚 Policy Q&A",
    direct_answer: "💬 Reply", guardrail_blocked: "🛡️ Blocked",
};

let token = sessionStorage.getItem("tp_token");
let user = JSON.parse(sessionStorage.getItem("tp_user") || "null");
let current = null;
let latestMarkdown = "";

function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text == null ? "" : String(text);
    return div.innerHTML;
}

function renderMarkdown(el, md) {
    el.innerHTML = DOMPurify.sanitize(marked.parse(md || ""));
}

function showError(message) {
    $("errorBox").textContent = message;
    $("errorBox").classList.remove("hidden");
}

function hideError() {
    $("errorBox").classList.add("hidden");
}

async function api(path, options = {}) {
    const headers = { ...(options.headers || {}) };
    if (token) headers.Authorization = `Bearer ${token}`;
    if (options.json !== undefined) {
        headers["Content-Type"] = "application/json";
        options.body = JSON.stringify(options.json);
    }
    const res = await fetch(path, { ...options, headers });
    if (!res.ok) {
        let detail = `${res.status}`;
        try { const body = await res.json(); detail = body.detail || body.error || detail; } catch (_) { /* not json */ }
        if (res.status === 401) await login(user ? user.role : "employee");
        throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
    return res;
}

async function login(role) {
    if (!DEV_LOGIN) return;
    const res = await fetch("/api/auth/dev-login", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ role }),
    });
    const body = await res.json();
    token = body.token;
    user = body.user;
    sessionStorage.setItem("tp_token", token);
    sessionStorage.setItem("tp_user", JSON.stringify(user));
    applyRole();
}

function applyRole() {
    $("userBadge").textContent = user ? `${user.name} · ${user.role}` : "signed out";
    $("roleSelect").value = user ? user.role : "employee";
    $("roleSelect").classList.toggle("hidden", !DEV_LOGIN);
    document.querySelectorAll(".tab[data-roles]").forEach((tab) => {
        tab.classList.toggle("hidden", !user || !tab.dataset.roles.split(",").includes(user.role));
    });
    $("uploadBox").classList.toggle("hidden", !user || user.role !== "admin");
    if (current) renderApproval(current);
}

function switchTab(name) {
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("hidden", p.id !== `tab-${name}`));
    hideError();
    if (name === "approvals") loadPending().catch((e) => showError(e.message));
    if (name === "audit") loadAudit().catch((e) => showError(e.message));
    if (name === "policies") loadPolicies().catch((e) => showError(e.message));
}

function setLoading(on) {
    $("sendBtn").disabled = on;
    $("btnText").classList.toggle("hidden", on);
    $("btnLoader").classList.toggle("hidden", !on);
}

// ---------- live timeline ----------
const chips = {};

function resetLive() {
    $("timeline").innerHTML = "";
    $("ragSteps").innerHTML = "";
    $("streamBox").textContent = "";
    $("streamBox").classList.add("hidden");
    for (const k of Object.keys(chips)) delete chips[k];
    $("livePanel").classList.remove("hidden");
}

function onNodeStart(ev) {
    let chip = chips[ev.node];
    if (!chip) {
        chip = document.createElement("span");
        chip.className = "agent-chip running";
        $("timeline").appendChild(chip);
        chips[ev.node] = chip;
    }
    chip.className = "agent-chip running";
    chip.textContent = `${AGENT_LABELS[ev.node] || ev.node} …`;
}

function onNodeEnd(ev) {
    const chip = chips[ev.node] || document.createElement("span");
    chip.className = `agent-chip ${ev.status === "ok" ? "done" : "failed"}`;
    const tokens = ev.input_tokens + ev.output_tokens;
    chip.textContent = `${AGENT_LABELS[ev.node] || ev.node} · ${Math.round(ev.latency_ms)} ms` + (tokens ? ` · ${tokens} tok` : "");
    chip.title = ev.note || "";
    if (!chips[ev.node]) { $("timeline").appendChild(chip); chips[ev.node] = chip; }
}

function onRagStep(ev) {
    const li = document.createElement("div");
    li.className = "rag-step";
    const extra = ev.method ? ` · ${ev.grade} via ${ev.method}` : ev.query ? ` · “${ev.query}”` : ev.kept !== undefined ? ` · kept ${ev.kept}` : "";
    li.textContent = `RAG ${ev.step} (${Math.round(ev.latency_ms)} ms)${extra}`;
    $("ragSteps").appendChild(li);
}

function onToken(ev) {
    const box = $("streamBox");
    box.classList.remove("hidden");
    box.textContent += ev.text;
}

// ---------- send ----------
async function send() {
    hideError();
    const message = $("userInput").value.trim();
    if (message.length < 2) return showError("Please enter a request.");
    setLoading(true);
    resetLive();
    $("resultSection").classList.add("hidden");
    try {
        const res = await api("/api/travel/stream", { method: "POST", json: { message } });
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        for (;;) {
            const { value, done } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            const parts = buffer.split("\n\n");
            buffer = parts.pop();
            for (const part of parts) {
                if (!part.startsWith("data: ")) continue;
                const ev = JSON.parse(part.slice(6));
                if (ev.type === "node_start") onNodeStart(ev);
                else if (ev.type === "node_end") onNodeEnd(ev);
                else if (ev.type === "rag_step") onRagStep(ev);
                else if (ev.type === "token") onToken(ev);
                else if (ev.type === "result") renderResult(ev.data);
                else if (ev.type === "error") throw new Error(`${ev.error} (request ${ev.request_id})`);
            }
        }
    } catch (e) {
        showError(e.message);
    } finally {
        setLoading(false);
    }
}

// ---------- result rendering ----------
function renderResult(data) {
    current = data;
    latestMarkdown = data.answer || "";
    $("resultSection").classList.remove("hidden");
    $("streamBox").classList.add("hidden");

    const passed = data.guardrail_allowed !== false;
    $("guardrailStatus").className = `guardrail-status ${passed ? "guardrail-passed" : "guardrail-failed"}`;
    $("guardrailStatus").textContent = passed ? "✓ GUARDRAIL PASSED" : "✕ BLOCKED";
    $("supervisorText").textContent = passed
        ? `${data.intent || ""} — ${data.supervisor_reasoning || ""}` : (data.guardrail_reason || "");
    $("agentList").innerHTML = (data.selected_agents || [])
        .map((a) => `<span class="agent-chip">${escapeHtml(AGENT_LABELS[a] || a)}</span>`).join("");

    renderCompliance(data.compliance);
    $("resultTitle").textContent = data.requires_approval ? "Draft for manager review"
        : data.intent === "plan_trip" ? "Final travel plan" : "Answer";
    $("threadInfo").textContent = data.thread_id ? `Trip ${data.thread_id} · status: ${data.status}` : "";
    renderMarkdown($("resultBox"), latestMarkdown);
    renderSources(data.citations || []);
    const t = data.totals || {};
    $("runStats").textContent = `⏱ ${Math.round(data.wall_ms || 0)} ms wall · ${t.llm_calls || 0} LLM calls · `
        + `${(t.input_tokens || 0) + (t.output_tokens || 0)} tokens · $${(t.cost_usd || 0).toFixed(4)}`
        + (data.policy_retrieval && data.policy_retrieval.method ? ` · policy evidence graded by ${data.policy_retrieval.method}` : "");
    renderApproval(data);
}

function renderCompliance(compliance) {
    const panel = $("compliancePanel");
    if (!compliance || !compliance.checks) { panel.classList.add("hidden"); return; }
    panel.classList.remove("hidden");
    const badge = $("complianceBadge");
    badge.textContent = compliance.overall.replace("_", " ").toUpperCase();
    badge.className = `status-tag ${compliance.overall}`;
    $("complianceRows").innerHTML = compliance.checks.map((c) => `<tr>
        <td>${escapeHtml(c.rule)}</td><td><span class="status-tag ${escapeHtml(c.status)}">${escapeHtml(c.status)}</span></td>
        <td>${escapeHtml(c.detail)}</td><td>${escapeHtml((c.clause_refs || []).join(", "))}</td></tr>`).join("");
    $("approvalsRequired").textContent = (compliance.approvals_required || []).length
        ? `Approvals required: ${compliance.approvals_required.join(", ")}` : "";
}

function renderSources(citations) {
    const box = $("sources");
    if (!citations.length) { box.classList.add("hidden"); return; }
    box.classList.remove("hidden");
    const policy = citations.filter((c) => c.type === "policy");
    const web = citations.filter((c) => c.type === "web" && /^https?:\/\//.test(c.url || ""));
    box.innerHTML = "<h3>Sources</h3>"
        + policy.map((c) => `<span class="ref-chip" title="${escapeHtml(c.title)}">${escapeHtml(c.ref)}</span>`).join("")
        + "<ul>" + web.map((c) => `<li><a href="${escapeHtml(c.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(c.title || c.url)}</a></li>`).join("") + "</ul>";
}

function renderApproval(data) {
    const panel = $("approvalPanel");
    if (!data.requires_approval) { panel.classList.add("hidden"); return; }
    panel.classList.remove("hidden");
    $("approvalRequest").textContent = data.approval_request || "";
    const canApprove = user && ["manager", "admin"].includes(user.role);
    $("approvalControls").classList.toggle("hidden", !canApprove);
    $("approvalWaiting").classList.toggle("hidden", canApprove);
}

async function resolveApproval(approved) {
    hideError();
    const feedback = $("approvalFeedback").value.trim();
    if (!approved && !feedback) return showError("Please describe what should change.");
    $("approveBtn").disabled = $("reviseBtn").disabled = true;
    resetLive();
    try {
        const res = await api("/api/travel/approve", { method: "POST", json: { thread_id: current.thread_id, approved, feedback } });
        $("approvalFeedback").value = "";
        $("livePanel").classList.add("hidden");
        renderResult(await res.json());
    } catch (e) {
        showError(e.message);
    } finally {
        $("approveBtn").disabled = $("reviseBtn").disabled = false;
    }
}

// ---------- voice ----------
let recorder = null;

async function toggleMic() {
    if (recorder && recorder.state === "recording") { recorder.stop(); return; }
    let stream;
    try {
        stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (_) {
        return showError("Microphone not available (needs localhost or HTTPS and permission).");
    }
    const chunks = [];
    recorder = new MediaRecorder(stream);
    recorder.ondataavailable = (e) => chunks.push(e.data);
    recorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        $("micBtn").classList.remove("recording");
        const form = new FormData();
        form.append("audio", new Blob(chunks, { type: recorder.mimeType }), "speech.webm");
        try {
            const res = await api("/api/voice/transcribe", { method: "POST", body: form });
            $("userInput").value = (await res.json()).text;
        } catch (e) { showError(e.message); }
    };
    recorder.start();
    $("micBtn").classList.add("recording");
}

async function listen() {
    const text = $("resultBox").innerText.slice(0, 4000);
    if (!text) return;
    $("listenBtn").disabled = true;
    try {
        const res = await api("/api/voice/speak", { method: "POST", json: { text } });
        const url = URL.createObjectURL(await res.blob());
        const audio = new Audio(url);
        audio.onended = () => URL.revokeObjectURL(url);
        await audio.play();
    } catch (e) { showError(e.message); } finally { $("listenBtn").disabled = false; }
}

// ---------- other tabs ----------
async function loadPending() {
    const runs = (await (await api("/api/runs")).json()).runs.filter((r) => r.status === "awaiting_approval");
    $("pendingRows").innerHTML = runs.length ? runs.map((r) => `<tr>
        <td>${escapeHtml(r.created_at)}</td><td>${escapeHtml(r.requester_sub)}</td><td>${escapeHtml(r.query.slice(0, 90))}</td>
        <td><span class="status-tag ${escapeHtml(r.compliance)}">${escapeHtml(r.compliance || "-")}</span></td>
        <td><button class="copy-btn" data-open="${escapeHtml(r.run_id)}">Review</button></td></tr>`).join("")
        : `<tr><td colspan="5" class="muted">Nothing waiting for approval.</td></tr>`;
}

async function openTrip(threadId) {
    const data = await (await api(`/api/travel/${threadId}`)).json();
    switchTab("plan");
    $("livePanel").classList.add("hidden");
    renderResult(data);
    $("resultSection").scrollIntoView({ behavior: "smooth" });
}

async function loadAudit() {
    const m = await (await api("/api/metrics")).json();
    const tiles = [["Runs", m.runs], ["Avg cost", `$${m.avg_cost_usd}`], ["Avg LLM calls", m.avg_llm_calls],
        ["Wall p50", `${m.wall_p50_ms} ms`], ["Wall p95", `${m.wall_p95_ms} ms`],
        ["Search cache hits", `${m.search_cache.hits}/${m.search_cache.hits + m.search_cache.misses}`]];
    $("metricTiles").innerHTML = tiles.map(([k, v]) => `<div class="tile"><div class="tile-v">${escapeHtml(v)}</div><div class="tile-k">${escapeHtml(k)}</div></div>`).join("");
    $("nodeRows").innerHTML = Object.entries(m.per_node).map(([n, s]) =>
        `<tr><td>${escapeHtml(AGENT_LABELS[n] || n)}</td><td>${s.count}</td><td>${s.p50_ms}</td><td>${s.p95_ms}</td></tr>`).join("");
    const runs = (await (await api("/api/runs")).json()).runs;
    $("runRows").innerHTML = runs.map((r) => `<tr class="clickable" data-run="${escapeHtml(r.run_id)}">
        <td>${escapeHtml(r.created_at)}</td><td>${escapeHtml(r.requester_sub)}</td><td>${escapeHtml(r.status)}</td>
        <td>${escapeHtml(r.compliance || "-")}</td><td>${r.llm_calls}</td><td>${Number(r.cost_usd).toFixed(4)}</td><td>${Math.round(r.wall_ms)}</td></tr>`).join("");
}

async function showRun(runId) {
    const run = await (await api(`/api/runs/${runId}`)).json();
    $("runDetail").textContent = run.events.map((e) => e.kind === "node"
        ? `${e.ts}  node ${e.node.padEnd(18)} ${e.status.padEnd(6)} ${String(Math.round(e.latency_ms)).padStart(6)} ms  ${e.llm_calls} llm  ${e.detail.note || ""}`
        : `${e.ts}  ${e.kind.toUpperCase()}  ${JSON.stringify(e.detail)}`).join("\n");
    $("runDetail").classList.remove("hidden");
}

async function loadPolicies() {
    const d = await (await api("/api/policy/documents")).json();
    $("indexInfo").textContent = `Embeddings: ${d.embedder} · reranker: ${d.reranker}`;
    $("docList").innerHTML = Object.entries(d.documents).map(([s, n]) => `<li>${escapeHtml(s)} — ${n} chunks</li>`).join("");
}

async function upload() {
    const file = $("policyFile").files[0];
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    try {
        const r = await (await api("/api/policy/ingest", { method: "POST", body: form })).json();
        $("uploadResult").textContent = `Indexed ${r.source}: ${r.chunks} chunks.`;
        loadPolicies();
    } catch (e) { showError(e.message); }
}

// ---------- utilities ----------
function copyResult() {
    navigator.clipboard.writeText($("resultBox").innerText).then(() => {
        $("copyBtn").textContent = "Copied!";
        setTimeout(() => { $("copyBtn").textContent = "Copy"; }, 1400);
    });
}

// Print a clean, text-based copy through a hidden iframe ("Save as PDF" in the print dialog).
// No canvas snapshot: html2pdf rendered via canvas, which Brave's fingerprinting protection scrambles.
function downloadPDF() {
    if (!latestMarkdown) return;
    const sources = $("sources").classList.contains("hidden") ? "" : $("sources").innerHTML;
    const frame = document.createElement("iframe");
    frame.style.cssText = "position:fixed;right:0;bottom:0;width:0;height:0;border:0";
    document.body.appendChild(frame);
    const doc = frame.contentDocument;
    doc.open();
    doc.write(`<!DOCTYPE html><html><head><meta charset="utf-8"><title>Trip plan</title><style>
        @page { size: A4; margin: 16mm 15mm; }
        * { box-sizing: border-box; }
        body { font: 11pt/1.5 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; color: #111827; margin: 0; }
        header { border-bottom: 2px solid #1e3a8a; padding-bottom: 8px; margin-bottom: 16px; }
        header h1 { font-size: 18pt; margin: 0; color: #1e3a8a; }
        header p { margin: 2px 0 0; color: #6b7280; font-size: 9pt; }
        h1, h2, h3 { color: #1e3a8a; break-after: avoid; margin: 16px 0 6px; }
        h2 { font-size: 14pt; } h3 { font-size: 12pt; }
        p, li { margin: 4px 0; } ul, ol { padding-left: 20px; }
        table { width: 100%; border-collapse: collapse; margin: 8px 0; font-size: 9.5pt; break-inside: auto; }
        th, td { border: 1px solid #d1d5db; padding: 5px 7px; text-align: left; vertical-align: top; }
        th { background: #eef2ff; } tr { break-inside: avoid; }
        code { background: #f3f4f6; padding: 0 3px; border-radius: 3px; }
        a { color: #1d4ed8; text-decoration: none; }
        .sources { margin-top: 18px; padding-top: 8px; border-top: 1px solid #d1d5db; font-size: 9pt; color: #374151; }
    </style></head><body>
        <header><h1>TripPolicy Copilot: trip plan</h1><p>Generated ${new Date().toLocaleString()}</p></header>
        ${$("resultBox").innerHTML}
        ${sources ? `<div class="sources">${sources}</div>` : ""}
    </body></html>`);
    doc.close();
    frame.contentWindow.focus();
    setTimeout(() => {
        frame.contentWindow.print();
        setTimeout(() => frame.remove(), 1000);
    }, 250);
}

document.addEventListener("click", (e) => {
    const t = e.target;
    if (t.matches(".tab")) switchTab(t.dataset.tab);
    else if (t.dataset.prompt) $("userInput").value = t.dataset.prompt;
    else if (t.dataset.open) openTrip(t.dataset.open).catch((err) => showError(err.message));
    else if (t.closest("tr[data-run]")) showRun(t.closest("tr[data-run]").dataset.run).catch((err) => showError(err.message));
});
$("sendBtn").addEventListener("click", send);
$("micBtn").addEventListener("click", toggleMic);
$("listenBtn").addEventListener("click", listen);
$("copyBtn").addEventListener("click", copyResult);
$("pdfBtn").addEventListener("click", downloadPDF);
$("approveBtn").addEventListener("click", () => resolveApproval(true));
$("reviseBtn").addEventListener("click", () => resolveApproval(false));
$("uploadBtn").addEventListener("click", upload);
$("roleSelect").addEventListener("change", (e) => login(e.target.value));
$("userInput").addEventListener("keydown", (e) => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") send(); });

(async () => {
    if (!token && DEV_LOGIN) await login("employee");
    applyRole();
})();
