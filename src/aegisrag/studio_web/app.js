"use strict";

const $ = id => document.getElementById(id);
const state = {token: "", knowledgeBases: [], providers: [], current: null,
               sessionId: crypto.randomUUID(), traceId: "", events: [], mode: "none",
               benchmarkRuns: [], activeTurn: null};
const stageNames = {workflow: "Workflow", authorize: "Authorize", decision: "Decision",
  "decision.provider": "Decision provider", retrieval: "Retrieve evidence", qa: "Grounded answer",
  generation: "Generate", planning: "Understand request", state_update: "Update user context", coverage: "Assess evidence", order_tool: "Order lookup"};

function el(tag, text, className) {
  const item = document.createElement(tag);
  item.textContent = text;
  if (className) item.className = className;
  return item;
}
function invalidateTurn() { state.activeTurn = null; $("sendQuestion").disabled = false; }
function message(text, className) { $("messages").append(el("p", text, className)); }
function authHeaders(extra = {}) { return {Authorization: `Bearer ${state.token}`, ...extra}; }
async function request(path, options = {}) {
  const response = await fetch(path, {...options, headers: authHeaders(options.headers)});
  if (!response.ok) throw Error(`Request failed (${response.status}).`);
  return response.json();
}
function root() {
  if (!state.current) throw Error("Select a knowledge base first.");
  return `/v1/workspaces/${encodeURIComponent(state.current.workspace_id)}/knowledge-bases/${encodeURIComponent(state.current.kb_id)}`;
}
function setStatus(text) { $("connectionStatus").textContent = text; }
function showView(name) {
  document.querySelectorAll(".view").forEach(view => { view.hidden = view.id !== name; });
  document.querySelectorAll("[data-view]").forEach(button => {
    button.setAttribute("aria-pressed", String(button.dataset.view === name));
  });
}
document.querySelectorAll("[data-view]").forEach(button => {
  button.addEventListener("click", () => showView(button.dataset.view));
});

function renderDocuments() {
  const choice = $("documentSelect");
  choice.replaceChildren();
  for (const doc of state.current?.documents || []) {
    const option = el("option", doc.name);
    option.value = doc.document_id;
    choice.append(option);
  }
  if (!choice.children.length) choice.append(el("option", "No active document"));
  choice.disabled = !state.current?.documents?.length;
  $("versionLabel").textContent = state.current?.version_id
    ? `Active version ${state.current.version_id.slice(0, 12)}` : "No active version";
  $("sourceText").textContent = "No document selected.";
  $("chunks").replaceChildren();
  $("documentMeta").textContent = `${state.current?.documents?.length || 0} active documents`;
}
function renderCatalog(data) {
  state.knowledgeBases = data.knowledge_bases || [];
  state.providers = data.providers || [];
  const prior = state.current?.kb_id;
  const kbSelect = $("kbSelect");
  kbSelect.replaceChildren();
  for (const kb of state.knowledgeBases) {
    const option = el("option", `${kb.name} · ${kb.workspace_id.slice(0, 8)}`);
    option.value = kb.kb_id;
    kbSelect.append(option);
  }
  if (!kbSelect.children.length) kbSelect.append(el("option", "No knowledge base available"));
  kbSelect.disabled = !state.knowledgeBases.length;
  state.current = state.knowledgeBases.find(kb => kb.kb_id === prior) || state.knowledgeBases[0] || null;
  if (state.current) kbSelect.value = state.current.kb_id;
  const providerSelect = $("providerSelect");
  const priorProvider = providerSelect.value;
  providerSelect.replaceChildren();
  for (const provider of state.providers) {
    const option = el("option", provider);
    option.value = provider;
    providerSelect.append(option);
  }
  providerSelect.disabled = !state.providers.length;
  if (state.providers.includes(priorProvider)) providerSelect.value = priorProvider;
  else if (state.providers.includes(data.default_provider)) providerSelect.value = data.default_provider;
  renderDocuments();
}
async function refreshCatalog() { renderCatalog(await request("/v1/studio/catalog")); }
$("connectForm").addEventListener("submit", async event => {
  event.preventDefault();
  renderRuntimeContext({});
  $("messages").replaceChildren(el("p", "Start with a question.", "muted"));
  $("answerSources").replaceChildren();
  setTrace("none", "", []);
  invalidateTurn();
  state.sessionId = crypto.randomUUID();
  state.token = $("token").value.trim();
  try {
    await refreshCatalog();
    $("token").value = "";
    setStatus(`Connected · ${state.knowledgeBases.length} knowledge base(s)`);
    await loadBenchmarkHistory();
  } catch (error) { state.token = ""; setStatus(error.message); }
});
$("disconnect").addEventListener("click", () => {
  renderRuntimeContext({});
  invalidateTurn();
  state.token = ""; state.current = null; state.knowledgeBases = []; state.events = [];
  $("token").value = ""; renderCatalog({knowledge_bases: [], providers: []});
  $("messages").replaceChildren(el("p", "Start with a question.", "muted"));
  $("answerSources").replaceChildren();
  setTrace("none", "", []); setStatus("Not connected");
  renderBenchmarkHistory([]);
});
$("kbSelect").addEventListener("change", () => {
  renderRuntimeContext({});
  $("messages").replaceChildren(el("p", "Start with a question.", "muted"));
  $("answerSources").replaceChildren();
  invalidateTurn();
  state.sessionId = crypto.randomUUID();
  setTrace("none", "", []);
  state.current = state.knowledgeBases.find(kb => kb.kb_id === $("kbSelect").value) || null;
  renderDocuments();
  loadBenchmarkHistory();
});

$("newConversation").addEventListener("click", async () => {
  try {
    await request(root() + "/workflow/reset", {method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({schema_version: 1, session_id: state.sessionId})});
    invalidateTurn();
    state.sessionId = crypto.randomUUID();
    renderRuntimeContext({});
    setTrace("none", "", []);
    $("messages").replaceChildren(el("p", "Start with a question.", "muted"));
    $("answerSources").replaceChildren();
  } catch (error) { setStatus(error.message); }
});

$("uploadForm").addEventListener("submit", async event => {
  event.preventDefault();
  const file = $("uploadFile").files[0];
  if (!file || !state.current) { $("jobStatus").textContent = "Connect and choose a file."; return; }
  $("jobStatus").textContent = "Uploading…";
  try {
    const params = new URLSearchParams({name: file.name, request_id: crypto.randomUUID()});
    const job = await request(`${root()}/documents?${params}`, {
      method: "POST", body: await file.arrayBuffer()});
    const saved = await request(`${root()}/jobs/${encodeURIComponent(job.id)}`);
    $("jobStatus").textContent = `Job ${saved.id.slice(0, 12)} · ${saved.status}${saved.error ? ` · ${saved.error}` : ""}`;
    if (saved.status === "ready") { await refreshCatalog(); $("uploadFile").value = ""; }
  } catch (error) { $("jobStatus").textContent = error.message; }
});
$("inspectDocument").addEventListener("click", async () => {
  if (!state.current || $("documentSelect").disabled) return;
  try {
    const doc = await request(`${root()}/documents/${encodeURIComponent($("documentSelect").value)}`);
    $("sourceText").textContent = doc.source;
    $("documentMeta").textContent = `${doc.name} · version ${doc.version_id.slice(0, 12)} · ${doc.chunks.length} chunks`;
    $("chunks").replaceChildren();
    for (const chunk of doc.chunks) {
      const item = el("li", "", "chunk");
      item.append(el("code", `${chunk.id.slice(0, 12)} · [${chunk.start}, ${chunk.end})`),
                  el("p", chunk.text));
      $("chunks").append(item);
    }
  } catch (error) { $("documentMeta").textContent = error.message; }
});

function setTrace(mode, id, events) {
  state.mode = mode; state.traceId = id; state.events = events;
  $("traceMode").textContent = {live: "LIVE", replay: "REPLAY", demo: "DEMO DATA", none: "NO TRACE"}[mode];
  $("traceMode").className = `mode ${mode}`;
  $("traceId").textContent = id || "—";
  $("replayId").value = mode === "demo" ? "" : id;
  renderTrace();
}
function renderTrace() {
  const nodes = new Map();
  for (const event of state.events) {
    if (event.status === "started") nodes.set(event.span_id, {start: event, latest: event});
    else if (nodes.has(event.span_id)) nodes.get(event.span_id).latest = event;
  }
  const list = $("traceTimeline"); list.replaceChildren();
  for (const [id, node] of nodes) {
    let depth = 0, parent = node.start.parent_span_id;
    while (parent && nodes.has(parent) && depth < 5) { depth++; parent = nodes.get(parent).start.parent_span_id; }
    const item = el("li", "", `node ${node.latest.status}`);
    item.style.setProperty("--depth", String(depth));
    const button = el("button", `${stageNames[node.start.stage] || node.start.stage} · ${node.latest.status}${node.latest.elapsed_ms == null ? "" : ` · ${node.latest.elapsed_ms} ms`}`);
    button.type = "button";
    button.addEventListener("click", () => {
      list.querySelectorAll("button").forEach(other => other.classList.remove("selected"));
      button.classList.add("selected");
      $("traceDetail").textContent = JSON.stringify({start: node.start, latest: node.latest}, null, 2);
    });
    item.append(button); list.append(item);
  }
  if (!nodes.size) list.append(el("li", "No observed nodes yet.", "muted"));
  $("traceStatus").textContent = `${state.events.length} actual event(s) · ${state.mode === "demo" ? "sample only" : state.mode}`;
}
function consumeFrame(frame, onResult) {
  const lines = frame.split("\n");
  const kind = lines.find(line => line.startsWith("event: "))?.slice(7);
  const data = lines.find(line => line.startsWith("data: "))?.slice(6);
  if (!kind || !data) return;
  const payload = JSON.parse(data);
  if (kind === "trace") { setTrace("live", payload.trace_id, []); showView("trace"); }
  if (kind === "span") { state.events.push(payload); renderTrace(); }
  if (kind === "result") onResult(payload);
  if (kind === "error") throw Error(payload.code || "Workflow failed");
}
async function streamTurn(body, onResult, isCurrent) {
  const response = await fetch(`${root()}/workflow/stream`, {
    method: "POST", headers: authHeaders({"Content-Type": "application/json"}), body: JSON.stringify(body)});
  if (!response.ok || !response.body) throw Error(`Stream failed (${response.status}).`);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  try {
    while (true) {
      const {value, done} = await reader.read();
      if (!isCurrent()) { await reader.cancel(); return; }
      pending += decoder.decode(value || new Uint8Array(), {stream: !done}).replaceAll("\r\n", "\n");
      let end;
      while ((end = pending.indexOf("\n\n")) !== -1) {
        const frame = pending.slice(0, end); pending = pending.slice(end + 2);
        if (isCurrent()) consumeFrame(frame, onResult);
      }
      if (done) break;
    }
  } finally { reader.releaseLock(); }
}
function renderRuntimeContext(result) {
  const current = result.conversation_state;
  $("conversationPanel").hidden = !current;
  $("conversationState").replaceChildren();
  if (current) {
    $("conversationState").append(el("strong", "Inferred goal · " + current.goal));
    if (current.objects?.length) $("conversationState").append(el("p", current.objects.join(", ")));
    for (const condition of current.user_constraints || []) {
      $("conversationState").append(el("p", condition.name + " · " + condition.value + " · user provided"),
                                     el("blockquote", condition.quote));
    }
    if (current.pending_choice) $("conversationState").append(el("p", current.pending_choice));
  }
  const coverage = result.evidence_coverage;
  const facts = coverage?.facts || [];
  const wording = Array.from(coverage?.user_question || "");
  $("coveragePanel").hidden = !facts.length;
  $("coverageFacts").replaceChildren();
  const labels = {supported: "Evidence found", missing: "Unconfirmed", conflicting: "Sources disagree"};
  for (const fact of facts) {
    const label = fact.reason === "context_limit" ? "Context limit · unconfirmed" : labels[fact.status];
    const span = fact.request_span;
    const valid = span && Number.isInteger(span.start) && Number.isInteger(span.end)
      && span.start >= 0 && span.start < span.end && span.end <= wording.length;
    const title = valid ? wording.slice(span.start, span.end).join("") : "Check without attributed user wording";
    $("coverageFacts").append(el("li", title + " — " + (label || fact.status)));
  }
}
function showAnswer(result) {
  renderRuntimeContext(result);
  message(`Assistant · ${result.status}\n${result.message}`, "assistantMessage");
  $("answerSources").replaceChildren();
  for (const source of result.sources || []) {
    const item = el("section", "", "sourceCard");
    item.append(el("strong", source.document), el("blockquote", source.claim),
                el("code", `[${source.start}, ${source.end})`));
    $("answerSources").append(item);
  }
  if (!(result.sources || []).length) $("answerSources").append(el("p", "No source citation for this turn.", "muted"));
}
$("chatForm").addEventListener("submit", async event => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question || !state.current || !state.token || !state.providers.length) return;
  const body = {schema_version: 1, session_id: state.sessionId, question,
                provider_id: $("providerSelect").value};
  const orderId = $("orderId").value.trim();
  if (orderId) body.order_id = orderId;
  const turn = Symbol("turn");
  state.activeTurn = turn;
  const isCurrent = () => state.activeTurn === turn;
  $("sendQuestion").disabled = true;
  message(`You · ${question}`, "userMessage");
  try {
    await streamTurn(body, showAnswer, isCurrent);
    if (!isCurrent()) return;
    $("question").value = "";
    $("traceStatus").textContent += " · stored for reload";
  } catch (error) { if (!isCurrent()) return; renderRuntimeContext({}); $("answerSources").replaceChildren(); message(`Request failed · ${error.message}`, "errorMessage"); }
  finally { if (isCurrent()) { state.activeTurn = null; $("sendQuestion").disabled = false; } }
});
$("replayForm").addEventListener("submit", async event => {
  event.preventDefault();
  try {
    const id = $("replayId").value.trim();
    if (!/^[0-9a-f]{32}$/.test(id)) throw Error("Enter a 32-character trace ID.");
    const saved = await request(`${root()}/traces/${id}`);
    setTrace("replay", saved.trace_id, saved.events);
    $("traceStatus").textContent += ` · ${saved.status}${saved.truncated ? " · truncated" : ""}`;
  } catch (error) { $("traceStatus").textContent = error.message; }
});
$("demoTrace").addEventListener("click", () => {
  const start = {schema_version: 1, trace_id: "DEMO DATA", sequence: 1, span_id: "sample",
    parent_span_id: null, stage: "workflow", status: "started", at: "sample", elapsed_ms: null,
    metadata: {}};
  setTrace("demo", "DEMO DATA", [start, {...start, sequence: 2, status: "finished", elapsed_ms: 12}]);
});

function renderBenchmarkHistory(runs) {
  state.benchmarkRuns = runs;
  const history = $("benchmarkHistory");
  history.replaceChildren();
  for (const run of runs) {
    const info = run.manifest;
    history.append(el("li", `${run.kind} · ${info.provider_id} · ${info.split} · ${info.run_id.slice(0, 12)}`));
  }
  if (!runs.length) history.append(el("li", "No registered runs for this knowledge base.", "muted"));
  for (const id of ["benchmarkLeft", "benchmarkRight"]) {
    const selector = $(id); selector.replaceChildren();
    for (const run of runs) {
      const option = el("option", `${run.kind} · ${run.manifest.provider_id} · ${run.manifest.run_id.slice(0, 8)}`);
      option.value = run.manifest.run_id; selector.append(option);
    }
    selector.disabled = !runs.length;
  }
  if (runs.length > 1) $("benchmarkRight").selectedIndex = 1;
  $("benchmarkChart").replaceChildren(el("p", "Select compatible runs to see a chart.", "muted"));
  $("benchmarkTable").querySelector("tbody").replaceChildren();
}
async function loadBenchmarkHistory() {
  if (!state.token || !state.current) { renderBenchmarkHistory([]); return; }
  try {
    const data = await request(`${root()}/benchmarks`);
    renderBenchmarkHistory(data.runs || []);
    $("benchmarkStatus").textContent = `${state.benchmarkRuns.length} registered run(s) · local history`;
  } catch (error) {
    renderBenchmarkHistory([]);
    $("benchmarkStatus").textContent = `Benchmark history unavailable: ${error.message}`;
  }
}
function metricValue(value, rate = false) {
  if (value === null || value === undefined) return "not measured";
  return rate ? `${(value * 100).toFixed(1)}%` : String(value);
}
function renderComparison(data) {
  const left = data.left, right = data.right;
  const single = left.manifest.run_id === right.manifest.run_id;
  const fields = [
    ["Routing accuracy", "routing_accuracy", true],
    ["Routing macro-F1", "routing_macro_f1", true],
    ["Task success", "task_success_rate", true],
    ["Citation validity", "citation_valid_rate", true],
    ["Escalation misses", "escalation_misses", false],
    ["Observed input tokens", "observed_input_tokens", false],
    ["Estimated cost USD", "estimated_cost_usd", false]
  ];
  const head = $("benchmarkTable").querySelectorAll("thead th");
  head[1].textContent = `${left.kind} · ${left.manifest.provider_id}`;
  head[2].textContent = single ? "" : `${right.kind} · ${right.manifest.provider_id}`;
  const body = $("benchmarkTable").querySelector("tbody"); body.replaceChildren();
  for (const [label, key, rate] of fields) {
    const row = document.createElement("tr");
    row.append(el("th", label), el("td", metricValue(left.summary[key], rate)),
               el("td", single ? "" : metricValue(right.summary[key], rate)));
    body.append(row);
  }
  const chart = $("benchmarkChart"); chart.replaceChildren();
  for (const [label, key] of fields.slice(0, 3)) {
    const group = el("section", "", "barGroup");
    group.append(el("strong", label));
    for (const run of single ? [left] : [left, right]) {
      const track = el("div", "", "barTrack");
      const bar = el("div", "", `bar ${run.kind === "DEMO DATA" ? "demoBar" : "measuredBar"}`);
      bar.style.width = `${Math.max(0, Math.min(100, (run.summary[key] || 0) * 100))}%`;
      track.append(bar);
      group.append(el("span", `${run.kind} · ${run.manifest.provider_id} · ${metricValue(run.summary[key], true)}`), track);
    }
    chart.append(group);
  }
  $("comparisonStatus").textContent = single
    ? `Single run · ${left.manifest.dataset_id} · ${left.manifest.split}`
    : `Comparable · ${left.manifest.dataset_id} · ${left.manifest.split} · same snapshot/config`;
}
$("compareRuns").addEventListener("click", async () => {
  if (!state.current || !state.benchmarkRuns.length) return;
  const leftId = $("benchmarkLeft").value, rightId = $("benchmarkRight").value;
  try {
    const params = new URLSearchParams({left_id: leftId, right_id: rightId});
    renderComparison(await request(`${root()}/benchmarks/compare?${params}`));
  } catch (error) {
    $("comparisonStatus").textContent = error.message.includes("409")
      ? "Runs differ in dataset, snapshot, split or execution settings (409)." : error.message;
    $("benchmarkChart").replaceChildren();
    $("benchmarkTable").querySelector("tbody").replaceChildren();
  }
});
document.querySelectorAll("[data-export]").forEach(button => button.addEventListener("click", async () => {
  if (!state.current || !state.benchmarkRuns.length) return;
  const id = $("benchmarkLeft").value, format = button.dataset.export;
  try {
    const response = await fetch(`${root()}/benchmarks/${encodeURIComponent(id)}/export?format=${format}`,
                                 {headers: authHeaders()});
    if (!response.ok) throw Error(`Export failed (${response.status}).`);
    const url = URL.createObjectURL(await response.blob());
    const link = document.createElement("a"); link.href = url;
    link.download = `benchmark-${id}.${format === "md" ? "md" : format}`;
    link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (error) { $("comparisonStatus").textContent = error.message; }
}));
