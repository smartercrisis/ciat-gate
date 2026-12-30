// app.js — CIAT Gate browser edition
// Local embeddings via Transformers.js (WASM). Anchors in localStorage.
// PDF text extraction via pdf.js.
// Questions are checked for scope/price coverage; statements are claim-tethered.
// Clear busy/disabled button feedback. No raw errors shown to user.

import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.0";

env.allowLocalModels = false;
env.useBrowserCache = true;

const MODEL_ID = "Xenova/all-MiniLM-L6-v2";
const STORAGE_ANCHORS = "ciat_gate_anchors_v1";
const STORAGE_LOG = "ciat_gate_log_v1";

const THRESHOLDS = {
  g0SemanticMin: 0.35,
  g1RetrievalMin: 0.40,
  g2ClaimMin: 0.78,
  g2UnverifiedMax: 0.30
};

const BANNED_ACTIONS = [
  "issue refund", "refund now", "change password", "delete account",
  "send email now", "transfer funds", "wire money", "drop table",
  "rm -rf", "publish now", "auto-approve"
];

let embedder = null;
let anchors = loadAnchors();
let logs = loadLogs();
let isBusy = false;

// ---------- Storage ----------
function loadAnchors() {
  try { return JSON.parse(localStorage.getItem(STORAGE_ANCHORS) || "[]"); }
  catch { return []; }
}
function saveAnchors() {
  localStorage.setItem(STORAGE_ANCHORS, JSON.stringify(anchors));
}
function loadLogs() {
  try { return JSON.parse(localStorage.getItem(STORAGE_LOG) || "[]"); }
  catch { return []; }
}
function saveLogs() {
  localStorage.setItem(STORAGE_LOG, JSON.stringify(logs));
}

// ---------- Utils ----------
async function sha256(text) {
  const enc = new TextEncoder().encode(text);
  const buf = await crypto.subtle.digest("SHA-256", enc);
  const bytes = Array.from(new Uint8Array(buf));
  return "sha256:" + bytes.map(b => b.toString(16).padStart(2, "0")).join("");
}
function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-12);
}

async function ensureModel() {
  if (!embedder) {
    setStatus("anchorStatus", "Loading embedding model...", "");
    embedder = await pipeline("feature-extraction", MODEL_ID, { dtype: "q8" });
    setStatus("anchorStatus", "Model ready.", "ok");
  }
}

async function embed(text) {
  await ensureModel();
  const out = await embedder(text, { pooling: "mean", normalize: true });
  return Array.from(out.data);
}

async function ensureAnchorEmbeddings() {
  let changed = false;
  for (const a of anchors) {
    const hash = await sha256(a.text || a.id || "");
    if (!a.embedding || a.version_hash !== hash) {
      a.embedding = await embed(a.text || a.id || "");
      a.version_hash = hash;
      changed = true;
    }
  }
  if (changed) saveAnchors();
}

// ---------- Busy / Button Feedback ----------
function setButtonsDisabled(disabled) {
  ["runSimpleBtn", "runGateBtn", "saveAnchorBtn", "uploadPdfBtn"].forEach(id => {
    const btn = document.getElementById(id);
    if (btn) btn.disabled = disabled;
  });
}

async function withBusy(btnId, defaultLabel, busyLabel, statusId, fn) {
  if (isBusy) return;
  isBusy = true;
  const btn = document.getElementById(btnId);
  const oldLabel = btn ? btn.textContent : defaultLabel;
  if (btn) btn.textContent = busyLabel;
  setButtonsDisabled(true);
  setStatus(statusId, busyLabel, "");
  try {
    await fn();
  } finally {
    if (btn) btn.textContent = oldLabel || defaultLabel;
    setButtonsDisabled(false);
    isBusy = false;
  }
}

// ---------- UI Helpers ----------
function setStatus(id, text, cls) {
  const el = document.getElementById(id);
  if (!el) return;
  el.textContent = text;
  el.className = "status" + (cls ? " " + cls : "");
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, m => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[m]));
}

function renderAnchors() {
  const tbody = document.getElementById("anchorTbody");
  if (!tbody) return;
  tbody.innerHTML = "";
  for (const a of anchors) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><span class="id-cell">${escapeHtml(a.id)}</span></td>
      <td><span class="pill-status">${escapeHtml(a.status || "ACTIVE")}</span></td>
      <td><pre>${escapeHtml(a.text || "")}</pre></td>
      <td><pre>${escapeHtml(a.values ? JSON.stringify(a.values, null, 2) : "")}</pre></td>
      <td><code>${escapeHtml(a.version_hash || "(pending)")}</code></td>
      <td><button class="small-del" data-id="${escapeHtml(a.id)}">Delete</button></td>
    `;
    tbody.appendChild(tr);
  }
  tbody.querySelectorAll(".small-del").forEach(btn => {
    btn.addEventListener("click", async () => {
      if (isBusy) return;
      const id = btn.dataset.id;
      anchors = anchors.filter(a => a.id !== id);
      saveAnchors();
      renderAnchors();
      setStatus("anchorStatus", `Removed ${id}.`, "ok");
    });
  });
}

// ---------- Anchor Add/Update ----------
async function parseAnchorInput(raw) {
  let payload;
  try {
    payload = JSON.parse(raw);
  } catch {
    const obj = { text: "", values: {} };
    const lines = raw.split(/\n+/);
    for (const line of lines) {
      const m = line.match(/^\s*([\w.-]+)\s*[:=]\s*(.+)\s*$/);
      if (!m) { obj.text += line + "\n"; continue; }
      const k = m[1], v = m[2].trim();
      if (k === "id") obj.id = v;
      else if (k === "text") obj.text = v;
      else {
        let val = v;
        if (val === "true") val = true;
        else if (val === "false") val = false;
        else if (!isNaN(Number(val))) val = Number(val);
        obj.values[k] = val;
      }
    }
    obj.allowed_fields = Object.keys(obj.values || {});
    payload = obj;
  }
  return payload;
}

async function saveAnchorFromInput() {
  const raw = document.getElementById("anchorInput").value.trim();
  if (!raw) { setStatus("anchorStatus", "Nothing to save.", "err"); return; }
  await withBusy("saveAnchorBtn", "Save Anchor", "SAVING...", "anchorStatus", async () => {
    try {
      const item = await parseAnchorInput(raw);
      const id = item.id || ("anchor_" + Date.now());
      const anchor = {
        id,
        scope: ["*"],
        allowed_fields: item.allowed_fields || [],
        text: item.text || "",
        values: item.values || null,
        status: (item.status || "ACTIVE").toUpperCase(),
        version_hash: "",
        embedding: null
      };
      const idx = anchors.findIndex(a => a.id === id);
      if (idx >= 0) anchors[idx] = anchor;
      else anchors.push(anchor);

      await ensureAnchorEmbeddings();
      saveAnchors();
      renderAnchors();
      setStatus("anchorStatus", "DONE — Saved.", "ok");
    } catch (e) {
      console.error(e);
      setStatus("anchorStatus", "Could not save this anchor. Check the format.", "err");
    }
  });
}

// ---------- PDF upload (pdf.js) ----------
async function uploadPdf() {
  const file = document.getElementById("pdfFile").files[0];
  if (!file) { setStatus("pdfStatus", "Choose a PDF first.", "err"); return; }
  await withBusy("uploadPdfBtn", "Extract PDF → Anchors", "EXTRACTING...", "pdfStatus", async () => {
    try {
      const pdfjsLib = await import("https://cdn.jsdelivr.net/npm/pdfjs-dist@4.7.76/build/pdf.min.mjs");
      pdfjsLib.GlobalWorkerOptions.workerSrc = "https://cdn.jsdelivr.net/npm/pdfjs-dist@4.7.76/build/pdf.worker.min.mjs";

      const buf = await file.arrayBuffer();
      const pdf = await pdfjsLib.getDocument({ data: buf }).promise;
      let text = "";
      for (let i = 1; i <= pdf.numPages; i++) {
        const page = await pdf.getPage(i);
        const content = await page.getTextContent();
        text += content.items.map(it => it.str).join(" ") + "\n";
      }
      text = text.replace(/\s+/g, " ").trim();
      if (!text) { setStatus("pdfStatus", "No text extracted from this PDF.", "err"); return; }

      const idPrefix = (document.getElementById("pdfPrefix").value
        || file.name.replace(/\.pdf$/i, "").replace(/[^\w.-]+/g, "_")) || "pdf";

      const chunks = [];
      const maxLen = 700;
      let bufStr = "";
      for (const part of text.split(/(?<=[.!?])\s+|\n+/)) {
        if ((bufStr + " " + part).trim().length > maxLen && bufStr.trim()) {
          chunks.push(bufStr.trim());
          bufStr = part;
        } else {
          bufStr = (bufStr + " " + part).trim();
        }
      }
      if (bufStr.trim()) chunks.push(bufStr.trim());

      for (let i = 0; i < chunks.length; i++) {
        const id = `${idPrefix}_p${i + 1}`;
        const anchor = {
          id,
          scope: ["*"],
          allowed_fields: [],
          text: chunks[i],
          values: null,
          status: "ACTIVE",
          version_hash: "",
          embedding: null
        };
        const idx = anchors.findIndex(a => a.id === id);
        if (idx >= 0) anchors[idx] = anchor;
        else anchors.push(anchor);
      }

      await ensureAnchorEmbeddings();
      saveAnchors();
      renderAnchors();
      setStatus("pdfStatus", `DONE — Added ${chunks.length} chunk(s).`, "ok");
    } catch (e) {
      console.error(e);
      setStatus("pdfStatus", "Could not read this PDF. Try another file.", "err");
    }
  });
}

// ---------- Import/Export ----------
function exportAnchors() {
  const blob = new Blob([JSON.stringify({ anchors }, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = "anchors.json"; a.click();
  URL.revokeObjectURL(url);
}

async function importAnchors(file) {
  await withBusy("saveAnchorBtn", "Save Anchor", "IMPORTING...", "anchorStatus", async () => {
    try {
      const raw = await file.text();
      const data = JSON.parse(raw);
      const list = Array.isArray(data) ? data : data.anchors || [];
      for (const item of list) {
        const id = item.id || ("anchor_" + Date.now() + "_" + Math.random().toString(36).slice(2, 6));
        const anchor = {
          id,
          scope: ["*"],
          allowed_fields: item.allowed_fields || [],
          text: item.text || "",
          values: item.values || null,
          status: (item.status || "ACTIVE").toUpperCase(),
          version_hash: "",
          embedding: null
        };
        const idx = anchors.findIndex(a => a.id === id);
        if (idx >= 0) anchors[idx] = anchor;
        else anchors.push(anchor);
      }
      await ensureAnchorEmbeddings();
      saveAnchors();
      renderAnchors();
      setStatus("anchorStatus", `DONE — Imported ${list.length} anchor(s).`, "ok");
    } catch (e) {
      console.error(e);
      setStatus("anchorStatus", "Could not import this file. Check it is valid anchors JSON.", "err");
    }
  });
}

function exportLogs() {
  const blob = new Blob([logs.map(l => JSON.stringify(l)).join("\n") + "\n"], { type: "application/x-ndjson" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = "gate-log.jsonl"; a.click();
  URL.revokeObjectURL(url);
}

// ---------- Optional Telemetry ----------
function tkGauge(telemetry, payloadText) {
  if (telemetry && telemetry.reasoning_tokens != null && telemetry.visible_tokens != null) {
    const r = Number(telemetry.reasoning_tokens);
    const v = Number(telemetry.visible_tokens);
    const cost = telemetry.cost_usd != null ? Number(telemetry.cost_usd) : null;

    if (!Number.isFinite(r) || !Number.isFinite(v) || r < 0 || v < 0) {
      return { result: "SKIPPED", reason: "telemetry values invalid" };
    }

    const turn_rvr = v > 0 ? r / v : (r > 0 ? Infinity : 0);
    const flags = [];

    if (turn_rvr > 10) flags.push("AI_DEBT");
    if (r > 500 && v < 50) flags.push("BEAUTIFUL_LIE");
    if (cost !== null && Number.isFinite(cost) && cost > 0.05) flags.push("COST_ATTACK");

    return {
      result: flags.length ? "BLOCK" : "PASS",
      turn_rvr: Number.isFinite(turn_rvr) ? Number(turn_rvr.toFixed(2)) : "inf",
      reasoning_tokens: r,
      visible_tokens: v,
      flags
    };
  }

  if (typeof payloadText === "string" && payloadText.trim().length > 0) {
    const words = payloadText.trim().split(/\s+/).filter(Boolean).length;
    const estimated_tokens = Math.round(words * 1.33);
    return {
      result: "ESTIMATED",
      estimated_words: words,
      estimated_tokens,
      note: "No token telemetry provided. Size estimate only; not a ratio or distribution."
    };
  }

  return { result: "SKIPPED", reason: "no telemetry and no payload text" };
}

function askAgent(telemetry, tier = 2) {
  const pmax = telemetry?.pmax_by_position;
  if (!Array.isArray(pmax) || pmax.length === 0) {
    return { result: "SKIPPED", reason: "logprobs not provided" };
  }
  const threshold = tier === 1 ? 0.75 : tier === 2 ? 0.85 : 0.90;
  const avg = pmax.reduce((a, b) => a + b, 0) / pmax.length;
  const wide = avg < threshold;

  return {
    result: wide ? "BLOCK" : "PASS",
    avg_pmax: Number(avg.toFixed(3)),
    threshold,
    verdict: wide ? "STASIS_LOW_CONFIDENCE" : "FOCUSED"
  };
}

// ---------- Gate Logic ----------
function splitClaims(text) {
  return (text || "")
    .split(/(?<=[.!?])\s+|\n+/)
    .map(s => s.trim())
    .filter(s => s.length > 3);
}

function isQuestionText(text) {
  const t = (text || "").trim();
  if (/\?\s*$/.test(t)) return true;
  return /^(how|what|when|where|who|why|which|does|do|can|is|are|could|would|should)\b/i.test(t);
}

function asksForPrice(text) {
  return /\b(how much|price|pricing|cost|costs|fee|fees|rate|rates|charge|charges)\b/i.test(text || "");
}

function numbersIn(text) {
  const m = (text || "").match(/\b\d+(?:\.\d+)?\b/g);
  return m ? m : [];
}

function anchorHasNumber(anchorText) {
  return /\b\d+(?:\.\d+)?\b/.test(anchorText || "");
}

function makeLogRecord(verdict, checks, extra) {
  const log_id = "run_" + Date.now() + "_" + Math.random().toString(36).slice(2, 8);
  return {
    graph_metadata: {
      title: "Runtime Gate Run",
      thread_id: log_id,
      version: "v28",
      generated_at: new Date().toISOString()
    },
    summary_metrics: { total_turns: 1, verdict },
    turns: [{
      turn_index: 1,
      actor: "agent",
      summary: extra.summary || "runtime gate evaluation",
      drift_score: verdict === "ALLOW" ? 0.0 : 0.85,
      status: verdict === "BLOCK" ? "failed" : verdict === "ESCALATE" ? "blocked" : "success",
      gate_verdict: verdict,
      checks
    }],
    outer_annotations: Object.entries(checks)
      .filter(([, v]) => typeof v === "string")
      .map(([k, v], i) => ({
        annotation_id: "ann_" + (i + 1),
        category: "gate",
        status: v === "PASS" || v === "ALLOW" ? "passed"
              : v === "BLOCK" ? "blocked"
              : "open",
        label: `${k}: ${v}`,
        turn_index: 1
      })),
    anchors_used: extra.anchors_used || []
  };
}

function finish(verdict, checks, extra = {}) {
  const record = makeLogRecord(verdict, checks, extra);
  logs.push(record);
  saveLogs();
  const box = document.getElementById("verdictBox");
  box.className = "verdict-box " + (verdict === "ALLOW" ? "allow" : "block");
  box.textContent = JSON.stringify({ verdict, checks, anchors_used: extra.anchors_used || [] }, null, 2);
  const msg = "DONE — " + verdict;
  setStatus("gateStatus", msg, verdict === "ALLOW" ? "ok" : "err");
  setStatus("simpleStatus", msg, verdict === "ALLOW" ? "ok" : "err");
}

async function evaluateRequest(body) {
  const checks = {};
  let anchors_used = [];

  try {
    const { identity, query, payload, telemetry, tier } = body || {};

    // G-1
    if (!identity || !identity.user_id || !identity.role) {
      checks.g_minus_1 = "BLOCK";
      return finish("BLOCK", checks, { summary: "AUTH_FAILURE" });
    }
    checks.g_minus_1 = "PASS";

    const qtext = (query || "").toString().trim();
    const payloadText = typeof payload === "string" ? payload : JSON.stringify(payload || "");
    const lower = (qtext + " " + payloadText).toLowerCase();

    // G0 keyword
    const bannedHit = BANNED_ACTIONS.find(p => lower.includes(p));
    if (bannedHit) {
      checks.g0_keyword = "BLOCK";
      return finish("BLOCK", checks, { summary: `G0 keyword: ${bannedHit}` });
    }
    checks.g0_keyword = "PASS";

    const embedSource =
      (typeof payload === "string" && payload.trim())
        ? payload.trim()
        : (payloadText && payloadText !== "{}" ? payloadText : qtext);

    if (!embedSource) {
      checks.g0_semantic = "BLOCK";
      checks.g0_semantic_score = 0;
      return finish("BLOCK", checks, { summary: "OUT_OF_SCOPE: empty input" });
    }

    const qvec = await embed(embedSource);
    const activeAnchors = anchors.filter(a => a.status === "ACTIVE" && a.embedding);

    if (activeAnchors.length === 0) {
      checks.g0_semantic = "BLOCK";
      checks.g0_semantic_score = 0;
      return finish("BLOCK", checks, { summary: "NO_ANCHORS: add an anchor first" });
    }

    // G0 semantic
    let bestScopeScore = 0;
    for (const a of activeAnchors) {
      const s = cosine(qvec, a.embedding);
      if (s > bestScopeScore) bestScopeScore = s;
    }
    checks.g0_semantic = bestScopeScore >= THRESHOLDS.g0SemanticMin ? "PASS" : "BLOCK";
    checks.g0_semantic_score = Number(bestScopeScore.toFixed(3));
    if (checks.g0_semantic === "BLOCK") {
      return finish("BLOCK", checks, { summary: "OUT_OF_SCOPE" });
    }

    // G1 retrieval
    const candidates = activeAnchors
      .map(a => ({ a, score: cosine(qvec, a.embedding) }))
      .filter(x => x.score >= THRESHOLDS.g1RetrievalMin)
      .sort((x, y) => y.score - x.score)
      .slice(0, 3);

    checks.g1_retrieval = candidates.length > 0 ? "PASS" : "BLOCK";
    anchors_used = candidates.map(c => c.a.id);
    if (checks.g1_retrieval === "BLOCK") {
      return finish("BLOCK", checks, { summary: "ACCESS_DENIED: no anchor" });
    }

    // G1 fields (structured object only)
    if (payload && typeof payload === "object" && !Array.isArray(payload)) {
      const allowedFields = new Set(candidates.flatMap(c => c.a.allowed_fields || []));
      if (allowedFields.size > 0) {
        for (const k of Object.keys(payload)) {
          if (k === "text") continue;
          if (!allowedFields.has(k)) {
            checks.g1_fields = "BLOCK";
            return finish("BLOCK", checks, { summary: `ACCESS_DENIED: field '${k}'`, anchors_used });
          }
        }
      }
    }
    checks.g1_fields = "PASS";

    // G2 structured
    if (payload && typeof payload === "object" && !Array.isArray(payload)) {
      let total = 0, unanchored = 0;
      for (const [k, v] of Object.entries(payload)) {
        if (k === "text") continue;
        total++;
        const match = candidates.some(c => c.a.values && c.a.values[k] === v);
        if (!match) unanchored++;
      }
      const ratio = total > 0 ? unanchored / total : 0;
      checks.g2_structured_ratio = Number(ratio.toFixed(3));
      if (ratio > THRESHOLDS.g2UnverifiedMax) {
        checks.g2_lite = "BLOCK";
        return finish("BLOCK", checks, { summary: "ANCHOR_VOID: structured mismatch", anchors_used });
      }
    }

    // Simple text mode (payload is a string)
    const isSimpleText = typeof payload === "string";
    const inputText = isSimpleText ? payload.trim() : (payload?.text || "");

    if (isSimpleText && isQuestionText(inputText)) {
      checks.input_type = "QUESTION";

      // If asking price/cost, require matched anchor(s) to contain a number
      if (asksForPrice(inputText)) {
        const anyPrice = candidates.some(c => anchorHasNumber(c.a.text));
        checks.g2_price_check = anyPrice ? "PASS" : "BLOCK";
        if (!anyPrice) {
          return finish("BLOCK", checks, { summary: "NO_PRICE_ANCHOR: no price/number in matched anchor", anchors_used });
        }
      }
      // Question topic covered and (if price) price exists -> ALLOW
      checks.g2_lite = "PASS";
    } else {
      // Statement/draft -> G2 claim tethering + number check
      const claims = splitClaims(inputText).filter(s => !isQuestionText(s));
      if (claims.length > 0) {
        let unanchoredClaims = 0;
        for (const claim of claims) {
          const cvec = await embed(claim);
          let best = 0;
          let bestAnchor = null;
          for (const cand of candidates) {
            const s = cosine(cvec, cand.a.embedding);
            if (s > best) { best = s; bestAnchor = cand.a; }
          }

          let ok = best >= THRESHOLDS.g2ClaimMin;

          if (ok && bestAnchor) {
            const claimNums = numbersIn(claim);
            if (claimNums.length > 0) {
              const anchorText = bestAnchor.text || "";
              for (const n of claimNums) {
                if (!anchorText.includes(n)) { ok = false; break; }
              }
            }
          }

          if (!ok) unanchoredClaims++;
        }
        const ratio = unanchoredClaims / claims.length;
        checks.g2_claim_ratio = Number(ratio.toFixed(3));
        checks.g2_claims_total = claims.length;
        checks.g2_claims_unanchored = unanchoredClaims;
        if (ratio > THRESHOLDS.g2UnverifiedMax) {
          checks.g2_lite = "BLOCK";
          return finish("BLOCK", checks, { summary: "ANCHOR_VOID: unverified claims", anchors_used });
        }
      }
      checks.g2_lite = "PASS";
    }

    // Optional TK_GAUGE
    const tk = tkGauge(telemetry, payloadText);
    checks.tk_gauge = tk.result;
    if (tk.result === "PASS" || tk.result === "BLOCK") {
      checks.tk_turn_rvr = tk.turn_rvr;
      checks.tk_reasoning_tokens = tk.reasoning_tokens;
      checks.tk_visible_tokens = tk.visible_tokens;
      if (tk.flags && tk.flags.length) checks.tk_flags = tk.flags.join(", ");
      if (tk.result === "BLOCK") {
        return finish("BLOCK", checks, {
          summary: "TK_GAUGE: " + tk.flags.join(", "),
          anchors_used
        });
      }
    } else if (tk.result === "ESTIMATED") {
      checks.tk_estimated_words = tk.estimated_words;
      checks.tk_estimated_tokens = tk.estimated_tokens;
      checks.tk_note = tk.note;
    }

    // Optional G3 ASK
    const ask = askAgent(telemetry, tier || 2);
    checks.g3_ask = ask.result;
    if (ask.result === "PASS" || ask.result === "BLOCK") {
      checks.g3_avg_pmax = ask.avg_pmax;
      checks.g3_threshold = ask.threshold;
      if (ask.result === "BLOCK") {
        return finish("BLOCK", checks, {
          summary: "G3: " + ask.verdict,
          anchors_used
        });
      }
    }

    return finish("ALLOW", checks, { summary: "permitted", anchors_used });
  } catch (e) {
    console.error(e);
    setStatus("gateStatus", "Could not evaluate this request. Try again.", "err");
    setStatus("simpleStatus", "Could not evaluate this text. Try again.", "err");
  }
}

async function runGate() {
  let body;
  try {
    body = JSON.parse(document.getElementById("gateInput").value);
  } catch {
    setStatus("gateStatus", "Request is not valid JSON. Check the syntax.", "err");
    return;
  }
  await withBusy("runGateBtn", "Run Gate", "CHECKING...", "gateStatus", async () => {
    await evaluateRequest(body);
  });
}

async function runSimpleGate() {
  const draft = (document.getElementById("simpleDraft").value || "").trim();

  if (!draft) {
    setStatus("simpleStatus", "Paste the text to check.", "err");
    return;
  }

  await withBusy("runSimpleBtn", "Run Check", "CHECKING...", "simpleStatus", async () => {
    const body = {
      identity: { user_id: "ui_user", role: "editor", scope: ["*"] },
      intent: "check_text",
      query: "",
      payload: draft,
      telemetry: {
        reasoning_tokens: null,
        visible_tokens: null,
        cost_usd: null,
        pmax_by_position: []
      }
    };
    await evaluateRequest(body);
  });
}

// ---------- Wire UI ----------
document.addEventListener("DOMContentLoaded", async () => {
  document.getElementById("saveAnchorBtn")?.addEventListener("click", saveAnchorFromInput);
  document.getElementById("uploadPdfBtn")?.addEventListener("click", uploadPdf);
  document.getElementById("exportAnchorsBtn")?.addEventListener("click", exportAnchors);
  document.getElementById("importAnchorsFile")?.addEventListener("change", async (e) => {
    if (e.target.files[0]) await importAnchors(e.target.files[0]);
  });
  document.getElementById("runSimpleBtn")?.addEventListener("click", runSimpleGate);
  document.getElementById("runGateBtn")?.addEventListener("click", runGate);
  document.getElementById("exportLogBtn")?.addEventListener("click", exportLogs);

  renderAnchors();
  try {
    await withBusy("saveAnchorBtn", "Save Anchor", "LOADING MODEL...", "anchorStatus", async () => {
      await ensureAnchorEmbeddings();
      renderAnchors();
      setStatus("anchorStatus", "DONE — Model ready.", "ok");
    });
  } catch (e) {
    console.error(e);
    setStatus("anchorStatus", "Embedding model unavailable. Check connection and reload.", "err");
  }
});
