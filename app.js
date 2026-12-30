// app.js — CIAT Gate browser edition (v12)
// Calibration modes:
//   BROAD  = topic match (semantic + 1-2 keywords), good for long text / questions
//   STRICT = full keyword coverage + number verification, good for factual claims
// Auto re-embeds old anchors (EMBED_VERSION bump).
// Lazy-loads Transformers.js only on click.

const MODEL_ID = "Xenova/all-MiniLM-L6-v2";
const EMBED_VERSION = "v2";
const STORAGE_ANCHORS = "ciat_gate_anchors_v1";
const STORAGE_LOG = "ciat_gate_log_v1";
const STORAGE_MODE = "ciat_gate_mode_v1";

const THRESHOLDS = {
  g0SemanticMin: 0.30,
  g1RetrievalMin: 0.40,
  semanticStrong: 0.72
};

const BANNED_ACTIONS = [
  "issue refund", "refund now", "change password", "delete account",
  "send email now", "transfer funds", "wire money", "drop table",
  "rm -rf", "publish now", "auto-approve"
];

const STOPWORDS = new Set([
  "the","and","for","that","this","with","from","have","has","had","was","were",
  "are","is","been","being","will","would","could","should","can","may","might",
  "must","shall","not","but","what","when","where","who","why","how","which",
  "does","did","done","doing","any","much","many","about","into","over","under",
  "between","during","after","before","above","below","again","further","then",
  "once","here","there","all","both","each","few","more","most","other","some",
  "such","only","own","same","than","too","very","just","now","app","application",
  "product","products","use","used","using","get","make","know","tell","give",
  "want","need","ask","or","to","in","at","on","of","by","as","it","be","we",
  "us","our","your","my","his","her","its","they","them","their","he","she",
  "you","me","if","so","no","yes","up","out","off","per","via","vs","amp"
]);

const BRAND_TOKENS = new Set(["smartercrisis", "smarter", "crisis"]);

const KEYWORD_CANON = {
  offer: "service", offers: "service", provide: "service", provides: "service",
  provided: "service", providing: "service", service: "service", services: "service",
  consult: "service", consulting: "service", consultant: "service", consultants: "service",
  governance: "governance", govern: "governance", compliance: "governance",
  gate: "gate", gates: "gate", runtime: "gate", enforcement: "gate",
  deterministic: "deterministic", determinism: "deterministic",
  agent: "agent", agents: "agent", ai: "agent"
};

let pipelineFn = null;
let envObj = null;
let transformersPromise = null;
let embedder = null;
let modelLoadingPromise = null;

let anchors = loadAnchors();
let logs = loadLogs();
let matchMode = loadMode(); // "broad" | "strict"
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
function loadMode() {
  const m = localStorage.getItem(STORAGE_MODE);
  return m === "strict" ? "strict" : "broad";
}
function saveMode() {
  localStorage.setItem(STORAGE_MODE, matchMode);
}

// ---------- Utils ----------
function normalizeBrand(text) {
  return String(text || "").replace(/smarter\s+crisis/gi, "smartercrisis");
}

function stripBrandForEmbedding(text) {
  return normalizeBrand(text)
    .replace(/\bsmartercrisis\b/gi, "thecompany")
    .trim();
}

async function sha256(text) {
  const enc = new TextEncoder().encode(text);
  const buf = await crypto.subtle.digest("SHA-256", enc);
  const bytes = Array.from(new Uint8Array(buf));
  return "sha256:" + bytes.map(b => b.toString(16).padStart(2, "0")).join("");
}

async function anchorHash(text) {
  return sha256(EMBED_VERSION + "|" + normalizeBrand(text || ""));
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

function tokenize(text) {
  return normalizeBrand(text)
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .split(/\s+/)
    .filter(t => t.length >= 3 && !STOPWORDS.has(t) && !BRAND_TOKENS.has(t));
}

function stripSuffix(word) {
  return word.replace(/(ing|ed|es|s)$/, "");
}

function canonical(word) {
  return KEYWORD_CANON[word] || word;
}

function tokensMatch(a, b) {
  if (a === b) return true;
  const ca = canonical(a);
  const cb = canonical(b);
  if (ca === cb) return true;
  const sa = stripSuffix(a), sb = stripSuffix(b);
  if (sa.length >= 3 && sa === sb) return true;
  if (a.length >= 4 && b.length >= 4 && (a.startsWith(b) || b.startsWith(a))) return true;
  return false;
}

function tokenCoverage(claimText, anchorText) {
  const c = [...new Set(tokenize(claimText))];
  const a = tokenize(anchorText);
  if (c.length === 0) return { total: 0, matched: 0, unmatched: [], ratio: 1 };
  const unmatched = [];
  let matched = 0;
  for (const ct of c) {
    if (a.some(at => tokensMatch(ct, at))) matched++;
    else unmatched.push(ct);
  }
  return { total: c.length, matched, unmatched, ratio: matched / c.length };
}

function extractNumbers(text) {
  const clean = String(text || "").replace(/\b\d+(?:[.,]\d+)?\s*%/g, " ");
  const m = clean.match(/\b\d+(?:[.,]\d+)?\b/g);
  return m ? m.map(x => x.replace(",", ".")) : [];
}

// ---------- Lazy Model Loading ----------
async function loadTransformers() {
  if (pipelineFn) return;
  if (!transformersPromise) {
    transformersPromise = import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.0");
  }
  const mod = await transformersPromise;
  envObj = mod.env;
  envObj.allowLocalModels = false;
  envObj.useBrowserCache = true;
  pipelineFn = mod.pipeline;
}

async function ensureModel() {
  if (embedder) return;
  if (modelLoadingPromise) {
    await modelLoadingPromise;
    return;
  }
  modelLoadingPromise = (async () => {
    await loadTransformers();
    embedder = await pipelineFn("feature-extraction", MODEL_ID, { dtype: "q8" });
  })();
  try {
    await modelLoadingPromise;
  } finally {
    modelLoadingPromise = null;
  }
}

async function embed(text) {
  await ensureModel();
  const clean = stripBrandForEmbedding(text);
  const out = await embedder(clean, { pooling: "mean", normalize: true });
  return Array.from(out.data);
}

async function ensureAnchorEmbeddings() {
  let changed = false;
  for (const a of anchors) {
    const cleanText = normalizeBrand(a.text || a.id || "");
    const hash = await anchorHash(cleanText);
    if (!a.embedding || a.version_hash !== hash) {
      a.embedding = await embed(cleanText);
      a.version_hash = hash;
      changed = true;
    }
  }
  if (changed) saveAnchors();
  return changed;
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

function updateModeButtons() {
  const broad = document.getElementById("modeBroadBtn");
  const strict = document.getElementById("modeStrictBtn");
  if (broad) broad.classList.toggle("active", matchMode === "broad");
  if (strict) strict.classList.toggle("active", matchMode === "strict");
}

const ACTION_BUTTONS = ["runSimpleBtn", "runGateBtn", "saveAnchorBtn", "uploadPdfBtn"];

function setButtonsDisabled(disabled) {
  ACTION_BUTTONS.forEach(id => {
    const btn = document.getElementById(id);
    if (btn) btn.disabled = disabled;
  });
}

async function withBusy(btnId, busyLabel, statusId, fn) {
  if (isBusy) return;
  isBusy = true;
  const btn = document.getElementById(btnId);
  const oldLabel = btn ? btn.textContent : "";
  if (btn) {
    btn.textContent = busyLabel;
    btn.disabled = true;
  }
  setStatus(statusId, busyLabel, "");
  try {
    await fn();
  } finally {
    if (btn) {
      btn.textContent = oldLabel;
      btn.disabled = false;
    }
    isBusy = false;
  }
}

function renderAnchors() {
  const tbody = document.getElementById("anchorTbody");
  if (!tbody) return;
  tbody.innerHTML = "";
  if (anchors.length === 0) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td colspan="6"><span style="color:var(--muted-soft)">No anchors saved yet. Paste one below and tap Save Anchor.</span></td>`;
    tbody.appendChild(tr);
    return;
  }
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
      setStatus("anchorStatus", `DONE — Removed ${id}.`, "ok");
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
  if (!raw) { setStatus("anchorStatus", "Paste anchor JSON or text first.", "err"); return; }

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

    saveAnchors();
    renderAnchors();
    setStatus("anchorStatus", "DONE — Saved. Loading model to embed...", "ok");

    withBusy("saveAnchorBtn", "EMBEDDING...", "anchorStatus", async () => {
      try {
        await ensureAnchorEmbeddings();
        saveAnchors();
        renderAnchors();
        setStatus("anchorStatus", "DONE — Saved & embedded.", "ok");
      } catch (e) {
        console.error(e);
        setStatus("anchorStatus", "Saved (embedding failed — check connection).", "err");
      }
    });
  } catch (e) {
    console.error(e);
    setStatus("anchorStatus", "Could not save anchor. Check format.", "err");
  }
}

// ---------- PDF upload ----------
async function uploadPdf() {
  const file = document.getElementById("pdfFile").files[0];
  if (!file) { setStatus("pdfStatus", "Choose a PDF first.", "err"); return; }
  await withBusy("uploadPdfBtn", "EXTRACTING...", "pdfStatus", async () => {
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

      saveAnchors();
      renderAnchors();
      setStatus("pdfStatus", `DONE — Added ${chunks.length} chunk(s). Embedding...`, "ok");

      await ensureAnchorEmbeddings();
      saveAnchors();
      renderAnchors();
      setStatus("pdfStatus", `DONE — Added & embedded ${chunks.length} chunk(s).`, "ok");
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
    saveAnchors();
    renderAnchors();
    setStatus("anchorStatus", `DONE — Imported ${list.length} anchor(s). Embedding...`, "ok");

    await ensureAnchorEmbeddings();
    saveAnchors();
    renderAnchors();
    setStatus("anchorStatus", `DONE — Imported & embedded ${list.length} anchor(s).`, "ok");
  } catch (e) {
    console.error(e);
    setStatus("anchorStatus", "Could not import file. Check anchors JSON.", "err");
  }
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
      note: "No token telemetry provided. Size estimate only."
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

// ---------- Claim Checking ----------
function splitClaims(text) {
  return (text || "")
    .split(/(?<=[.!?])\s+|\n+/)
    .map(s => s.trim())
    .filter(s => s.length > 3);
}

function isGrounded(sim, cov, mode) {
  if (mode === "strict") {
    if (cov.total === 0) return sim >= THRESHOLDS.semanticStrong;
    return cov.unmatched.length === 0;
  }
  // broad / topic mode
  if (sim >= THRESHOLDS.semanticStrong) return true;
  if (sim >= 0.40 && cov.matched >= 1) return true;
  if (sim >= 0.20 && cov.matched >= 2) return true;
  return false;
}

async function checkClaim(claim, activeAnchors, mode) {
  const cleanClaim = normalizeBrand(claim);
  const cvec = await embed(cleanClaim);

  let best = null;
  for (const a of activeAnchors) {
    const s = cosine(cvec, a.embedding);
    const cov = tokenCoverage(cleanClaim, normalizeBrand(a.text || ""));
    const grounded = isGrounded(s, cov, mode);
    const score = grounded ? 2 + s + cov.ratio : s + cov.ratio * 0.5;
    if (!best || score > best.score) {
      best = { a, sim: s, cov, grounded, score };
    }
  }

  if (!best) {
    return {
      claim, ok: false, score: 0, keyword_overlap: 0, keyword_coverage: 0,
      unmatched: [], anchor: null, reason: "no anchors", mode
    };
  }

  const sim = best.sim;
  const cov = best.cov;
  let ok = best.grounded;
  let reason = "";

  if (mode === "strict") {
    if (cov.total === 0) {
      reason = `strict: no content keywords, semantic ${sim.toFixed(3)}`;
    } else if (cov.unmatched.length === 0) {
      reason = `strict: all ${cov.total} keywords matched, semantic ${sim.toFixed(3)}`;
    } else {
      reason = `strict: unmatched keywords: ${cov.unmatched.join(", ")}`;
    }
  } else {
    reason = ok
      ? `broad: semantic ${sim.toFixed(3)}, keyword overlap ${cov.matched}`
      : `broad: semantic ${sim.toFixed(3)}, keyword overlap ${cov.matched}`;
  }

  if (ok) {
    const nums = extractNumbers(cleanClaim);
    if (nums.length > 0) {
      const blob = normalizeBrand(
        (best.a.text || "") + " " + JSON.stringify(best.a.values || {})
      );
      for (const n of nums) {
        if (!blob.includes(n)) {
          ok = false;
          reason = `number ${n} not found in anchor ${best.a.id}`;
          break;
        }
      }
    }
  }

  return {
    claim,
    ok,
    score: Number(sim.toFixed(3)),
    keyword_overlap: cov.matched,
    keyword_coverage: Number(cov.ratio.toFixed(2)),
    unmatched: cov.unmatched,
    anchor: best.a.id,
    reason,
    mode
  };
}

// ---------- Gate Logic ----------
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
      status: verdict === "BLOCK" ? "failed" : "success",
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
  box.textContent = JSON.stringify({
    verdict,
    mode: matchMode,
    summary: extra.summary || "",
    checks,
    details: extra.details || [],
    anchors_used: extra.anchors_used || []
  }, null, 2);
  const msg = "DONE — " + verdict;
  setStatus("gateStatus", msg, verdict === "ALLOW" ? "ok" : "err");
  setStatus("simpleStatus", msg, verdict === "ALLOW" ? "ok" : "err");
}

async function evaluateRequest(body) {
  const checks = {};
  let anchors_used = [];
  let details = [];

  try {
    const { identity, query, payload, telemetry, tier } = body || {};

    if (!identity || !identity.user_id || !identity.role) {
      checks.g_minus_1 = "BLOCK";
      return finish("BLOCK", checks, { summary: "AUTH_FAILURE" });
    }
    checks.g_minus_1 = "PASS";
    checks.match_mode = matchMode;

    const qtext = normalizeBrand((query || "").toString().trim());
    const payloadText = typeof payload === "string" ? payload : JSON.stringify(payload || "");
    const lower = normalizeBrand(qtext + " " + payloadText).toLowerCase();

    const bannedHit = BANNED_ACTIONS.find(p => lower.includes(p));
    if (bannedHit) {
      checks.g0_keyword = "BLOCK";
      return finish("BLOCK", checks, { summary: `G0 keyword: ${bannedHit}` });
    }
    checks.g0_keyword = "PASS";

    const embedSource = normalizeBrand(
      (typeof payload === "string" && payload.trim())
        ? payload.trim()
        : (payloadText && payloadText !== "{}" ? payloadText : qtext)
    );

    if (!embedSource) {
      checks.g0_semantic = "BLOCK";
      checks.g0_semantic_score = 0;
      return finish("BLOCK", checks, { summary: "Empty input" });
    }

    // Ensure anchors are embedded with current EMBED_VERSION
    if (anchors.some(a => a.status === "ACTIVE" && !a.embedding)) {
      setStatus("simpleStatus", "EMBEDDING ANCHORS...", "");
      setStatus("gateStatus", "EMBEDDING ANCHORS...", "");
      await ensureAnchorEmbeddings();
      saveAnchors();
      renderAnchors();
    } else {
      const changed = await ensureAnchorEmbeddings();
      if (changed) renderAnchors();
    }

    const qvec = await embed(embedSource);
    const activeAnchors = anchors.filter(a => a.status === "ACTIVE" && a.embedding);

    if (activeAnchors.length === 0) {
      checks.g0_semantic = "BLOCK";
      checks.g0_semantic_score = 0;
      return finish("BLOCK", checks, { summary: "No anchors saved yet" });
    }

    // G0 hybrid: semantic OR at least 1 keyword match
    let bestScore = 0;
    let g0Pass = false;
    for (const a of activeAnchors) {
      const s = cosine(qvec, a.embedding);
      const cov = tokenCoverage(embedSource, normalizeBrand(a.text || ""));
      if (s > bestScore) bestScore = s;
      if (s >= THRESHOLDS.g0SemanticMin || cov.matched >= 1) g0Pass = true;
    }
    checks.g0_semantic = g0Pass ? "PASS" : "BLOCK";
    checks.g0_semantic_score = Number(bestScore.toFixed(3));
    if (checks.g0_semantic === "BLOCK") {
      return finish("BLOCK", checks, { summary: `Out of scope (semantic ${checks.g0_semantic_score}, no keyword match)` });
    }

    // G1 hybrid
    const candidates = activeAnchors
      .map(a => {
        const s = cosine(qvec, a.embedding);
        const cov = tokenCoverage(embedSource, normalizeBrand(a.text || ""));
        return { a, score: s, cov };
      })
      .filter(x => x.score >= THRESHOLDS.g1RetrievalMin || x.cov.matched >= 1)
      .sort((x, y) => (y.cov.ratio + y.score) - (x.cov.ratio + x.score))
      .slice(0, 5);

    checks.g1_retrieval = candidates.length > 0 ? "PASS" : "BLOCK";
    anchors_used = candidates.map(c => c.a.id);
    if (checks.g1_retrieval === "BLOCK") {
      return finish("BLOCK", checks, { summary: `Out of scope (below ${THRESHOLDS.g1RetrievalMin})` });
    }

    if (payload && typeof payload === "object" && !Array.isArray(payload)) {
      const allowedFields = new Set(candidates.flatMap(c => c.a.allowed_fields || []));
      if (allowedFields.size > 0) {
        for (const k of Object.keys(payload)) {
          if (k === "text") continue;
          if (!allowedFields.has(k)) {
            checks.g1_fields = "BLOCK";
            return finish("BLOCK", checks, { summary: `Field '${k}' not allowed`, anchors_used });
          }
        }
      }
    }
    checks.g1_fields = "PASS";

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
      if (ratio > 0.30) {
        checks.g2_lite = "BLOCK";
        return finish("BLOCK", checks, { summary: "Structured value mismatch", anchors_used });
      }
    }

    const textToCheck = typeof payload === "string" ? payload : (payload?.text || embedSource);
    const claims = splitClaims(textToCheck);
    if (claims.length === 0) claims.push(textToCheck);

    let unanchored = 0;
    for (const claim of claims) {
      const res = await checkClaim(claim, activeAnchors, matchMode);
      details.push(res);
      if (!res.ok) unanchored++;
    }

    const ratio = unanchored / claims.length;
    checks.g2_claim_ratio = Number(ratio.toFixed(3));
    checks.g2_claims_total = claims.length;
    checks.g2_claims_unanchored = unanchored;
    if (ratio > 0.30) {
      checks.g2_lite = "BLOCK";
      const firstFail = details.find(d => !d.ok);
      return finish("BLOCK", checks, {
        summary: `Unverified: "${firstFail?.claim}" (${firstFail?.reason})`,
        details,
        anchors_used
      });
    }
    checks.g2_lite = "PASS";

    const tk = tkGauge(telemetry, payloadText);
    checks.tk_gauge = tk.result;
    if (tk.result === "PASS" || tk.result === "BLOCK") {
      checks.tk_turn_rvr = tk.turn_rvr;
      checks.tk_reasoning_tokens = tk.reasoning_tokens;
      checks.tk_visible_tokens = tk.visible_tokens;
      if (tk.flags && tk.flags.length) checks.tk_flags = tk.flags.join(", ");
      if (tk.result === "BLOCK") {
        return finish("BLOCK", checks, { summary: "TK_GAUGE: " + tk.flags.join(", "), details, anchors_used });
      }
    } else if (tk.result === "ESTIMATED") {
      checks.tk_estimated_words = tk.estimated_words;
      checks.tk_estimated_tokens = tk.estimated_tokens;
      checks.tk_note = tk.note;
    }

    const ask = askAgent(telemetry, tier || 2);
    checks.g3_ask = ask.result;
    if (ask.result === "PASS" || ask.result === "BLOCK") {
      checks.g3_avg_pmax = ask.avg_pmax;
      checks.g3_threshold = ask.threshold;
      if (ask.result === "BLOCK") {
        return finish("BLOCK", checks, { summary: "G3: " + ask.verdict, details, anchors_used });
      }
    }

    return finish("ALLOW", checks, { summary: "Grounded in active anchors", details, anchors_used });
  } catch (e) {
    console.error(e);
    const msg = "Could not evaluate. Check connection and try again.";
    setStatus("gateStatus", msg, "err");
    setStatus("simpleStatus", msg, "err");
  }
}

async function runGate() {
  let body;
  try {
    body = JSON.parse(document.getElementById("gateInput").value);
  } catch {
    setStatus("gateStatus", "Request is not valid JSON.", "err");
    return;
  }
  await withBusy("runGateBtn", "CHECKING...", "gateStatus", async () => {
    await evaluateRequest(body);
  });
}

async function runSimpleGate() {
  const draft = (document.getElementById("simpleDraft").value || "").trim();
  if (!draft) { setStatus("simpleStatus", "Paste text to check.", "err"); return; }

  await withBusy("runSimpleBtn", "CHECKING...", "simpleStatus", async () => {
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
  document.getElementById("modeBroadBtn")?.addEventListener("click", () => {
    matchMode = "broad";
    saveMode();
    updateModeButtons();
  });
  document.getElementById("modeStrictBtn")?.addEventListener("click", () => {
    matchMode = "strict";
    saveMode();
    updateModeButtons();
  });

  document.getElementById("saveAnchorBtn")?.addEventListener("click", saveAnchorFromInput);
  document.getElementById("uploadPdfBtn")?.addEventListener("click", uploadPdf);
  document.getElementById("exportAnchorsBtn")?.addEventListener("click", exportAnchors);
  document.getElementById("importAnchorsFile")?.addEventListener("change", async (e) => {
    if (e.target.files[0]) await importAnchors(e.target.files[0]);
  });
  document.getElementById("runSimpleBtn")?.addEventListener("click", runSimpleGate);
  document.getElementById("runGateBtn")?.addEventListener("click", runGate);
  document.getElementById("exportLogBtn")?.addEventListener("click", exportLogs);

  updateModeButtons();
  renderAnchors();
  setStatus("simpleStatus", "READY", "ok");
  setStatus("anchorStatus", "READY", "ok");
});
