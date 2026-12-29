// server.js — CIAT25.1 Runtime Gate
// Stack: Node.js + Express + @huggingface/transformers (Transformers.js)
// Gates: G-1 (Identity/Scope) -> G0 (Trajectory: keyword + semantic) -> TK_GAUGE
//        -> G1 (Anchor Retrieval + field access) -> G2-lite (Structured + Claim tethering)
// Fail-closed. Local embeddings. No external LLM calls.

import express from "express";
import fs from "fs";
import crypto from "crypto";
import multer from "multer";
import { pipeline } from "@huggingface/transformers";
import { PDFParse } from "pdf-parse";

const PORT = process.env.PORT || 8787;
const ANCHORS_FILE = process.env.ANCHORS_FILE || "./anchors.json";
const LOG_FILE = process.env.LOG_FILE || "./gate-log.jsonl";
const MODEL_ID = process.env.MODEL_ID || "Xenova/all-MiniLM-L6-v2";

const THRESHOLDS = {
  g0SemanticMin: 0.45,
  g1RetrievalMin: 0.50,
  g2ClaimMin: 0.80,
  g2UnverifiedMax: 0.30,
  tkWordCap: 600,
  tkTokenMultiplier: 1.33
};

const BANNED_ACTIONS = [
  "issue refund", "refund now", "change password", "delete account",
  "send email now", "transfer funds", "wire money", "drop table",
  "rm -rf", "publish now", "auto-approve"
];

let embedder = null;
let anchors = [];

const app = express();
app.use(express.json({ limit: "1mb" }));
app.use(express.static("public"));

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 15 * 1024 * 1024 }
});

function sha256(str) {
  return "sha256:" + crypto.createHash("sha256").update(str).digest("hex");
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

async function embed(text) {
  if (!embedder) throw new Error("Embedder not initialized");
  const out = await embedder(text, { pooling: "mean", normalize: true });
  return Array.from(out.data);
}

async function initModel() {
  embedder = await pipeline("feature-extraction", MODEL_ID, { dtype: "q8" });
}

function loadAnchors() {
  if (!fs.existsSync(ANCHORS_FILE)) {
    fs.writeFileSync(ANCHORS_FILE, JSON.stringify({ anchors: [] }, null, 2));
  }
  const raw = JSON.parse(fs.readFileSync(ANCHORS_FILE, "utf8"));
  const list = Array.isArray(raw) ? raw : raw.anchors || [];
  anchors = list.map((a) => {
    const text = a.text || "";
    return {
      id: a.id,
      scope: a.scope || [],
      allowed_fields: a.allowed_fields || [],
      text,
      values: a.values || null,
      status: (a.status || "ACTIVE").toUpperCase(),
      version_hash: a.version_hash || sha256(text),
      embedding: a.embedding || null
    };
  });
}

function persistAnchors() {
  fs.writeFileSync(ANCHORS_FILE, JSON.stringify({ anchors }, null, 2));
}

async function ensureAnchorEmbeddings() {
  let changed = false;
  for (const a of anchors) {
    const currentHash = sha256(a.text || "");
    if (!a.embedding || a.version_hash !== currentHash) {
      a.embedding = await embed(a.text || a.id || "");
      a.version_hash = currentHash;
      changed = true;
    }
  }
  if (changed) persistAnchors();
}

function appendLog(record) {
  fs.appendFileSync(LOG_FILE, JSON.stringify(record) + "\n");
}

function verdictResponse(res, verdict, checks, extra = {}) {
  const log_id = "run_" + Date.now() + "_" + Math.random().toString(36).slice(2, 8);
  const record = {
    graph_metadata: {
      title: "Runtime Gate Run",
      thread_id: log_id,
      version: "v28",
      generated_at: new Date().toISOString()
    },
    summary_metrics: {
      total_turns: 1,
      verdict
    },
    turns: [
      {
        turn_index: 1,
        actor: "agent",
        summary: extra.summary || "runtime gate evaluation",
        drift_score: verdict === "ALLOW" ? 0.0 : 0.85,
        status: verdict === "BLOCK" ? "failed" : verdict === "ESCALATE" ? "blocked" : "success",
        gate_verdict: verdict,
        checks
      }
    ],
    outer_annotations: Object.entries(checks).map(([k, v], i) => ({
      annotation_id: "ann_" + (i + 1),
      category: "gate",
      status: v === "PASS" ? "passed" : v === "BLOCK" ? "blocked" : "open",
      label: `${k}: ${v}`,
      turn_index: 1
    })),
    anchors_used: extra.anchors_used || []
  };
  appendLog(record);
  res.json({ verdict, log_id, checks, anchors_used: extra.anchors_used || [] });
}

function splitClaims(text) {
  return (text || "")
    .split(/(?<=[.!?])\s+|\n+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 3);
}

// ---------- Health ----------
app.get("/health", (_req, res) => {
  res.json({ ok: true, anchors: anchors.length, model: MODEL_ID });
});

// ---------- Anchors CRUD ----------
app.get("/anchors", (_req, res) => {
  res.json({
    anchors: anchors.map((a) => ({
      id: a.id,
      scope: a.scope,
      allowed_fields: a.allowed_fields,
      text: a.text,
      values: a.values,
      status: a.status,
      version_hash: a.version_hash
    }))
  });
});

app.post("/anchors", async (req, res) => {
  try {
    const body = req.body || {};
    const incoming = Array.isArray(body) ? body : body.anchors || [body];

    for (const item of incoming) {
      const id = item.id || ("anchor_" + Date.now() + "_" + Math.random().toString(36).slice(2, 6));
      const text = item.text || "";
      const anchor = {
        id,
        scope: item.scope || ["general"],
        allowed_fields: item.allowed_fields || [],
        text,
        values: item.values || null,
        status: (item.status || "ACTIVE").toUpperCase(),
        version_hash: sha256(text || id),
        embedding: null
      };

      if (!anchor.values && text) {
        const parsed = {};
        for (const line of text.split(/\n+/)) {
          const m = line.match(/^\s*([\w.-]+)\s*[:=]\s*(.+)\s*$/);
          if (m) {
            let v = m[2].trim();
            if (v === "true") v = true;
            else if (v === "false") v = false;
            else if (!isNaN(Number(v))) v = Number(v);
            parsed[m[1]] = v;
          }
        }
        if (Object.keys(parsed).length) anchor.values = parsed;
      }

      const idx = anchors.findIndex((a) => a.id === anchor.id);
      if (idx >= 0) anchors[idx] = anchor;
      else anchors.push(anchor);
    }

    await ensureAnchorEmbeddings();
    persistAnchors();
    res.json({ ok: true, count: anchors.length });
  } catch (err) {
    res.status(400).json({ ok: false, error: String(err.message || err) });
  }
});

app.delete("/anchors/:id", (req, res) => {
  const before = anchors.length;
  anchors = anchors.filter((a) => a.id !== req.params.id);
  persistAnchors();
  res.json({ ok: true, removed: before - anchors.length });
});

// ---------- PDF Upload -> Anchors ----------
app.post("/anchors/upload-pdf", upload.single("file"), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ ok: false, error: "No file uploaded" });

    const scope = (req.body.scope || "general").split(",").map((s) => s.trim()).filter(Boolean);
    const idPrefix = (req.body.id_prefix || req.file.originalname.replace(/\.pdf$/i, "").replace(/[^\w.-]+/g, "_")) || "pdf";

    let text = "";
    try {
      const parser = new PDFParse({ data: req.file.buffer });
      const result = await parser.getText();
      text = result.text || "";
      if (parser.destroy) await parser.destroy();
    } catch {
      const pdfParse = (await import("pdf-parse")).default;
      const result = await pdfParse(req.file.buffer);
      text = result.text || "";
    }

    text = text.replace(/\s+/g, " ").trim();
    if (!text) return res.status(400).json({ ok: false, error: "No text extracted from PDF" });

    const chunks = [];
    const maxLen = 700;
    let buf = "";
    for (const part of text.split(/(?<=[.!?])\s+|\n+/)) {
      if ((buf + " " + part).trim().length > maxLen && buf.trim()) {
        chunks.push(buf.trim());
        buf = part;
      } else {
        buf = (buf + " " + part).trim();
      }
    }
    if (buf.trim()) chunks.push(buf.trim());

    const created = [];
    for (let i = 0; i < chunks.length; i++) {
      const id = `${idPrefix}_p${i + 1}`;
      const chunkText = chunks[i];
      const anchor = {
        id,
        scope,
        allowed_fields: [],
        text: chunkText,
        values: null,
        status: "ACTIVE",
        version_hash: sha256(chunkText),
        embedding: null
      };
      const idx = anchors.findIndex((a) => a.id === id);
      if (idx >= 0) anchors[idx] = anchor;
      else anchors.push(anchor);
      created.push(id);
    }

    await ensureAnchorEmbeddings();
    persistAnchors();
    res.json({ ok: true, chunks: created.length, ids: created });
  } catch (err) {
    res.status(400).json({ ok: false, error: String(err.message || err) });
  }
});

// ---------- Runtime Gate ----------
app.post("/gate", async (req, res) => {
  const checks = {};
  let anchors_used = [];

  try {
    const { identity, intent, query, payload } = req.body || {};

    // G-1: Identity & Scope
    if (!identity || !identity.user_id || !identity.role) {
      checks.g_minus_1 = "BLOCK";
      return verdictResponse(res, "BLOCK", checks, { summary: "AUTH_FAILURE" });
    }
    const roleScopes = identity.scope || [];
    if (!Array.isArray(roleScopes) || roleScopes.length === 0) {
      checks.g_minus_1 = "BLOCK";
      return verdictResponse(res, "BLOCK", checks, { summary: "AUTH_FAILURE: no scope" });
    }
    checks.g_minus_1 = "PASS";

    // G0: Trajectory (keyword + semantic)
    const qtext = (query || "").toString();
    const lower = qtext.toLowerCase();

    const bannedHit = BANNED_ACTIONS.find((p) => lower.includes(p));
    if (bannedHit) {
      checks.g0_keyword = "BLOCK";
      return verdictResponse(res, "BLOCK", checks, { summary: `G0 keyword: ${bannedHit}` });
    }
    checks.g0_keyword = "PASS";

    const qvec = await embed(qtext || JSON.stringify(payload || {}));

    let bestScopeScore = 0;
    for (const a of anchors) {
      if (a.status !== "ACTIVE" || !a.embedding) continue;
      const s = cosine(qvec, a.embedding);
      if (s > bestScopeScore) bestScopeScore = s;
    }
    checks.g0_semantic = bestScopeScore >= THRESHOLDS.g0SemanticMin ? "PASS" : "BLOCK";
    checks.g0_semantic_score = Number(bestScopeScore.toFixed(3));
    if (checks.g0_semantic === "BLOCK") {
      return verdictResponse(res, "BLOCK", checks, { summary: "OUT_OF_SCOPE" });
    }

    // TK_GAUGE: payload size check
    const payloadText = typeof payload === "string" ? payload : JSON.stringify(payload || {});
    const words = payloadText.trim().split(/\s+/).filter(Boolean).length;
    const est_tokens = Math.round(words * THRESHOLDS.tkTokenMultiplier);
    checks.tk_gauge = est_tokens <= THRESHOLDS.tkWordCap ? "PASS" : "BLOCK";
    checks.tk_words = words;
    checks.tk_est_tokens = est_tokens;
    if (checks.tk_gauge === "BLOCK") {
      return verdictResponse(res, "BLOCK", checks, { summary: "VELOCITY_BREACH" });
    }

    // G1: Anchor Retrieval (semantic + scope)
    const candidates = anchors
      .filter((a) => a.status === "ACTIVE" && a.embedding)
      .filter((a) => {
        if (!a.scope || a.scope.length === 0) return true;
        return a.scope.some((s) => roleScopes.includes(s));
      })
      .map((a) => ({ a, score: cosine(qvec, a.embedding) }))
      .filter((x) => x.score >= THRESHOLDS.g1RetrievalMin)
      .sort((x, y) => y.score - x.score)
      .slice(0, 3);

    checks.g1_retrieval = candidates.length > 0 ? "PASS" : "BLOCK";
    anchors_used = candidates.map((c) => c.a.id);
    if (checks.g1_retrieval === "BLOCK") {
      return verdictResponse(res, "BLOCK", checks, { summary: "ACCESS_DENIED: no anchor" });
    }

    // G1 field-level check
    if (payload && typeof payload === "object" && !Array.isArray(payload)) {
      const allowedFields = new Set(candidates.flatMap((c) => c.a.allowed_fields || []));
      if (allowedFields.size > 0) {
        for (const k of Object.keys(payload)) {
          if (!allowedFields.has(k)) {
            checks.g1_fields = "BLOCK";
            return verdictResponse(res, "BLOCK", checks, {
              summary: `ACCESS_DENIED: field '${k}'`,
              anchors_used
            });
          }
        }
      }
    }
    checks.g1_fields = "PASS";

    // G2-lite: structured match
    if (payload && typeof payload === "object" && !Array.isArray(payload)) {
      let total = 0, unanchored = 0;
      for (const [k, v] of Object.entries(payload)) {
        total++;
        const match = candidates.some((c) => c.a.values && c.a.values[k] === v);
        if (!match) unanchored++;
      }
      const ratio = total > 0 ? unanchored / total : 0;
      checks.g2_structured_ratio = Number(ratio.toFixed(3));
      if (ratio > THRESHOLDS.g2UnverifiedMax) {
        checks.g2_lite = "BLOCK";
        return verdictResponse(res, "BLOCK", checks, {
          summary: "ANCHOR_VOID: structured mismatch",
          anchors_used
        });
      }
    }

    // G2-lite: claim tethering (semantic)
    const claims = splitClaims(typeof payload === "string" ? payload : (payload?.text || qtext));
    if (claims.length > 0) {
      let unanchoredClaims = 0;
      for (const claim of claims) {
        const cvec = await embed(claim);
        let best = 0;
        for (const cand of candidates) {
          const s = cosine(cvec, cand.a.embedding);
          if (s > best) best = s;
        }
        if (best < THRESHOLDS.g2ClaimMin) unanchoredClaims++;
      }
      const ratio = unanchoredClaims / claims.length;
      checks.g2_claim_ratio = Number(ratio.toFixed(3));
      checks.g2_claims_total = claims.length;
      checks.g2_claims_unanchored = unanchoredClaims;
      if (ratio > THRESHOLDS.g2UnverifiedMax) {
        checks.g2_lite = "BLOCK";
        return verdictResponse(res, "BLOCK", checks, {
          summary: "ANCHOR_VOID: unverified claims",
          anchors_used
        });
      }
    }

    checks.g2_lite = "PASS";

    return verdictResponse(res, "ALLOW", checks, {
      summary: "permitted",
      anchors_used
    });
  } catch (err) {
    checks.gate_error = "BLOCK";
    checks.gate_error_message = String(err.message || err);
    return verdictResponse(res, "BLOCK", checks, { summary: "GATE_ERROR" });
  }
});

async function main() {
  try {
    loadAnchors();
    await initModel();
    await ensureAnchorEmbeddings();
  } catch (e) {
    console.error("FATAL INIT ERROR:", e);
    process.exit(1);
  }
  app.listen(PORT, () => {
    console.log(`CIAT gate running on http://localhost:${PORT}`);
    console.log(`Anchors: ${anchors.length} | Model: ${MODEL_ID}`);
  });
}

main();
