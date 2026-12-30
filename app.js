<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>CIAT GATE — BROWSER RUNTIME</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Saira+Condensed:wght@400&family=Cormorant+Garamond:wght@400&family=JetBrains+Mono:wght@400&display=swap" rel="stylesheet">
<link rel="stylesheet" href="styles.css" />
<script type="module" src="app.js"></script>
</head>
<body>

<header class="top-nav">
  <a class="nav-label" href="https://smartercrisis.github.io/ciat-graph/" target="_blank" rel="noopener">GRAPH</a>
  <span class="wordmark">CIAT GATE</span>
  <span class="nav-label right">BROWSER · OFFLINE</span>
</header>

<main class="container">

  <div class="page-head">
    <p class="caption">Runtime Enforcement · Browser Edition</p>
    <h1 class="display-xl">Gate</h1>
    <p class="lead">Paste any text to check it against your verified anchors. Runs entirely in your browser. No server, no external calls.</p>
  </div>

  <!-- 01 CHECK TEXT -->
  <section class="band">
    <h2 class="display-md">01 / Check Text</h2>
    <div class="grid-2">
      <div class="form-stack">
        <h3 class="title-md">Text to Check</h3>
        <textarea id="simpleDraft" spellcheck="false" placeholder="Paste the caption, question, email, or draft text here. Every sentence is checked against your anchors."></textarea>
        <div class="btn-row">
          <button id="runSimpleBtn">Run Check</button>
          <span class="status" id="simpleStatus"></span>
        </div>
      </div>

      <div class="form-stack">
        <h3 class="title-md">Verdict</h3>
        <div id="verdictBox" class="verdict-box">No request run yet.</div>
      </div>
    </div>
  </section>

  <!-- 02 ANCHORS -->
  <section class="band">
    <h2 class="display-md">02 / Anchors</h2>
    <p class="lead" style="font-size:14px;color:var(--muted);margin-bottom:24px;">
      Add your brand rules, product facts, or source documents. Accepts JSON, plain text, or PDF.
    </p>

    <div class="grid-2">
      <div class="form-stack">
        <h3 class="title-md">Add / Update (JSON or Plain Text)</h3>
        <textarea id="anchorInput" spellcheck="false" placeholder='JSON:
{
  "id": "pricing_2026_q4",
  "text": "Plan B costs 49 USD per month and includes SSO.",
  "values": { "price_usd": 49 }
}

PLAIN TEXT:
id: pricing_2026_q4
price_usd: 49
Plan B costs 49 USD per month and includes SSO.'></textarea>
        <div class="btn-row">
          <button id="saveAnchorBtn">Save Anchor</button>
          <button class="secondary" id="exportAnchorsBtn">Export anchors.json</button>
          <label class="file-btn secondary">
            Import anchors.json
            <input type="file" id="importAnchorsFile" accept=".json,application/json" hidden />
          </label>
          <span class="status" id="anchorStatus"></span>
        </div>
      </div>

      <div class="form-stack">
        <h3 class="title-md">Upload PDF</h3>
        <input type="file" id="pdfFile" accept="application/pdf" />
        <input id="pdfPrefix" type="text" placeholder="id prefix (optional)" />
        <div class="btn-row">
          <button id="uploadPdfBtn">Extract PDF → Anchors</button>
          <span class="status" id="pdfStatus"></span>
        </div>
      </div>
    </div>

    <div class="table-wrap" style="margin-top:32px;">
      <table>
        <thead>
          <tr><th>ID</th><th>Status</th><th>Text</th><th>Values</th><th>Hash</th><th></th></tr>
        </thead>
        <tbody id="anchorTbody"></tbody>
      </table>
    </div>
  </section>

  <!-- 03 ADVANCED JSON -->
  <section class="band">
    <h2 class="display-md">03 / Advanced (JSON Request)</h2>
    <div class="grid-2">
      <div class="form-stack">
        <h3 class="title-md">Gate Request (JSON)</h3>
        <textarea id="gateInput" spellcheck="false">{
  "identity": { "user_id": "u1", "role": "agent", "scope": ["pricing"] },
  "intent": "draft_reply",
  "query": "What does Plan B cost?",
  "payload": {
    "plan_name": "Plan B",
    "price_usd": 49,
    "sso_included": true,
    "text": "Plan B costs 49 USD per month and includes SSO."
  },
  "telemetry": {
    "reasoning_tokens": null,
    "visible_tokens": null,
    "cost_usd": null,
    "pmax_by_position": []
  }
}</textarea>
        <div class="btn-row">
          <button id="runGateBtn">Run Gate</button>
          <button class="secondary" id="exportLogBtn">Export gate-log.jsonl</button>
          <span class="status" id="gateStatus"></span>
        </div>
      </div>
    </div>
  </section>

</main>

<footer>
  <span class="wordmark">CIAT GATE</span>
  <p>Browser-only · No server · Local embeddings · Deterministic checks</p>
</footer>

</body>
</html>
