# CIAT GATE — Browser Edition

Deterministic pre-execution gate for AI agents. Runs entirely in the browser on GitHub Pages — no server, no backend, no external LLM calls.

## Live

https://smartercrisis.github.io/ciat-gate/

## What it does

Paste a gate request (JSON) and get a verdict: `ALLOW` or `BLOCK` with per-gate checks.

Gate sequence:
- **G-1 Identity & Scope** — requester must have a user_id, role, and non-empty scope.
- **G0 Trajectory** — keyword blocklist (direct action commands) + local semantic similarity against active anchors.
- **G1 Anchor Retrieval** — returns only anchors matching the requester's scope; enforces field-level access (`allowed_fields`).
- **G2-lite Grounding** — structured value match against anchor `values` + claim-level semantic tethering against anchor text. If unverified ratio > 0.30 → `ANCHOR_VOID`.
- **TK_GAUGE (optional)** — if the caller provides real `reasoning_tokens` and `visible_tokens`, computes `turn_rvr` and flags `AI_DEBT`, `BEAUTIFUL_LIE`, `COST_ATTACK`. If only text is provided, returns an honest `ESTIMATED` size estimate (no fake ratio, no flags). If nothing is provided, `SKIPPED` and the rest of the gate still runs.
- **G3 ASK (optional)** — if the caller provides `pmax_by_position` (real logprobs), checks whether the distribution is wide (`STASIS_LOW_CONFIDENCE`) or focused. Otherwise `SKIPPED`.

## Anchors

Stored in `localStorage` in your browser. Nothing is sent anywhere.

You can:
- Add or update anchors with **structured JSON** or **plain `key: value` text**.
- Upload a **PDF** — text is extracted in the browser (pdf.js), chunked into ~700-char segments, each stored as an anchor.
- **Export** `anchors.json`, **import** it later.
- **Delete** anchors by ID.

## Telemetry (optional)

Add a `telemetry` block to the request only if you have real values from your LLM API receipt:

```json
"telemetry": {
  "reasoning_tokens": 312,
  "visible_tokens": 28,
  "cost_usd": 0.004,
  "pmax_by_position": [0.94, 0.88, 0.72]
}
