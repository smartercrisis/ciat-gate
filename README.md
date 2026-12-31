# CIAT GATE — Browser Edition

Deterministic pre-execution gate for AI agents. Runs entirely in the browser on GitHub Pages — no server, no backend, no external LLM calls.

## Live

https://smartercrisis.github.io/ciat-gate/

## What it does

Paste text to check it against your verified anchors. Every sentence is evaluated locally in your browser using local embeddings (`Xenova/all-MiniLM-L6-v2`) and keyword/number checks.

Gate sequence:
- **G-1 Identity & Scope** — requester identity/role check.
- **G0 Trajectory** — banned-action keyword check and topic/semantic scope check.
- **G1 Anchor Retrieval** — retrieves active anchors matching the input and enforces allowed fields for structured payloads.
- **G2-lite Grounding** — checks claim tethering, keyword overlap, and exact number matches against anchors. More than 30% unverified sentences triggers `ANCHOR_VOID` (`BLOCK`).
- **TK_GAUGE (optional)** — if real `reasoning_tokens` and `visible_tokens` are provided, computes `turn_rvr` and flags `AI_DEBT`, `BEAUTIFUL_LIE`, `COST_ATTACK`. If only text is provided, shows an `ESTIMATED` size only. If nothing is provided, `SKIPPED` and never blocks.
- **G3 ASK (optional)** — if real `pmax_by_position` logprobs are provided, checks distribution confidence (`STASIS_LOW_CONFIDENCE` vs `FOCUSED`). Otherwise `SKIPPED`.

## Calibration Modes

- **Broad (Topic)** — topic-level matching for drafts, questions, and longer text. Allows topic matches with semantic + keyword overlap (1-keyword floor `0.50`, or 2 keywords down to `0.20`).
- **Strict (Coverage)** — factual claim verification. Every meaningful word in the sentence must be covered by the anchor, and any number in the text must exist in the anchor.

Mode is saved in the browser (`localStorage`).

## Anchors

Anchors persist in this browser's `localStorage` (nothing is sent to a server).

- Add/update via structured JSON or plain `key: value` text.
- Upload a PDF — extracted in-browser via `pdf.js`, chunked (~700 chars) into anchors.
- Export/import `anchors.json`.
- Delete by ID.

## Advanced JSON mode

Section 03 accepts a full gate request:

```json
{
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
}
