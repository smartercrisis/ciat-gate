# CIAT GATE

Deterministic pre-execution gate for AI agents: **G-1 Identity**, **G0 Trajectory**, **G1 Anchor Retrieval**, **G2-lite Grounding**, and **TK_GAUGE**. Local embeddings via Transformers.js, keyword rules, SHA-256 anchor hashing, fail-closed logging, and an anchor management UI with JSON, plain text, and PDF upload.

## Architecture

```text
[Automation / Agent / App]
        │  POST /gate { identity, intent, query, payload }
        ▼
[ciat-gate (Node + Express)]
  G-1  Identity & Scope
  G0   Trajectory (keyword + local semantic)
  TK   Token / word velocity cap
  G1   Anchor Retrieval (semantic + field-level access)
  G2   Structured value + claim tethering (local semantic)
        │
        ├── BLOCK / ESCALATE ──> halt before action
        │
        └── ALLOW ──> proceed + write v28 JSON log (gate-log.jsonl)
                                   │
                                   ▼
                        [ciat-graph] (post-hoc review UI)
