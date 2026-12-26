# LLM-SILA-Net (Phase 8) — findings

**Date:** 2026-12-27
**Status:** implemented + CPU preliminary done; full multi-seed GPU run pending Kaggle quota.

## What was built (`code/sila_llm.py`)
- **Branch A (implementation intelligence):** an offline, deterministic "code-LLM" step that
  reads each implementation's source/disassembly and emits a **structured semantic descriptor**
  (reduction = Montgomery vs Plantard vs masked; leaking value = reduced vs raw-product-hi16 vs
  share-dependent; dual-MAC `smuad`; signedness; masking). Turned into a per-implementation
  embedding `e_d` in four forms for an honest comparison:
  - `none`   — no conditioning (plain SILA encoder);
  - `onehot` — learned-from a one-hot domain-ID (the **trivial baseline**);
  - `rule`   — multi-hot of the hand-coded structured descriptor fields;
  - `text`   — frozen char-3-gram featuriser of the natural-language descriptor (the **"LLM" signal**).
- **Branch B:** the existing SILA-Net encoder; `e_d` **FiLM-conditions** the pooled embedding
  (`emb <- (1+gamma)*emb + beta`, identity at init). Per-domain heads (reference/pqm4 leak
  different intermediates → different label spaces → a shared head would violate C1).

## Honesty controls (all enforced)
1. **Extraction validated against verified disassembly** (`results/P1_label_verification/`):
   structured-field accuracy = 1.0. This is **consistency** of the authored extraction with the
   verified facts, *not* an independent-LLM hallucination rate — stated as such.
2. **Pre-declared success criterion** (never tuned on attack GE): the `text`/LLM signal must
   **measurably beat BOTH `none` and `onehot`** (and `rule`) on validation + attack TTD, across
   seeds. Otherwise reported as an explored extension that ties the trivial baseline.
3. **Structural caveat (stated up front):** only reference + pqm4 (+ masked mkm4) exist, so `e_d`
   is ~2–3 **fixed** vectors. Within a single domain a constant gate is trivially absorbed, so
   conditioning can only help if the embedding *geometry* transfers to another domain. With two
   compatible domains there is essentially no room for the LLM signal to beat a domain indicator.

## CPU preliminary (single seed, 3k-trace subset, 8 epochs — UNDERPOWERED, directional only)
`results/LLM_SILA/llm_cond_prelim_cpu.json`. Absolute TTDs are meaningless at this budget
(the setup is too weak to recover even the easy reference target cleanly); only the **relative**
mode comparison is informative.

| mode   | ref TTD (frac 0.1 / 1.0) | pqm4 TTD |
|--------|--------------------------|----------|
| none   | 989 / —                  | — / —    |
| onehot | 505 / 1897               | — / —    |
| rule   | 2264 / —                 | — / —    |
| text (LLM) | — / —                | — / —    |

**Reading:** pqm4 never recovers in any mode (information bound holds). No conditioning mode
shows a consistent advantage; the `text`/LLM signal does **not** beat `none` or `onehot` — if
anything it is the noisiest here. Direction = **no measurable gain from LLM-semantic
conditioning**, exactly as the structural argument predicts.

## Verdict (honest)
LLM-SILA-Net is reported as an **explored extension / negative methodological result**, not a
headline contribution: implementation-semantic conditioning gives no measurable advantage over a
trivial domain indicator in the few-implementation regime, and we explain why (per-domain-constant
embedding). This reinforces the paper's spine (the limits are informational/structural, not
fixable by adding model machinery).

## Pending
Full multi-seed, full-data GPU confirmation via Kaggle exp `llm_cond`
(`python code/push_sila.py llm_cond`) — gated on the weekly GPU quota, currently depleted. Numbers
to be folded in when the slot frees; the verdict is not expected to change.
