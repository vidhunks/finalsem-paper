# SILA-Net / LLM-SILA-Net — Implementation Plan for Neurocomputing

**Status:** PLAN (nothing implemented yet — awaiting go-ahead + two decisions, see §7)
**Author:** drafted by Claude for vidhun, 2026-12-26
**Source of requirements:** advisor's review via ChatGPT (two shared chats), synthesized here. The review text is an external AI's suggestions — treated as requirements to weigh, not gospel.

---

## 0. What changed and why

Earlier this project deliberately kept an **honest, narrow experimental scope** ("why does DL-SCA fail to transfer across ML-KEM implementations?"). The guide now says that is **not enough for Neurocomputing**, which is a *computational-intelligence* journal that rewards **algorithmic novelty**, not just a careful attack study. The new goal:

> Reframe into a **methodological paper** whose central contribution is a new learning framework —
> **SILA-Net** (Self-supervised Implementation-aware Leakage Alignment Network), then
> **LLM-SILA-Net** (adds a code-LLM branch that extracts implementation semantics).

New central research question:
> *Can implementation-aware, self-supervised (and optionally LLM-guided) representation learning achieve more reliable cross-implementation generalisation — with fewer labelled profiling traces — while preserving implementation-specific leakage information?*

The existing A8/A9/A11/E1–E6 results are **retained as the experimental foundation / supporting studies**.

---

## 1. The hard scientific tension (read this first)

Our own strongest, most defensible result is that the **pqm4 plateau is an information/SNR bound, not a capacity or architecture problem**:
- **A4:** an oracle HW predictor recovers the key → the label *identifies* the key; the plateau is predictor-accuracy/SNR-limited.
- **A6:** GE is governed empirically by predictor accuracy and SNR at fixed trace budget.
- **A11:** five very different architectures all plateau identically on pqm4.

SILA-Net's headline promise is **better cross-implementation generalisation**. But a *trained-model* cannot "transfer" across ref↔pqm4 in the naive sense, because **the leaking intermediate itself changes** (reduced product vs raw product) — that is literally our C1 finding. And on pqm4 the ceiling is informational, so **a cleverer architecture may not beat the CNN**.

**Implication (non-negotiable for a Q1/honest paper):**
1. SILA-Net is a **hypothesis**, not a guaranteed win. The ChatGPT review says this too, repeatedly.
2. We implement it **rigorously with honest baselines and pre-declared success criteria**, and **report whatever happens**. We do **not** tune on attack-set GE to manufacture a win.
3. If SILA-Net does **not** beat the baselines, that is itself a **publishable, honest result** that *reinforces* our mechanistic story (the bound is informational). The paper's spine survives either outcome.
4. Where SILA-Net *can* genuinely help is the part that is **not** informational-bounded: **label efficiency** (few-shot via SSL pretraining) and **warm-start fine-tuning** when target data is scarce — we already saw a hint of this in A2 (GE 163 vs 1073 at 2k traces). That is the most credible place for a real improvement, so we foreground it.

This framing is baked into every phase below as an explicit **decision gate**.

---

## 2. Assets we already have (verified on disk)

| Need | Have? | Location |
|---|---|---|
| reference EM (profiling+attack) | yes | `data/upload2/reference`, `data/upload/reference`, `data/refvar` |
| pqm4 EM | yes | `data/upload_pqm4/reference`, `data/upload_pqm4b`, `data/pqm4var` |
| masked mkm4 EM (shares) | yes | `data/masked_fixed`, `data/masked_sub` |
| power (cross-modality) | yes | `data/ppm_power` |
| CNN/ResNet/Inception/TCN/Transformer | yes | `code/a11_arch_family.py` |
| A8 causal ablation / A9 calibration / A4 oracle / A6 SNR | yes | `code/a8_*.py`, `a9_*.py`, `a4_*.py`, `a6_*.py` |
| transfer (ref→pqm4, fine-tune) | partial | `code/a2_cross_impl_transfer.py` |

So the **transfer matrix** (ref / pqm4 / mkm4) and **few-shot** curves are feasible with existing data.

---

## 3. Phased plan (maps to the guide's 10-phase roadmap)

Each phase lists: **deliverable**, **method**, **honest guardrail**, **rough CPU cost**.

### Phase 1 — Validate foundation + verify the raw-product label against the binary *(Essential)*
- **Deliverable:** (a) re-confirm existing labels/leakage/results reproduce; (b) **disassemble the pqm4 basemul** and verify signedness, multiply width, and which bits leak — the review calls this *"more important than introducing another neural-network architecture."*
- **Method:** `objdump`/`arm-none-eabi-objdump` on the pqm4 build (or PQClean/pqm4 source + reference asm) → confirm `smlad/smull/smulbb`-style full 32-bit product before Montgomery reduction. Document exactly.
- **Guardrail:** if the binary disagrees with our `hi16` label, we fix the label and re-run — the whole paper depends on this being right.
- **Why it matters double:** this verified semantics becomes the **ground truth** for the later LLM-semantic-extraction branch (so the LLM is validated against real disassembly, not another LLM).
- **CPU:** low (analysis + a few re-runs).

### Phase 2 — A11 multi-seed + A8-on-pqm4 + uncertainty-conditioned GE *(Essential corrections)*
- **Deliverable:** A11 across **5 architectures × 5 seeds** with mean/std/CI (current table is seed-0 only — a reviewer will reject an "invariance" claim from one seed); A8 occlusion **repeated on pqm4**; A9 extended to **uncertainty-conditioned GE** + reliability diagrams + entropy-vs-GE correlation.
- **Guardrail:** report CIs; don't over-claim invariance beyond what seeds support.
- **CPU:** moderate-heavy (A11 was 5.2 h for 1 seed × 2 targets; 5 seeds ≈ ~1 day CPU — see §7 compute).

### Phase 3 — SILA-Net core architecture *(Essential; = the guide's "IALR-Net")*
- **Deliverable:** `code/sila_net.py` — PyTorch model with:
  1. **Multi-scale temporal encoder** (CNN + dilated convs).
  2. **Shared encoder** `E_s` (common physical leakage) + **private encoder** `E_p` (implementation-specific).
  3. **Uncertainty-aware head** (calibrated softmax; temperature / proper scoring).
- **Losses (modular, each toggleable):** CE (supervised) + **leakage-semantic contrastive** `L_sem` (align only *compatible* leakage semantics — never force reduced-product and raw-product into one representation) + **disentanglement** `L_dis` (decorrelate shared/private) + optional **SSL** (Phase 4).
- **Guardrail:** every loss weight selected on **profiling/validation**, never attack GE. Semantic-compatibility is derived from the **Phase-1 verified intermediates**, not assumed.
- **CPU:** heavy.

### Phase 4 — Self-supervised pretraining *(High)*
- **Deliverable:** two SSL variants, compared head-to-head (the review says don't assume they combine well): **(a) masked temporal reconstruction**, **(b) contrastive pretraining** on unlabelled traces → then supervised fine-tune.
- **Metric:** does SSL reduce labelled-profiling need? (label-efficiency curves, Phase 6).
- **CPU:** heavy.

### Phase 5 — Shared-private contrastive alignment wiring *(Essential)*
- **Deliverable:** full SILA-Net training loop integrating Phases 3–4; checkpointing; incremental JSON logging (like a11).
- **CPU:** heavy.

### Phase 6 — Cross-implementation transfer matrix + few-shot + baselines *(Essential)*
- **Deliverable:**
  - **Transfer matrix** over compatible pairs (ref↔pqm4 with the *correct per-impl label*; mkm4 handled per-share; **do not** treat incompatible masked labels as interchangeable).
  - **Few-shot** curves at 1/5/10/25/50/100% target labels.
  - **Baselines (critical):** plain CNN, **shared-only**, **private-only**, ordinary contrastive, **DANN** (domain-adversarial), + the A11 architecture family. SILA-Net must beat *these*, not just a bare CNN.
- **Decision gate:** report GE/TTD with CIs. **If SILA-Net ≤ baselines on recovery**, we pivot the headline to label-efficiency / warm-start (where improvement is plausible) and report the recovery parity honestly.
- **CPU:** very heavy (this is the bulk).

### Phase 7 — Statistical validation + ablations *(Essential)*
- Multi-seed (≥5) for every headline number; bootstrap CIs; component-ablation table (shared/private/contrastive/SSL on/off = rows A–F); significance tests.

### Phase 8 — LLM-SILA-Net extension *("then the SILA with LLM")*
- **Deliverable:** add **Branch A (code-LLM)**: a code-capable LLM reads reference-C / pqm4-asm / mkm4 source → structured implementation semantics → text embedding → **conditions** the physical encoder (feature-gating). Branch B (physical) is SILA-Net.
- **Honest scoping (important):**
  - There are **only 3 implementations** → an LLM-per-implementation embedding is effectively **3 fixed vectors**. That is a *thin* contribution and a reviewer will see it. So we **must** validate it against a **rule-based semantic baseline** (hand-coded from Phase-1 disassembly) and a **non-LLM text encoder**. Present LLM as novelty **only if it measurably beats those**.
  - **Validation:** LLM semantic-extraction accuracy vs **verified disassembly ground truth** (precision/recall/F1), hallucination rate, embedding stability across paraphrases. "LLM agreeing with another LLM" is not validation.
  - LLM **never predicts keys**; it only guides representation learning.
- **CPU/infra:** needs an actual LLM — **decision required (§7)**.

### Phase 9 — Rewrite manuscript for Neurocomputing *(Final)*
- Expand to full-length article (the review's 12-section structure): Proposed SILA-Net → Learning Algorithm → Experimental Setup → Cross-Impl Results → Representation Analysis → Uncertainty/Robustness → Ablations.
- New contribution statements (C1 mechanistic finding retained; C5/C6/C7 for causal/uncertainty/architecture; SILA-Net as the methodological core).
- **Fix the claim inconsistencies the review flagged:** full-key language (only acquired basemuls recovered), the cross-device over-claim (power ≠ cross-device), cross-modality precision ("substantially reduces GE, not stable rank-1").
- Add the **Generative-AI disclosure statement** (Elsevier requirement).

---

## 4. Novelty honesty ledger (what is actually new vs borrowed)

| Component | Prior art | Our novelty claim (defensible version) |
|---|---|---|
| Shared-private encoders | domain-separation nets (DSN) | *leakage-semantic*-conditioned split for SCA |
| Contrastive alignment | SimCLR / SupCon / DANN | align **only semantically-compatible** leakage; refuse to merge different intermediates |
| SSL on traces | masked-reconstruction TS models | application + label-efficiency quantification for SCA |
| Uncertainty head | calibration literature | tie calibrated prediction to **key-ranking** outcome |
| LLM branch | code-LLMs | validated impl-semantic extraction as a *conditioning signal* (only if it beats rule-based) |

The **most honest single-sentence novelty** is: *a leakage-semantic-compatibility-aware shared-private representation learner that improves label efficiency / warm-start transfer for cross-implementation SCA without destroying implementation-specific information.* We claim exactly what the experiments support.

---

## 5. Risks

- **R1 (central):** SILA-Net may not beat baselines on pqm4 recovery (informational bound). → Mitigate via label-efficiency framing + honest reporting (§1).
- **R2:** compute — this is **dozens of hours of CPU**; the full matrix × few-shot × multi-seed × ablations could be **days**. → §7 decision.
- **R3:** LLM branch may be cosmetic (3 impls). → rule-based baseline gate (Phase 8).
- **R4:** scope creep — this is a *different, bigger paper*. Realistic calendar is **weeks**, not days, even with GPU.

---

## 6. Rough sequencing / effort

Phases 1–2 (foundation + corrections) → 3–5 (build SILA-Net) → 6–7 (the big experiments) → 8 (LLM) → 9 (rewrite).
Phases 1 and 2 are the fastest wins and strengthen the paper **regardless** of how SILA-Net turns out, so we start there.

---

## 7. Two decisions I need from you before building

1. **Compute.** This program is far beyond A11's 5 hours — realistically **days of CPU**. Do you want me to:
   (a) run everything **on this PC's CPU** (slow, but no accounts/keys), or
   (b) use **GPU on your Kaggle/Colab** — that is *your* account and an outward action, so I will only do it with your explicit OK, and I will **never** put your Kaggle token in any file/log/repo.
2. **The LLM branch.** "Include LLM" needs a concrete choice:
   (a) a **local/open code model** (heavier to run here, no API key), or
   (b) an **API** (OpenAI/Anthropic/etc.) — needs *your* key and is an outward/account action, so again only with your explicit OK and the key kept out of the repo, or
   (c) treat the LLM semantic-extraction as **offline/one-time** (I analyse the 3 implementations' code+disassembly once, with a rule-based baseline) and only promote it to "LLM-guided" novelty if it measurably helps.

My recommendation: **start Phases 1–2 now on CPU** (high-value, honest, cheap-ish) while you decide compute + LLM for the heavy phases.
