# Experiment plan & numbering (enhanced for Q1)

Live plan doc: https://claude.ai/artifact/L6qFtDa1t4PTJZRF4ENd5V

## Q1 thesis (the paper's single clear story)

**Leakage-model portability in deep-learning side-channel attacks on ML-KEM.**
A profiled DL attack trained on one ML-KEM implementation is *blind* to another — not
merely because of distribution shift, but because the **exploitable intermediate itself
changes** between implementations (reference C leaks the Montgomery-reduced product; the
optimised pqm4 and masked builds leak the raw 32-bit product). We characterise this
mechanistically, show how to overcome it, and deliver the **first profiled deep-learning
second-order attack on the masked implementation (mkm4)**.

This focus matters for Q1: the dataset paper (ePrint 2026/1851) runs no attacks of its own;
portability work to date treats the problem as distribution alignment; the only existing
mkm4 break is classical second-order CPA. A *focused* paper with 3-4 deep, novel
contributions beats a sprawl of shallow re-runs.

## Contributions (what makes it Q1)

- **C1 — Mechanistic leakage-model mismatch.** Systematic leakage characterisation + model
  interpretability (gradient attribution) across reference/pqm4/mkm4 showing *which*
  intermediate leaks *where*. (Core novelty.)
- **C2 — Cross-implementation portability, diagnosed and fixed.** Not just "transfer fails"
  — a constructive method (leakage-model-aware relabelling and/or domain adaptation) that
  restores transfer, with a cost curve (how many target traces to recover).
- **C3 — First profiled DL second-order attack on masked mkm4.** The network *learns* the
  share-combination (vs the hand-crafted centered product of classical CPA).
- **C4 — Methodology: label/identifiability study.** HW vs value vs bit models; why the HW
  model plateaus; principled guidance. An honest negative/caution result.

## Experiments

### Core (vidhun's E1–E6)
- **E1 — Baseline (reference).** DONE: TTD ~12 traces.
- **E2 — DL vs classical (CPA, templates).** DONE: DL ~12 vs template ~100 vs CPA several hundred.
- **E3 — Cross-implementation transfer (reference → pqm4).** DONE: transfer fails; leakage
  model differs; ~9x reduction with the correct model, plateaus. Value-model run local now.
- **E4 — Cross-modality (EM ↔ power).** Needs a power dataset (ours is EM-only). Do it WITH a
  domain-adaptation method, not just zero-shot.
- **E5 — Masked (mkm4), second-order, DL-native.** Headline. Shares leak in profiling
  (0.70/0.57); open issue: fixed-key share-1 attack-set leakage weak (0.16) — under diagnosis.
- **E6 — Full-key recovery.** Extend single-coefficient pipeline to all 256 coefficients.

### Added for Q1 (vidhun: "we will implement those too")
- **A1 — Leakage attribution / interpretability maps.** Gradient (saliency) + CPA overlays on
  trained E1/E3 models; auto-localise leaking windows; quantitatively confirm reduced-vs-raw
  product mechanism across implementations. (CPU, uses trained models — no GPU.) *Backs C1.*
- **A2 — Leakage-model-aware transfer.** Retrain/relabel the reference model with pqm4's true
  leaking intermediate; measure recovered transfer + the fine-tune cost curve
  (TTD vs #target traces). *Backs C2.*
- **A3 — Domain adaptation baseline.** CORAL / DANN feature alignment for EM→pqm4 and
  EM→power; compare to A2. *Backs C2/E4.*
- **A4 — Label/identifiability ablation.** HW(13/17) vs value(256) vs per-bit models;
  profiling-size and POI-count sweeps; explain the pqm4 plateau. *Backs C4.*
- **A5 — Architecture ablation.** CNN vs MLP vs (optionally) small Transformer, matched
  budget — trace-efficiency comparison. (Light.)

### Future work (NOTE only — not implemented)
Cross-device generalisation; desynchronisation/jitter robustness; higher-order (2nd/3rd)
masking; a universal multi-implementation meta-model; self-supervised pretraining;
security-level scaling (512/768/1024).

## Compute
- **Local CPU (this PC):** ~0.24 s/batch, 12 threads → a full 40k/75-epoch run ≈ 48 min; a
  reduced 10k/40-epoch run ≈ 6 min. **Primary path** when the Kaggle queue is congested.
- Kaggle free GPU (2-session limit; congested) and Colab (needs Drive upload) as faster
  options when available. Per-epoch checkpoint + resume everywhere.
