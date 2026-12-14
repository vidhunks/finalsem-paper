# Experiment plan & numbering

Live plan doc: https://claude.ai/artifact/L6qFtDa1t4PTJZRF4ENd5V

Goal: a Q1-journal-level study of deep-learning side-channel attacks on ML-KEM-768,
across implementations and against the masking countermeasure.

## Numbering (authoritative)

- **E1 — Prove it works (baseline).** Train and test on the EM reference set (held-out
  traces). Shows the attack recovers the key at all. *Done: ~12 traces.*
- **E2 — Compare to classical methods.** Our DL attack vs CPA and template attacks on the
  same data. *Done: DL ~12 vs template ~100 vs CPA several hundred.*
- **E3 — Across implementations.** Train on reference, test on pqm4 (a different build of
  the same algorithm) without retraining. *Done: transfer fails; pqm4 leaks a different
  intermediate; ~9x reduction with the correct model, plateaus; value-model attempt
  running.*
- **E4 — Across signal types.** Train on one measurement modality, test on the other
  (EM ↔ power). *Blocked: current dataset is EM-only; needs a separate power dataset.*
- **E5 — Against the defence.** Attack the masked (protected) implementation; second-order
  (secret `b = b_s0 + b_s1 mod q`, shares captured separately). *Prepared; not run.*
- **E6 — (optional) Full-key recovery.** Extend from one coefficient to all 256. *Not
  started.*

## Infrastructure
- GPU: Kaggle free tier (2 concurrent-session limit — the recurring blocker) and/or Google
  Colab. Per-epoch checkpointing + resume throughout so interrupted runs continue.
- Dataset: d0nj0n ML-KEM EM dataset (reference, pqm4, masked). Raw traces are large and are
  NOT stored in this repo.

## Related work to position against
- "Enhancing Portability in Deep-Learning Side-Channel Attacks Against Kyber" (2024) —
  cross-device/implementation portability; our E3 finding (implementation-specific leakage
  model, not just distribution shift) complements it.
