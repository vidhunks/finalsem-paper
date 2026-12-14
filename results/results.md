# Results summary

Metric: **guessing entropy (GE)** = rank of the true secret coefficient among 3329
candidates (0 = recovered). **TTD** = traces to disclosure (first N with GE ≤ 0.5).
Random-guess baseline ≈ 1664.

## E1 — Reference baseline (train + test on reference)
- Secret coefficient a0 = 1026 recovered.
- **TTD = 12 traces.** GE → 0 and stays.
- Leakage: `HW(fqmul(a,b))`, max correlation ≈ 0.41.
- Artifacts: `E1/E1_ge_curve.png`, `E1/E1_cnn_seed0_ge.npy`, `E1/manifest.json`.

## E2 — Deep learning vs classical (reference)
Recovering the same a0 = 1026, same attack traces, fair baselines:

| Method | Traces to full recovery |
|--------|-------------------------|
| Deep learning (CNN) | **12** |
| Template attack (profiled, LDA) | ~100 (then plateaus near rank 1) |
| CPA (correlation, non-profiled) | several hundred (GE ≈ 24 at 100 traces) |

- DL is ~8–10x more trace-efficient and reaches rank 0 where classical methods stall.
- Classical baselines implemented competently (normalised correlation; profiled Gaussian
  templates) — a fair comparison, not a strawman.
- Artifacts: `E2_dl_vs_classical/E2_comparison.png`, `.../E2_comparison.json`.

## E3 — Cross-implementation (reference → pqm4)
1. **Transfer fails:** a reference-trained model on pqm4 — zero-shot and fine-tuned on up
   to 20k pqm4 traces — stays at ~random (GE ~2785 zero-shot; never recovers).
2. **Wrong model hides the leak:** the reference's label `HW(fqmul)` correlates only ~0.04
   on pqm4 — pqm4 looks deceptively "secure" under the reference's model.
3. **Correct model reveals it:** pqm4 (optimised asm) leaks the **raw 32-bit product's high
   half**, not the reduced value — correlation up to 0.68 (coef 1), 0.32 (coef 0).
4. **Partial recovery:** with the correct model the key rank drops ~1664 → ~190 (≈9x
   reduction) but **plateaus** — confirmed by both a CNN and an independent classical
   template attack, i.e. a property of the (Hamming-weight-like) leakage, not tuning.
5. **Value-model attempt (in progress):** classifying the product byte value (256 classes)
   rather than its Hamming weight, to try for full recovery.
- Artifacts: `E3_pqm4/E2_transfer.png` (transfer fails), `E2b_vs_E2.png` (wrong vs correct
  model), `E2c_plateau.png` (scaled, two coefficients), manifests + GE curves.

## E4 — Cross-modality (EM ↔ power)
- Not run: the d0nj0n dataset is EM-only. Needs a separate power-trace dataset.

## E5 — Masked implementation (leakage characterised; attack pending)
- Target: masked ML-KEM-768 basemul; `a` public (ciphertext), `b` secret key,
  arithmetically masked `b = b_s0 + b_s1 mod q`. Each share's basemul captured separately
  (`traces_s0`, `traces_s1`). Second-order attack (combine the two shares).
- **Leakage characterisation (coef 0, 6k traces):** each share leaks strongly under the
  raw-product-high-bits model (same as pqm4; the reduced `fqmul` value is ~0.04):

  | share | best model | max corr | POI |
  |-------|-----------|----------|-----|
  | s0 | HW(raw product >>20) | **0.70** | ~510 |
  | s1 | HW(raw product >>20) | **0.57** | ~472 |

- Implication: first-order masking splits the secret so first-order attacks on `b` fail,
  but each share leaks individually at a clear point — so a **second-order attack**
  (combining the two shares via `b = b_s0 + b_s1`) is expected to recover the key. This is
  the headline test of whether DL-SCA defeats the masking countermeasure.
- Attack implementation pending (profile per-share models, combine over the mask).
