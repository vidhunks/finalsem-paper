# Validation probes for the theory section (review RQ3/RQ4) — findings

**Date:** 2026-12-27. Status: 3-seed CPU runs done and folded into the paper (A9, A14);
GPU multi-seed (`disentangle`, `uncertainty_ge` kernel exps) wired, optional tightening.

Headline numbers below are the **3-seed** CPU runs (`results/PROBES/probes_3seed_cpu.json`,
subset 5000, 12 epochs). The single-seed preliminaries (`disentangle_prelim_cpu.json`,
`uncertainty_ge_prelim_cpu.json`) are kept for provenance. Paper (A9, A14) uses the 3-seed values.

## 1. Shared/private disentanglement probe (`probes_3seed_cpu.json`, 3 seeds)
Same joint reference+pqm4 model trained with the disentanglement loss OFF then ON; probe each branch
(held-out traces) for implementation identity and the HW label.

| L_dis | \|\|Cov(z_s,z_p)\|\|_F (per seed) | domain-ID shared/private | HW-ref shared/private |
|-------|-----------------------------------|--------------------------|-----------------------|
| off   | 51.3 / 41.7 / 41.9  (~45)         | 0.90–0.99 / 0.93–0.99    | ~0.38 / ~0.36–0.40    |
| on    | 21.8 / 23.5 / 14.9  (~20)         | 0.93–0.97 / 0.89–0.97    | seed-dependent        |

**Honest reading (3-seed):** the disentanglement penalty roughly **halves** the standardised
shared/private cross-correlation (||cov||_F ~45→~20, all seeds) — it reduces redundancy as designed.
But (a) implementation identity stays highly decodable from **both** branches (~0.9–0.99) regardless of
the penalty — decorrelation does NOT yield domain-invariance (SILA uses decorrelation, not a
domain-adversarial term; deliberate, per C1); and (b) which branch carries more HW-label info is
**seed-dependent** (seed0 shared>private, seed1 private>shared, seed2 ~tie), so there is NO clean
shared=common/private=specific separation. Conclusion: the split reduces redundancy without an
interpretable decomposition; SILA's measurable gain is from attention pooling (A12). Running 3 seeds
tempered a single-seed over-claim (that shared concentrates the label) — kept honest.

## 2. Uncertainty-conditioned guessing entropy (`probes_3seed_cpu.json`, 3 seeds)
Split the reference attack traces by predictive entropy; compute GE on the low- vs high-entropy half.

| subset        | TTD (per seed) | GE_final |
|---------------|----------------|----------|
| low-entropy   | 11 / 12 / 9    | 0.0      |
| high-entropy  | 296 / 523 / 177| 0.0      |

**Honest reading (3-seed):** predictive uncertainty strongly and consistently predicts attack
feasibility — confident (low-entropy) traces recover the key in 9–12 traces vs 177–523 for uncertain
ones, at equal trace count (~20–50×). Turns A9 from a diagnostic into an operationally useful signal
(review RQ4): entropy flags which traces carry usable leakage. On the information-bounded pqm4 target
no trace selection crosses the A4 ceiling.

## Caveats
3-seed CPU runs at reduced budget (subset 5000, 12 epochs; val_acc ~0.50). Directions are large and
consistent across seeds; reported as controlled mechanism studies, not headline attack numbers. GPU
multi-seed (`disentangle`/`uncertainty_ge` kernel exps) would tighten them further. No tuning on
attack GE; probes fit on held-out splits.
