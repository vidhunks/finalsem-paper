# Validation probes for the theory section (review RQ3/RQ4) — findings

**Date:** 2026-12-27. Status: CPU single-seed preliminaries done (directional); full multi-seed
GPU runs wired (`disentangle`, `uncertainty_ge`) and pending the GPU queue.

## 1. Shared/private disentanglement probe (`results/PROBES/disentangle_prelim_cpu.json`)
Same joint reference+pqm4 model trained with the disentanglement loss OFF then ON; probe what each
branch encodes.

| L_dis | \|\|Cov(z_s,z_p)\|\|_F | domain-ID (shared/private) | HW-ref (shared/private) |
|-------|------------------------|----------------------------|-------------------------|
| off   | 52.1                   | 0.999 / 0.999              | 0.222 / 0.223           |
| on    | 10.9                   | 0.828 / 0.817             | 0.381 / 0.327           |

**Honest reading:** the disentanglement penalty does what it claims — it cuts shared/private
redundancy ~5× (52→11) and concentrates the leakage-label signal in the *shared* branch
(HW 0.38 vs 0.33 private). It does **not** make the shared representation domain-invariant
(implementation identity still ~0.83 decodable), because SILA uses decorrelation, not a
domain-adversarial objective — a deliberate choice (C1: forcing domain-invariance could destroy
implementation-specific leakage). Supports the shared-private design with honest scope.

## 2. Uncertainty-conditioned guessing entropy (`results/PROBES/uncertainty_ge_prelim_cpu.json`)
Split the reference attack traces by predictive entropy; compute GE on the low- vs high-entropy half.

| subset        | TTD | GE_final |
|---------------|-----|----------|
| low-entropy   | 13  | 0.0      |
| high-entropy  | 1243| 0.0      |

**Honest reading:** predictive uncertainty is strongly predictive of attack feasibility — confident
(low-entropy) traces recover the key ~100x faster than uncertain ones, at equal trace count. This
turns A9 from a diagnostic into an operationally useful signal (review RQ4): entropy flags which
traces carry usable leakage. (Single-seed, 10-epoch CPU preliminary; magnitude is large and clear,
multi-seed GPU confirmation pending.)

## Caveats
Both are CPU single-seed, reduced-epoch preliminaries (subset 4000, 10 epochs) — directions are
clear and large, but paper numbers should come from the multi-seed GPU runs (`disentangle`,
`uncertainty_ge` kernel exps). No tuning on attack GE; probes fit on held-out splits.
