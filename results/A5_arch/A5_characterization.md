# A5 — does predictor quality move the pqm4 plateau? (architecture + stability)

Motivated by A4 (the pqm4 ceiling is a *predictor/SNR* limit, not an information limit): if
a better predictor existed, could it break the plateau? We test stronger architectures, an
ensemble, and — critically — the seed stability of the result.

## A5a: architecture sweep (Kaggle GPU, raw hi16 label, coef 0)
Reported as GE_min over the cumulative rank curve (20 random orderings):

| model | GE_min |
|---|---|
| cnn_base | 19.5 |
| cnn_big | 188.5 |
| mlp | 146.9 |
| ensemble (3× cnn_base) | 111.5 |

The lone cnn_base=19.5 looked like a break — so we verified it.

## A5b: seed stability (the decisive test, Kaggle GPU)
Five independent seeds of cnn_base, reporting the **robust** statistics — GE at the full
20,000 attack traces and traces-to-disclosure (TTD):

| seed | GE_min | GE@1k | GE@5k | GE_final | TTD |
|---|---|---|---|---|---|
| 0 | 155.2 | 178.1 | 171.7 | 163.0 | — |
| 1 | 276.9 | 285.1 | 308.9 | 278.0 | — |
| 2 | 170.2 | 195.7 | 187.9 | 211.0 | — |
| 3 | 425.4 | 456.7 | 443.9 | 436.0 | — |
| 4 | 222.1 | 284.1 | 254.6 | 258.6 | — |

**GE_final = 269 ± 92; TTD = −1 for all five seeds; zero keys recovered.**

## Conclusion
1. **No architecture recovers the key.** Bigger CNN, MLP, ensemble, and five seeds of the
   base CNN all fail to reach rank 1 (TTD −1). The pqm4 plateau is robust.
2. **GE_min is a misleading metric** for a marginal attack: over a noisy cumulative-rank
   curve it catches transient dips (seed-0 read as 19.5 with 20 orderings, 155 with 40).
   The honest statistics are **GE_final and TTD**, which show no recovery. We report those.
3. This **confirms A4** from the attack side: the information is present (oracle recovers the
   key) but no realistic predictor — across capacity and seeds — exploits it on pqm4. The
   limit is predictor SNR, not architecture and not identifiability.

Artifacts: `A5_arch.json` (sweep), `A5b_stability.json` (5-seed); code `code/a5_arch_ablation.py`,
kernels `push_A5/`, `push_A5b/`.
