# E5 (masked mkm4) — second-order attack diagnosis

## Summary
A profiled second-order attack on the dataset's **fixed-key (attack) capture** does **not**
recover the secret, because the **second mask share leaks too weakly in that capture**. This
is a property of the data, not of the method. Documented honestly; the final confirmation
(a CNN trained on share-1's full trace) is pending CPU time.

## Evidence
Shares are captured in the same run (shared trigger), so desync cannot explain an asymmetry.

| Measurement | share-0 | share-1 |
|---|---|---|
| Variable-key capture, best CPA (rawhi20) | 0.70 | **0.54** (both leak — profiling OK) |
| Fixed-key capture, best CPA (whole trace) | 0.68–0.70 @510 | **0.16–0.19 @407** (weak) |
| Template HW-class mean spread (fixed-key) | ~4.1 | ~1.1 (little class info) |
| Multivariate LDA class-accuracy (K=200 POIs) | 0.378 | 0.30 (≈ 0.27 majority baseline) |

Ruled out as causes of the fixed-key share-1 weakness:
- **Row misalignment**: rolling metadata ±1..3 rows drops |r| to ~0.04 (so k=0 is correct).
- **Desync/jitter**: per-trace shift std = 0.7 samples; alignment does not restore it.
- **Wrong leakage model**: rawhi16/20/24, HW(share), HW(a), fqmul-like all weak on share-1.
- **Bad file**: files 0 and 1 show the identical pattern (same fixed key b0=1681).

Profiled second-order attack (templates per share, circular-convolution combine, recover
b0=1681): GE does **not** descend — 100→2630, 500→1606, 1000→854, 2000→1737, 4000→729
(random ≈1664). No convergence.

## Interpretation & paper framing (two honest branches)
- **If the pending CNN on share-1 also fails** (expected, given LDA/200-POI ≈ baseline):
  the benchmark's fixed-key masked set is **resistant to profiled 2nd-order attacks because
  the second share barely leaks in the attack capture** — a documented limitation of the
  dataset, and a methodology caution (profiling SNR ≠ attack SNR).
- **If the CNN extracts share-1 from distributed leakage** where single-POI/LDA could not:
  then **DL succeeds where classical 2nd-order fails** — the headline DL-vs-classical result.

## Next step
Train a CNN on share-1's full fixed-key trace (HW-class target); feed its soft predictions
into the convolution attack; measure GE. Run on local CPU after E2d finishes.

Scripts: `code/e5_second_order.py`, `code/e5_share1_diag.py`, `code/e5_full_attack.py`,
`code/e5_share1_multivar.py`.
