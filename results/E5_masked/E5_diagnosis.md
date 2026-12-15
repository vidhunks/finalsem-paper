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

## RESOLVED — deep-learning second-order attack (the decisive CNN test)
We trained a per-share CNN on the full fixed-key trace (HW-class target) and combined the
two networks' soft outputs over the mask (circular convolution). Result:

| | share 0 | share 1 |
|---|---|---|
| CNN HW-class accuracy | 0.491 | 0.414 |
| majority-class baseline | 0.253 | **0.429** |

The share-0 network learns well (0.49 ≫ 0.25). The **share-1 network does not beat its
majority baseline (0.414 < 0.429)** — a full CNN on the whole trace extracts no usable
secret-dependent signal from share 1 in the fixed-key attack set. Accordingly the DL
second-order attack's guessing entropy does **not** converge (GE at 100/500/2000/6000 traces
= 1267 / 796 / 160 / 516 — bouncing around random, no stable descent).

## Conclusion (honest limitation — the documented result)
On this benchmark's **fixed-key (attack) capture**, a profiled second-order attack on mkm4
is **data-limited**: the second mask share barely leaks in the attack traces (CPA ~0.16;
CNN below baseline), even though both shares leak in the *profiling* capture (0.70 / 0.54).
This holds for classical templates **and** a deep network — so it is a property of the
dataset, not of the method. The paper reports this as a limitation and a methodology caution
(**profiling SNR ≠ attack SNR**), not a mask break. A clean DL second-order break would
require an attack capture in which the second share leaks (future work).

Artifact: `results/E5_masked/E5_cnn_result.json`; code `code/e5_cnn_second_order.py`.

Scripts: `code/e5_second_order.py`, `code/e5_share1_diag.py`, `code/e5_full_attack.py`,
`code/e5_share1_multivar.py`.
