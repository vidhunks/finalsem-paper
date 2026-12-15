# E2d — pqm4 value (identity) model vs the HW model

Tests whether a 256-class value/identity label `((a*b)>>20)&0xFF` beats the Hamming-weight
label on pqm4 (coef 0, 40k profiling / 20k attack, true a=679). Run on local CPU.

## Result: the value model does NOT beat the plateau — it overfits
Guessing entropy by epoch (lower = better; random ~1664; HW model floor ~176–190):

| epoch | 0 | 10 | 20 | 30 | 40 | 50 |
|---|---|---|---|---|---|---|
| GE_min | 506 | **237** | 419 | 467 | 374 | 558 |
| train loss | 2.89 | 2.13 | 1.53 | 0.97 | 0.57 | 0.34 |

The training loss falls steadily while guessing entropy **rises** after epoch 10 — classic
overfitting. The best value-model GE (~237, epoch 10) is already **worse** than the HW
model's ~176–190, and it degrades thereafter. (The run was interrupted at epoch 50 by a
usage-limit reset; the trend is unambiguous and completion was not needed.)

## Interpretation
Consistent with A4: the pqm4 plateau is a predictor-accuracy/SNR limit, not missing
information. A harder 256-class target has far less data per class and lower per-class SNR,
so the network overfits and predicts worse — it does not recover the lost rank. The HW
label remains the better predictor on pqm4; breaking the plateau needs a better predictor
or higher SNR (see A5), not a finer label.
