# A4 / C4 — The pqm4 plateau is a predictor limit, not an identifiability ceiling

## Question
E3 showed the pqm4 attack's guessing entropy plateaus around rank ~176–190 instead of
reaching 1 (both CNN and Gaussian template). Is this because the Hamming-weight (HW)
leakage label is fundamentally ambiguous (many secret candidates are indistinguishable),
or because the model cannot predict the label accurately enough from pqm4's low-SNR traces?

## Method
Give the attacker a perfect **oracle** HW predictor (the true HW label per trace) and rank
the q=3329 candidates by likelihood. If even the oracle plateaus above rank 1, the ceiling
is intrinsic to the label; if the oracle reaches rank 1, the information is present and the
plateau is a predictor/SNR limit.

## Result (oracle, true a=679, 20,000 attack traces)
| Label | GE at 100 | GE at 500 | GE at 5000 | aliases over all 20k b |
|---|---|---|---|---|
| reference HW(fqmul) | 0 | 0 | 0 | 1 |
| pqm4 HW(hi16) | 0 | 0 | 0 | 1 |
| pqm4 HW(hi20 byte) | 6.7 | 1.0 | 0 | 1 |

For every label, exactly **one** candidate (the true key) is consistent with the oracle
over all traces, and the oracle reaches rank 1. **The HW label fully identifies the key.**

## Conclusion
The pqm4 plateau is **not** an information-theoretic identifiability limit — the information
is present and recoverable. It is a **predictor-accuracy / SNR limit**: on pqm4's low-SNR
raw-product leakage the CNN (and template) cannot estimate the HW label accurately enough
to exploit the available information. (This corrects an earlier reading that attributed the
plateau to HW identifiability.)

A secondary note: simple i.i.d. prediction noise would *not* produce a stable plateau —
weak-but-unbiased per-trace evidence still accumulates to rank 1 over thousands of traces,
as standard in SCA. The existence of a stable floor therefore implies the CNN's prediction
errors are **structured** (correlated with the known operand), not random. Our value-model
attempt (E2d) overfits and does not beat the plateau, consistent with a learning/SNR
bottleneck rather than missing information.

## Implication for the paper (C4)
pqm4 is attackable in principle; closing the plateau is a question of predictor quality
(architecture, trace count, SNR, or de-correlating the operand), not of fundamental
leakage ambiguity. This is a more precise and useful methodology result than "HW is
ambiguous," and it reframes the portability story: the barrier is learning an accurate
implementation-specific predictor, not information availability.

Artifact: `results/A4_identifiability/A4_oracle.json`; code `code/a4_identifiability_oracle.py`.
