# E4 — cross-modality (EM vs power) leakage-model test

We attacked the Kyber **reference** pair-pointwise multiplication by **EM** (our main dataset).
E4 attacks the **same operation** captured by **power** (Rezaeezade et al., Zenodo 15352482 /
ePrint 2025/811; PQClean reference, Cortex-M4, fixed-key: secret coefficient a = 558, input b
variable, 100k traces of 50,000 samples). The question is the cross-*modality* version of
C1/C2: is the leaking intermediate — and the portable raw-product label — a property of the
**implementation** or of the **acquisition modality**?

## Leakage characterization on power (CPA, 3,000 traces)
| candidate intermediate | power CPA | EM reference (C1) |
|---|---|---|
| reduced (Montgomery) product `fqmul(a,b)` | **0.236** | 0.41 |
| raw 32-bit product, high half | **0.363** | 0.62 |
| operand b (known) | 0.318 | 0.57 |
| operand a (secret) | 0.000 (a is fixed) | — |
| stored output | 0.978 | — |

**Both the reduced and the raw product leak on power, just as they do on EM reference.** The
leaking intermediate is therefore determined by the **implementation**, not by the acquisition
modality: the same reference C code exposes the same Montgomery-reduced and raw products whether
measured by EM or by power. (The stored output leaks very strongly on power — 0.98 — an
expected memory-write effect, not a secret-recovery target on its own.)

## Attack (CNN, raw-product label, power)
Training on 11,000 power traces and attacking 4,000, the CNN with the **portable raw-product
label** drives the guessing entropy for the secret coefficient from 3329 (random) to **GE = 7**
— a ~475× reduction — confirming the label transfers across modalities. As in the pqm4 case,
it does **not** reach stable rank-1 (TTD −1) within this trace budget; GE improves with more
traces (32 at 600 → 7 at 4,000), consistent with the same predictor-SNR bound characterised in
A4/A5 rather than an information limit.

## Cross-modality conclusion (promotes C2)
A model *trained on EM* would not transfer zero-shot to power — the trace geometry is entirely
different (EM ~13k samples vs power 50k samples, different POIs) — exactly as cross-*implementation*
transfer failed. What **is** portable is the leakage **model**: the raw-product intermediate is
the right label in both modalities, and retraining on power with it recovers strong
secret-dependent signal. This is the cross-modality analogue of C1/C2: portability lives at the
level of the leaking intermediate, not the trained network or the measurement channel.

Artifacts: `E4_crossmodality.json`; code `code/e4_cross_modality.py`, `code/E4_colab.ipynb`.
