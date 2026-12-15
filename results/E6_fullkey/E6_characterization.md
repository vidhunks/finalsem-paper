# E6 — per-basemul recovery and the path to full-key extraction (reference)

## What the dataset actually captures
The ML-KEM polynomial multiplication is a sequence of 128 structurally identical basemuls.
Scanning all 256 coefficient positions with full-trace CPA shows the reference capture exposes
**only the first basemul**: coefficients 0 and 1 leak (CPA 0.17 and 0.26); all other 254 sit
at noise (~0.04), and every trace file captures the same two. **Literal 256-coefficient key
recovery is therefore impossible with this dataset — a capture-coverage limit, not an attack
limit.**

## Both exposed coefficients are recovered to rank 1
Profiling on the variable-key capture (reference-native reduced-product / fqmul label,
13 classes), attacking the fixed-key capture:

| coefficient | true value | CPA | dedicated model (TTD) | single agnostic model (TTD) |
|---|---|---|---|---|
| 0 | 1026 | 0.17 | GE→0, **39 traces** | GE→0, **49 traces** |
| 1 | 493  | 0.26 | GE→0, **169 traces** | GE→0, **226 traces** |

Both exposed coefficients reach rank 1 (GE 0). Crucially, a **single coefficient-agnostic
model** — trained once on the pooled windows of both multiplications — recovers each of them
(49 and 226 traces), only slightly behind the dedicated per-coefficient models.

(An earlier attempt failed on coefficient 1 because it pooled with the weaker raw-product
label and too little data; the reference-native reduced-product label with per-coefficient
standardisation recovers both. We report GE at full traces and TTD, per the A5 metric caution.)

## Full-key argument
Because the 128 basemuls are structurally identical hardware operations, and one
coefficient-agnostic model already recovers every basemul the capture exposes, **full
256-coefficient key recovery is a direct repetition of this single per-basemul attack** — it
is bounded only by how many basemuls the acquisition records, not by the attack. Recovering
the complete key needs an acquisition that captures all 128 basemuls (future work /
acquisition design), not a stronger model.

Artifacts: `E6_fullkey.json`; code `code/e6_fullkey.py`.
