# Deep-Learning Side-Channel Attacks on ML-KEM (Kyber-768)

Profiled deep-learning side-channel analysis (DL-SCA) of the ML-KEM-768 (`q = 3329`)
polynomial base-multiplication (`basemul`), across three implementations — a plain
C **reference**, the optimised Cortex-M4 **pqm4** build, and a first-order **masked**
implementation — using the public *d0nj0n* EM dataset.

## Experiment plan (status)

| ID | Experiment | Status |
|----|------------|--------|
| E1 | Baseline profiled attack on the **reference** implementation (train + test on reference). | **Done** — key coefficient recovered in ~12 traces. |
| E2 | **Deep learning vs classical** (CPA, templates) on the same reference data. | **Done** — DL ~12 traces vs template ~100, CPA several hundred. |
| E3 | **Cross-implementation** transfer: train on reference, attack **pqm4** (no retraining). | **Done** — transfer fails; pqm4's own leakage model (raw 32-bit product, not the reduced value) gives a ~9x key-space reduction but plateaus. Value-model run (full-recovery attempt) in progress. |
| E4 | **Cross-modality** transfer: EM ↔ power. | Blocked — the d0nj0n dataset is EM-only; needs a separate power dataset. |
| E5 | Attack the **masked** (protected) implementation — second-order (`b = b_s0 + b_s1 mod q`). | Prepared (data layout characterised); not yet run. |
| E6 | *(optional)* Full-key recovery: all 256 coefficients. | Not started. |

See [plan.md](plan.md) for details and the live plan doc:
https://claude.ai/artifact/L6qFtDa1t4PTJZRF4ENd5V

## Layout

```
code/      attack + training scripts (Kaggle/Colab kernels, classical baselines)
results/   guessing-entropy curves (.npy), plots (.png), and manifests per experiment
paper/     LaTeX scaffold
```

## Key method

- **Target:** `basemul` intermediate. The device uses Montgomery arithmetic, so the
  reference attack labels on `HW(fqmul(a, b))` with `fqmul(x,y) = x·y·2^-16 mod q`.
- **Metric:** guessing entropy (GE) = rank of the true secret coefficient among all 3329
  candidates vs. number of attack traces; traces-to-disclosure (TTD) = first trace count
  with GE ≤ 0.5 (full recovery).
- **Model:** 1-D CNN (4 conv blocks + dense head), per-epoch checkpointing with resume.

## Reproducing

Data is **not** committed (raw traces are large; see `.gitignore`). Obtain the d0nj0n
ML-KEM EM dataset, build the per-experiment trace/label `.npy` subsets, then run the
scripts in `code/` on a GPU (Kaggle or Colab). `code/run_kaggle.py` drives the Kaggle path.

## Note on file naming

Some scripts carry internal working names (`e2b/e2c/e2d`) from development; these are all
part of **E3** (pqm4) — the raw-product HW model, the scaled 40k/20k run over two
coefficients, and the value-based model respectively. `e2_dl_vs_classical.py` produces E2.
