# C1 — Cross-implementation leakage characterization

Max |CPA| correlation of each candidate intermediate against the trace, per implementation.
`operand_b_HW` is a **secret-independent baseline** (the known operand); it cannot recover
the key and is shown only to confirm the devices leak loaded values. Key-recovery
intermediates depend on the secret `a`.

| Implementation | reduced product HW(fqmul) | raw product HW(hi16) | raw product HW(hi20 byte) | operand HW (baseline) |
|---|---|---|---|---|
| reference      | **0.411** | 0.617 | 0.601 | 0.574 |
| pqm4           | 0.040 | **0.317** | 0.316 | 0.371 |
| masked share 0 | 0.040 | 0.691 | **0.694** | 0.652 |
| masked share 1 | 0.042 | **0.545** | 0.538 | 0.465 |

## Finding
- The **Montgomery-reduced product (fqmul) leaks only on the reference** implementation
  (0.41) and is at noise level (~0.04) on pqm4 and both masked shares.
- The **raw 32-bit product leaks on every implementation** (0.32–0.69).

So the reduced product is a *reference-specific* intermediate (the reference C code
materialises the reduced value in a leaky way; the optimised and masked builds keep the
product in registers, exposing the raw product). The raw product is the *universal* one.

## Consequences
- **C1:** a model trained on the reference's reduced-product label is implementation-specific
  and goes blind on pqm4/masked — the mechanistic cause of the transfer failure in E3.
- **C2 (hypothesis to test in A2):** the portable label is the raw product; a raw-product
  model should transfer across implementations where the reduced-product model cannot.
- This doubles as a practical **leakage-model auto-detector**: run CPA for each candidate
  intermediate on an unknown target and pick the argmax to pick the right attack label.

Artifacts: `results/C1_leakage/C1_leakage_table.json`, `C1_leakage_heatmap.png`;
code `code/c1_leakage_characterization.py`.
