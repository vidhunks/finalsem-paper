# A2 — cross-implementation transfer with the portable raw-product label

Tests contribution C2: the raw 32-bit product leakage model is portable across
implementations, so a model profiled on `reference` can be *adapted* to `pqm4` by
fine-tuning, even though the two have different trace geometry (POI 1676 vs 2096). Both
cropped to a 1000-sample window around their POI.

## Robust findings (consistent GE, confirmed by TTD)
- **Reference raw-product model recovers on its own implementation:** GE→0, TTD 862. The
  raw label is learnable and sufficient on `reference`.
- **Zero-shot transfer fails:** the reference model applied directly to pqm4 gives GE 488,
  no recovery (TTD −1). The leakage *model* is shared but the trace representation is not —
  transfer needs adaptation, not copy.
- **The reduced-product label fails on pqm4:** GE 1285, no recovery. Confirms C1 — the
  reduced product does not leak on pqm4, so only the raw-product label is portable.

## Fine-tune vs scratch (GE_min — interpret with care)
| pqm4 profiling traces | scratch GE_min | fine-tune GE_min |
|---|---|---|
| 2,000  | 1073 | 163 |
| 5,000  | 781  | 483 |
| 10,000 | 166  | 431 |
| 40,000 | 18*  | 591 |

Fine-tuning from the reference model gives a large **warm-start advantage when pqm4 data is
scarce** (GE 163 vs 1073 at 2k traces): the portable label transfers useful features. As
pqm4 data grows, training from scratch catches up and the warm start washes out — expected
for fine-tuning. **Caveat:** these are single-run GE_min values, and (per A5b) GE_min over a
noisy rank curve catches transient dips — the scratch "18*" at 40k is almost certainly such
an artifact (no TTD; cf. A5b where a transient "19" smoothed to ~155 and never recovered).
None of the pqm4 conditions achieve a stable TTD, consistent with the A4/A5 plateau. (A
rigorous multi-seed GE_final/TTD version of the scratch-vs-fine-tune comparison is a planned
strengthening pass; the robust findings above do not depend on the noisy GE_min column.)

## Conclusion
The raw-product leakage model is **portable in the sense that matters**: it is the label
that leaks on both implementations (C1), both networks key on its POI (A1), and it provides
a transferable warm start under data scarcity. It is **not** a magic transfer — the pqm4
plateau still bounds final performance regardless of initialization (A4/A5). This is the
honest C2 result: portability of the *leakage model*, not implementation-independent attack
success.

Artifacts: `A2_transfer.json`; code `code/a2_cross_impl_transfer.py`.
