# Phase 1 — Raw-product leakage-label verification against pqm4 source

**Date:** 2026-12-26
**Goal:** verify the central mechanistic claim (pqm4 leaks the *raw pre-reduction product*, not the reduced value) against the **actual published pqm4 Cortex-M4 assembly**, checking signedness, multiply width, and bit extraction — as the Neurocomputing review demanded ("verify against the actual compiled implementation ... This is more important than introducing another neural-network architecture").

**Source analysed:** `mupq/pqm4` → `crypto_kem/ml-kem-768/m4fspeed/fastbasemul.S` (saved alongside as `pqm4_fastbasemul.S`).
**Caveat (unchanged from the paper):** we verify against the *published* pqm4 source, **not** the exact binary used for the EM capture (which we do not have). The empirical CPA anchor (raw 0.32 vs reduced 0.04, from C1) remains the build-agnostic evidence; this source analysis corroborates the *mechanism* and refines the label description.

---

## What the assembly shows

The basemul is done in three routines:

1. `basemul_asm_opt_16_32(int32_t *r, const int16_t *a, const int16_t *b, const int16_t *aprime)`
2. `basemul_asm_acc_opt_32_32(int32_t *r, ...)`
3. `basemul_asm_acc_opt_32_16(int16_t *r, ..., const int32_t *tmp)`

Core multiply instructions: **`smuad` / `smuadx` / `smlad` / `smladx`** (signed dual 16×16 multiply[-accumulate]).

```
ldr poly0, [aptr], #4        ; loads TWO packed int16 coefficients
ldr poly1, [bptr], #4
smuad  tmp2, tmp2, poly1     ; tmp2 = a_bottom*b_bottom + a_top*b_top  (32-bit)
str    tmp2, [rptr_tmp], #4  ; <-- stores the FULL 32-bit product, UNREDUCED, to int32_t[]
...
smlad  res0, tmp2, poly1, res0   ; 32-bit multiply-accumulate
plant_red q, qa, qinv, res0      ; <-- reduction happens HERE, only in routine 3
pkhtb  res0, res1, res0, asr#16  ; pack back to int16
str    res0, [rptr], #4          ; store reduced int16 result
```

### Verified facts (confirm the paper's claim)
- **The reduced value is NOT what sits in the register/memory at multiply time.** Routines 1–2 compute and `str` the **full 32-bit product into an `int32_t` array** with no reduction. Reduction (`plant_red`) and the narrowing back to 16-bit (`pkhtb`) happen only in routine 3. → A model trained on the *reduced* product is looking at a quantity that is not present at the leaking instruction. This is exactly C1.
- **Operands are 16-bit**, loaded two-per-word (`ldr ...,#4` on `int16_t*`). → our 16-bit-operand assumption is correct.
- **The product is full machine width (32-bit) before reduction.** → our "raw 32-bit product, high bits leak" model is mechanistically right.

### Honest refinements the source forces (to fold into the Methodology rewrite, Phase 9)
1. **It is a *dual*-MAC, not a single product.** `smuad` computes `a_b·b_b + a_t·b_t` (two coefficient products summed), interleaved with a zeta twiddle (`aprime`). Our label `HW(((a·b)&0xffffffff)>>16 & 0xffff)` models a **single** 16×16 product's high half. It is therefore a **proxy** for the leaking register, not a bit-exact model of the `smuad` output. The empirical CPA (0.32) shows the proxy is good enough to correlate; we should state it is a proxy, not claim bit-exactness.
2. **Operands are signed `int16_t`.** Our generator treats operands as unsigned for the HW computation. For non-negative coefficients this is identical; for negative values two's-complement changes the exact bit pattern (and hence HW). This is a second reason the label is a proxy. Worth a sentence + (optionally) re-running C1 with signed operands to check the CPA barely moves.
3. **This build uses Plantard reduction (`plant_red`), not Montgomery.** The *reference* C build uses Montgomery `fqmul = a·b·2⁻¹⁶ mod q`; this optimised pqm4 build reduces with **Plantard**. So the "reduced product" is not even in the same representation across the two implementations — which *strengthens* C1 (the reference's Montgomery-reduced label is doubly inapplicable to pqm4). Caveat: the EM capture's specific build may predate the Plantard switch; state this as build-dependent.

---

## Verdict
- **Core claim CONFIRMED:** pqm4 holds/stores the unreduced full-width product at the leaking operation; the reduced value is not present there. Raw-product label is mechanistically justified, not just empirically.
- **Label is a validated proxy**, not bit-exact: single-product vs dual-MAC, unsigned vs signed, Montgomery vs Plantard. None of these contradicts the paper; they make the description precise and honest.
- **Action items for Phase 9 rewrite:** (a) describe the `smuad` dual-MAC + deferred `plant_red`; (b) call the hi16 label a proxy; (c) note signedness; (d) note Montgomery-vs-Plantard as build-dependent; (e) keep the "did not disassemble the exact capture binary" caveat.
- **Feeds Phase 8 (LLM branch):** this verified semantics is the **ground-truth** the LLM's implementation-semantic extraction will be scored against (not another LLM).
