# Cover letter — Neurocomputing submission

**[PLACEHOLDER: Date]**

To the Editor-in-Chief and Editorial Board,
*Neurocomputing*

Dear Editors,

We are pleased to submit our manuscript, **"Deep-Learning Side-Channel Analysis of ML-KEM
(Kyber-768): An Implementation-Aware Architecture and the Information Limits of Portability and
Masking,"** for consideration as a research article in *Neurocomputing*.

**Scope and fit.** The paper develops and evaluates a deep-learning framework (SILA-Net) for
profiled side-channel analysis of the post-quantum standard ML-KEM, and characterises, both
empirically and information-theoretically, when learned representations can and cannot help. It
sits squarely within the journal's interest in representation learning, attention mechanisms,
self-supervised learning, uncertainty-aware prediction, and their rigorous evaluation on a
demanding real-world signal-analysis problem.

**Main contributions.**
1. A mechanistic result on *leakage-model portability*: attack models fail to transfer across
   ML-KEM implementations because the exploitable intermediate itself changes, not merely because
   of distribution shift — demonstrated across reference, pqm4, and masked implementations and
   confirmed by gradient attribution.
2. An information-theoretic analysis (data-processing, metadata-invariance, Bayes-error, and
   attention-pooling propositions) that bounds what any learned attack can achieve, explaining the
   observed pqm4 plateau as an informational rather than architectural limit.
3. SILA-Net, an implementation-aware, self-supervised network, evaluated honestly with
   pre-registered success criteria: it *matches* but does not beat a plain CNN on recovery, while
   yielding one portable, reproducible architectural lesson — attention pooling halves
   traces-to-disclosure and removes seed-to-seed instability versus the global-average pooling
   standard in the field.
4. An LLM-guided semantic-conditioning extension reported as an honest negative result in the
   few-implementation regime, with a structural and information-theoretic explanation.

**Integrity.** All success criteria and model-selection rules were fixed before attack-set
outcomes were seen; no result was tuned on attack-set guessing entropy. We report every outcome —
win, tie, and loss — plainly, including the negative LLM result. All code, result files, and seeds
are publicly available.

**Originality and ethics.** This manuscript is original, has not been published elsewhere, and is
not under consideration by another journal. It analyses only previously published, public datasets;
no new primary measurements were collected and no live systems were attacked. All authors have
approved the submission and declare no competing interests.

We believe this work will interest the journal's readership both as a methodological study of
representation learning under hard information limits and as a rigorous, reproducible evaluation
template for a security-critical application. We thank you for your consideration.

Sincerely,

**[PLACEHOLDER: Author name]**
**[PLACEHOLDER: Affiliation]**
**[PLACEHOLDER: Email]**
