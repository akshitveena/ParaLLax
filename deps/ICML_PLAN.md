# ParaLLax → ICML 2027: plan (2026-12-13)

**Decision.** What to change so the paper is accepted at ICML 2027 (full paper due Jan 22, 2027 AoE; abstract Jan 14). About 5.5 weeks remain.

**Question.** What makes this an ICML paper rather than a workshop paper? The candidate answers were:
- (a) a better detector
- (b) more and larger corpora
- (c) an evaluation contribution: an audit of the field's benchmarks plus causal evidence
- (d) better writing alone

**Answer.** (c), with (b) as the means to get there. Option (a) has been tested and rejected (P4, P5′, P9 pending). Option (d) is necessary but not enough.

## 1. Honest potential

| State | My estimate of acceptance |
|---|---|
| Current paper, polished | ~10–15% |
| With the plan below executed well | ~30–40% (ICML base rate ~27%) |
| Strong accept | Unlikely for a single-author evaluation paper; aim for a clean accept |

These are judgement calls, not measurements.

**What is already strong:**
- A clear, under-tested question: do verifiers read validity or difficulty?
- Human labels.
- A pre-registered protocol with logged deviations.
- Withdrawn claims are documented.
- Leakage-free matched pairs: 0.674 vs a null of 0.539.
- Measured difficulty (P2).
- The arithmetic rival is quantified (P10).

**What is weak:**
- One corpus (1,700 solutions).
- The fixed-problem pilot ties the null (43 pairs).
- No causal (rewrite) evidence.
- The detector is not necessary (P4).

## 2. Landscape (what changed since the workshop)

| Work | What it does | Threat or use |
|---|---|---|
| PRIME, ACL 2026 (arXiv 2602.11570) | 2,530 expert-labelled college STEM samples. Finds verifiers miss "lucky guesses" (correct answer, flawed derivation). Uses difficulty-aware filtering. Claims verifier accuracy on PRIME predicts RLVR gains (R² > 0.92). | Biggest novelty threat, and also the biggest opportunity. It reports raw detection without a surface or difficulty null. Auditing it is the paper's strongest possible new result. Data is stated as released (GitHub/HF); not yet verified. |
| PRMBench (2501.03124) | Synthetic error injection; 6,216 samples. | Audit target: injected errors may shift length and surface statistics. |
| RATE, ICML 2025 (Reber, …, Veitch) | Causal effect of an attribute on a reward model via LLM rewrites, corrected by rewriting twice. | The established method for P8 (controlled rewrites). Adopting it answers R4 with a method ICML reviewers already accept. |
| CoLD (2507.15698) | Training-side length debiasing for PRMs. | Differentiate: CoLD fixes the model, ParaLLax fixes the measurement. Audit a CoLD-debiased PRM under the protocol, if weights are available. |
| Verifiable Counterfactual Supervision (2605.02395) | Paired correct/erroneous trajectories with known first error; mostly logic. | Related design to fixed-problem pairs; cite and differentiate. |
| ConfLens, NeurIPS 2026 (2609.35074) | Detects shortcut reasoning via premature answer confidence. | A different verifier family; optional extra row in the audit. |
| Socratic-PRMBench | Reports PRMs rely on surface pattern recognition. | Supporting prior evidence; cite. |

## 3. Reframing (the single most important change)

- **From:** "Step-SDAE disentangles difficulty from validity."
- **To:** "Benchmarks for unsound-but-correct reasoning confound validity with difficulty and surface form. Here is a protocol that separates them, an audit of three benchmarks and several verifiers, and causal rewrite evidence."
- **Contribution type:** Evaluations / benchmarks.
- **Step-SDAE** becomes one of the audited detectors. P4 and P5′ go to the appendix.

## 4. Reviews → actions

| Concern (reviewer) | Status | Action |
|---|---|---|
| Difficulty not measured (R2, R3, R4) | Done (P2) | Report MATH level and Omni rating; rename to "text-free surface null" |
| Over-control / dataset variable (R1, R2) | Partly (P2b/c) | Show control sets {surface}, {+dataset}, {+measured difficulty} side by side |
| Fixed-problem experiment (R1) | Pilot ties the null (43 pairs) | Matched pairs (P1b) as the primary; scale up fixed-problem pairs (P6) or via PRIME if it has multiple responses per problem |
| Threshold-free within-dataset metrics (R1) | Done (P3) | Main table in AUROC/AUPRC; no f1 headline |
| Single small corpus (R2, R4) | Open | Audit PRIME + PRMBench (**top priority**) |
| No controlled rewrites (R4) | Open | P8 with the RATE estimator |
| Math only (R4) | Open | PRIME includes engineering; state scope honestly |
| Is Step-SDAE necessary (R4) | Answered: no (P4) | Say so; make it a demonstration |
| Writing, notation, figures, citations (R2, R4) | Open | Rewrite around one claim; conclusion-titled figures; cite PRIME, RATE, CoLD |

## 5. Plan (pre-register each item before running)

| Week | Work | Compute / cost |
|---|---|---|
| Dec 14–20 | P9 aggregate. **P11 benchmark audit:** text-free null + controls on PRIME and PRMBench. | P9 on A100; P11 on Mac CPU. Needs permission to download PRIME/PRMBench. |
| Dec 14–27 | **P8 rewrites (RATE):** length-only and verbosity-only rewrites of fixed-validity solutions, rewritten twice; measure verifier score shift vs validity effect. | A100 with an open rewriter (e.g. Qwen2.5-32B via vLLM) avoids API cost. |
| Dec 21–Jan 3 | ≥ 3 verifiers × 3 corpora under one protocol (Shepherd, RLHFlow, Qwen-PRM, one generative verifier). Scale fixed-problem pairs (P6) only if labels are affordable. | A100 |
| Jan 4–14 | Rewrite paper; figures; AI-use disclosure; release the protocol as a package. Abstract Jan 14. | — |
| Jan 15–22 | Independent critique by a different model; fix; submit. | — |

**What to cut:**
- Step-SDAE as the contribution.
- Further detector variants.
- MHCoT.

**P6 risk:** labelling generated solutions needs humans or a judge. A judge's labels are noisy, and paid judging needs your approval. PRIME's expert labels may substitute.

## 6. Where the plan flips (switching values)

**If the text-free null is near 0.5 on PRIME and PRMBench:**
- The confound would be specific to ProcessBench.
- Then: report it honestly, and narrow the claim to "ProcessBench-style corpora." That still beats one corpus, but loses the headline.

**If rewrites show verifier scores do not move with length at fixed validity:**
- The confound lives in the labels/benchmarks, not the verifiers.
- That is still a strong evaluation paper ("benchmarks are confounded"), so the framing works either way.

**If fixed-problem pairs at scale tie the null:**
- The controlled-signal claim weakens.
- Then: lead with the audit and rewrites, and present the controlled signal as modest.

**If PRIME data is not usable:**
- Fall back to PRMBench + ProcessBench + a generated corpus.

## 7. Not verified

- Each landscape row comes from search abstracts or snippets, not full texts. Read PRIME, RATE, CoLD and 2605.02395 before citing them.
- The PRIME release contents and licence are unchecked.
- The ICML 2027 contribution-type list was checked in an earlier session and should be re-checked on icml.cc before submitting.
- No independent critique by a second model has been run. The prompt is in `deps/ICML_STRATEGY.md`.
