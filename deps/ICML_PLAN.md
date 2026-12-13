# ParaLLax → ICML 2027: plan v2 (2026-12-13, after the P11 audit)

**Decision.** What the paper must contain to earn a strong accept at ICML 2027. The full paper is due Jan 22, 2027 AoE; the abstract Jan 14. About 5.5 weeks remain.

## 1. The paper in one sentence

Benchmarks for reasoning verifiers can be partly passed without reading the reasoning. Here is a pre-registered protocol that measures how much: text-free nulls, null-adjusted verifier scores, matched pairs and causal rewrites. It is applied to ProcessBench, PRMBench and PRIME.

## 2. What today's audit established (P11 + exploratory P11x; details in RESULTS.md)

**Step level, ProcessBench.** Three features a causal PRM can see (step index, step length, LaTeX density) predict first-error steps at AUROC 0.776. Of three PRMs, only RLHFlow beats that (0.802). Shepherd scores 0.735 and Qwen 0.559.
- Position is not the mechanism: position alone gives 0.543.
- Comparing only same-position steps leaves the PRMs unchanged or better.
- The mechanism is step length: first-error steps are longer.
- Controlling for step features reduces RLHFlow from 0.802 to 0.735 and Shepherd from 0.735 to 0.697. Qwen falls to chance (0.509).

**Step level, PRMBench.** The labels are predictable from *relative* position, i.e. errors are injected late in chains (0.761).
- This needs the total step count, which whole-solution judges see but causal PRMs do not.
- Prefix-only features give only 0.599.

**Solution level:**
- ProcessBench: 0.78, surface-predictable.
- PRIME: about 0.63, on the 0.60 boundary (see RESULTS, D6a).
- PRMBench pooled: 0.57, weak. Within pairs, though, the null picks the error-injected version 71% of the time: injection lengthens the text.

**Not shown yet:**
- That *current* strong verifiers exploit any of this (needs GPU scoring).
- That rankings change.
- Causal sensitivity (needs rewrites).

## 3. The strong-accept bar (what reviewers must be able to say)

Ordered by impact on the decision:

1. **"They tested the verifiers people actually use."** At least 6 verifiers on all three benchmarks, including current strong ones:
   - Qwen2.5-Math-PRM-7B (and the 72B in 4-bit if it fits)
   - Skywork-PRM (fix the adapter)
   - RLHFlow and Math-Shepherd
   - one generative verifier/critic (e.g. QwQ-32B or an R1-distill used as judge)

   Report raw vs null-adjusted scores and the Kendall τ between rankings. *Without this, the paper reads as auditing old PRMs. This is the single biggest risk.*
2. **"The effect is causal, not just correlational."** Run P8 with RATE's rewrite-twice estimator: length-only edits at fixed validity, and the causal effect of length on each verifier's score. Position it against EST-PRM: EST-PRM stress-tests verifiers with perturbations; P8 estimates causal effects on natural benchmark data.
3. **"It generalizes."** Three benchmarks, two levels, four subjects (PRIME is 61% non-math). Report the borderline and weak results as such.
4. **"They give the field a fix."** Three parts:
   - Null-adjusted reporting, the evaluation analogue of length-controlled AlpacaEval.
   - Position-stratified and length-matched step AUROC.
   - A small package plus matched subsets: PRMBench is Apache-2.0; for PRIME release only IDs and a script, since it has no licence.
5. **"We trust them."**
   - Pre-registration with timestamps and disclosed deviations D1–D6a.
   - Negative results in the appendix (Step-SDAE not needed, the Step-SDVAE collapse, the PRIME boundary).
   - No withdrawn claim resurfaces.
6. **"It's well placed and fair to prior work."**
   - Construct-validity framing (Bean et al., NeurIPS 2025, with their checklist in an appendix).
   - Hypothesis-only baselines (Poliak et al. 2018) and annotation artifacts (Gururangan et al. 2018).
   - Length-controlled AlpacaEval (Dubois et al. 2024) and RATE (Reber et al., ICML 2025).
   - Verifier-bias work: CoLD, PRISM, EST-PRM.
   - Tone: the artifacts follow naturally from construction choices (first-error labelling, late injection, lucky-guess sampling). We add diagnostics; we do not debunk.

## 4. Reviews → status

| Concern | Status after today |
|---|---|
| Difficulty not measured (R2, R3, R4) | Done (P2), plus PRMBench holds difficulty fixed by pairing |
| Over-control / dataset (R1, R2) | Control ladder (P2b/c); text-free null with and without metadata (P11) |
| Fixed-problem test (R1) | Matched pairs P1b (0.674 vs 0.539). PRMBench gives about 6k same-problem pairs for the null; verifier pair accuracy needs GPU scoring |
| Threshold-free within-dataset (R1) | Done (P3); everything in AUROC/AUPRC |
| Single small corpus (R2, R4) | **Addressed**: three benchmarks, about 11k solutions, 89k labelled steps |
| No rewrites (R4) | Open: P8 (RATE) |
| Math only (R4) | Partly addressed: PRIME chemistry, biology, physics |
| Step-SDAE necessary? (R4) | Answered no (P4, P5′); it becomes the "learned content probe" |
| Writing / figures / citations (R2, R4) | Open: rewrite around §1, with figure titles that state conclusions |

## 5. Plan, in order (pre-register every new analysis before running it)

| When | Work | Where |
|---|---|---|
| Dec 14–16 | P9 aggregate. Pre-register P12, the GPU verifier audit: model list, gates, null-adjusted scores, stratified step AUROC, Kendall τ, PRMBench within-pair verifier accuracy. | A100 for P9; Mac for the writing |
| Dec 16–23 | P12: score ≥ 6 verifiers on ProcessBench-AC, PRIME-AC and PRMBench. | A100 (vLLM / HF) |
| Dec 23–30 | P8: RATE rewrites (length-only, fixed validity) on about 600 solutions with an open rewriter; rescore with all verifiers. | A100, no API cost |
| Dec 30–Jan 6 | Analysis, figures, matched subsets, protocol package (anonymized repo). | Mac |
| Jan 6–14 | Write the paper. Freeze title and abstract by Jan 14. | — |
| Jan 15–22 | Independent critique by a different model (you run it; prompt in ICML_STRATEGY.md); fix; AI-use disclosure; submit. | — |

**What would change the plan:**
- **If strong verifiers clear the nulls by a wide margin and rankings don't move,** the paper becomes: benchmarks carry artifacts, strong verifiers don't exploit them, and here is how to measure that. Still publishable, but a weak accept at best.
- **If rewrites show length sensitivity in strong verifiers,** that becomes the headline.

## 6. Admin (each can sink a submission)

- **Double-blind:**
  - The GitHub repo and the MATH-AI paper carry your name.
  - Use an anonymized mirror (anonymous.4open.science).
  - Export the pre-registration commit log (hash, time, message) as a file so the timestamps can be checked after review.
- **MATH-AI archival status:** confirm it is non-archival, or ICML's dual-submission rule applies.
- **ICML 2027 CFP:** re-check the contribution types, page limit, AI-use disclosure and reciprocal reviewing on icml.cc.
- **Licences:** PRIME has none (analysis only, never redistributed); PRMBench is Apache-2.0; check ProcessBench's.
- **Citations to read in full before citing:** PRIME, PRMBench, ProcessBench, EST-PRM, CoLD, PRISM, RATE, Bean et al. 2025, Dubois et al. 2024, Poliak et al. 2018, Gururangan et al. 2018.
