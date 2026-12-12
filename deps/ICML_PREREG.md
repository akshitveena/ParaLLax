# ParaLLax — ICML 2027 pre-registered analysis plan

Written and committed **before** running any analysis listed below. The git commit timestamp of
this file is the registration time. Any later deviation is logged in the *Deviations* section at
the bottom with the reason and its effect on the result. Results that contradict a hypothesis are
reported, not dropped.

Corpus for everything below unless stated: the 1,700 answer-correct ProcessBench solutions
(1,547 distinct problems; A/B labels are 100% human-derived from ProcessBench step annotations).
Positive class = Type B. "Detector" = Step-SDAE (frozen MiniLM encoder, default config, 30 epochs).

---

## P1. Fixed-problem pilot (reviewers R1, R2, R4)

**Question.** Holding the problem fixed (difficulty exactly constant), does the detector still rank
the Type-B solution above the Type-A solution?

**Data.** Every problem with ≥1 A and ≥1 B solution (40 problems, 43 A×B pairs; known in advance
from a count only — no scores were looked at). Problems matched by exact stripped problem text.

**Leakage rule.** Every solution of a pair problem is excluded from training. Detector trained on
the remaining records, 5 seeds (0–4); score = mean P(B) over seeds.

**Primary metric.** Pairwise accuracy = P(score_B > score_A), ties = 0.5, averaged over all A×B
pairs. 95% CI by 10,000-draw bootstrap **resampling problems** (cluster bootstrap), seed 0.

**Comparators (same pairs, same training records):**
1. difficulty-only null: logistic regression on [log length, LaTeX density, n_steps, dataset];
2. length-only: score = log length (longer = more Type-B);
3. pooled SBERT: mean of step embeddings → logistic regression.

**Decision rule.**
- *Supports* the headline if the detector's CI lower bound > 0.5 **and** its point estimate exceeds
  every comparator's.
- *Inconclusive* if the point estimate exceeds comparators but the CI includes 0.5 (expected risk
  at n = 43). Then the generated fixed-problem corpus (P6) is required before claiming it.
- *Warning* if the detector's point estimate ≤ the null or ≤ length-only. Then the ICML headline is
  re-scoped before more writing.

## P2. Directly measured difficulty (R2, R3, R4)

**Measures.** MATH problems → MATH-500 `level` (1–5); Omni-MATH problems → its `difficulty` rating.
Matched by normalized exact problem text against the locally cached datasets. Match rate reported;
only matched problems are used; unmatched problems are not imputed.

**Analyses.**
- (a) Type-B rate by measured difficulty *within* each dataset. Test: Spearman ρ between difficulty
  and the B label, plus a logistic-regression slope with 95% CI. Hypothesis: positive slope.
- (b) Null variants, held-out AUROC and AUPRC (5 seeds, the standard seed-based 80/20 split):
  {surface}, {surface + dataset}, {measured difficulty}, {surface + measured difficulty}.
  The deployment-realistic null is the one **without** dataset ID; the 0.515 null is reported as an
  upper bound.
- (c) Control rerun with measured difficulty replacing dataset ID in the confound set; report the
  detector's controlled AUROC under both confound sets.

## P3. Threshold-free metrics within each dataset (R1)

Held-out AUROC and AUPRC per dataset (MATH, OlympiadBench, Omni-MATH; GSM8K reported but not
interpreted, n_B ≈ 7) for: difficulty-only null, pooled SBERT, Step-SDAE raw, Step-SDAE controlled.
5 seeds, mean ± sd. No thresholds.

## P4. Simple baselines (R4)

Same splits and confound control as the headline. (i) mean-pooled step embeddings + logistic
regression; (ii) attention pooling over step embeddings with no denoising bottleneck, trained with
the chain loss only. Report raw and controlled AUROC, 5 seeds. If a baseline matches Step-SDAE
within its sd, the paper says so and presents Step-SDAE as the demonstration vehicle, not as a
necessary architecture.

## P5. Conditional-VAE instrument (appendix; R1, R2 over-control)

Step-level CVAE: the decoder receives measured difficulty c; latent z (per step) is encouraged to
carry no difficulty because c is given. Probe A/B on attention-pooled z. Report (i) difficulty
decodability from z (R²; should fall), (ii) validity AUROC from z. **Convergence** = (ii) within
0.03 AUROC of the residualized controlled AUROC from P2(c). Run after P1–P4. If posterior collapse
(KL < 0.1 nats/step) occurs, report the run as failed rather than tuning until it works.

## P6–P8. Deferred (need GPU or paid API; separate pre-registration addendum before running)

- P6. Generated multi-sample corpus: fixed-problem pairs at scale, empirical solve rate as difficulty.
- P7. Best-of-N: does PRM reranking select Type-B; does a confound-controlled score fix it.
- P8. Controlled rewrites scored by PRMs (inert padding + LLM paraphrase preserving steps).

---

## Deviations

**D1 (added 2026-12-12, after P1 returned WARNING, before running P1b).** P1 used a leakage-free
detector and tied the null (0.651 vs 0.651). The earlier matched-pair result in RESULTS.md (Phase MP,
0.871 vs 0.555) used a detector trained on all records, including the matched solutions. Added:

**P1b. Leakage-free rerun of the coarsened-exact-matching (CEM) pairs.** 5-fold cross-fitting grouped
by problem (GroupKFold); for each fold, train the frozen detector (seed 0, 30 epochs) and the
difficulty-only null on the other four folds, score the held-out fold → out-of-fold P(B) for all
1,700. Then the identical CEM procedure as Phase MP (same dataset, exact n_steps, |Δ log length| ≤
0.1, greedy nearest match) and pairwise accuracy with a 10,000-draw bootstrap over pairs. Whatever
the result, it replaces 0.871 / 0.555 in RESULTS.md as the reportable number.
