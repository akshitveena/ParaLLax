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

**D2 (added 2026-12-12, after the MATH test-set download, before running P2–P4).** Decisions the
plan left open, fixed now without having seen any P2–P4 output:
1. *Coverage.* Measured difficulty is available for 1,000 problems: MATH 500/500 (levels 1–5, matched
   to the full 5,000-problem MATH test set; only 57 are in MATH-500) and Omni-MATH 500/500 (rating).
   OlympiadBench and GSM8K have no rating; P2(b) and P2(c) therefore use only MATH + Omni-MATH rows.
2. *Common scale.* MATH levels and Omni-MATH ratings are on different scales, so pooled analyses use
   the **within-dataset percentile rank** of the rating (0–1). This removes between-dataset difficulty
   on purpose, so it is the conservative test of "difficulty itself". P2(a) also reports, per dataset,
   the threshold-free AUROC of the raw rating used directly as a Type-B score (no fitting).
3. *No checkpoint reuse.* For every seed s, the 80/20 split is the standard seed-based shuffle of all
   1,700 records, and a fresh frozen Step-SDAE is trained on that seed's 80%. Earlier checkpoints are
   not reused (their splits may not match — the D1 lesson).
4. *"Raw" vs "controlled" for any representation* = logistic probe on the pooled representation,
   without vs with linear residualization of the representation on the confound set (residualizer
   and probe fit on train rows only). Step-SDAE's pooled representation is the model's
   attention-pooled chain representation.
5. *P4(ii) attention-pool baseline:* one linear attention scorer over the 384-d step embeddings,
   softmax over non-pad steps, weighted sum, linear head, BCE on the chain label; Adam lr 1e-3,
   batch 32, 30 epochs, seed s.
6. *P2(a) slope:* logistic regression of the B label on the standardized rating within each dataset,
   95% CI from 2,000 bootstrap resamples of solutions.

**D3 (added 2026-12-12, after P4, before any code for P9 existed).**

**P9. End-to-end architecture check.** Does per-step structure help once the encoder is fine-tuned,
the regime of the paper's 0.591 headline?

*Selection-leak note found while designing P9.* `train_sdae_e2e.py` picks the best epoch by f1_B on
its validation split and `eval_e2e.py` reports the controlled probe on that same split, so the 0.591
headline used checkpoint selection on the evaluation data. P9 fixes this and measures the size of
the effect.

*Split.* Per seed s ∈ {0..4}: the identical 80/20 shuffle used by `split_recs(recs, s)` and
`probe_f1` (so the test 20% equals the old headline's split). Inside the 80%, a dev set of 12.5% of
it (10% of all), chosen with RandomState(s + 1000), is used only for early stopping. The test 20% is
never used for any choice.

*Models* (same fine-tuned MiniLM init, same text corruption of training inputs, del_ratio 0.25;
AdamW, encoder lr 2e-5, head lr 3e-4, wd 0.01, batch 32, ≤12 epochs, patience 4, selection = dev
AUROC of the model's own chain output):
- **F** — Step-SDAE, heads prm_chain (the paper's model).
- **MP** — mean-pool the step embeddings → linear chain head (chain loss only).
- **AP** — attention-pool the step embeddings → linear chain head (chain loss only).
- **APS** — AP plus a linear per-step head on the step embeddings trained with the step labels
  (per-step supervision without the bottleneck or decoder; separates "structure" from "extra labels").

*Metrics on the test 20%* (pooled representation = F's attention-pooled bottleneck; MP's mean;
AP/APS's attention pool): raw and controlled AUROC / AUPRC / f1_B of the paper's probe (confounds =
`build_confounds`, residualizer and logistic probe fit on the 80%); plus the model's own chain-output
AUROC. Diagnostic only: head AUROC on test at the epoch that would have been chosen by test vs by dev.

*Primary.* Controlled AUROC, F − MP, paired by seed. **The per-step-architecture claim survives only
if** the mean paired difference is ≥ 0.02 **and** its 95% t-interval over the 5 seeds excludes 0.
Otherwise the paper drops "measuring validity requires per-step structure" and presents Step-SDAE as
one demonstration vehicle. Secondary (reported, not decisive): F − AP, F − APS, and AUPRC versions.

**D4 (added 2026-12-12, before any SDVAE code existed). P5 is replaced by P5′ (Step-SDVAE).**

**P5′. Step-SDVAE: a detector that is confound-free by construction.** Question: can a step-level
variational model keep the validity signal while its raw score needs no post-hoc control? And can
validity be separated from surface statistics at all (E5 found them entangled in the 7B)?

*Expectation stated in advance:* controlled AUROC is not expected to exceed ~0.64 (frozen inputs;
P4/E4 ceiling). Success is about the raw–controlled gap, not about a higher number.

*Model.* Inputs = cached frozen MiniLM step embeddings; denoising = 25% of steps replaced by a learned
mask token (`make_corrupt`). Linear 384→256 + 2-layer Transformer encoder (d 256, 4 heads, ffn 512),
then per-step Gaussian heads: z_v (16-d, validity factor) and z_c (48-d, content factor). Decoder:
MLP on [z_v, z_c, c] → clean step embedding, loss 1 − cosine. Conditioning vector c (per solution):
standardized [log length, LaTeX density, n_steps] (fit on train), measured-difficulty percentile
(0 if missing) + missing flag, dataset one-hot (9 dims). Prior N(0, I); β = 1 with linear warm-up over
the first 5 epochs. Heads on z_v only: per-step PRM head (BCE, step labels) and attention-pooled chain
head (BCE). Adversary: gradient reversal (λ = 1) → MLP 16→64→9 predicting c from attention-pooled
z_v (MSE). AdamW lr 3e-4, wd 0.01, batch 32, 30 epochs, seeds 0–4. Evaluation uses posterior means.

*Splits.* Same seed-based 80/20 shuffle as P2–P4 (so numbers pair with P4 seed by seed). A Step-SDAE
reference is retrained on the same splits for the decodability comparison.

*Metrics (test 20%).* Representation = attention-pooled z_v means. Raw and controlled AUROC/AUPRC
with the P4 probe (residualize on [1, surface, dataset one-hot], fit on train). Chain-head AUROC.
Confound decodability from the pooled representation: ridge R² for each of log length, LaTeX
density, n_steps; dataset accuracy (logistic). Same for the Step-SDAE reference. Mean KL per step
for z_v and z_c.

*Pairs.* Fixed-problem 43 pairs (P1 protocol: pair-problem solutions excluded from training, 5 seeds,
chain-head P(B)). CEM 334 pairs (P1b protocol: 5-fold GroupKFold by problem, seed 0, out-of-fold
chain-head P(B)). Pairwise accuracy with the same bootstraps.

*Primary success (both required, means over the 5 seeds):*
(1) gap = raw AUROC − controlled AUROC ≤ 0.03 (Step-SDAE's gap in P4 was 0.111), and
(2) controlled AUROC ≥ Step-SDAE reference controlled AUROC − 0.01.
Secondary: lower surface decodability than the Step-SDAE reference.

*Failure rules.* Mean z_v KL < 0.1 nats/step = posterior collapse → run reported as failed, not tuned.
No hyperparameter changes after seeing test numbers; any change goes in a new deviation entry.

*Mech-interp (descriptive, seed 0).* For each z_v dimension: Spearman ρ with each surface statistic
and with the B label; mean-ablation (set to train mean) → change in chain-head AUROC; traversal ±2σ on
all steps → change in mean chain P(B). A dimension is "surface-carrying" if |ρ| > 0.2 with any surface
statistic. Report the controlled AUROC of a probe on the non-surface-carrying dimensions only.

**D5 (added 2026-12-13, before any analysis code existed). New entry P10.**

**P10. Is the PRMs' "difficulty reading" just min-aggregation arithmetic?** Rival explanation (rule 10):
the chain score 1 − min(step scores) rises with the number of steps purely as an order statistic, and
harder problems have more steps. If so, the PRM-difficulty association is arithmetic, not something the
PRM reads.

*Data.* Cached step scores (`results/results_prm/scores*.json`) for every PRM whose step-level gate
AUROC > 0.55 (as in E1); Skywork excluded (adapter produced no rows). Measured difficulty = within-dataset
percentile of MATH level / Omni-MATH rating (P2 matching), MATH and Omni-MATH rows only.

*Aggregators* (higher = more suspicious): min (1 − min), mean (1 − mean), min-of-k (k = 3: average over
200 random 3-step subsets of 1 − min; all steps if fewer than 3), last (1 − last step).
*Arithmetic null:* replace each solution's step scores with i.i.d. draws from that PRM's pooled step-score
distribution, keeping n_steps; aggregate with min; average over 200 draws. This carries length but no
content.

*Metrics, per PRM.* (a) Spearman ρ of each aggregator and of the arithmetic null with measured difficulty
(pooled MATH + Omni rows); 2,000-draw bootstrap over solutions. (b) AUROC for Type B, raw and controlled
(P4 protocol: residualize on [1, standardized log length, LaTeX density, n_steps, dataset one-hot]; fit
on the seed-0 80% split, evaluate on 20%; seeds 0–4, mean).

*Decision rule (per PRM, then majority).* "Arithmetic" if ρ(null, difficulty) ≥ 0.5 · ρ(min, difficulty)
AND ρ(min-of-k, difficulty) ≤ 0.5 · ρ(min, difficulty). "Read" if ρ(null) < 0.5 · ρ(min) AND
ρ(min-of-k) > 0.5 · ρ(min). Otherwise "mixed". Secondary: controlled AUROC of min-of-k vs min.

**D6 (added 2026-12-13, before any P11 analysis code existed). New entry P11: benchmark audit.**

*Inspected before registering (and nothing else):* schemas, row counts, label value counts, label
cross-tabs, number of repeated questions, PRMBench per-category structure. No association between any
label and any text or surface feature was computed. Data: `wonderful9462/PRIME` (PRIME.jsonl, sha256
prefix e2ef111919be163d, no declared licence: analysis only, never redistributed) and
`hitsmy/PRMBench_Preview` (Apache-2.0, sha256 prefix 3efe79ff68875136), stored in git-ignored
`data/external/`.

**P11. Can a benchmark's validity label be predicted without reading the reasoning?** The analogue of
hypothesis-only baselines in NLI. It measures *label predictability from text-free features*, not
whether verifiers use those features (that is P8, rewrites). Wording in the paper: "surface-predictable",
not "confounded".

*Corpora and labels (B = flawed).*
- **ProcessBench-AC**: our 1,700 answer-correct solutions (B = Type B). Group = problem text. Metadata =
  source dataset (4).
- **PRIME-AC**: rows with `result` = 1 (1,455). B = `process` = 0 (429 lucky guesses), A = `process` = 1.
  Group = question. Metadata = `first_level_subject` (4).
- **PRMBench-pairs**: A = unique original processes (deduplicated on question + process text),
  B = modified processes. Excluded: `multi_solutions` (no error by construction). Group = original
  question. **Primary estimate also excludes `redundency`**, where the error is *defined* as added steps
  (length is the construct there); it is reported separately. No metadata (same source; problems paired).
- Secondary: **PRIME-full**, the benchmark's own task: predict `verdict` over all 2,527 rows.

*Steps.* ProcessBench and PRMBench: the given step lists. PRIME: `output` split on blank lines; if that
yields fewer than 2 segments, on single newlines; empty segments dropped.

*Text-free features (primary null, solution level).* log(1 + words), LaTeX density
((count of "\\" + count of "$") / words), number of steps. "+metadata" variant adds the one-hot metadata.
*Flexible null (secondary).* Histogram gradient boosting (sklearn defaults, random_state 0) on 8
character-class features: the 3 above + mean and max log step length, digit fraction, "=" per word,
fraction of steps containing LaTeX.

*Step level.* Labelled steps only. ProcessBench: step label 0/1 (−1 = after the first error, excluded).
PRMBench: steps of modified processes (excluding `multi_solutions`), label 1 iff the 1-indexed position is
in `error_steps`; rows with any `error_steps` index outside 1..n are excluded and counted. Text-free step
features: relative position k/n, log k, log n, log(1 + step words), step LaTeX density. PRIME has no
step labels and is not in the step-level analysis.

*Estimation.* Logistic regression (standardized features) unless stated. 5-fold cross-fitting with
folds assigned by problem (groups permuted with RandomState(0)); out-of-fold scores → AUROC and AUPRC.
95% CI: cluster bootstrap over problems, 2,000 draws. Sensitivity: fold seeds 1–4 reported as a range.
PRMBench-pairs also: within-pair accuracy P(score(modified) > score(original)), cluster-bootstrapped.

*Decision rule (per corpus, primary null).* **Surface-predictable** if the 95% CI lower bound of AUROC
> 0.60; **not surface-predictable** if the upper bound < 0.55; otherwise **weak**. Same thresholds at
step level. The headline "validity benchmarks are surface-predictable" is supported only if at least 2 of
the 3 corpora are surface-predictable at solution level; if PRIME and PRMBench both are not, the claim is
narrowed to ProcessBench-style corpora and this is reported.

*Secondary (descriptive).* (i) Per PRMBench category and per PRIME subject. (ii) Direction: sign of each
standardized coefficient (is B longer?). (iii) Content probe: frozen all-MiniLM-L6-v2 step embeddings,
mean-pooled, standardized LR, same cross-fitting; raw vs controlled (residualized on the corpus's surface
features + metadata, fit on training folds); surface share = (raw − controlled) / (raw − 0.5).
(iv) ProcessBench step level: cached PRM step scores (Shepherd, RLHFlow, Qwen; gate > 0.55 as in E1),
raw step AUROC vs controlled (residualized on the step features). (v) The 2 × 2 of what each benchmark
holds fixed: difficulty (PRMBench yes, by pairing; others no) × surface (none by design).

*Deferred to GPU, registered now.* The same PRMs plus ≥ 1 generative verifier scored on PRIME-AC and
PRMBench; raw vs controlled AUROC per verifier; verifier ranking raw vs controlled (Kendall τ over all
verifiers that pass their gate). Run after P9, before any paper text reports P11.

**D6a (2026-12-13, after a code check with 20 bootstrap draws, before the registered 2,000-draw run).**
(1) Two PRIME outputs are bare integers ("1", "4"); they are converted to text and kept.
(2) Problem identity for grouping: the first implementation keyed on `strip()` text; a group-count
check showed near-duplicate questions (whitespace/case variants) can land in different folds (PRMBench:
1,641 → 1,548 groups after normalization). The key is now normalized (whitespace collapsed, lower-cased).
This also changes the random fold assignment for every corpus. **Disclosure:** in the 20-draw code
check, PRIME-AC was 0.634 [0.608, …] with the `strip` key (surface-predictable; headline 2/3) and 0.628
[0.599, …] with the normalized key (weak; headline 1/3): the PRIME verdict sits on the 0.60 boundary and
moves with fold assignment. Therefore both keys are run with the registered 2,000 draws and both are
reported; the normalized key is primary because it is the correct implementation of "folds by problem".
A fold-seed sweep (seeds 0–4) of the decision quantity is added as descriptive. If the two keys give
different PRIME verdicts, PRIME is reported as **borderline** and the headline rule as **not robustly met**.

**D6b (2026-12-13, after the registered P11 run).** Bug in the *secondary* content-probe analysis: the
controlled probe was trained on rows residualized by fold-specific fits that had seen the test fold
(two-stage cross-fitting), instead of the registered "residualization fit on the training folds". Found
by cross-checking against P4 (registered P11 code gave ProcessBench controlled 0.528; the P4 protocol
reproduces 0.636 exactly, grouped 5-fold gives 0.618; cached embeddings verified identical to the base
encoder, cosine 1.000000). Fixed (per fold: fit on training rows, apply to all, train, score held-out
fold) and re-run. The buggy numbers (ProcessBench 0.528, PRIME 0.586, PRMBench 0.728) are withdrawn.
Primary analyses (solution- and step-level nulls) and the PRM step control (single-stage) are
unaffected.

