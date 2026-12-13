# RiDAE — Results Ledger

Persistent record of benchmarks (numbers were otherwise only in stdout/tmp logs).
All runs in conda env `ridae` (py3.11); prefix `HF_HUB_OFFLINE=1` when no network.
Rigorous numbers are **confound-controlled + leakage-free** unless noted.

---

## Phase 0 — Phenomenon + judge (validated)

- **Wrong-approach-right-answer scales with difficulty** (ProcessBench, human labels, answer-correct subset):
  GSM8K 4% · MATH 19% · OlympiadBench 32% · OmniMath 52%.
- **Mechanism judge vs ProcessBench humans:** Cohen's κ ≈ 0.60, precision 0.84, recall 0.73 (F1 ≈ 0.78).
  Disagreements are mostly *non-causal / self-corrected* errors — our definition is a stricter causal subset.
- PRM800K checked and **ruled out** for the phenomenon (0% — its construction curates good paths).

## Phase 1 — Representation (the core result)

Training corpus: ProcessBench, 1,700 answer-correct solutions (A=1,179 / B=521), human per-step error labels.
Metric: **confound-controlled, leakage-free held-out A/B f1_B** (length/latex/#steps/dataset residualized).

| model | f1_B |
|---|---|
| pooled AE (mean-pool → 64-d)              | **0.286**  (≈ raw-SBERT ceiling; pooling destroys validity) |
| step-structured SDAE+PRM, **frozen** encoder | **0.436** |
| step-structured SDAE+PRM, **e2e** (unfrozen + text corruption) | **0.576** |

Reproduce: `main/train_sdae.py` (frozen) / `main/train_sdae_e2e.py` (e2e, ~166 min CPU) →
`main/diagnose_sdae_e2e.py`.

### Phase 1a — Multi-seed error bars on the core ablation (#1)

5 seeds (each varies init + data order + corruption + 80/20 split together), same
confound-controlled leakage-free probe. `experiments/multiseed_ablation.py`.

| model | f1_B (mean ± std, n=5) |
|---|---|
| raw-SBERT (mean-pooled)      | **0.291 ± 0.045** |
| step-structured SDAE, frozen | **0.497 ± 0.047** |

Gap +0.205 ± 0.062; all 5 seeds positive, CIs non-overlapping. **Honest correction:** the
single-run frozen number in the table above (0.436) was a low draw — the multi-seed mean is
0.497 ± 0.047. Step-structure over raw pooling is the robust, seed-stable effect.

### Phase 1b — Corruption-composition ablation (#2): what carries the signal?

Train the frozen step-SDAE (denoise + PRM + chain) under 5 corruption regimes × 3 seeds; the
denoising *target* is always the clean step sequence, only the corrupted *input* changes.
`experiments/corruption_composition.py`.

| training corruption | f1_B (mean ± std) | Δ vs mask |
|---|---|---|
| **none** (AE + heads, zero corruption) | 0.527 ± 0.037 | −0.015 |
| mask (the default)                     | 0.541 ± 0.052 |  +0.000 |
| shuffle                                | 0.515 ± 0.056 | −0.026 |
| noise                                  | 0.500 ± 0.040 | −0.042 |
| all (mask+shuffle+noise)               | 0.530 ± 0.043 | −0.012 |

**All five regimes are statistically indistinguishable** (every mean in 0.50–0.54, every std
~0.04–0.06, CIs fully overlapping). Critically, **`none` ≈ `mask`**: removing the denoising
corruption entirely costs nothing. → The Type-B signal is **not** produced by the denoising
objective; it is carried by the **step-structured supervised heads** (per-step PRM + chain A/B).
This corroborates the toxicology finding and honestly reframes the contribution as a
*step-structured supervised representation*, not a denoising autoencoder — the "denoising" is
architecturally present but empirically inert for validity discrimination.

### Phase 1c — Content-preservation probe (#1c): is the latent empty, or just unused?

Phase 1b showed the *classifier's* f1_B is flat across corruption regimes — the denoising
objective is inert **for classification**. That does not prove the latent `z` is empty of
content: a flat score only proves the classifier doesn't *need* reconstruction. Phase 1c checks
`z` **directly**, with the two supervised heads switched OFF.

- **Variant R** (recon-only, `--heads none`, L_denoise alone): trained fresh, 5 seeds.
- **Variant F** (full, denoise+PRM+chain): the Phase-1a frozen checkpoints — *same* embeddings,
  *same* per-seed splits as R, so R-vs-F isolates one variable (heads on vs off). (We do **not**
  use `sdae_e2e_best.pt`: it bundles a fine-tuned MiniLM → different embedding distribution →
  not comparable. This matched-frozen F is stricter than the spec's n=1 fallback.)
- **Probe 1 (retrieval):** `r_i =` decode(encode(corrupted_i)); target `t_i =` clean step
  embeddings (the L_denoise target — a frozen MiniLM quantity, so co-adaptation collapse is
  impossible by construction). Candidate-level mean-pool → N=340 val, chance R@1 ≈ 0.003.
- **Probe 2 (specificity):** mean pairwise cosine among `r_i` (collapse detector); targets as ceiling.

`experiments/content_probe.py` (5 seeds).

| metric | R (recon-only) | F (full, frozen) | chance |
|---|---|---|---|
| Recall@1      | **0.996 ± 0.004** | 0.068 ± 0.079 | 0.003 |
| Recall@10     | **0.998 ± 0.002** | 0.275 ± 0.219 | 0.03 |
| Median rank   | **1.0 ± 0.0**     | 45.6 ± 34.8   | ~170 |
| MRR           | **0.997 ± 0.003** | 0.139 ± 0.120 | ~0.02 |
| Decode spec ↓ | 0.299 ± 0.013     | 0.697 ± 0.132 | (target ceiling 0.229) |
| Val L_denoise ↓ | 0.194 ± 0.002   | 0.529 ± 0.044 | — |

**The latent is FULL, not empty — and the heads actively evict content.** Recon-only recovers
its own clean target essentially perfectly (R@1 = 0.996, median rank 1) with near-ceiling
specificity (decode spec 0.299 vs target 0.229 — almost no collapse). The full model retains
little content (R@1 = 0.068, median rank 46), its decodes partially collapse (0.697), and its
reconstruction is 2.7× worse (L_denoise 0.529 vs 0.194). So Phase 1b's "inert" was a fact about
the *classifier*, not the *memory*: `z` holds the content, the A/B classifier simply doesn't use
it, **and training the PRM/chain heads actively trades that content away.** This is the
detection↔generation tension measured, not argued — content-invariance (what validity detection
rewards) and content-preservation (what generation needs) pull the one bottleneck in opposite
directions. Sanity: L_denoise fell 0.62→0.19 every R seed; targets non-degenerate (spec 0.229);
`r_i` std non-zero.

### Phase 1d — Validity in the content-preserving latent (#1d): is it there without supervision?

Phase 1c: content survives with the validity heads off (Variant R, Recall@1 0.996). Phase 1d
asks the other half — is any A/B *validity* signal still inside that content-preserving `z`, even
though nothing ever trained it there? Variant R never had a classifier, so this is a held-out
linear probe on frozen `z`, the identical confound-controlled protocol behind F's 0.497 (clean
candidates in, no corruption, no grad; length/latex/#steps/dataset residualized; fit on train,
eval on held-out val). `experiments/phase1d_validity_probe.py`, 5 seeds.

| representation | f1_B | AUC | accuracy |
|---|---|---|---|
| pooled raw-SBERT (floor, Phase 1a) | 0.291 ± 0.045 | — | — |
| **R (recon-only) latent**          | **0.416 ± 0.032** | **0.693 ± 0.030** | 0.718 ± 0.016 |
| F (full) latent                    | 0.497 ± 0.047 | 0.673 ± 0.031 | 0.739 ± 0.020 |

(F reproduces its Phase-1a 0.497 ± 0.047 exactly — the probe protocol is identical.)

**Outcome (a): validity is largely *latent*, not manufactured by supervision.** R's z — trained
only to reconstruct, never shown an A/B label — probes to f1_B 0.416, **+0.125 above the pooled
floor** and only 0.081 below the fully-supervised F. (Both gaps are confirmed by the Phase-2e
paired bootstrap: R−pooled 95% CI [+0.040, +0.214]; F−R [+0.007, +0.157]. An earlier draft of
this line justified the gap with "≈2.8σ of the floor" using seed-variance — that was an
overclaim; held-out *sampling* variance dominates and the paired test is the valid one.) Strikingly, R's **AUC
(0.693) slightly exceeds F's (0.673)**: the content-preserving latent *ranks* A/B at least as
well as the supervised one — F's f1 edge is a better-calibrated threshold, not better
separability. Read with Phase 1c, the heads pay a large content cost (Recall@1 0.996→0.068) for a
small, threshold-level classification gain (f1 0.416→0.497) and **essentially no new separability
(AUC tied)**. This is direct evidence for the factored direction — a lightweight validity
*readout* on top of a content-preserving encoder (PRM as input feature, not a competing loss
head) — rather than baking A/B into the bottleneck by gradient pressure.

## Phase M4/m5/M7 — reviewer cluster (label provenance, leakage fix, selection pressure)

**M4 — no judge circularity (labels are human).** `chain=='B'` iff a ProcessBench *human* per-step
error label exists — agreement **1.000 across all splits incl. OmniMath**. The κ=0.60 judge was used
only for validation, never for training/eval labels. The M4 premise ("OmniMath labels are LLM-judge")
is false for this corpus; no re-run needed.

**m5 — Table 4 leakage fixed (encoder retrained per held-out dataset).** Leave-one-DATASET-out,
confound-controlled, leakage-free:

| held-out | leakage-free AUC | f1_B | (leaky Table 4) |
|---|---|---|---|
| MATH | 0.562 | 0.300 | ~0.9 |
| OlympiadBench | 0.615 | 0.426 | 0.898 |
| OmniMath | 0.712 | 0.634 | 0.954 |

The leaky 0.90+ was badly inflated. Honest cross-dataset transfer is **modest (0.56–0.71), strongest
to OmniMath**. Replace Table 4's leaky numbers with these and soften "domain-independent validity
axis" to "modest, above-chance cross-dataset transfer." An overclaim removed.

**M7 — selection pressure (reward-hacking gradient, measured).** Math-Shepherd soundness score:
corr(soundness, log_length) = **−0.513**, corr(soundness, validity[A]) = **+0.408** — tracks length
more than validity; and its top-20% "most sound" picks are SHORTER (mean log-len 5.03) than even the
true-sound Type-A solutions (5.45), i.e. it over-selects a length regime beyond validity. A policy
optimising this PRM is pushed toward a length regime, not validity — the reward-hacking concern
stated as a MEASURED tendency (answers M7 without an RL run; makes the E1 text-attack optional).

## Phase MP — Matched-pair discrimination (assumption-free) + trivial baseline (reviewer program)

> **CORRECTED 2026-12-12 (prereg D1 / P1b).** The first version of this section reported 0.871 vs
> 0.555 using a detector trained on all records, including the matched solutions. That number was
> leakage-inflated and is **withdrawn**. The reportable result is the leakage-free rerun below.

Hold surface difficulty constant by coarsened exact matching (same dataset, EXACT step count,
log-length within ±0.1) → **334 A/B pairs**. Out-of-fold scores: 5-fold cross-fitting grouped by
problem (`experiments/icml/p1b_cem_leakfree.py`, seed 0).

| leakage-free, out-of-fold | pairwise A<B accuracy | 95% CI |
|---|---|---|
| Step-SDAE detector | **0.674** | [0.623, 0.725] |
| difficulty-only null | 0.539 | [0.485, 0.593] |

With surface features matched, the null is at chance and the detector still discriminates; the CIs do
not overlap. The effect is real but about 40% of the size first reported (lift over chance 0.174, not
0.371).

## Phase P11 — Benchmark audit (pre-registered D6; deviations D6a, D6b): can a validity label be predicted without reading the reasoning?

`experiments/icml/p11_audit.py` (registered) and `p11x_exploratory.py` (not registered). Data:
ProcessBench answer-correct subset (ours), PRIME (ACL 2026; no licence, analysis only),
PRMBench (Apache-2.0). Five-fold cross-fitting grouped by normalized problem text; 2,000-draw cluster
bootstrap. Normalized-key numbers are primary; `strip`-key numbers in brackets where they differ (D6a).

**Solution level (registered primary).** Null = logistic regression on log words, LaTeX density, n_steps.

| corpus | n (B) | null AUROC [95% CI] | +metadata | flexible null | verdict |
|---|---|---|---|---|---|
| ProcessBench-AC | 1,700 (521) | 0.780 [0.755, 0.803] | 0.797 | 0.776 | **surface-predictable** (both keys, 5/5 fold seeds) |
| PRIME-AC | 1,455 (429) | 0.628 [0.596, 0.659] {strip: 0.634 [0.604, 0.667]} | 0.653 | 0.666 | **borderline**: weak (norm) vs surface-predictable (strip); 3/5 fold seeds pass |
| PRMBench-pairs (excl. redundancy) | 8,197 (5,293) | 0.572 [0.563, 0.581] | — | 0.685 | weak (both keys, 5/5 seeds); within-pair accuracy 0.711 [0.697, 0.725] |

**Pre-registered headline (≥ 2 of 3 surface-predictable): NOT robustly met** (1/3 primary key, 2/3
strip key → per D6a, "not robustly met"). Do not claim that validity benchmarks are generally
surface-predictable at the solution level.

Secondary: PRIME-full (its own `verdict` task) 0.597. PRIME per subject: physics 0.700, math 0.606,
biology 0.596, chemistry 0.554. Direction: B is longer in ProcessBench (coef +1.42 log words) and PRIME
(+0.36, plus more LaTeX +0.32); PRMBench modified processes have more words but fewer steps.
PRMBench per error type (within-pair accuracy of the pooled null): confidence 0.79, missing condition
0.77, domain inconsistency 0.73, deception 0.68, step contradiction 0.67, circular 0.67,
counterfactual 0.66, redundancy 0.38 (modified are longer in 93% of redundancy pairs, but the pooled
model learned "fewer steps → modified").

**Step level (registered).** Null = relative position, log k, log n, step log words, step LaTeX.

| corpus | labelled steps (errors) | null AUROC [95% CI] | verdict |
|---|---|---|---|
| ProcessBench-AC | 10,125 (521) | 0.790 [0.769, 0.810] | **surface-predictable** |
| PRMBench (modified processes) | 78,836 (12,954) | 0.761 [0.755, 0.768] | **surface-predictable** |

100 of 6,051 PRMBench rows were excluded because their `error_steps` fall outside 1..n.

*Exploratory (P11x, not registered).* Prefix-only null (drops n and k/n, which a causal PRM cannot
see): ProcessBench 0.776 [0.756, 0.796], PRMBench 0.599 [0.590, 0.608]. Position-only (log k):
0.543 / 0.509. So the mechanisms differ:
- **ProcessBench:** step length. First-error steps are longer; this is visible to any verifier.
- **PRMBench:** relative position. Errors are injected late; only whole-solution judges can see this.

Position-stratified AUROC on ProcessBench (same-position pairs only): Shepherd 0.735 → 0.766, RLHFlow
0.802 → 0.802, Qwen 0.559 → 0.585, prefix-only null 0.776 → 0.767. Position does not inflate these PRMs.

**PRM step scores on ProcessBench (registered secondary), raw → controlled for the step features:**
Shepherd 0.735 → 0.697 [0.675, 0.720]; RLHFlow 0.802 → 0.735 [0.712, 0.756]; Qwen 0.559 → 0.508
[0.479, 0.536]. The text-free step null is 0.790 on the same steps: above Shepherd and Qwen, about
level with RLHFlow.

**Content probe (registered secondary; D6b-corrected).** Frozen MiniLM, mean-pooled, logistic regression.

| corpus | raw | controlled | share explained by surface |
|---|---|---|---|
| ProcessBench-AC | 0.724 [0.698, 0.750] | 0.618 [0.588, 0.649] | 47% |
| PRIME-AC | 0.636 [0.605, 0.667] | 0.623 [0.592, 0.653] | 10% |
| PRMBench-pairs | 0.757 [0.747, 0.767] | 0.744 [0.734, 0.755] | 5% |

The buggy pre-D6b values (0.528 / 0.586 / 0.728) are withdrawn. **Rival explanation to test next:** a
frozen sentence-embedding probe cannot check arithmetic, yet it separates PRMBench's injected errors at
0.744 after surface control. That points to lexical or stylistic artifacts of the injection (e.g. the
"confidence" type), not validity. It is a hypothesis until a registered per-category / lexical-cue test.

**What P11 supports for the paper:**
- At the step level, the use these benchmarks are built for, labels are predictable without reading the
  reasoning, through different construction mechanisms.
- On ProcessBench a three-feature null rivals the PRMs we have.
- At the solution level the picture varies by benchmark: ProcessBench strong, PRIME borderline, PRMBench
  pooled weak but paired-shifted.

**Not shown:** whether current strong verifiers exploit these artifacts (GPU, P12).

## Phase P10 — Is the PRM difficulty reading min-aggregation arithmetic? (pre-registered D5): **MIXED** (3/3 PRMs)

`experiments/icml/p10_aggregation.py`. ρ = Spearman with measured difficulty (MATH + Omni rows, ~1,000).

| PRM (gate) | ρ min | ρ min-of-3 | ρ mean | ρ arithmetic null | ctl AUROC min / min-of-3 / mean / null |
|---|---|---|---|---|---|
| Math-Shepherd (0.735) | +0.330 | +0.322 | +0.348 | +0.251 | 0.646 / 0.650 / 0.660 / 0.482 |
| RLHFlow (0.802) | +0.464 | +0.442 | +0.454 | +0.248 | 0.686 / 0.707 / 0.710 / 0.460 |
| Qwen (0.559, weak gate) | +0.217 | +0.205 | +0.211 | +0.256 | 0.490 / 0.493 / 0.512 / 0.429 |

Verdict MIXED by the pre-registered rule, because both halves of the rival hold partly:
- **Arithmetic is real.** Step scores with no content (i.i.d., same step count) already give ρ ≈ +0.25
  with difficulty, because harder problems have more steps.
- **But it is not the whole story** for the two PRMs with good gates. Step-count-invariant aggregation
  (min-of-3) keeps almost all of the difficulty association (0.322 vs 0.330; 0.442 vs 0.464), so they
  read difficulty-related content beyond the order statistic. Qwen sits at or below the null: its
  difficulty reading is arithmetic only, and it has no controlled validity signal (0.49).
- **The protocol removes the arithmetic.** The content-free null's controlled AUROC is below chance
  (0.43–0.48), so the confound controls absorb the step-count artifact completely.
- Not a criterion, descriptive: step-count-invariant aggregators give equal or slightly higher
  controlled AUROC than min (RLHFlow 0.707–0.710 vs 0.686). Single split family; no CI on this difference.

Paper use: answers "is this just min arithmetic?" — partly, quantified, and the controls handle it.

## Phase P5′ — Step-SDVAE (pre-registered D4): **FAILED** (posterior collapse) — informative negative

`experiments/icml/p5_sdvae.py`. Validity latent z_v (16-d) + content latent z_c (48-d) per step;
decoder conditioned on surface statistics, measured difficulty and dataset; PRM and chain heads on z_v;
gradient-reversal adversary predicting the confounds from pooled z_v. Same splits as P4; 5 seeds.

| | raw AUROC | controlled AUROC | gap | ctl AUPRC | R² length | R² LaTeX | R² steps | dataset acc |
|---|---|---|---|---|---|---|---|---|
| Step-SDVAE | 0.800±0.018 | 0.662±0.014 | +0.138 | 0.485 | 0.57 | 0.12 | 0.45 | 0.55 |
| Step-SDAE ref | 0.744±0.039 | 0.633±0.035 | +0.112 | 0.464 | 0.74 | 0.57 | 0.94 | 0.59 |

**Pre-registered verdict: FAILED** — mean z_v KL 0.062 nats/step < 0.1 (z_c 0.007: fully collapsed).
Not tuned, per the rule. The primary criterion also fails independently of collapse: gap 0.138 vs the
≤ 0.03 target (larger than Step-SDAE's 0.112). The adversary reduced surface decodability but the
remaining surface information is the label-correlated part.

**Mech-interp (seed 0, descriptive):** 16/16 dimensions are surface-carrying. Every validity-tracking
dimension tracks length with the same sign (dim 4: ρ(B) +0.46, ρ(length) +0.56; dim 10: ρ(B) −0.47,
ρ(length) −0.56; dim 3: +0.46 / +0.55). Single-dimension ablation moves AUROC by ≤ 0.002 (distributed).
A model built to separate validity from surface statistics could not. With E5 (entangled in the 7B),
this suggests the entanglement is a property of the labels (unsound solutions are longer), not of any
verifier. Suggestive only: it comes from a collapsed run.

Not claimable (failed run, not a criterion): controlled AUROC 0.662 vs 0.633 (≈1 sd); fixed-problem
pairs 0.674 [0.524, 0.810] (null 0.651); CEM pairs 0.686 [0.635, 0.734]. The prediction "controlled ≤
~0.64" was slightly off. **Recommendation:** report as a negative appendix result; do not retry with
anti-collapse tricks (the gap misses by 0.11 and the mech-interp shows why), unless a new
pre-registered entry is filed and disclosed as a second attempt.

## Phase P2–P4 — Measured difficulty, threshold-free within dataset, simple baselines (pre-registered)

`experiments/icml/p234.py`; prereg P2–P4 + D2. 5 seeds, fresh frozen Step-SDAE per seed, held-out 20%.
Measured difficulty: MATH level (500/500 matched to the full MATH test set), Omni-MATH rating (500/500).

**P2a — Type-B rises with directly measured difficulty, within a dataset.**

| dataset | B-rate by difficulty | Spearman ρ | rating as score, AUROC | logit slope [95% CI] |
|---|---|---|---|---|
| MATH | L1 0.11 · L2 0.12 · L3 0.19 · L4 0.20 · L5 0.27 | +0.133 (p=0.003) | 0.596 | +0.35 [+0.12, +0.59] |
| Omni-MATH | low 0.31 · mid 0.55 · high 0.76 | +0.418 (p≈1e-22) | 0.741 | +1.00 [+0.78, +1.25] |

The phenomenon holds with a direct difficulty measure and is not dataset identity (answers R3).

**P2b — text-free null variants (MATH + Omni-MATH rows; held-out AUROC / AUPRC).**

| null features | AUROC | AUPRC |
|---|---|---|
| surface (length, LaTeX, steps) | 0.788±0.026 | 0.667±0.036 |
| surface + dataset | 0.793±0.032 | 0.677±0.033 |
| measured difficulty only | 0.667±0.029 | 0.526±0.044 |
| surface + measured difficulty | 0.788±0.024 | 0.679±0.031 |

Dataset ID adds nothing beyond surface features (+0.005). Measured difficulty alone is weaker (0.667)
and adds nothing on top of surface. **So the null's power comes from solution-level surface
statistics, which subsume problem difficulty. "Difficulty-only null" is a misnomer; call it the
text-free surface null.** Consistent with P1 (surface features still separate A/B within a problem).

**P2c — controlling measured difficulty instead of dataset ID (Step-SDAE, same rows).**
raw 0.757±0.044 → control {surface + dataset} 0.640±0.038 → control {surface + measured difficulty}
0.649±0.040 (AUPRC 0.525 both). Swapping dataset ID for measured difficulty changes almost nothing,
so the controlled result is not an artifact of controlling dataset identity (answers R1's
over-control concern about the dataset variable).

**P3 — threshold-free within each dataset (AUROC, held-out).**

| | MATH | OlympiadBench | Omni-MATH |
|---|---|---|---|
| text-free surface null | **0.742±0.070** | **0.708±0.053** | 0.732±0.028 |
| pooled SBERT | 0.644±0.075 | 0.663±0.062 | **0.751±0.025** |
| Step-SDAE raw | 0.694±0.099 | 0.687±0.048 | 0.720±0.023 |
| Step-SDAE controlled | 0.603±0.113 | 0.659±0.035 | 0.675±0.034 |

(GSM8K: n_B ≈ 7 per split; not interpreted.) Within every dataset the text-free null is strong
(0.71–0.74) and raw Step-SDAE does **not** beat it. A controlled signal survives above chance in
every dataset (0.60–0.68). **This withdraws the trivial-baseline sentence in Phase MP** ("the null
never meaningfully beats a constant classifier within a dataset") — that was thresholded f1;
threshold-free, the null is strong within every dataset.

**P4 — simple baselines (overall held-out, AUROC / AUPRC).**

| representation | raw | controlled |
|---|---|---|
| mean-pooled steps + logistic regression | 0.736±0.023 / 0.564±0.027 | 0.636±0.011 / 0.429±0.016 |
| attention pooling, no SDAE | 0.746±0.027 / 0.580±0.032 | 0.634±0.010 / 0.429±0.017 |
| Step-SDAE (frozen) | 0.744±0.039 / 0.590±0.048 | 0.633±0.035 / 0.464±0.036 |

**By the pre-registered P4 rule, the baselines match Step-SDAE within one sd**, so frozen Step-SDAE
is a demonstration vehicle, not a necessary architecture (R4 was right). Only controlled AUPRC shows
a small edge (+0.035, about 1 sd). The earlier "pooled representations fall to the floor (f1 0.29)
while per-step reaches 0.59" contrast does not hold threshold-free for frozen encoders and is likely
largely a fixed-threshold artifact. **Open:** end-to-end (unfrozen) Step-SDAE vs an end-to-end pooled
baseline, which the paper's 0.591 headline uses.

**What survives for ICML:** every representation deflates by about 0.10–0.11 AUROC under control,
and a residual signal of about 0.63–0.65 AUROC survives for all of them. The contribution is the
measurement claim, not the architecture.

## Phase P1 — Fixed-problem pilot (pre-registered, deps/ICML_PREREG.md)

Same problem, so problem difficulty is exactly constant. 40 problems with both an A and a B solution
(39 OlympiadBench, 1 GSM8K), 43 A×B pairs; every solution of these problems excluded from training;
5 seeds; cluster bootstrap over problems (`experiments/icml/p1_fixed_problem.py`).

| scorer | pairwise accuracy | 95% CI |
|---|---|---|
| Step-SDAE (5-seed mean) | 0.651 | [0.500, 0.787] |
| difficulty-only null | 0.651 | [0.489, 0.796] |
| length-only | 0.581 | [0.422, 0.738] |
| pooled SBERT | 0.581 | [0.419, 0.733] |

**Pre-registered verdict: WARNING** (detector does not beat the null). Reading, together with MP:
within a fixed problem the surface features are *not* matched, and the unsound solution of a problem
tends to be longer / have more steps, so surface statistics alone reach 0.65. So part of the
"difficulty" confound is **solution-level** (unsound solutions differ in length and step count even on
the same problem), not only problem-level difficulty. This sharpens R3's point. The pilot is
underpowered (43 pairs, one dataset) and cannot separate 0.65 from 0.5 or 0.79; the generated
multi-sample corpus (prereg P6) is required before any fixed-problem claim.

**Trivial all-positive baseline** (f1 = 2p/(1+p)) vs difficulty-null vs step-SDAE, within dataset:

| dataset | trivial f1 | difficulty-null | step-SDAE |
|---|---|---|---|
| MATH | 0.316 | 0.087 (below) | 0.448 (+0.132) |
| Olympiad | 0.487 | 0.331 (below) | 0.662 (+0.175) |
| OmniMath | 0.682 | 0.717 (+0.035) | 0.802 (+0.120) |

**[Withdrawn 2026-12-12 — thresholded-f1 artifact; see Phase P2–P4 / P3.]** Original text: the difficulty-null is at-or-below trivial (below on MATH/Olympiad, +0.035 on
OmniMath), while step-SDAE clears trivial by a consistent +0.12–0.18. Removes the OmniMath caveat's
sting: the null never *meaningfully* beats a constant classifier; the step-structured signal does.

## Phase W1 — Difficulty-only null model + stratified control (audit W1/W2/W12/W13)

The null model the paper was missing. `experiments/difficulty_baseline.py`, 5 seeds, CPU.
Base rate = **0.306** Type-B (n=1,700); AUPRC chance = 0.306.

| representation | f1_B | AUC | AUPRC |
|---|---|---|---|
| **difficulty-only (4 confounds, no text)** | **0.515 ± 0.008** | 0.791 ± 0.024 | 0.610 ± 0.034 |
| raw-SBERT pooled (uncontrolled) | 0.580 ± 0.032 | 0.830 ± 0.027 | 0.740 ± 0.039 |
| frozen step-SDAE (uncontrolled)  | 0.624 ± 0.042 | 0.816 ± 0.032 | 0.708 ± 0.047 |

**W1 — the critique's missing number, and it lands.** Difficulty alone (length/latex/#steps/
dataset, no text at all) reaches f1_B **0.515** — most of the way to what *uncontrolled* detectors
score (0.58–0.62). So the bulk of a naive detector's apparent Type-B skill is difficulty. Every
uncontrolled number must be read against 0.515, not raw-SBERT's 0.291. (This is why the
confound-*controlled* numbers — frozen 0.497, e2e 0.591 — are the honest headline: they are what
survives *after* removing this.)

**W2 — stratified within-dataset, the model-free control (no residualization assumption):**

| dataset | n | %B | difficulty-only f1_B | step-SDAE f1_B |
|---|---|---|---|---|
| gsm8k        | 200 | 3.5% | 0.000 | 0.000 (only ~7 pos — uninformative) |
| math         | 500 | 18.8% | 0.087 | **0.448** |
| olympiadbench| 500 | 32.2% | 0.331 | **0.662** |
| omnimath     | 500 | 51.8% | 0.717 | **0.802** |

**This is the result that rescues the representation.** *Within* a single dataset — where the
dataset difficulty-proxy is constant — difficulty-only largely collapses (math 0.087, olympiad
0.331) while the step-SDAE retains large signal (0.448, 0.662, 0.802). So the step-structured
representation is **not** merely reading difficulty: its signal survives where difficulty range is
narrow. Crucially this is a *model-free* confirmation of the linear residualization (audit W2's
concern that linear control misses nonlinear difficulty dependence) — two independent methods,
same conclusion. Note most of difficulty-only's aggregate 0.515 comes from the *dataset* variable
(the coarse 4→52% base-rate proxy); strip it and difficulty-within-dataset is weak.

**W13 — confound justification (point-biserial r with the Type-B label):** length **+0.415**
(dominant), n_steps +0.115 (weak), latex_density −0.010 (inert). Length is the real confound;
latex is kept for completeness but carries ~no marginal signal — state this rather than asserting
all four matter equally.

## Phase E3 — Second corpus (PRM800K): NEGATIVE, and informative

Attempted the answer-correct-with-error slice from PRM800K (Birchlabs flattened stepwise-critic).
`experiments/prm800k_build.py`. Reconstructed the followed (preferred-response) solution per
problem; Type B = followed path reaches a solution AND contains a human-labelled error (rating −1).

Result: **7,841 solution-reaching chains but only 23 Type-B (0.3%)** — vs ProcessBench's 30.6%.
Unusable for the core ablation (a held-out split would have ~4 positives).

**This is structural, not a bug.** PRM800K's preferred path is the human-*curated correct*
trajectory: labelers select good continuations, so errors almost never lie on the followed path.
The wrong-approach-right-answer phenomenon requires *model-generated* solutions that err yet still
reach the right answer — precisely ProcessBench's construction, and precisely what a curated
stepwise-critique tree lacks. Worth one sentence in the paper: the phenomenon is a property of
sampled model reasoning, not of human-curated solution trees, so PRM800K cannot serve as its
second corpus. "One benchmark" is instead addressed by breadth on the ProcessBench axis (E1 PRM
panel across labs, E2 encoder ladder across scales); a matched second corpus would require
*generating* one (sample solutions → verify answers → judge Type-B; W3 shows the judge is not
difficulty-biased, so this is defensible) — deferred.

## Phase M1 — Where the confound enters OUR model (mech-interp, CPU)

`experiments/mechinterp_m1.py` (Mac/CPU, ~1 min, frozen Phase-1a checkpoint). Stages:
per-step MiniLM **H** → bottleneck step-codes **Z** → attention-pooled chain **c**.

**M1b — aggregation manufactures the confound (probe R²/acc, 5-fold):**

| stage | log_length | n_steps | latex_density | dataset acc |
|---|---|---|---|---|
| H (per-step MiniLM, pooled) | 0.239 | **0.072** | 0.612 | 0.628 |
| Z (bottleneck, pooled)      | 0.642 | **0.986** | 0.520 | 0.622 |
| c (attention-pooled chain)  | 0.640 | 0.982 | 0.530 | 0.620 |

n_steps and length are near-invisible in H and **explode at Z**. MiniLM encodes steps
independently so it *cannot* see total length / step-count — the **aggregation creates the two
confounds that matter** (length is the dominant one, W13 r=0.415). This is the mechanistic version
of the pooling critique: the confound is not in the features, it is in the pooling. (Latex density
is already high at H — a genuinely per-step surface feature.)

**M1c — causal single-direction ablation is INSUFFICIENT (honest negative):** A/B f1_B on c —
raw 0.638, 4-confound residualized 0.523, **length-direction-ablated 0.638** (unchanged).
Projecting out the single length direction does not reproduce residualization → the confound is
**distributed across a multi-variable subspace**, not one linear direction. This *justifies*
residualizing (a subspace projection) rather than a targeted edit — and it means the length
direction in c is ~orthogonal to the A/B axis (removing it doesn't touch the signal).

**Attention analysis — the chain head reads signal, not surface:** attention weight vs step-length
r = +0.138 (mild), but mean attention on **error steps 0.168 > non-error 0.142**. The learned
attention-pooling up-weights error-containing steps — it attends to the validity signal, with only
a weak surface-length bias. Figure: `experiments/results_mechinterp/m1_where_confound.png`.

## Phase M2 — Where difficulty lives in the 7B PRM, and can it be removed? (A100)

`experiments/mechinterp_m2.py`, bf16 on A100 (validated stack: cand [648,387], tag 12902, 12
skipped, **baseline reproduces 2c exactly** — raw 0.429 / ctl 0.075 / gate 0.735). Cache residual
activations every 4th layer at each step tag → probe log_length/n_steps by layer → mean-ablate the
peak length direction → re-measure.

**Probe: difficulty is strongly, linearly represented in Math-Shepherd's residual stream, peaking
mid-network.** log_length probe R² by layer:

| layer | 0 | 4 | 8 | 12 | 16 | 20 | 24 | 28 | 32 |
|---|---|---|---|---|---|---|---|---|---|
| R² | −0.66 | 0.69 | 0.91 | **0.92** | 0.92 | 0.92 | 0.91 | 0.91 | 0.84 |

Difficulty (length/step-count) is almost perfectly decodable (R² ≈ 0.92) across layers 8–28,
peaking at layer 12. A SOTA PRM internally encodes response length/difficulty richly — the
mechanistic counterpart of the statistical confound.

**Ablation: distributed, not one direction (honest negative).**

| | raw f1_B | ctl f1_B | step gate |
|---|---|---|---|
| baseline | 0.429 | 0.075 | 0.735 |
| length-direction mean-ablated @ L12 | 0.433 | 0.076 | 0.732 |
| Δ | +0.005 | +0.001 | −0.003 |

**M3 subspace sweep (update): difficulty is a ~16-dim subspace ENTANGLED with competence.**
Ablating k PLS difficulty directions — raw f1_B reaches the controlled floor by k=16 (0.127), but
the step-gate falls with it (0.735→0.637 at k=16, →0.48 at k=64). You cannot remove the difficulty
subspace without degrading step-error competence — the confound is distributed, self-repairing
(downstream R² recovers ~0.90 under a k=64 ablation — Hydra effect), and inseparable from
capability. => statistical control is a mechanistic necessity, not just convenience. See
`deps/MECHINTERP_M1_RESULTS.md`.

Mean-ablating the single peak length direction does **not** move the raw score toward its
controlled value (Δ ≈ 0). Difficulty is decodable from a high-R² but **multi-dimensional, redundant**
subspace, and 20 downstream layers can reconstruct it — so a single-direction, single-layer edit
cannot remove its influence on the score. **This matches M1c** (single-direction ablation also
failed in our own model): in both the 22M encoder and the 7B PRM, the difficulty confound is
distributed, so statistical control cannot be replaced by a targeted causal edit. Figure:
`experiments/results_mechinterp/m2_where.png`.

**Net for the paper:** M2 delivers a clean positive (difficulty is linearly, richly represented in
the PRM's residual stream, R² 0.92, localized to mid-layers — a real interpretability result) *and*
a coherent negative (it is not a single removable direction), the latter agreeing across both
models. Not the "one clean ablation" best case, but a consistent, honest mechanistic account.

## Phase Steer — Activation steering (causal bookend to M2/M3, A100)

`experiments/mechinterp_steer.py`. M2/M3 REMOVED the difficulty direction; this ADDS it (α·σ·w_length
at the peak layer) and re-scores the 7B. Sign-agnostic.

| α (σ units) | −4 | −2 | −1 | 0 | +1 | +2 | +4 |
|---|---|---|---|---|---|---|---|
| mean Type-B score | 0.369 | 0.362 | 0.364 | 0.368 | 0.376 | 0.386 | **0.419** |
| raw f1_B | 0.416 | 0.463 | 0.463 | 0.429 | 0.442 | 0.465 | **0.515** |

**Adding difficulty (α>0) monotonically inflates the PRM's Type-B score** (0.368→0.419) and raw f1_B
(0.429→0.515), with the step gate flat (~0.73 — no competence change). The negative side is floored
(can't push scores below their min). So injecting the length direction *causally drives the verifier's
score up* — the additive confirmation of the confound, complementing M2/M3's ablation. (The auto
"non-monotonic" flag only tripped on the floored negative arm; the causal claim holds for α≥0.)

## Phase E2-followup — Factored architecture (reviewer ask #2): decouple content from validity

`experiments/parallax-followup/experiments/e2_factored_architecture.py` (+ `e2_run.py`). Frozen
recon-only (Variant R) encoder + trained validity readout; 5 seeds, CPU.

| regime | validity AUC | Recall@1 |
|---|---|---|
| A frozen encoder + attention-pooled readout | **0.832 ± 0.025** | 0.996 (encoder unchanged) |
| B + non-competing LoRA adapter | 0.831 ± 0.028 | 0.996 |
| C shared e2e (known, Phase 2b) | 0.741 | 0.007 |

**A frozen content-preserving encoder + a trained readout reaches HIGHER raw validity AUC (0.83)
than the shared-bottleneck e2e (0.74) while preserving content (Recall@1 0.996)** — content and
validity need not compete in one bottleneck. The adapter (B) ≈ plain readout (A): the LoRA pathway
adds nothing. **Caveat (open):** the confound-controlled f1B here is not yet properly measured — the
runner residualized *mean*-pooled codes (0.402, a pooling artifact), not the readout's
attention-pooled representation. The decision rule (factored reaches controlled f1B ≥ 0.591?) is
unresolved pending that recompute; the raw-AUC result stands.

## Phase E5 — Surgical erasure (reviewer M5): is the causal effect specific?

`experiments/parallax-followup/experiments/mechinterp_e5.py` (A100). Layer 12; baseline subspace
ablation vs validity-protecting "oblique" operator; re-score the 7B.

| operator | val AUROC | Δval | step gate | Δgate | diff R² |
|---|---|---|---|---|---|
| unablated ref | 0.761 | — | 0.735 | — | 0.923 |
| baseline ablation | 0.688 | −0.073 | 0.637 | −0.098 | 0.923 |
| oblique (protect validity dir) | 0.690 | −0.072 | 0.639 | −0.096 | 0.923 |

**No linear operator is surgical.** Both drop validity AUROC (~−0.07) AND the step gate (~−0.10)
together; the validity-protecting oblique operator gives NO benefit over plain ablation (the
difficulty subspace is ~orthogonal to the validity direction, so there was nothing to add back).
diff R² is unchanged (0.923) because difficulty is redundantly encoded (Hydra) — a 16-dim erasure
does not reduce full-vector length-decodability, so the val/gate drop mixes difficulty-removal with
generic perturbation and cannot be cleanly separated. **Paper stance for M5: do NOT claim causal
specificity — claim ENTANGLEMENT.** In this verifier difficulty, validity and step-competence are
not linearly separable; no validity-preserving linear operator isolates the difficulty channel.
This concedes the reviewer's "non-surgical" point cleanly and reframes it as the stronger entangled
claim (consistent with §3.4 + self-repair). (LEACE skipped: concept-erasure not installed; the
oblique operator already covers the validity-protection design.)

## Phase E4 — Non-linear confound control (reviewer ask #4): is the surviving signal nonlinear leakage?

`experiments/parallax-followup/experiments/e4_nonlinear_control.py` (+ `e4_run.py` wiring). Frozen
Step-SDAE rep, 4-confound set, cross-fit residualization; CPU.

| control | null f1B | null AUC | controlled f1B | controlled AUC | residualizer held-out R² |
|---|---|---|---|---|---|
| linear | 0.482 | 0.756 | 0.523 | 0.685 | 0.33 |
| KRR (RBF, nonlinear) | 0.525 | 0.748 | 0.500 | 0.661 | 0.40 |

**Signal robust to nonlinear control.** (i) The difficulty-only null does NOT jump under nonlinear
modelling (AUC 0.756→0.748) — difficulty's predictive power is essentially linear, so linear control
was not missing hidden nonlinear difficulty. (ii) Nonlinear (KRR) residualization causes only a
small extra drop (controlled AUC 0.685→0.661) and the residualizer's held-out R² is 0.40 — far from
1.0 — so this is not an over-control artifact regressing out everything. The surviving validity
signal is not nonlinear difficulty leakage. Caveat: run on the frozen rep (0.497-regime); the e2e
0.591 rep needs the e2e codes (box) — mechanism identical.

## Phase R3 — Threshold-free metrics + over-control check (reviewer item R3)

`experiments/r3_metrics.py`, CPU. Two reviewer-requested robustness analyses.

**R3a — AUC/AUPRC alongside f1_B (the f1 collapse overstates; AUC is the honest metric).**

| PRM | raw f1 | raw AUC | raw AP | ctl f1 | ctl AUC | ctl AP |
|---|---|---|---|---|---|---|
| Math-Shepherd-7B | 0.533 | 0.757 | 0.521 | 0.446 | 0.651 | 0.401 |
| RLHFlow-8B | 0.588 | 0.815 | 0.611 | 0.501 | 0.687 | 0.451 |

Under confound control, threshold-free **AUROC deflates ~0.10** (0.76→0.65, 0.82→0.69) and AUPRC
~0.12–0.16 — real but modest. The panel's headline **f1 "0.43→0.08" was partly a threshold
artifact** (a fitted LR on the residualized 1-D score collapses to near-all-negative); AUC matches
the panel's raw/ctl (0.76/0.65) and is stable across threshold rules. **Correction for the paper:
report AUROC/AUPRC deflation as the primary claim and note f1 magnitude is threshold-dependent** —
removes the "cherry-picked threshold" attack surface. The critique stands; it's just stated
threshold-free.

**R3b — over-control check: is the `dataset` variable doing the work?** Re-ran the difficulty-only
null and the confound-controlled probe (frozen step-SDAE rep) WITH vs WITHOUT the dataset dummy:

| confound set | null f1 | ctl probe f1 |
|---|---|---|
| WITH dataset | 0.606 | 0.683 |
| WITHOUT dataset | 0.587 | 0.712 |

**Δ controlled on dropping dataset = +0.029 (< 0.05) → NOT an over-control artifact** (pre-committed
threshold). Removing the coarse dataset variable barely changes the controlled score, so the
control removes *within-dataset* difficulty, not just a legitimate 4-way source signal; W2
(within-dataset control) corroborates. (Absolute f1s run high here: `all_metrics` uses a base-rate
quantile threshold, not the fitted-LR threshold — only the WITH-vs-WITHOUT delta is interpreted.)

## Phase E1 — PRM panel (audit E1/W5): confound inflation across the field

2c generalised: score multiple open PRMs (different labs, different base models) through the
IDENTICAL confound protocol + sanity gate. `experiments/prm_panel.py`. Pre-committed to reporting
every model run, deflating or not.

| PRM | lab / base | gate | raw f1_B | ctl f1_B | Δf1 | raw AUC | ctl AUC |
|---|---|---|---|---|---|---|---|
| Math-Shepherd-7B | DeepSeek / Mistral | 0.735 | 0.429 | **0.075** | **−0.353** | 0.761 | 0.666 |
| RLHFlow-8B-PRM | RLHFlow / Llama-3.1 | 0.802 | 0.508 | **0.125** | **−0.383** | 0.804 | 0.683 |
| Qwen2.5-Math-PRM-7B | Qwen / Qwen-2.5 | 0.559† | — | — | — | — | — |
| Skywork-o1-PRM-7B | Skywork / Qwen-2.5 | — | — | — | — | — | — |

gate = step-score AUC vs ProcessBench HUMAN labels (must clear 0.55 to trust the row).

**Two independent PRMs, two labs, two base families — both collapse under confound control**
(Δf1 −0.35 / −0.38; ctl f1_B 0.075 / 0.125). Confound inflation of PRM Type-B evaluation is **not
a single-model quirk** — it reproduces across established verifiers. This is the "claim about the
field, not the model" upgrade.

†**Qwen — reported, inconclusive (pre-commitment).** Adapter format verified correct by
`qwen_diag.py` (out is (B,L,2) `TokenClassifierOutput`, `<extra_0>` aligned, official class index),
but its reward head scores OUR step segmentation weakly and near-monotonically (gate 0.559,
barely over threshold; ctl f1_B degenerates to 0.000, ctl AUC 0.488 ≈ chance). This is a
train/eval step-format distribution mismatch (Qwen PRM trained on its own segmentation), not a bug.
Excluded from the headline claim; reported honestly rather than dropped.
**Skywork** uses bespoke repo inference incompatible with the shared `<extra_0>` scheme on
transformers 5.x — 0/1700 scored, adapter unvalidated, reported as such.

## Phase W3 — Does the judge read difficulty? (the sharpest attack)

If the LLM judge (κ=0.60) calls solutions flawed *more when the problem is hard*, the judge-labelled
splits are difficulty-confounded and a detector recovering them is partly recovering difficulty —
circular. Tested directly on the 99 problems with BOTH human and judge labels
(`data/processbench_calib.jsonl`). `experiments/judge_confound_check.py`.

| labeller | confound→B AUC | std length coef |
|---|---|---|
| human | 0.665 | 0.691 |
| judge | 0.700 | 0.672 |

judge − human confound→AUC gap = **+0.034, 95% CI [−0.090, +0.129]** (bootstrap, spans 0);
labeller agreement 0.80.

**The attack is answered: the judge is NOT more difficulty-driven than humans.** Both labellers show
the *same* moderate difficulty-dependence (AUC ~0.67–0.70, near-identical length coefficients) —
which is expected and correct, because Type-B genuinely rises with difficulty (4%→52% across
splits). The point is that the judge adds **no extra** difficulty bias beyond what human labels
already carry; the CI on the gap spans zero. So judge labels are clean *on the difficulty axis* and
a detector recovering them is not circularly recovering judge-injected difficulty. Caveat: n=99,
wide CI (±0.11) — reported as "no detectable contamination," not "provably none."

## Phase E2 — Encoder scale ladder (audit E2/W7): does it survive at scale?

Core ablation (pooled vs step-structured, confound-controlled f1_B, 5 seeds) at three encoder
sizes. `experiments/encoder_ladder.py`. Kills "22M-on-a-laptop".

| encoder | dim | pooled (controlled) | step-SDAE (controlled) | lift |
|---|---|---|---|---|
| all-MiniLM-L6-v2 (22M)  | 384  | 0.291 ± 0.045¹ | 0.497 ± 0.047¹ | +0.206 |
| all-mpnet-base-v2 (110M)| 768  | 0.270 ± 0.037 | 0.523 ± 0.043 | +0.253 |
| gte-large (335M)        | 1024 | **0.011 ± 0.009** | 0.511 ± 0.049 | +0.500 |

¹MiniLM row = the Phase-1a 5-seed numbers (the ladder's 1-seed MiniLM check reproduced them:
pooled 0.288, step 0.486).

**The clean-win outcome: the lift is not a small-encoder artifact.** The step-structured controlled
f1_B is flat and healthy (0.497 → 0.523 → 0.511) from 22M to 335M, and pooled-controlled never
clears the difficulty floor at any scale (0.291, 0.270, 0.011). Scaling the encoder 15× does not let
pooling recover the validity axis. "22M-on-a-laptop" is answered: the step-structure > pooling result
holds across encoder sizes, and the lift *grows* (+0.21 → +0.25 → +0.50).

**Honest correction (a predicted number that the data refuted).** An earlier draft of this row
claimed the gte-large pooled collapse to 0.011 showed "stronger encoders are *more* confounded — the
control erases a strong signal." A direct check refuted that: gte-large pooled is a **weak Type-B
detector even UNCONTROLLED** (f1_B = 0.305, barely above the 0.306 base rate) — lower, not higher,
than MiniLM pooled uncontrolled (0.580). So the 0.011 is not "control erasing strong signal"; gte's
mean-pooled vector barely carries Type-B signal in the first place, and what little it has is
confound. The defensible cross-scale claims are therefore: (a) pooled-controlled ≤ floor at every
scale, (b) step-structured ≈ 0.50 at every scale, (c) the gap survives scaling. Do **not** claim
"more confounded with scale."

**Not a broken embedding (the gap is real):** on the *same* gte-large embeddings the step-SDAE
reaches 0.511, so the embeddings do carry Type-B signal — it is specifically *mean-pooling* gte that
fails to expose it (gte is a retrieval encoder; its mean-pool may simply be ill-suited to this
classification, which itself is a fair point about pooled baselines). The method's scale-robustness
(0.50 at every size) is the load-bearing E2 result; the pooled magnitudes are the foil.

## Phase 2a / 2b — e2e multi-seed + content/validity under the unfrozen encoder (DONE)

A100, 5 seeds each, fully unfrozen encoder + heads. `cluster/run_phase2.sh` →
`experiments/eval_e2e.py`. Harness first validated by reproducing the published single-run
**f1_B = 0.5761** on the old checkpoint (probe protocol identical to `diagnose_sdae_e2e.py`).

### 2a — e2e headline, now with error bars

| | validity f1_B | AUC | accuracy |
|---|---|---|---|
| e2e F, single run (old Table 1) | 0.576 | — | — |
| **e2e F, 5 seeds**              | **0.591 ± 0.050** | 0.741 ± 0.019 | 0.781 ± 0.025 |

**The headline holds.** The single-run 0.576 sits inside the 5-seed band; the mean is if anything
slightly higher (0.591). No 0.436→0.497-style correction needed this time. Table 1's e2e row can
now carry ±0.050.

### 2b — content/validity under the unfrozen encoder (removes the frozen-only caveat)

Retrieval on the held-out split (N=340), R-e2e vs F-e2e, 5 seeds each:

| metric | R-e2e (recon-only) | F-e2e (full) | frozen R / F (Phase 1c/1d) |
|---|---|---|---|
| Recall@1     | **0.981 ± 0.006** | 0.007 ± 0.005 | 0.996 / 0.068 |
| median rank  | **1.0 ± 0.0**     | 110.5 ± 19.0  | 1.0 / 45.6 |
| decode spec ↓| 0.370 ± 0.005     | 0.882 ± 0.057 | 0.299 / 0.697 |
| val L_denoise↓| 0.247 ± 0.003    | 0.588 ± 0.014 | 0.194 / 0.529 |
| validity f1_B | 0.432 ± 0.025    | 0.591 ± 0.050 | 0.416 / 0.497 |
| validity AUC  | 0.692 ± 0.023    | 0.741 ± 0.019 | 0.693 / 0.673 |

**The content result replicates and strengthens.** Recon-only preserves content almost perfectly
(R@1 0.981, median rank 1); the full model evicts it *harder* than in the frozen regime (R@1
0.007 vs frozen 0.068; median rank 110 vs 46; decode spec 0.882 = near-total collapse). Giving the
encoder freedom to specialise makes the eviction worse, not better. The frozen-encoder caveat on
Phase 1c is removed — the tension is not a frozen-features artifact.

**The validity result CHANGES under e2e — reported, not suppressed (spec §2b).** In the frozen
regime, recon-only z had AUC (0.693) *equal to or above* the supervised F (0.673): supervision
added no separability, only a threshold. **Under the unfrozen encoder that flips: F-e2e AUC (0.741)
now clearly exceeds R-e2e (0.692), and F's f1 lead over R widens to 0.16 (vs 0.08 frozen).**
Interpretation: a frozen MiniLM cannot reshape its features toward validity, so supervision can
only re-weight what is already there (no AUC gain); once the encoder is trainable, supervision
genuinely *reshapes* features to create validity structure — separability the recon-only objective
does not produce on its own. So the honest, sharpened claim across both regimes:

> Content and validity compete for one bottleneck. Recon-only always keeps content (R@1 ≥ 0.98).
> Supervision always evicts it, and the more plastic the encoder, the harder it evicts. What the
> encoder's plasticity *buys* for that cost is regime-dependent: nothing separability-wise when
> frozen (only a threshold), but real, measurable validity structure (AUC +0.05) when unfrozen.

This is a *stronger* two-regime result than "the pattern survives" — it quantifies what unfreezing
trades content away *for*.

## Phase 2c — External PRM under our confound protocol (highest-impact result)

An established open PRM — `peiyi9979/math-shepherd-mistral-7b-prm`, full precision (bf16, no
quantization), a different lab than ProcessBench's — scored through our *exact* confound protocol.
`experiments/prm_external.py`, 1,688/1,700 solutions (12 dropped to truncation, recorded not
padded), 2.1 min on an A100. **Sanity gate passed:** the PRM's per-step scores predict
ProcessBench *human* step labels at AUC 0.735 — the scoring format is correct, so the numbers below
are trustworthy.

| aggregation | raw f1_B | ctrl f1_B | raw AUC | ctrl AUC |
|---|---|---|---|---|
| min (weakest-step, primary) | 0.429 | **0.075** | 0.761 | 0.666 |
| mean (secondary)            | 0.494 | **0.131** | 0.794 | 0.688 |

**The difficulty-artifact critique generalises to a strong, widely-used 7B PRM — outcome 1, the
strongest possible upgrade to the paper's impact.** Residualising length / LaTeX-density / #steps /
dataset collapses Math-Shepherd's Type-B f1_B from ~0.43–0.49 to **0.075–0.131** (Δ ≈ −0.35). So a
SOTA process reward model's apparent ability to flag wrong-approach-right-answer is *almost entirely
a confound artifact*: control for difficulty and it is near-useless at the operating point.

Two honest nuances:
- **AUC deflates less than f1** (0.76→0.67, Δ−0.10). The PRM keeps a *weak* confound-independent
  ranking signal (ctrl AUC 0.666 > 0.5), but its thresholded discrimination is destroyed. Correct
  claim: strong PRMs retain faint rank signal after control; their headline f1-style numbers do not
  survive it.
- **The min-vs-mean robustness check clears cleanly** — both aggregations deflate almost identically
  (Δf1 −0.353 vs −0.363), so the effect is not an artifact of the weakest-step `min` aggregator (and
  there is no quantization here to blame either). Full-precision, both aggregators, same story.

This reframes the paper's contribution from "our small model inflates under naive evaluation" to
"**difficulty confounds inflate PRM Type-B evaluation across the board, including SOTA verifiers**" —
a claim about how the field measures verifiers, not just about our model.

## Phase 2e — Bootstrap confidence intervals

10,000 resamples on the held-out split, resampled at the PROBLEM level. *Honest note:* this
corpus has 1,700 records / 1,700 unique problems (max 1 candidate per problem), so problem-level
grouping **degenerates to record-level** — implemented correctly, but it is not a safeguard we
actually needed here. `experiments/bootstrap_ci.py`, no retraining. (0.2 min, CPU.)

| representation | f1_B | marginal 95% CI |
|---|---|---|
| pooled raw-SBERT      | 0.291 ± 0.045 | [0.189, 0.390] |
| frozen step-SDAE (F)  | 0.497 ± 0.047 | [0.402, 0.583] |
| recon-only latent (R) | 0.416 ± 0.032 | [0.317, 0.508] |

Marginal CIs are wide because the held-out split is only ~340 records (~30% B) — **sampling
variance, not seed variance, is the dominant uncertainty in this project.** But overlapping
marginal CIs are an overly conservative test. Since every representation shares the same val
split per seed, the valid test is the **paired difference** on shared resamples:

| comparison | Δ | 95% CI | verdict |
|---|---|---|---|
| frozen F − pooled | +0.206 | [+0.113, +0.302] | **significant** |
| R − pooled        | +0.125 | [+0.040, +0.214] | **significant** (marginals overlapped) |
| F − R             | +0.081 | [+0.007, +0.157] | **significant, barely** |

All three headline gaps survive. Two of them (R−pooled, F−R) would have been wrongly softened by
the naive overlapping-CI heuristic. **Claim calibration:** F's edge over R is real but *small*
(lower bound +0.007) — so Phase 1d's reading should be stated as "supervision buys a small but
reliable f1 gain **and no separability gain** (AUC 0.673 vs 0.693, F not ahead) at a large
content cost," not "supervision buys nothing."

**Known limitation this does NOT fix:** checkpoints are selected on val chain_f1 and the probe is
evaluated on that same held-out split (true in every phase, 1a–2a alike). Bootstrapping resamples
the same optimistically-selected split, so it cannot correct selection optimism. Uniform across
phases ⇒ internal comparisons stay valid, but this should be disclosed in Limitations.

## Phase 2 — PRM process-verifier benchmark

Held-out ProcessBench val (`main/eval_prm_e2e.py`):
- step-level error **AUC = 0.799**
- clean-chain "no error" acc = 0.772
- first-error exact localization = 0.277 (within ±1 = 0.436)
- ProcessBench-style F1 (harmonic) = 0.407

Honest: strong as a step-error *ranker*; modest as an *exact* localizer; small model (1.3M head on MiniLM).

## Phase 3 — Utility

**Correctness-reranking (OpenR1, R1 traces) — NEGATIVE.** `main/openr1_rerank.py` (250 mixed problems):
random 0.495 · self-consistency 0.604 · **PRM-rerank 0.476** · oracle 1.000.
Diagnostic `main/openr1_diag.py`: AUC(P_sound→correct) = 0.478 ≈ noise → **distribution shift**
(ProcessBench short solutions → long R1 `<think>` traces; PRM reads ~all R1 traces as flawed, P_sound≈0.33).
Conclusion: transfer failure, *not* a representation failure; uninformative about true utility.

**Type-B mining (the right reframe) — POSITIVE.** `main/eval_typeb_retrieval.py`, held-out val, base rate 0.276:
- precision@10 = **1.000** (3.6× base) · @20 = 0.950 · @50 = 0.740
- AUPRC = 0.711 · ROC-AUC = 0.840

Reranking *for Type B* (find wrong-approach-right-answer) keeps the phenomenon as the target and works —
a trustworthy miner (corpus-building / faithfulness flagging).

## Phase 4 — Geometry (domain-independent validity)

`main/geometry_sdae.py` → figures in `outputs_geometry/{geom_by_type,geom_by_subject,geom_by_dataset}.png`.
- z separates A/B visibly; subjects **intermix** (B-cluster is not one topic); a difficulty gradient exists
  (easy GSM8K → hard OmniMath), so the *raw* separation is partly difficulty.
- Probes: A/B AUC 0.948 (raw), subject acc 0.711 (chance 0.14), dataset acc 0.581 (chance 0.25).

**Confound-controlled domain transfer** (`main/domain_transfer_controlled.py`, difficulty/dataset/length
residualized, leave-one-subject-out):

| held-out subject | raw AUC | resid AUC |
|---|---|---|
| algebra | 0.963 | 0.896 |
| combinatorics | 0.988 | 0.954 |
| geometry | 0.946 | 0.909 |
| number_theory | 0.946 | 0.908 |
| other | 0.923 | 0.794 |
| probability | 0.955 | 0.924 |
| **MEAN** | **0.954** | **0.898** |

**Validity transfers across held-out subjects even after difficulty is removed** (only −0.056).
→ the validity axis is **domain-independent beyond difficulty**.
Caveat: these AUCs carry representation leakage (encoder saw the candidates); the rigorous *magnitude*
of validity is the 0.576 f1_B above. Two honest claims: strength = 0.576, generality = domain-independent.

## Phase 5 — Novel reasoning

Not started. Oracle-gated (needs a correctness oracle + a text decoder). Longest horizon.

---

## Key artifacts

- Data: `data/processed_pb/` (1,700 labeled), `data/step_cache.pt` (12,303 step embeddings + labels + text)
- Checkpoints: `checkpoints/checkpoints_sdae_e2e/sdae_e2e_best.pt` (the working model)
- Figures: `outputs_geometry/*.png`
- Model: `main/sdae_prm.py` (step-transformer + decoder + PRM head + chain head) — a *representation*
  (denoising AE latent) with verification/A-B *readouts*, not a bare labeler.

## Deferred / stranded

- `dose_response.py` — toxicology dose-study, built for the **old pooled** model; needs adapting to the
  step-structured SDAE to complete Phase-4 characterization.
- `train_supervised.py` — pooled SupCon control; not run (user's prior evidence that pooling fails).
