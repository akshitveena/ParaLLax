# Architecture is not the lever: spend design effort on aggregation, training signal and measurement

Research-rigor report, 2026-12-12. Decision support for the ICML 2027 submission (Evaluations &
Benchmarks track; abstract Jan 14, paper Jan 22, 2027).

## Brief

- **Decision:** where to spend the remaining ~6 weeks of design effort, and what (if anything)
  "architectural" to build from what we learned. Decided by the author.
- **Question:** given that per-step structure did not beat simple baselines under control (P4), which
  design change buys the most evidence that ICML reviewers value?
- **Candidate answers, written before ranking:**
  1. A better encoder/architecture (bigger Step-SDAE, VAE variants) to raise the controlled signal.
  2. Put de-confounding into the training objective and show a downstream fix (Best-of-N).
  3. No new architecture: make the protocol the product (benchmark + harness), and use it to audit
     existing debiased verifiers.
  4. Use what per-step structure uniquely offers: error localization under control.

## The answer

**Don't build a new encoder architecture.** Six independent results say the representation is not
the bottleneck. The two real architectural lessons are about **how step scores are aggregated** and
**what the training signal holds constant**. Turn them into evaluated interventions, in this order:

1. **Step-count-invariant aggregation (CPU, now).** Standard PRM chain scores take the minimum over
   steps, and the minimum of more numbers is lower even when nothing is wrong. Part of the PRMs'
   "difficulty reading" may be this arithmetic, not the model. Testing it is a rival explanation we
   have never checked (rule 10), and if it holds, the fix is one line every PRM user can adopt.
2. **Audit existing length-debiased PRMs with our protocol (GPU).** CoLD (2025) already debiases
   PRM step lengths. That makes "a length-debiased Step-SDAE" incremental, but it turns the closest
   prior work into a test subject: does training-time debiasing remove the *evaluation* confound?
   Either answer is publishable.
3. **One de-confounding training objective, only if P6 data arrives in time.** Product-of-experts with
   the frozen text-free surface null as the bias expert, or a pairwise loss on within-problem A/B pairs.
   Evaluate on fixed-problem pairs and Best-of-N. Pre-register before running. Drop it first if late.
4. **Ship the protocol as a benchmark:** surface-matched and fixed-problem splits, the text-free null
   built in, threshold-free metrics by default.

Confidence: high that architecture is the wrong lever (six concordant results). Medium on (1)'s
size (untested). Unknown whether CoLD released checkpoints (unverified).

## Findings

### Every representation lands in the same place under control
- P4 (frozen): controlled AUROC Step-SDAE 0.633 ± 0.035, mean-pool + LR 0.636 ± 0.011,
  attention pool 0.634 ± 0.010.
- E2 ladder: flat across a 15× encoder range (22M → 335M).
- E4: nonlinear (kernel) control gives the same answer as linear.
- E5: no linear operator in the 7B removes difficulty without removing competence.
- P2b: the text-free surface null reaches 0.788 AUROC; dataset ID and measured difficulty add nothing.
- P2c: controlled ≈ 0.64–0.65 whichever confound set is used.

So the residual validity signal (~0.63–0.65 AUROC) is a property of the data, not of the encoder.
More architecture cannot move it; better measurement can establish it. P9 (end-to-end) is the one
open check that could narrow this.

### The confound enters at aggregation and at the solution level, which is where design matters
- M1: inside our model, step count is barely decodable per step (R² 0.07) but almost perfectly after
  pooling (R² 0.99). Aggregation manufactures the confound.
- P1 + P2b: within a fixed problem, the unsound solution still tends to be longer, so surface
  statistics separate A from B at 0.65. Within-problem training cancels problem difficulty but **not**
  solution-level surface statistics. Cancelling those needs surface-matched pairs or counterfactual
  rewrites.
- Implication: the levers are (a) the aggregation function and (b) which variables the training pairs
  hold fixed. Neither is an encoder change.

### Prior art closes off "length-debiased verifier" as a novelty claim
- **ODIN** (Chen et al., ICML 2024): reward model with a length head and a quality head; the length head
  is dropped during RL. Verified from the proceedings abstract.
- **CoLD** (arXiv 2507.15698, 2025): counterfactual length debiasing for PRMs in math. It defines
  length bias as the change in PRM output when step length varies with semantics and correctness
  fixed, which overlaps our planned P8 rewrites. Search snippet only; full paper not yet read.
- **PRISM** (arXiv 2606.09078, 2026): attributes PRM false positives on flawed reasoning to pointwise
  cross-entropy under label imbalance, which is close to Type-B. Snippet only.
- **FiMi-RM** (arXiv 2505.12843): fits and decorrelates length bias in outcome reward models.
  Snippet only.

**Differentiation we can defend:** these papers debias the *training signal*. None asks whether
*evaluation* numbers for unsound-reasoning detection are inflated by text-free statistics, or shows
that label prevalence itself tracks surface statistics within and across datasets. Our contribution is
the evaluation claim plus the protocol. P8 must cite CoLD's operational definition.

## What could change the answer

| Assumption | Switches if | How plausible | Experiment |
|---|---|---|---|
| Residual signal is representation-agnostic | P9 end-to-end F beats MP by ≥ 0.02 with CI > 0 | Low–medium | P9 (running on A100) |
| PRM deflation reflects what the model reads | Step-count-invariant aggregation removes most of the 0.10 deflation | Unknown; never tested | Aggregation test (CPU) |
| Surface length is a gameable shortcut, so controlling is justified | Inert padding of *sound* solutions moves PRM scores negligibly | Medium | P8 rewrites (GPU) |
| A validity signal survives with difficulty fixed | Fixed-problem detector − null CI includes 0 at ≥ 300 pairs | Medium (P1 tied, n = 43) | P6 generated corpus (GPU) |

Note on the third row: the headline evaluation claim (a text-free null reaches 0.79 AUROC) does not
depend on it. Only the reward-hacking framing does.

Note on the last row: if it switches, the paper becomes "Type-B detection scores are not evidence of
validity detection". That is still an E&B paper, but a weaker one. This is the biggest open risk.

**Winners-only check (rule 9).** The original "per-step beats pooled" story was built from successes:
f1 at a fixed threshold, where pooled models predicted almost no B. Threshold-free, the "failed"
pooled models matched. Every architecture claim from now on is reported threshold-free, against simple
baselines, on the same splits.

## Method note
- All new experiments are pre-registered in `deps/ICML_PREREG.md` before running (P1–P5, D1–D3).
- This report used only results already in `deps/RESULTS.md`. The candidate answers were written
  before the ranking.
- Not verified: CoLD checkpoint availability; the full text of CoLD, PRISM and FiMi-RM (search
  snippets only); whether newer 2026 PRM-debiasing work exists beyond one extended search.

## Verification
- **Independent critique: not done.** No second model is reachable from this session. Run the prompt
  below in a different model (fresh chat), attaching this file, `deps/RESULTS.md` and
  `deps/ICML_PREREG.md`. Record disagreements here.
- **Citation check:** 1 of 5 external sources opened beyond a snippet (ODIN abstract). Citation
  precision is unchecked for CoLD, PRISM, FiMi-RM and the 2026 survey. Read each before citing.
  Internal numbers trace to RESULTS.md phases.

### Critique prompt (paste into a different model)

```text
You are reviewing research produced by another AI. Your job is to find where it is wrong, not to agree with it.
Attached: the question and the decision it serves, the method (fixed before results), the source ledger, the calculations and the draft conclusion.
1. Recompute every number the conclusion depends on from the cited data. Report any mismatch.
2. For each critical claim, say whether the cited source actually establishes it, only touches the topic, or doesn't support it.
3. Check whether sources counted as independent share an origin.
4. List alternative explanations the draft did not test, and the evidence that would decide between them.
5. Say which assumption, if wrong, would most likely flip the conclusion.
6. Name sources or data the work should have used and didn't.
Where you disagree, show your reasoning and evidence. Say plainly where you could not check something.
```

Sources: [ODIN (ICML 2024)](https://proceedings.mlr.press/v235/chen24bn.html) ·
[CoLD](https://arxiv.org/html/2507.15698) · [PRISM](https://arxiv.org/pdf/2606.09078) ·
[FiMi-RM](https://arxiv.org/html/2505.12843v2) · [Reward-modeling survey](https://arxiv.org/html/2602.09305v1)
