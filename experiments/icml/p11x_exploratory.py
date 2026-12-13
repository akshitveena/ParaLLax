"""P11 EXPLORATORY (not pre-registered; written after the registered P11 code check). Two robustness checks
a reviewer will ask for:
 (a) prefix-only step null: drop features a causal PRM cannot see (total steps n, relative position k/n);
     keep log k, step log words, step LaTeX density.  Also position-only (log k) null.
 (b) position-stratified step AUROC: only (error, correct) step pairs at the same position k are compared,
     so position cannot help any scorer.  Cached PRM scores on ProcessBench; text-free null for reference.
"""
import json, re, numpy as np, torch
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]; EXT = ROOT / "data/external"; BOOT = 2000
nk = lambda s: re.sub(r"\s+", " ", str(s)).strip().lower()
words = lambda t: len(t.split()); latex = lambda t: (t.count("\\") + t.count("$")) / max(words(t), 1)
def folds(groups, seed=0, k=5):
    ug = np.unique(groups); np.random.RandomState(seed).shuffle(ug); f = {g: i % k for i, g in enumerate(ug)}
    return np.array([f[g] for g in groups])
def crossfit(X, y, g):
    fo = folds(g); p = np.zeros(len(y))
    for k in range(5):
        tr, te = fo != k, fo == k
        p[te] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p
def gidx(g):
    ug, inv = np.unique(g, return_inverse=True); o = np.argsort(inv, kind="stable"); return np.split(o, np.cumsum(np.bincount(inv))[:-1])
def ci(stat, g):
    rng = np.random.default_rng(0); gi = gidx(g); out = []
    for _ in range(BOOT):
        i = np.concatenate([gi[j] for j in rng.integers(0, len(gi), len(gi))])
        try: out.append(stat(i))
        except ValueError: pass
    return np.percentile(out, [2.5, 97.5])
def strat_auc(y, s, k):
    """Pooled within-stratum AUROC: fraction of same-position (error, correct) pairs ordered correctly."""
    num = den = 0.0
    for kk in np.unique(k):
        m = k == kk; yp, yn = s[m & (y == 1)], s[m & (y == 0)]
        if len(yp) == 0 or len(yn) == 0: continue
        r = rankdata(np.concatenate([yp, yn]))          # midranks handle ties
        u = r[:len(yp)].sum() - len(yp) * (len(yp) + 1) / 2
        num += u; den += len(yp) * len(yn)
    return num / den

def build(step_lists, labels, groups):
    rows = []
    for j, (st, lab, gg) in enumerate(zip(step_lists, labels, groups)):
        n = len(st)
        for k, (s, l) in enumerate(zip(st, lab)):
            if l >= 0: rows.append((j, k, l, gg, [(k + 1) / n, np.log(k + 1), np.log(n), np.log1p(words(s)), latex(s)]))
    j, k, y, g, X = zip(*rows); return np.array(j), np.array(k), np.array(y), np.array(g), np.array(X)

recs = torch.load(ROOT / "data/step_cache.pt", weights_only=False)
meta = {json.loads(l)["record_id"]: json.loads(l) for l in open(ROOT / "data/processed_pb/candidates.jsonl") if l.strip()}
PB = [json.loads(l) for l in open(EXT / "prmbench/prmbench_preview.jsonl") if l.strip()]
PB = [r for r in PB if r["classification"] != "multi_solutions" and r["error_steps"] and all(1 <= e <= len(r["modified_process"]) for e in r["error_steps"])]
data = {
    "ProcessBench-AC": build([list(r["steps_text"]) for r in recs], [[int(x) for x in r["step_labels"]] for r in recs], [nk(meta[r["id"]]["problem"]) for r in recs]),
    "PRMBench": build([r["modified_process"] for r in PB], [[int(k + 1 in r["error_steps"]) for k in range(len(r["modified_process"]))] for r in PB], [nk(r["original_question"]) for r in PB]),
}
res = {}
print("[P11x-a] step-level nulls (cross-fitted by problem; 95% cluster-bootstrap CI)")
print(f"  {'corpus':<18}{'registered (5 feat)':>24}{'prefix-only (log k, words, LaTeX)':>38}{'position-only (log k)':>26}")
for name, (J, K, Y, G, X) in data.items():
    out = {}
    for lab, cols in [("registered", [0, 1, 2, 3, 4]), ("prefix_only", [1, 3, 4]), ("position_only", [1])]:
        p = crossfit(X[:, cols], Y, G); a = roc_auc_score(Y, p); c = ci(lambda i: roc_auc_score(Y[i], p[i]), G); out[lab] = [a, *c]
    res[name] = {"nulls": out}
    print(f"  {name:<18}" + "".join(f"{out[l][0]:>10.3f} [{out[l][1]:.3f}, {out[l][2]:.3f}]".rjust(w) for l, w in [("registered", 24), ("prefix_only", 38), ("position_only", 26)]))

print("\n[P11x-b] ProcessBench steps: pooled AUROC vs position-stratified AUROC (same-position pairs only)")
J, K, Y, G, X = data["ProcessBench-AC"]; ids = [recs[j]["id"] for j in J]
p_null = crossfit(X[:, [1, 3, 4]], Y, G)
print(f"  {'scorer':<26}{'pooled AUROC':>14}{'stratified by k [95% CI]':>30}")
sa = strat_auc(Y, p_null, K); c = ci(lambda i: strat_auc(Y[i], p_null[i], K[i]), G)
print(f"  {'prefix-only text-free null':<26}{roc_auc_score(Y, p_null):>14.3f}{sa:>12.3f} [{c[0]:.3f}, {c[1]:.3f}]")
res["stratified"] = {"null_prefix_only": [roc_auc_score(Y, p_null), sa, *c]}
for f in ["scores.json", "scores_rlhflow.json", "scores_qwen.json"]:
    blob = json.load(open(ROOT / "results/results_prm" / f)); name = blob.get("key") or "shepherd"; sc = {r["id"]: r["step_scores"] for r in blob["rows"]}
    m = np.array([i in sc for i in ids]); s = np.array([1 - sc[i][k] if mm else 0.0 for i, k, mm in zip(ids, K, m)])
    pooled = roc_auc_score(Y[m], s[m]); sa = strat_auc(Y[m], s[m], K[m]); Ym, Sm, Km = Y[m], s[m], K[m]
    c = ci(lambda i: strat_auc(Ym[i], Sm[i], Km[i]), G[m])
    res["stratified"][name] = [pooled, sa, *c]
    print(f"  {name:<26}{pooled:>14.3f}{sa:>12.3f} [{c[0]:.3f}, {c[1]:.3f}]")
json.dump(res, open(ROOT / "experiments/icml/p11x_result.json", "w"), indent=2, default=float)
print("\nwrote experiments/icml/p11x_result.json  (EXPLORATORY — not pre-registered)")
