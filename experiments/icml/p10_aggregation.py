"""P10 (pre-registered, deps/ICML_PREREG.md D5): is the PRMs' difficulty reading min-aggregation arithmetic?"""
import sys, json, re, numpy as np, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
from datasets import load_dataset
from scipy.stats import spearmanr, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

recs = {r["id"]: r for r in torch.load(ROOT / "data/step_cache.pt", weights_only=False)}
meta = {json.loads(l)["record_id"]: json.loads(l) for l in open(ROOT / "data/processed_pb/candidates.jsonl") if l.strip()}
norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()
lv = {}
for cfg in ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]:
    for r in load_dataset("EleutherAI/hendrycks_math", cfg, split="test"): lv[norm(r["problem"])] = int(r["level"].split()[-1])
od = {norm(r["problem"]): float(r["difficulty"]) for r in load_dataset("KbsdJames/Omni-MATH", split="test")}
DSETS = ["gsm8k", "math", "olympiadbench", "omnimath"]
rng = np.random.default_rng(0); K, DRAWS = 3, 200
out = {}

for f in ["scores.json", "scores_rlhflow.json", "scores_qwen.json", "scores_skywork.json"]:
    blob = json.load(open(ROOT / "results/results_prm" / f)); rows = blob["rows"]; name = blob.get("key") or "shepherd"
    if len(rows) < 20: print(f"{name}: no rows, excluded"); continue
    fs, fl = zip(*[(1 - s, l) for r in rows for s, l in zip(r["step_scores"], r["step_labels"]) if l >= 0])
    gate = roc_auc_score(fl, fs)
    if gate <= 0.55: print(f"{name}: gate {gate:.3f} <= 0.55, excluded"); continue
    n = len(rows); SS = [np.array(r["step_scores"]) for r in rows]; NS = np.array([len(s) for s in SS], float)
    yb = np.array([r["chain"] == "B" for r in rows], int); DS = np.array([r["split"] for r in rows])
    txt = [meta[r["id"]].get("response_text") or "" for r in rows]
    L = np.array([np.log1p(len(t.split())) for t in txt]); LA = np.array([(t.count("\\") + t.count("$")) / max(len(t.split()), 1) for t in txt])
    Doh = np.stack([(DS == d).astype(float) for d in DSETS], 1)
    rating = np.array([(lv if DS[i] == "math" else od if DS[i] == "omnimath" else {}).get(norm(meta[r["id"]]["problem"]), np.nan) for i, r in enumerate(rows)])
    pct = np.full(n, np.nan)
    for d in ["math", "omnimath"]:
        ix = np.where((DS == d) & ~np.isnan(rating))[0]; pct[ix] = (rankdata(rating[ix]) - .5) / len(ix)

    pool = np.concatenate(SS)
    def mink(s):
        if len(s) <= K: return 1 - s.min()
        return float(np.mean([1 - s[rng.choice(len(s), K, replace=False)].min() for _ in range(DRAWS)]))
    AGG = {"min": np.array([1 - s.min() for s in SS]), "mean": np.array([1 - s.mean() for s in SS]),
           "min_of_3": np.array([mink(s) for s in SS]), "last": np.array([1 - s[-1] for s in SS]),
           "arith_null": np.array([np.mean(1 - rng.choice(pool, (DRAWS, len(s))).min(1)) for s in SS])}

    dm = ~np.isnan(pct); di = np.where(dm)[0]
    def rho_ci(v):
        r = spearmanr(v[di], pct[di])[0]
        bt = [spearmanr(v[b], pct[b])[0] for b in (rng.choice(di, len(di)) for _ in range(2000))]
        return [r, *np.percentile(bt, [2.5, 97.5])]
    res = {"gate": gate, "n": n, "n_difficulty": int(dm.sum()), "agg": {}}
    for a, v in AGG.items():
        raw, ctl = [], []
        for s in range(5):
            idx = np.arange(n); np.random.RandomState(s).shuffle(idx); tr, te = idx[:int(.8 * n)], idx[int(.8 * n):]
            S = StandardScaler().fit(np.c_[L, LA, NS][tr]).transform(np.c_[L, LA, NS]); C = np.c_[np.ones(n), S, Doh]
            vr = v - C @ np.linalg.lstsq(C[tr], v[tr], rcond=None)[0]
            raw.append(roc_auc_score(yb[te], v[te])); ctl.append(roc_auc_score(yb[te], vr[te]))
        res["agg"][a] = {"rho_difficulty": rho_ci(v), "rho_nsteps": spearmanr(v, NS)[0], "raw_auroc": float(np.mean(raw)), "ctl_auroc": float(np.mean(ctl))}
    rm, rn, rk = (res["agg"][a]["rho_difficulty"][0] for a in ["min", "arith_null", "min_of_3"])
    res["verdict"] = ("arithmetic" if rn >= .5 * rm and rk <= .5 * rm else "read" if rn < .5 * rm and rk > .5 * rm else "mixed")
    out[name] = res
    print(f"\n{name}  (gate {gate:.3f}, n {n}, {int(dm.sum())} with measured difficulty)  → VERDICT: {res['verdict'].upper()}")
    print(f"  {'aggregator':<11}{'ρ(difficulty) [95% CI]':>28}{'ρ(n_steps)':>12}{'raw AUROC':>11}{'ctl AUROC':>11}")
    for a, x in res["agg"].items():
        r = x["rho_difficulty"]
        print(f"  {a:<11}{r[0]:>+10.3f} [{r[1]:+.3f}, {r[2]:+.3f}]{x['rho_nsteps']:>+12.3f}{x['raw_auroc']:>11.3f}{x['ctl_auroc']:>11.3f}")

vs = [r["verdict"] for r in out.values()]
print(f"\n[P10] majority verdict over {len(vs)} PRMs: {max(set(vs), key=vs.count).upper()}  ({vs})")
json.dump(out, open(ROOT / "experiments/icml/p10_result.json", "w"), indent=2, default=float)
