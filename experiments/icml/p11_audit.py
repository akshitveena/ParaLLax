"""P11 (pre-registered, deps/ICML_PREREG.md D6): benchmark audit.

Can a validity benchmark's label be predicted without reading the reasoning? Text-free nulls on
ProcessBench-AC, PRIME-AC (+ PRIME-full) and PRMBench-pairs, at solution and step level; content probe
raw vs controlled; ProcessBench PRM step scores raw vs controlled.

    HF_HUB_OFFLINE=1 python -I experiments/icml/p11_audit.py              # full run
    HF_HUB_OFFLINE=1 python -I experiments/icml/p11_audit.py --no-embed --boot 50   # code check
"""
import json, re, argparse, collections, numpy as np, torch
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[2]; EXT = ROOT / "data/external"
ap = argparse.ArgumentParser(); ap.add_argument("--no-embed", action="store_true"); ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--key", choices=["norm", "strip"], default="norm")   # D6a: problem-identity key for grouping
A = ap.parse_args()

# ------------------------------------------------------------------ features
words = lambda t: len(t.split())
latex = lambda t: (t.count("\\") + t.count("$")) / max(words(t), 1)
def sol_feats(steps):
    t = "\n".join(steps); w = words(t); sl = np.array([np.log1p(words(s)) for s in steps]) if steps else np.zeros(1)
    prim = [np.log1p(w), latex(t), len(steps)]
    flex = prim + [sl.mean(), sl.max(), sum(c.isdigit() for c in t) / max(len(t), 1), t.count("=") / max(w, 1),
                   float(np.mean([("\\" in s or "$" in s) for s in steps])) if steps else 0.0]
    return prim, flex
def step_feats(steps):
    n = len(steps); return [[(k + 1) / n, np.log(k + 1), np.log(n), np.log1p(words(s)), latex(s)] for k, s in enumerate(steps)]
def split_output(t):
    t = str(t); seg = [s.strip() for s in re.split(r"\n\s*\n", t) if s.strip()]
    return seg if len(seg) >= 2 else [s.strip() for s in t.split("\n") if s.strip()]
nk = (lambda s: re.sub(r"\s+", " ", str(s)).strip().lower()) if A.key == "norm" else (lambda s: str(s).strip())
onehot = lambda v: (lambda u: np.stack([(np.array(v) == x).astype(float) for x in u], 1))(sorted(set(v)))

# ------------------------------------------------------------------ estimation
def folds(groups, seed, k=5):
    ug = np.unique(groups); np.random.RandomState(seed).shuffle(ug); f = {g: i % k for i, g in enumerate(ug)}
    return np.array([f[g] for g in groups])
def crossfit(X, y, groups, seed=0, model="lr"):
    fo = folds(groups, seed); p = np.zeros(len(y))
    for k in range(5):
        tr, te = fo != k, fo == k
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)) if model == "lr" else HistGradientBoostingClassifier(random_state=0)
        p[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p
def resid_crossfit(V, C, groups, seed=0):
    """Residualize columns of V on [1, standardized C], fit on training folds only."""
    fo = folds(groups, seed); R = np.zeros_like(V, dtype=float)
    for k in range(5):
        tr, te = fo != k, fo == k
        sc = StandardScaler().fit(C[tr]); C1 = np.c_[np.ones(len(C)), sc.transform(C)]
        R[te] = V[te] - C1[te] @ np.linalg.lstsq(C1[tr], V[tr], rcond=None)[0]
    return R
def group_index(groups):
    ug, inv = np.unique(groups, return_inverse=True); order = np.argsort(inv, kind="stable")
    return np.split(order, np.cumsum(np.bincount(inv))[:-1])
def cboot(stat, groups, B=None, seed=0):
    """stat(idx) -> float; cluster bootstrap over groups."""
    B = B or A.boot; rng = np.random.default_rng(seed); gi = group_index(groups); out = []
    for _ in range(B):
        idx = np.concatenate([gi[g] for g in rng.integers(0, len(gi), len(gi))])
        try: out.append(stat(idx))
        except ValueError: pass
    return np.percentile(out, [2.5, 97.5])
def auc_ci(y, s, groups):
    return [roc_auc_score(y, s), *cboot(lambda i: roc_auc_score(y[i], s[i]), groups)]
def verdict(ci): return "SURFACE-PREDICTABLE" if ci[1] > 0.60 else "NOT surface-predictable" if ci[2] < 0.55 else "WEAK"

emb_cache = {}
def embed(texts):
    if A.no_embed: return None
    from sentence_transformers import SentenceTransformer
    if "_m" not in emb_cache: emb_cache["_m"] = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    new = sorted({t for t in texts if t not in emb_cache})
    if new:
        V = emb_cache["_m"].encode(new, batch_size=64, convert_to_numpy=True, show_progress_bar=False)
        emb_cache.update(zip(new, V))
    return np.stack([emb_cache[t] for t in texts])
def pooled(step_lists):
    if A.no_embed: return None
    flat = [s for st in step_lists for s in st]; V = embed(flat); out, i = [], 0
    for st in step_lists: out.append(V[i:i + len(st)].mean(0)); i += len(st)
    return np.stack(out)

# ------------------------------------------------------------------ corpora
corp = {}
recs = torch.load(ROOT / "data/step_cache.pt", weights_only=False)
meta = {json.loads(l)["record_id"]: json.loads(l) for l in open(ROOT / "data/processed_pb/candidates.jsonl") if l.strip()}
corp["ProcessBench-AC"] = dict(steps=[list(r["steps_text"]) for r in recs], y=np.array([r["chain"] == "B" for r in recs], int),
                               g=np.array([nk(meta[r["id"]]["problem"]) for r in recs]), meta=[r["split"] for r in recs],
                               ids=[r["id"] for r in recs], step_labels=[[int(x) for x in r["step_labels"]] for r in recs])
P = [json.loads(l) for l in open(EXT / "prime/PRIME.jsonl") if l.strip()]
Pac = [r for r in P if r["result"] == 1]
corp["PRIME-AC"] = dict(steps=[split_output(r["output"]) for r in Pac], y=np.array([1 - r["process"] for r in Pac], int),
                        g=np.array([nk(r["question"]) for r in Pac]), meta=[r["first_level_subject"] for r in Pac])
corp["PRIME-full (verdict)"] = dict(steps=[split_output(r["output"]) for r in P], y=np.array([1 - r["verdict"] for r in P], int),
                                    g=np.array([nk(r["question"]) for r in P]), meta=[r["first_level_subject"] for r in P], secondary=True)
PB = [json.loads(l) for l in open(EXT / "prmbench/prmbench_preview.jsonl") if l.strip()]
PB = [r for r in PB if r["classification"] != "multi_solutions"]
def prmbench(rows):
    orig, steps, y, g, cat, pairs = {}, [], [], [], [], []
    for r in rows:
        q = nk(r["original_question"]); key = (q, tuple(r["original_process"]))
        if key not in orig:
            orig[key] = len(steps); steps.append(list(r["original_process"])); y.append(0); g.append(q); cat.append("original")
        steps.append(list(r["modified_process"])); y.append(1); g.append(q); cat.append(r["classification"])
        pairs.append((orig[key], len(steps) - 1, r["classification"]))
    return dict(steps=steps, y=np.array(y), g=np.array(g), meta=None, cat=np.array(cat), pairs=pairs)
corp["PRMBench-pairs"] = prmbench([r for r in PB if r["classification"] != "redundency"])
corp["PRMBench-pairs (all 8 error types)"] = prmbench(PB); corp["PRMBench-pairs (all 8 error types)"]["secondary"] = True

# ------------------------------------------------------------------ solution level
res = {"solution": {}, "step": {}, "content": {}, "prm_steps": {}}
print("=" * 118); print("[P11] SOLUTION LEVEL — text-free null (LR on log words, LaTeX density, n_steps), 5-fold cross-fitted by problem"); print("=" * 118)
print(f"  {'corpus':<36}{'n':>6}{'B':>6}{'groups':>7}  {'AUROC [95% CI]':<22}{'AUPRC':>7}{'+meta':>7}{'flex':>7}  {'seeds 1-4':<13} verdict")
for name, c in corp.items():
    F = [sol_feats(s) for s in c["steps"]]; X = np.array([f[0] for f in F]); Xf = np.array([f[1] for f in F]); y, g = c["y"], c["g"]
    p = crossfit(X, y, g); ci = auc_ci(y, p, g)
    pm = crossfit(np.c_[X, onehot(c["meta"])], y, g) if c["meta"] is not None else None
    pf = crossfit(Xf, y, g, model="hgb")
    sens = [roc_auc_score(y, crossfit(X, y, g, seed=s)) for s in range(1, 5)]
    coef = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X, y)[-1].coef_[0]
    v = verdict(ci) if not c.get("secondary") else "(secondary)"
    r = dict(n=len(y), n_B=int(y.sum()), groups=len(set(g)), auroc=ci, auprc=average_precision_score(y, p), base_rate=float(y.mean()),
             auroc_meta=roc_auc_score(y, pm) if pm is not None else None, auroc_flex=roc_auc_score(y, pf),
             seeds_1_4=[min(sens), max(sens)], coef_std={"log_words": coef[0], "latex": coef[1], "n_steps": coef[2]}, verdict=v)
    print(f"  {name:<36}{len(y):>6}{int(y.sum()):>6}{len(set(g)):>7}  {ci[0]:.3f} [{ci[1]:.3f}, {ci[2]:.3f}]  {r['auprc']:>6.3f}"
          f"{(format(r['auroc_meta'], '.3f') if pm is not None else '—'):>7}{r['auroc_flex']:>7.3f}  "
          f"{min(sens):.3f}-{max(sens):.3f}   {v}")
    print(f"  {'':<36}base rate B {y.mean():.3f}; standardized coef (B ⇐ +): log words {coef[0]:+.2f}, LaTeX {coef[1]:+.2f}, n_steps {coef[2]:+.2f}")
    if "pairs" in c:
        pr = c["pairs"]; pairs_g = np.array([g[a] for a, b, _ in pr])
        wp = lambda idx: float(np.mean([1.0 if p[pr[i][1]] > p[pr[i][0]] else 0.5 if p[pr[i][1]] == p[pr[i][0]] else 0.0 for i in idx]))
        acc = [wp(range(len(pr))), *cboot(wp, pairs_g)]; r["within_pair_acc"] = acc
        print(f"  {'':<36}within-pair accuracy P(null scores modified > original): {acc[0]:.3f} [{acc[1]:.3f}, {acc[2]:.3f}]")
        if c.get("secondary"):
            r["per_category"] = {}
            print(f"    {'error type':<22}{'pairs':>6}{'mod longer (words)':>20}{'mod more steps':>16}{'within-pair acc':>17}")
            for cat in sorted({k for *_, k in pr}):
                ix = [i for i, t in enumerate(pr) if t[2] == cat]
                lw = np.mean([words(" ".join(c["steps"][pr[i][1]])) > words(" ".join(c["steps"][pr[i][0]])) for i in ix])
                ms = np.mean([len(c["steps"][pr[i][1]]) > len(c["steps"][pr[i][0]]) for i in ix])
                r["per_category"][cat] = dict(pairs=len(ix), frac_mod_longer_words=lw, frac_mod_more_steps=ms, within_pair_acc=wp(ix))
                print(f"    {cat:<22}{len(ix):>6}{lw:>20.3f}{ms:>16.3f}{wp(ix):>17.3f}")
    if name == "PRIME-AC":
        r["per_subject"] = {s: roc_auc_score(y[np.array(c["meta"]) == s], p[np.array(c["meta"]) == s]) for s in sorted(set(c["meta"]))}
        print(f"  {'':<36}per subject AUROC: " + ", ".join(f"{k} {v:.3f}" for k, v in r["per_subject"].items()))
    res["solution"][name] = r; c["p_null"] = p; c["X"] = X

prim = [k for k in res["solution"] if not corp[k].get("secondary")]
n_sp = sum(res["solution"][k]["verdict"] == "SURFACE-PREDICTABLE" for k in prim)
res["headline_supported"] = n_sp >= 2
print(f"\n  HEADLINE RULE: {n_sp}/3 primary corpora surface-predictable → headline {'SUPPORTED' if n_sp >= 2 else 'NOT supported'}")

print("  fold-seed sensitivity of the decision quantity (CI lower bound, 2,000-draw style bootstrap per seed):")
res["seed_sweep"] = {}
for k in prim:
    c = corp[k]; out = []
    for sd in range(5):
        pp = crossfit(c["X"], c["y"], c["g"], seed=sd); ci = auc_ci(c["y"], pp, c["g"]); out.append(ci)
    res["seed_sweep"][k] = out
    print(f"    {k:<20} " + "  ".join(f"s{sd}: {o[0]:.3f} [{o[1]:.3f}]" for sd, o in enumerate(out)) + f"   verdicts: {[verdict(o)[:4] for o in out]}")

# ------------------------------------------------------------------ step level
print("\n" + "=" * 118); print("[P11] STEP LEVEL — text-free null (relative position, log k, log n, step log words, step LaTeX), cross-fitted by problem"); print("=" * 118)
def steps_table(name, step_lists, labels, groups):
    X, y, g, sid = [], [], [], []
    for j, (st, lab, gg) in enumerate(zip(step_lists, labels, groups)):
        for k, (f, l) in enumerate(zip(step_feats(st), lab)):
            if l >= 0: X.append(f); y.append(l); g.append(gg); sid.append((j, k))
    X, y, g = np.array(X), np.array(y), np.array(g); p = crossfit(X, y, g); ci = auc_ci(y, p, g)
    coef = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X, y)[-1].coef_[0]
    res["step"][name] = dict(n_steps=len(y), n_err=int(y.sum()), auroc=ci, auprc=average_precision_score(y, p), verdict=verdict(ci),
                             coef_std=dict(zip(["rel_pos", "log_k", "log_n", "log_words", "latex"], coef)))
    print(f"  {name:<36}{len(y):>7} steps {int(y.sum()):>6} errors  AUROC {ci[0]:.3f} [{ci[1]:.3f}, {ci[2]:.3f}]  AUPRC {res['step'][name]['auprc']:.3f}  {verdict(ci)}")
    print(f"  {'':<36}standardized coef: " + ", ".join(f"{k} {v:+.2f}" for k, v in res["step"][name]["coef_std"].items()))
    return X, y, g, sid, p
pbc = corp["ProcessBench-AC"]
Xs, ys, gs, sids, ps = steps_table("ProcessBench-AC (labelled steps)", pbc["steps"], pbc["step_labels"], pbc["g"])
valid = [r for r in PB if r["error_steps"] and all(1 <= e <= len(r["modified_process"]) for e in r["error_steps"])]
print(f"  PRMBench: {len(PB) - len(valid)} of {len(PB)} rows excluded for error_steps outside 1..n")
steps_table("PRMBench (modified-process steps)", [r["modified_process"] for r in valid],
            [[int(k + 1 in r["error_steps"]) for k in range(len(r["modified_process"]))] for r in valid], [nk(r["original_question"]) for r in valid])
res["step"]["prmbench_excluded_rows"] = len(PB) - len(valid)

# ------------------------------------------------------------------ PRM step scores on ProcessBench (cached)
print("\n" + "=" * 118); print("[P11 secondary] ProcessBench PRM step scores: raw vs controlled for the text-free step features (same steps)"); print("=" * 118)
for f in ["scores.json", "scores_rlhflow.json", "scores_qwen.json"]:
    blob = json.load(open(ROOT / "results/results_prm" / f)); name = blob.get("key") or "shepherd"; sc = {r["id"]: r["step_scores"] for r in blob["rows"]}
    m = np.array([pbc["ids"][j] in sc for j, k in sids]); s = np.array([1 - sc[pbc["ids"][j]][k] if mm else 0.0 for (j, k), mm in zip(sids, m)])
    gate = roc_auc_score(ys[m], s[m])
    if gate <= 0.55: print(f"  {name}: gate {gate:.3f} ≤ 0.55, excluded"); continue
    rs = resid_crossfit(s[m].reshape(-1, 1), Xs[m], gs[m])[:, 0]
    ctl = auc_ci(ys[m], rs, gs[m]); nul = roc_auc_score(ys[m], ps[m])
    res["prm_steps"][name] = dict(raw=gate, controlled=ctl, null_same_steps=nul)
    print(f"  {name:<10} raw step AUROC {gate:.3f} | controlled {ctl[0]:.3f} [{ctl[1]:.3f}, {ctl[2]:.3f}] | text-free null on same steps {nul:.3f}")

# ------------------------------------------------------------------ content probe
if not A.no_embed:
    print("\n" + "=" * 118); print("[P11 secondary] Content probe (frozen MiniLM, mean-pooled, LR): raw vs controlled for surface (+metadata)"); print("=" * 118)
    for name in ["ProcessBench-AC", "PRIME-AC", "PRMBench-pairs"]:
        c = corp[name]; E = pooled(c["steps"]); y, g = c["y"], c["g"]
        C = np.c_[c["X"], onehot(c["meta"])] if c["meta"] is not None else c["X"]
        raw = auc_ci(y, crossfit(E, y, g), g)
        # D6b fix: per outer fold, fit the residualization on that fold's training rows, apply it to all rows,
        # then train the probe on training rows and score the held-out fold (the earlier two-stage version
        # trained on rows residualized by fits that had seen the test fold).
        fo = folds(g, 0); pc = np.zeros(len(y))
        for k in range(5):
            tr, te = fo != k, fo == k
            sc = StandardScaler().fit(C[tr]); C1 = np.c_[np.ones(len(C)), sc.transform(C)]
            Rk = E - C1 @ np.linalg.lstsq(C1[tr], E[tr], rcond=None)[0]
            pc[te] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(Rk[tr], y[tr]).predict_proba(Rk[te])[:, 1]
        ctl = auc_ci(y, pc, g)
        share = (raw[0] - ctl[0]) / (raw[0] - 0.5) if raw[0] > 0.5 else float("nan")
        res["content"][name] = dict(raw=raw, controlled=ctl, surface_share=share)
        print(f"  {name:<20} raw {raw[0]:.3f} [{raw[1]:.3f}, {raw[2]:.3f}]  controlled {ctl[0]:.3f} [{ctl[1]:.3f}, {ctl[2]:.3f}]  surface share {share:.0%}")

if A.boot == 2000:
    out = ROOT / f"experiments/icml/p11_result_{A.key}{'_noembed' if A.no_embed else ''}.json"
    json.dump(res, open(out, "w"), indent=2, default=float); print(f"\nwrote {out.relative_to(ROOT)}")
