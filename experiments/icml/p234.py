"""P2 (measured difficulty), P3 (threshold-free within dataset), P4 (simple baselines).
Pre-registered in deps/ICML_PREREG.md (P2-P4 + deviation D2). 5 seeds, fresh training per seed."""
import sys, json, re, numpy as np, torch, torch.nn as nn
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "main"), str(ROOT / "experiments")]
from sdae_prm import StepSDAE_PRM, losses
from train_sdae import StepDS, collate, make_corrupt
from torch.utils.data import DataLoader
from datasets import load_dataset
from scipy.stats import spearmanr, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

recs = torch.load(ROOT / "data/step_cache.pt", weights_only=False)
meta = {json.loads(l)["record_id"]: json.loads(l) for l in open(ROOT / "data/processed_pb/candidates.jsonl") if l.strip()}
n = len(recs); y = np.array([r["chain"] for r in recs]); yb = (y == "B").astype(int)
txt = [meta[r["id"]].get("response_text") or "" for r in recs]
L = np.array([np.log1p(len(t.split())) for t in txt]); LA = np.array([(t.count("\\") + t.count("$")) / max(len(t.split()), 1) for t in txt])
NS = np.array([len(r["steps_text"]) for r in recs], float); DS = np.array([r["split"] for r in recs])
DSETS = ["gsm8k", "math", "olympiadbench", "omnimath"]
Doh = np.stack([(DS == d).astype(float) for d in DSETS], 1)

# ---- measured difficulty (D2.1-2) ----
norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()
lv = {}
for c in ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]:
    for r in load_dataset("EleutherAI/hendrycks_math", c, split="test"): lv[norm(r["problem"])] = int(r["level"].split()[-1])
od = {norm(r["problem"]): float(r["difficulty"]) for r in load_dataset("KbsdJames/Omni-MATH", split="test")}
rating = np.full(n, np.nan)
for i, r in enumerate(recs):
    k = norm(meta[r["id"]]["problem"])
    if DS[i] == "math": rating[i] = lv.get(k, np.nan)
    elif DS[i] == "omnimath": rating[i] = od.get(k, np.nan)
pct = np.full(n, np.nan)
for d in ["math", "omnimath"]:
    ix = np.where((DS == d) & ~np.isnan(rating))[0]; pct[ix] = (rankdata(rating[ix]) - 0.5) / len(ix)
matched = ~np.isnan(pct)
print(f"[P2] measured difficulty available: math {int(((DS=='math')&matched).sum())}, omnimath {int(((DS=='omnimath')&matched).sum())}")

out = {"P2a": {}, "P2b": {}, "P2c": {}, "P3": {}, "P4": {}}
print("\n[P2a] Type-B rate vs measured difficulty, within dataset")
for d in ["math", "omnimath"]:
    ix = np.where((DS == d) & matched)[0]; r_, yy = rating[ix], yb[ix]
    rho, pv = spearmanr(r_, yy); auc = roc_auc_score(yy, r_)
    z = (r_ - r_.mean()) / r_.std(); rng = np.random.default_rng(0)
    slope = LogisticRegression(C=1e6, max_iter=5000).fit(z[:, None], yy).coef_[0, 0]
    bs = []
    for _ in range(2000):
        b = rng.integers(0, len(ix), len(ix))
        if yy[b].min() != yy[b].max(): bs.append(LogisticRegression(C=1e6, max_iter=5000).fit(z[b][:, None], yy[b]).coef_[0, 0])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    if d == "math": bins = [(f"L{k}", r_ == k) for k in range(1, 6)]
    else:
        q = np.quantile(r_, [1/3, 2/3]); bins = [("low", r_ <= q[0]), ("mid", (r_ > q[0]) & (r_ <= q[1])), ("high", r_ > q[1])]
    rates = {nm: (float(yy[m].mean()), int(m.sum())) for nm, m in bins}
    out["P2a"][d] = {"spearman": rho, "p": pv, "auroc_rating_as_score": auc, "logit_slope": slope, "slope_ci": [lo, hi], "B_rate_by_bin": rates}
    print(f"  {d:<9} spearman {rho:+.3f} (p={pv:.1e})  AUROC(rating) {auc:.3f}  slope {slope:+.3f} [{lo:+.3f},{hi:+.3f}]")
    print("            B-rate: " + "  ".join(f"{k} {v[0]:.2f}(n={v[1]})" for k, v in rates.items()))

# ---- helpers ----
def sp(nn_, s):
    rng = np.random.RandomState(s); i = np.arange(nn_); rng.shuffle(i); c = int(.8 * nn_); return i[:c], i[c:]
def train_sdae(idx, seed, epochs=30):
    torch.manual_seed(seed); np.random.seed(seed)
    m = StepSDAE_PRM(); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.01); gen = torch.Generator().manual_seed(seed)
    dl = DataLoader(StepDS([recs[i] for i in idx]), batch_size=32, shuffle=True, collate_fn=collate, generator=torch.Generator().manual_seed(seed))
    for _ in range(epochs):
        m.train()
        for X, SL, pad, ch in dl:
            cm = make_corrupt(pad.cpu(), 0.25, gen); recon, prm, cl, _ = m(X, pad, cm)
            tot, *_ = losses(recon, X, prm, SL, cl, ch, pad, cm); opt.zero_grad(); tot.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return m.eval()
class AttnPool(nn.Module):
    def __init__(s, d=384): super().__init__(); s.att = nn.Linear(d, 1); s.head = nn.Linear(d, 1)
    def forward(s, X, pad):
        w = torch.softmax(s.att(X).squeeze(-1).masked_fill(pad, float("-inf")), 1).unsqueeze(-1)
        p = (X * w).sum(1); return s.head(p).squeeze(-1), p
def train_attn(idx, seed, epochs=30):
    torch.manual_seed(seed); m = AttnPool(); opt = torch.optim.Adam(m.parameters(), lr=1e-3); bce = nn.BCEWithLogitsLoss()
    dl = DataLoader(StepDS([recs[i] for i in idx]), batch_size=32, shuffle=True, collate_fn=collate, generator=torch.Generator().manual_seed(seed))
    for _ in range(epochs):
        for X, SL, pad, ch in dl:
            lg, _ = m(X, pad); loss = bce(lg, ch.float()); opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()
def pooled(m):
    P = []
    with torch.no_grad():
        for X, SL, pad, ch in DataLoader(StepDS(recs), batch_size=64, collate_fn=collate, shuffle=False):
            o = m(X, pad, None) if isinstance(m, StepSDAE_PRM) else m(X, pad)
            P.append(o[-1].numpy())
    return np.concatenate(P)
def resid(R, C, tr):
    return R - C @ np.linalg.lstsq(C[tr], R[tr], rcond=None)[0]
def probe(R, tr, te):
    sc = StandardScaler().fit(R[tr]); return LogisticRegression(max_iter=5000).fit(sc.transform(R[tr]), yb[tr]).predict_proba(sc.transform(R[te]))[:, 1]
def met(te, p):
    yy = yb[te]
    return (roc_auc_score(yy, p), average_precision_score(yy, p)) if 0 < yy.sum() < len(yy) else (np.nan, np.nan)

E = np.array([r["steps_emb"].mean(0) for r in recs])
recs_by = {}
for s in range(5):
    tr, te = sp(n, s); trs, tes = set(tr), set(te)
    S = StandardScaler().fit(np.c_[L, LA, NS][tr]).transform(np.c_[L, LA, NS])
    C_SD = np.c_[np.ones(n), S, Doh]
    Z = pooled(train_sdae(tr, s)); A = pooled(train_attn(tr, s))
    preds = {"difficulty-only null": probe(np.c_[S, Doh], tr, te), "pooled SBERT": probe(E, tr, te),
             "Step-SDAE raw": probe(Z, tr, te), "Step-SDAE controlled": probe(resid(Z, C_SD, tr), tr, te)}
    for k, p in preds.items():
        for d in DSETS:
            m_ = DS[te] == d; out["P3"].setdefault(k, {}).setdefault(d, []).append(met(te[m_], p[m_]))
    for nm, R in [("mean-pooled steps + LR", E), ("attention pooling (no SDAE)", A), ("Step-SDAE", Z)]:
        out["P4"].setdefault(nm, {"raw": [], "ctl": []})
        out["P4"][nm]["raw"].append(met(te, probe(R, tr, te))); out["P4"][nm]["ctl"].append(met(te, probe(resid(R, C_SD, tr), tr, te)))
    trm = np.array([i for i in tr if matched[i]]); tem = np.array([i for i in te if matched[i]])
    Dm = Doh[:, [1, 3]]
    for nm, F in [("surface", S), ("surface + dataset", np.c_[S, Dm]), ("measured difficulty", pct[:, None]), ("surface + measured difficulty", np.c_[S, pct])]:
        Fz = np.nan_to_num(F); out["P2b"].setdefault(nm, []).append(met(tem, probe(Fz, trm, tem)))
    C1 = np.c_[np.ones(n), S, Dm]; C2 = np.c_[np.ones(n), S, np.nan_to_num(pct)]
    for nm, R in [("raw (no control)", Z), ("control: surface + dataset", resid(Z, C1, trm)), ("control: surface + measured difficulty", resid(Z, C2, trm))]:
        out["P2c"].setdefault(nm, []).append(met(tem, probe(R, trm, tem)))
    print(f"  seed {s} done", flush=True)

def ms(v):
    a = np.array(v, float); return f"{np.nanmean(a[:,0]):.3f}±{np.nanstd(a[:,0]):.3f} / {np.nanmean(a[:,1]):.3f}±{np.nanstd(a[:,1]):.3f}"
print("\n[P2b] null variants on MATH+Omni-MATH rows (held-out AUROC / AUPRC, 5 seeds)")
for k, v in out["P2b"].items(): print(f"  {k:<32} {ms(v)}")
print("\n[P2c] Step-SDAE on MATH+Omni-MATH rows (AUROC / AUPRC)")
for k, v in out["P2c"].items(): print(f"  {k:<40} {ms(v)}")
print("\n[P3] within-dataset AUROC / AUPRC (held-out, 5 seeds)")
for k, dd in out["P3"].items():
    print(f"  {k}"); [print(f"     {d:<14} {ms(v)}") for d, v in dd.items()]
print("\n[P4] baselines, overall held-out (AUROC / AUPRC)")
for k, v in out["P4"].items(): print(f"  {k:<30} raw {ms(v['raw'])}   controlled {ms(v['ctl'])}")
json.dump(out, open(ROOT / "experiments/icml/p234_result.json", "w"), indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
