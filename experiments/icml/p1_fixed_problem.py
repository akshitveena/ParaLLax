"""P1 (pre-registered, deps/ICML_PREREG.md): fixed-problem pilot.
Pairs = all A x B solutions of the same problem. Every solution of a pair problem is excluded from
training. Detector = frozen Step-SDAE, 5 seeds, mean P(B). Metric = pairwise accuracy with a
cluster bootstrap over problems. Comparators: difficulty-only null, length-only, pooled SBERT."""
import sys, json, collections, numpy as np, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "main"), str(ROOT / "experiments")]
from sdae_prm import StepSDAE_PRM, losses
from train_sdae import StepDS, collate, make_corrupt
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder

recs = torch.load(ROOT / "data/step_cache.pt", weights_only=False)
meta = {json.loads(l)["record_id"]: json.loads(l) for l in open(ROOT / "data/processed_pb/candidates.jsonl") if l.strip()}
n = len(recs)
y = np.array([r["chain"] for r in recs]); yb = (y == "B").astype(int)
txt = [meta[r["id"]].get("response_text") or "" for r in recs]
prob = [meta[r["id"]]["problem"].strip() for r in recs]
L = np.array([np.log1p(len(t.split())) for t in txt])
LA = np.array([(t.count("\\") + t.count("$")) / max(len(t.split()), 1) for t in txt])
NS = np.array([len(r["steps_text"]) for r in recs], float)
DS = np.array([r["split"] for r in recs])

byp = collections.defaultdict(list)
for i, p in enumerate(prob): byp[p].append(i)
pair_probs = [p for p, ix in byp.items() if {"A", "B"} <= set(y[ix])]
test = sorted(i for p in pair_probs for i in byp[p]); tset = set(test)
train = [i for i in range(n) if i not in tset]
pairs = [(p, a, b) for p in pair_probs for a in byp[p] if y[a] == "A" for b in byp[p] if y[b] == "B"]
print(f"[P1] pair problems {len(pair_probs)} | pairs {len(pairs)} | test solutions {len(test)} | train {len(train)}")
print(f"     datasets of pair problems: {dict(collections.Counter(DS[byp[p][0]] for p in pair_probs))}")

def train_frozen(idx, seed, epochs=30):
    torch.manual_seed(seed); np.random.seed(seed)
    m = StepSDAE_PRM(); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.01)
    gen = torch.Generator().manual_seed(seed)
    dl = DataLoader(StepDS([recs[i] for i in idx]), batch_size=32, shuffle=True, collate_fn=collate,
                    generator=torch.Generator().manual_seed(seed))
    for _ in range(epochs):
        m.train()
        for X, SL, pad, ch in dl:
            cm = make_corrupt(pad.cpu(), 0.25, gen)
            recon, prm, cl, _ = m(X, pad, cm); tot, *_ = losses(recon, X, prm, SL, cl, ch, pad, cm)
            opt.zero_grad(); tot.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return m.eval()

def p_b(m, idx):
    out = []
    with torch.no_grad():
        for X, SL, pad, ch in DataLoader(StepDS([recs[i] for i in idx]), batch_size=64, collate_fn=collate, shuffle=False):
            _, _, cl, _ = m(X, pad, None); out.append(torch.sigmoid(cl).numpy())
    return np.concatenate(out)

scores = {}
det = np.zeros(n)
for s in range(5):
    m = train_frozen(train, s); det[test] += p_b(m, test) / 5
    print(f"  seed {s} trained", flush=True)
scores["Step-SDAE (5-seed mean)"] = det

surf = np.c_[L, LA, NS]; sc = StandardScaler().fit(surf[train])
oh = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(DS[train].reshape(-1, 1))
Z = np.c_[sc.transform(surf), oh.transform(DS.reshape(-1, 1))]
nl = LogisticRegression(max_iter=5000).fit(Z[train], yb[train]); scores["difficulty-only null"] = nl.predict_proba(Z)[:, 1]
scores["length-only"] = L.copy()
E = np.array([r["steps_emb"].mean(0) for r in recs]); se = StandardScaler().fit(E[train])
sb = LogisticRegression(max_iter=5000, C=1.0).fit(se.transform(E[train]), yb[train]); scores["pooled SBERT"] = sb.predict_proba(se.transform(E))[:, 1]

def pairwise(s):
    w = {p: [] for p in pair_probs}
    for p, a, b in pairs: w[p].append(1.0 if s[b] > s[a] else 0.5 if s[b] == s[a] else 0.0)
    flat = np.concatenate([w[p] for p in pair_probs]); rng = np.random.default_rng(0)
    boot = []
    for _ in range(10000):
        pick = rng.integers(0, len(pair_probs), len(pair_probs))
        boot.append(np.concatenate([w[pair_probs[k]] for k in pick]).mean())
    return flat.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)

res = {k: pairwise(v) for k, v in scores.items()}
print("\n[P1] pairwise accuracy P(score_B > score_A), same problem, cluster-bootstrap 95% CI")
for k, (m_, lo, hi) in res.items(): print(f"  {k:<26} {m_:.3f}  [{lo:.3f}, {hi:.3f}]")
d = res["Step-SDAE (5-seed mean)"]; others = [v[0] for k, v in res.items() if k != "Step-SDAE (5-seed mean)"]
if d[1] > 0.5 and d[0] > max(others): verdict = "SUPPORTS"
elif d[0] <= res["difficulty-only null"][0] or d[0] <= res["length-only"][0]: verdict = "WARNING"
elif d[0] > max(others): verdict = "INCONCLUSIVE (beats comparators, CI includes 0.5)"
else: verdict = "INCONCLUSIVE (does not beat every comparator)"
print(f"\n[P1] pre-registered verdict: {verdict}")
json.dump({"n_problems": len(pair_probs), "n_pairs": len(pairs), "results": {k: list(v) for k, v in res.items()}, "verdict": verdict},
          open(ROOT / "experiments/icml/p1_result.json", "w"), indent=2)
