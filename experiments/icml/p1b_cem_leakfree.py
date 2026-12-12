"""P1b (prereg D1): leakage-free rerun of the CEM matched pairs (Phase MP)."""
import sys, json, numpy as np, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "main"), str(ROOT / "experiments"), str(ROOT / "experiments/icml")]
import importlib.util
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
spec = importlib.util.spec_from_file_location("p1", ROOT / "experiments/icml/p1_fixed_problem.py")
# reuse helpers without re-running P1: copy the minimal pieces instead
from sdae_prm import StepSDAE_PRM, losses
from train_sdae import StepDS, collate, make_corrupt
from torch.utils.data import DataLoader
recs = torch.load(ROOT / "data/step_cache.pt", weights_only=False)
meta = {json.loads(l)["record_id"]: json.loads(l) for l in open(ROOT / "data/processed_pb/candidates.jsonl") if l.strip()}
n = len(recs); y = np.array([r["chain"] for r in recs]); yb = (y == "B").astype(int)
txt = [meta[r["id"]].get("response_text") or "" for r in recs]
groups = np.array([hash(meta[r["id"]]["problem"].strip()) for r in recs])
L = np.array([np.log1p(len(t.split())) for t in txt]); LA = np.array([(t.count("\\") + t.count("$")) / max(len(t.split()), 1) for t in txt])
NS = np.array([len(r["steps_text"]) for r in recs], float); DS = np.array([r["split"] for r in recs])

def train_frozen(idx, seed=0, epochs=30):
    torch.manual_seed(seed); np.random.seed(seed)
    m = StepSDAE_PRM(); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.01)
    gen = torch.Generator().manual_seed(seed)
    dl = DataLoader(StepDS([recs[i] for i in idx]), batch_size=32, shuffle=True, collate_fn=collate, generator=torch.Generator().manual_seed(seed))
    for _ in range(epochs):
        m.train()
        for X, SL, pad, ch in dl:
            cm = make_corrupt(pad.cpu(), 0.25, gen); recon, prm, cl, _ = m(X, pad, cm)
            tot, *_ = losses(recon, X, prm, SL, cl, ch, pad, cm); opt.zero_grad(); tot.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return m.eval()
def p_b(m, idx):
    out = []
    with torch.no_grad():
        for X, SL, pad, ch in DataLoader(StepDS([recs[i] for i in idx]), batch_size=64, collate_fn=collate, shuffle=False):
            _, _, cl, _ = m(X, pad, None); out.append(torch.sigmoid(cl).numpy())
    return np.concatenate(out)

det = np.zeros(n); nul = np.zeros(n)
for k, (tr, te) in enumerate(GroupKFold(5).split(np.zeros(n), yb, groups)):
    det[te] = p_b(train_frozen(list(tr)), list(te))
    surf = np.c_[L, LA, NS]; sc = StandardScaler().fit(surf[tr]); oh = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(DS[tr].reshape(-1, 1))
    Z = np.c_[sc.transform(surf), oh.transform(DS.reshape(-1, 1))]
    nul[te] = LogisticRegression(max_iter=5000).fit(Z[tr], yb[tr]).predict_proba(Z[te])[:, 1]
    print(f"  fold {k} done", flush=True)

A = [i for i in range(n) if y[i] == "A"]; B = [i for i in range(n) if y[i] == "B"]; used = set(); pairs = []
for b in B:
    c = [a for a in A if a not in used and DS[a] == DS[b] and NS[a] == NS[b] and abs(L[a] - L[b]) <= 0.1]
    if c: a = min(c, key=lambda a: abs(L[a] - L[b])); used.add(a); pairs.append((a, b))
def acc(s):
    w = np.array([1.0 if s[b] > s[a] else 0.5 if s[b] == s[a] else 0.0 for a, b in pairs]); rng = np.random.default_rng(0)
    bt = [rng.choice(w, len(w), replace=True).mean() for _ in range(10000)]
    return w.mean(), np.percentile(bt, 2.5), np.percentile(bt, 97.5)
r = {"Step-SDAE (out-of-fold)": acc(det), "difficulty-only null (out-of-fold)": acc(nul)}
print(f"\n[P1b] CEM pairs: {len(pairs)} (same dataset, exact n_steps, |dlogL|<=0.1)")
for k, (m_, lo, hi) in r.items(): print(f"  {k:<36} {m_:.3f}  [{lo:.3f}, {hi:.3f}]")
print("  (Phase MP, leaky detector, for reference: 0.871 vs 0.555)")
json.dump({"n_pairs": len(pairs), "results": {k: list(v) for k, v in r.items()}}, open(ROOT / "experiments/icml/p1b_result.json", "w"), indent=2)
