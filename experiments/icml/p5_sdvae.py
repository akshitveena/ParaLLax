"""P5' (pre-registered, deps/ICML_PREREG.md D4): Step-SDVAE, a detector confound-free by construction.

Per-step Gaussian latents z_v (validity, 16-d) and z_c (content, 48-d); decoder conditioned on the
confound vector c; PRM + chain heads on z_v only; gradient-reversal adversary predicts c from pooled z_v.
Success = raw-controlled AUROC gap <= 0.03 AND controlled AUROC >= Step-SDAE reference - 0.01.

    python experiments/icml/p5_sdvae.py            # main 5 seeds + pairs + mech-interp
    python experiments/icml/p5_sdvae.py --smoke    # 2 epochs, 1 seed, no pairs (code check only)
"""
import sys, json, re, argparse, collections, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "main"), str(ROOT / "experiments")]
from sdae_prm import StepSDAE_PRM, PositionalEncoding, losses
from train_sdae import StepDS, collate, make_corrupt
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from scipy.stats import spearmanr, rankdata
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, r2_score

ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); A = ap.parse_args()
EPOCHS = 2 if A.smoke else 30

recs = torch.load(ROOT / "data/step_cache.pt", weights_only=False)
meta = {json.loads(l)["record_id"]: json.loads(l) for l in open(ROOT / "data/processed_pb/candidates.jsonl") if l.strip()}
n = len(recs); y = np.array([r["chain"] for r in recs]); yb = (y == "B").astype(int)
txt = [meta[r["id"]].get("response_text") or "" for r in recs]
L = np.array([np.log1p(len(t.split())) for t in txt]); LA = np.array([(t.count("\\") + t.count("$")) / max(len(t.split()), 1) for t in txt])
NS = np.array([len(r["steps_text"]) for r in recs], float); DS = np.array([r["split"] for r in recs])
DSETS = ["gsm8k", "math", "olympiadbench", "omnimath"]; Doh = np.stack([(DS == d).astype(float) for d in DSETS], 1)
SURF = np.c_[L, LA, NS]; SURF_NAMES = ["log_length", "latex_density", "n_steps"]

norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()
lv = {}
for cfg in ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]:
    for r in load_dataset("EleutherAI/hendrycks_math", cfg, split="test"): lv[norm(r["problem"])] = int(r["level"].split()[-1])
od = {norm(r["problem"]): float(r["difficulty"]) for r in load_dataset("KbsdJames/Omni-MATH", split="test")}
rating = np.full(n, np.nan)
for i, r in enumerate(recs):
    k = norm(meta[r["id"]]["problem"])
    rating[i] = lv.get(k, np.nan) if DS[i] == "math" else od.get(k, np.nan) if DS[i] == "omnimath" else np.nan
pct = np.full(n, np.nan)
for d in ["math", "omnimath"]:
    ix = np.where((DS == d) & ~np.isnan(rating))[0]; pct[ix] = (rankdata(rating[ix]) - 0.5) / len(ix)

def make_c(tr):
    S = StandardScaler().fit(SURF[tr]).transform(SURF)
    return np.c_[S, np.nan_to_num(pct), np.isnan(pct).astype(float), Doh].astype(np.float32)   # 9 dims

class DS_(Dataset):
    def __init__(s, idx): s.idx = list(idx)
    def __len__(s): return len(s.idx)
    def __getitem__(s, k):
        i = s.idx[k]; e, l, c = StepDS([recs[i]])[0]; return e, l, c, i
def coll(b):
    X, SL, pad, ch = collate([(e, l, c) for e, l, c, _ in b]); return X, SL, pad, ch, torch.tensor([i for *_, i in b])

class GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam): ctx.lam = lam; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.lam * g, None

class StepSDVAE(nn.Module):
    def __init__(s, in_dim=384, d=256, zv=16, zc=48, cdim=9):
        super().__init__()
        s.proj = nn.Linear(in_dim, d); s.pos = PositionalEncoding(d); s.mask_token = nn.Parameter(torch.randn(d) * 0.02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 512, 0.1, batch_first=True), 2)
        s.mu_v, s.lv_v, s.mu_c, s.lv_c = nn.Linear(d, zv), nn.Linear(d, zv), nn.Linear(d, zc), nn.Linear(d, zc)
        s.dec = nn.Sequential(nn.Linear(zv + zc + cdim, 256), nn.GELU(), nn.Linear(256, in_dim))
        s.prm, s.att, s.chain = nn.Linear(zv, 1), nn.Linear(zv, 1), nn.Linear(zv, 1)
        s.adv = nn.Sequential(nn.Linear(zv, 64), nn.GELU(), nn.Linear(64, cdim))
    def forward(s, X, pad, c, corrupt=None, sample=True, shift=None):
        x = s.proj(X)
        if corrupt is not None: x = torch.where(corrupt.unsqueeze(-1), s.mask_token.view(1, 1, -1), x)
        h = s.enc(s.pos(x), src_key_padding_mask=pad)
        mv, lvv, mc, lvc = s.mu_v(h), s.lv_v(h).clamp(-8, 8), s.mu_c(h), s.lv_c(h).clamp(-8, 8)
        if shift is not None: mv = mv.clone(); mv[..., shift[0]] += shift[1]
        zv = mv + torch.randn_like(mv) * torch.exp(.5 * lvv) if sample else mv
        zc = mc + torch.randn_like(mc) * torch.exp(.5 * lvc) if sample else mc
        recon = s.dec(torch.cat([zv, zc, c.unsqueeze(1).expand(-1, X.size(1), -1)], -1))
        w = torch.softmax(s.att(zv).squeeze(-1).masked_fill(pad, float("-inf")), 1).unsqueeze(-1)
        pooled = (zv * w).sum(1)
        valid = (~pad).float()
        kl = lambda m, lvar: ((0.5 * (m ** 2 + lvar.exp() - 1 - lvar)).sum(-1) * valid).sum() / valid.sum()
        return recon, s.prm(zv).squeeze(-1), s.chain(pooled).squeeze(-1), pooled, s.adv(GradRev.apply(pooled, 1.0)), kl(mv, lvv), kl(mc, lvc)

def train_sdvae(idx, seed, C):
    torch.manual_seed(seed); np.random.seed(seed); gen = torch.Generator().manual_seed(seed)
    m = StepSDVAE(); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.01); Ct = torch.from_numpy(C)
    dl = DataLoader(DS_(idx), batch_size=32, shuffle=True, collate_fn=coll, generator=torch.Generator().manual_seed(seed))
    for ep in range(EPOCHS):
        beta = min(1.0, (ep + 1) / 5); m.train()
        for X, SL, pad, ch, ii in dl:
            cm = make_corrupt(pad, 0.25, gen); c = Ct[ii]
            recon, prm, cl, pooled, advp, klv, klc = m(X, pad, c, cm)
            valid = ~pad; pm = (SL >= 0) & valid
            loss = (1 - F.cosine_similarity(recon, X, dim=-1))[valid].mean() + beta * (klv + klc) \
                + (F.binary_cross_entropy_with_logits(prm[pm], SL[pm].float()) if pm.any() else 0) \
                + F.binary_cross_entropy_with_logits(cl, ch.float()) + F.mse_loss(advp, c)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return m.eval()

@torch.no_grad()
def infer_v(m, C, idx=None, shift=None):
    idx = range(n) if idx is None else idx; P, Z, KV, KC = [], [], [], []
    for X, SL, pad, ch, ii in DataLoader(DS_(idx), batch_size=64, collate_fn=coll, shuffle=False):
        _, _, cl, pooled, _, klv, klc = m(X, pad, torch.from_numpy(C)[ii], sample=False, shift=shift)
        P.append(torch.sigmoid(cl).numpy()); Z.append(pooled.numpy()); KV.append(float(klv)); KC.append(float(klc))
    return np.concatenate(P), np.concatenate(Z), float(np.mean(KV)), float(np.mean(KC))

def train_sdae(idx, seed):
    torch.manual_seed(seed); np.random.seed(seed); gen = torch.Generator().manual_seed(seed)
    m = StepSDAE_PRM(); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.01)
    dl = DataLoader(StepDS([recs[i] for i in idx]), batch_size=32, shuffle=True, collate_fn=collate, generator=torch.Generator().manual_seed(seed))
    for _ in range(EPOCHS):
        m.train()
        for X, SL, pad, ch in dl:
            cm = make_corrupt(pad, 0.25, gen); recon, prm, cl, _ = m(X, pad, cm)
            tot, *_ = losses(recon, X, prm, SL, cl, ch, pad, cm); opt.zero_grad(); tot.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval(); Z = []
    with torch.no_grad():
        for X, SL, pad, ch in DataLoader(StepDS(recs), batch_size=64, collate_fn=collate, shuffle=False): Z.append(m(X, pad, None)[3].numpy())
    return np.concatenate(Z)

def sp(s):
    rng = np.random.RandomState(s); i = np.arange(n); rng.shuffle(i); c = int(.8 * n); return i[:c], i[c:]
def probe(R, tr, te):
    sc = StandardScaler().fit(R[tr]); p = LogisticRegression(max_iter=5000).fit(sc.transform(R[tr]), yb[tr]).predict_proba(sc.transform(R[te]))[:, 1]
    return roc_auc_score(yb[te], p), average_precision_score(yb[te], p)
def resid(R, tr):
    S = StandardScaler().fit(SURF[tr]).transform(SURF); C = np.c_[np.ones(n), S, Doh]
    return R - C @ np.linalg.lstsq(C[tr], R[tr], rcond=None)[0]
def decod(R, tr, te):
    out = {nm: r2_score(SURF[te, j], Ridge(1.0).fit(R[tr], SURF[tr, j]).predict(R[te])) for j, nm in enumerate(SURF_NAMES)}
    sc = StandardScaler().fit(R[tr]); out["dataset_acc"] = float((LogisticRegression(max_iter=5000).fit(sc.transform(R[tr]), DS[tr]).predict(sc.transform(R[te])) == DS[te]).mean())
    return out

res = {"seeds": []}
for s in ([0] if A.smoke else range(5)):
    tr, te = sp(s); C = make_c(tr)
    m = train_sdvae(tr, s, C); P, Zv, klv, klc = infer_v(m, C)
    Zr = train_sdae(tr, s)
    r = {"seed": s, "kl_v": klv, "kl_c": klc, "head_auroc": roc_auc_score(yb[te], P[te])}
    for nm, R in [("sdvae", Zv), ("sdae_ref", Zr)]:
        ra, rp = probe(R, tr, te); ca, cp = probe(resid(R, tr), tr, te)
        r[nm] = {"raw_auroc": ra, "raw_auprc": rp, "ctl_auroc": ca, "ctl_auprc": cp, "gap": ra - ca, "decod": decod(R, tr, te)}
    res["seeds"].append(r)
    print(f"  seed {s}: SDVAE raw {r['sdvae']['raw_auroc']:.3f} ctl {r['sdvae']['ctl_auroc']:.3f} gap {r['sdvae']['gap']:+.3f} | "
          f"SDAE raw {r['sdae_ref']['raw_auroc']:.3f} ctl {r['sdae_ref']['ctl_auroc']:.3f} gap {r['sdae_ref']['gap']:+.3f} | KL_v {klv:.3f}", flush=True)
    if s == 0:                                                            # mech-interp, descriptive
        sd = Zv[tr].std(0); base = roc_auc_score(yb[te], P[te]); mi = []
        for j in range(Zv.shape[1]):
            rho = {nm: spearmanr(Zv[te, j], SURF[te, k])[0] for k, nm in enumerate(SURF_NAMES)}
            rho["B_label"] = spearmanr(Zv[te, j], yb[te])[0]
            Za = Zv.copy(); Za[:, j] = Zv[tr, j].mean()
            with torch.no_grad(): pa = torch.sigmoid(m.chain(torch.from_numpy(Za[te]).float()).squeeze(-1)).numpy()
            pu, _, _, _ = infer_v(m, C, te, shift=(j, 2 * float(sd[j]))); pd_, _, _, _ = infer_v(m, C, te, shift=(j, -2 * float(sd[j])))
            mi.append({"dim": j, "rho": rho, "ablate_d_auroc": roc_auc_score(yb[te], pa) - base,
                       "traverse_dPB_plus2sd": float(pu.mean() - P[te].mean()), "traverse_dPB_minus2sd": float(pd_.mean() - P[te].mean()),
                       "surface_carrying": bool(max(abs(v) for k, v in rho.items() if k != "B_label") > 0.2)})
        keep = [d["dim"] for d in mi if not d["surface_carrying"]]
        res["mechinterp"] = {"dims": mi, "non_surface_dims": keep,
                             "ctl_auroc_non_surface_dims": probe(resid(Zv[:, keep], tr), tr, te)[0] if keep else None}

if not A.smoke:
    pair_probs = collections.defaultdict(list)
    for i, r in enumerate(recs): pair_probs[meta[r["id"]]["problem"].strip()].append(i)
    pp = [p for p, ix in pair_probs.items() if {"A", "B"} <= set(y[ix])]
    test = sorted(i for p in pp for i in pair_probs[p]); tr1 = [i for i in range(n) if i not in set(test)]
    pairs = [(p, a, b) for p in pp for a in pair_probs[p] if y[a] == "A" for b in pair_probs[p] if y[b] == "B"]
    det = np.zeros(n); C1 = make_c(tr1)
    for s in range(5): det[test] += infer_v(train_sdvae(tr1, s, C1), C1, test)[0] / 5
    w = {p: [1.0 if det[b] > det[a] else 0.5 if det[b] == det[a] else 0.0 for q, a, b in pairs if q == p] for p in pp}
    rng = np.random.default_rng(0); flat = np.concatenate([w[p] for p in pp])
    bt = [np.concatenate([w[pp[k]] for k in rng.integers(0, len(pp), len(pp))]).mean() for _ in range(10000)]
    res["P1_fixed_problem"] = [flat.mean(), *np.percentile(bt, [2.5, 97.5])]
    groups = np.array([hash(meta[r["id"]]["problem"].strip()) for r in recs]); oof = np.zeros(n)
    for trf, tef in GroupKFold(5).split(np.zeros(n), yb, groups):
        Cf = make_c(trf); oof[tef] = infer_v(train_sdvae(list(trf), 0, Cf), Cf, list(tef))[0]
    Ai = [i for i in range(n) if y[i] == "A"]; used = set(); cem = []
    for b in [i for i in range(n) if y[i] == "B"]:
        c_ = [a for a in Ai if a not in used and DS[a] == DS[b] and NS[a] == NS[b] and abs(L[a] - L[b]) <= 0.1]
        if c_: a = min(c_, key=lambda a: abs(L[a] - L[b])); used.add(a); cem.append((a, b))
    ww = np.array([1.0 if oof[b] > oof[a] else 0.5 if oof[b] == oof[a] else 0.0 for a, b in cem])
    bt = [rng.choice(ww, len(ww), replace=True).mean() for _ in range(10000)]
    res["P1b_cem"] = [ww.mean(), *np.percentile(bt, [2.5, 97.5])]

S_ = res["seeds"]; mean = lambda f: float(np.mean([f(x) for x in S_])); sdv = lambda f: float(np.std([f(x) for x in S_]))
print("\n[P5'] Step-SDVAE vs Step-SDAE reference (same splits; mean ± sd over seeds)")
for nm in ["sdvae", "sdae_ref"]:
    print(f"  {nm:<9} raw {mean(lambda x: x[nm]['raw_auroc']):.3f}±{sdv(lambda x: x[nm]['raw_auroc']):.3f}  "
          f"ctl {mean(lambda x: x[nm]['ctl_auroc']):.3f}±{sdv(lambda x: x[nm]['ctl_auroc']):.3f}  gap {mean(lambda x: x[nm]['gap']):+.3f}  "
          f"ctl AUPRC {mean(lambda x: x[nm]['ctl_auprc']):.3f}  | decodability R² len {mean(lambda x: x[nm]['decod']['log_length']):.2f} "
          f"latex {mean(lambda x: x[nm]['decod']['latex_density']):.2f} steps {mean(lambda x: x[nm]['decod']['n_steps']):.2f} dataset-acc {mean(lambda x: x[nm]['decod']['dataset_acc']):.2f}")
print(f"  SDVAE chain-head AUROC {mean(lambda x: x['head_auroc']):.3f} | KL_v {mean(lambda x: x['kl_v']):.3f} KL_c {mean(lambda x: x['kl_c']):.3f} nats/step")
collapse = mean(lambda x: x["kl_v"]) < 0.1
c1 = mean(lambda x: x["sdvae"]["gap"]) <= 0.03; c2 = mean(lambda x: x["sdvae"]["ctl_auroc"]) >= mean(lambda x: x["sdae_ref"]["ctl_auroc"]) - 0.01
verdict = "FAILED (posterior collapse)" if collapse else ("SUCCESS" if c1 and c2 else f"NOT MET (gap<=0.03: {c1}; ctl kept: {c2})")
print(f"  PRE-REGISTERED VERDICT: {verdict}")
if "mechinterp" in res:
    mi = res["mechinterp"]; print(f"  mech-interp: {len(mi['non_surface_dims'])}/16 dims non-surface-carrying; ctl AUROC on them only: {mi['ctl_auroc_non_surface_dims']}")
    for d in sorted(mi["dims"], key=lambda d: -abs(d["ablate_d_auroc"]))[:5]:
        print(f"    dim {d['dim']:>2}: ablate ΔAUROC {d['ablate_d_auroc']:+.3f}  ρ(B) {d['rho']['B_label']:+.2f}  ρ(len) {d['rho']['log_length']:+.2f}  "
              f"ρ(steps) {d['rho']['n_steps']:+.2f}  traverse ΔP(B) {d['traverse_dPB_plus2sd']:+.3f}/{d['traverse_dPB_minus2sd']:+.3f}  {'SURFACE' if d['surface_carrying'] else ''}")
for k in ["P1_fixed_problem", "P1b_cem"]:
    if k in res: print(f"  {k}: {res[k][0]:.3f} [{res[k][1]:.3f}, {res[k][2]:.3f}]")
res["verdict"] = verdict
if not A.smoke: json.dump(res, open(ROOT / "experiments/icml/p5_sdvae_result.json", "w"), indent=2, default=float)
