"""P9 (pre-registered, deps/ICML_PREREG.md D3): end-to-end architecture check.

Fine-tunes MiniLM end to end for four models and compares them on an untouched test split:
  F   Step-SDAE (prm_chain heads)           MP  mean-pool -> linear chain head
  AP  attention-pool -> linear chain head   APS AP + linear per-step head (step labels)
Selection = dev AUROC of each model's own chain output (dev = 10% of all, carved from the train 80%).

    python experiments/icml/p9_e2e_baselines.py --device cuda            # all models x seeds 0-4
    python experiments/icml/p9_e2e_baselines.py --aggregate              # table + verdict
Resumable: a (model, seed) whose JSON exists is skipped.
"""
from __future__ import annotations
import argparse, copy, json, random, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "main"), str(ROOT / "experiments")]
from sdae_prm import StepSDAE_PRM
from ridae import RiDAE
from train_sdae_e2e import encode_batch
from multiseed_ablation import build_confounds

OUT = ROOT / "experiments/icml/results_p9"
MODELS = ["F", "MP", "AP", "APS"]


class Pool(nn.Module):
    """MP / AP / APS heads on top of the (fine-tuned) step embeddings."""
    def __init__(self, kind, d=384):
        super().__init__(); self.kind = kind
        self.head = nn.Linear(d, 1)
        if kind in ("AP", "APS"): self.att = nn.Linear(d, 1)
        if kind == "APS": self.step = nn.Linear(d, 1)

    def forward(self, X, pad):
        if self.kind == "MP":
            m = (~pad).unsqueeze(-1).float(); p = (X * m).sum(1) / m.sum(1).clamp(min=1)
        else:
            w = torch.softmax(self.att(X).squeeze(-1).masked_fill(pad, float("-inf")), 1).unsqueeze(-1)
            p = (X * w).sum(1)
        step = self.step(X).squeeze(-1) if self.kind == "APS" else None
        return self.head(p).squeeze(-1), p, step


def split(n, s):
    rng = np.random.RandomState(s); idx = np.arange(n); rng.shuffle(idx); cut = int(0.8 * n)
    tri, tei = idx[:cut], idx[cut:]
    r2 = np.random.RandomState(s + 1000); dev = r2.choice(tri, int(round(0.125 * len(tri))), replace=False)
    fit = np.array([i for i in tri if i not in set(dev)])
    return tri, fit, dev, tei


def forward(kind, enc, head, recs, dev, rng=None):
    X, target, pad, SL, ch = encode_batch(enc, recs, dev, rng=rng)
    if kind == "F":
        recon, prm, cl, pooled = head(X, pad, None)
        valid = ~pad; pm = (SL >= 0) & valid
        l_den = (1.0 - F.cosine_similarity(recon, target, dim=-1))[valid].mean()
        l_prm = F.binary_cross_entropy_with_logits(prm[pm], SL[pm].float()) if pm.any() else torch.zeros((), device=dev)
        loss = l_den + l_prm + F.binary_cross_entropy_with_logits(cl, ch.float())
    else:
        cl, pooled, step = head(X, pad)
        loss = F.binary_cross_entropy_with_logits(cl, ch.float())
        if step is not None:
            pm = (SL >= 0) & (~pad)
            if pm.any(): loss = loss + F.binary_cross_entropy_with_logits(step[pm], SL[pm].float())
    return loss, cl, pooled, ch


@torch.no_grad()
def infer(kind, enc, head, recs, dev, bs=64):
    enc.eval(); head.eval(); P, Z = [], []
    for i in range(0, len(recs), bs):
        _, cl, pooled, _ = forward(kind, enc, head, recs[i:i + bs], dev)
        P.append(torch.sigmoid(cl).float().cpu().numpy()); Z.append(pooled.float().cpu().numpy())
    return np.concatenate(P), np.concatenate(Z)


def run(kind, seed, recs, C, y, args):
    from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
    from sklearn.linear_model import LogisticRegression
    torch.manual_seed(seed); np.random.seed(seed); rng = random.Random(seed)
    dev = torch.device(args.device); n = len(recs); yb = (y == "B").astype(int)
    tri, fit, dvi, tei = split(n, seed)
    enc = RiDAE(device=args.device)
    head = (StepSDAE_PRM() if kind == "F" else Pool(kind)).to(dev)
    opt = torch.optim.AdamW([{"params": enc.st.parameters(), "lr": 2e-5},
                             {"params": head.parameters(), "lr": 3e-4}], weight_decay=0.01)
    best, best_state, no_imp, hist, t0 = -1.0, None, 0, [], time.time()
    for ep in range(args.epochs):
        enc.train(); head.train(); order = list(fit); rng.shuffle(order)
        for i in range(0, len(order), 32):
            loss, *_ = forward(kind, enc, head, [recs[j] for j in order[i:i + 32]], dev, rng=rng)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.st.parameters()) + list(head.parameters()), 1.0); opt.step()
        pdv, _ = infer(kind, enc, head, [recs[i] for i in dvi], dev)
        pte, _ = infer(kind, enc, head, [recs[i] for i in tei], dev)
        a_dev, a_te = roc_auc_score(yb[dvi], pdv), roc_auc_score(yb[tei], pte)   # test AUROC: diagnostic only
        hist.append({"epoch": ep, "dev_auc": a_dev, "test_auc_diag": a_te})
        print(f"  [{kind} s{seed}] ep{ep} dev AUROC {a_dev:.3f}  ({(time.time()-t0)/60:.1f}m)", flush=True)
        if a_dev > best + 1e-4:
            best, no_imp = a_dev, 0
            best_state = (copy.deepcopy(enc.st.state_dict()), copy.deepcopy(head.state_dict()))
        else:
            no_imp += 1
            if no_imp >= 4: break
    enc.st.load_state_dict(best_state[0]); head.load_state_dict(best_state[1])
    P, Z = infer(kind, enc, head, recs, dev)

    def probe(R):
        clf = LogisticRegression(max_iter=2000).fit(R[tri], y[tri]); pb = clf.predict_proba(R[tei])[:, list(clf.classes_).index("B")]
        return {"auroc": roc_auc_score(yb[tei], pb), "auprc": average_precision_score(yb[tei], pb),
                "f1_B": f1_score(y[tei], clf.predict(R[tei]), pos_label="B")}
    beta = np.linalg.lstsq(C[tri], Z[tri], rcond=None)[0]
    sel_dev = max(hist, key=lambda h: h["dev_auc"]); sel_te = max(hist, key=lambda h: h["test_auc_diag"])
    res = {"model": kind, "seed": seed, "epochs_run": len(hist), "minutes": (time.time() - t0) / 60,
           "head_auroc": roc_auc_score(yb[tei], P[tei]), "head_auprc": average_precision_score(yb[tei], P[tei]),
           "raw": probe(Z), "controlled": probe(Z - C @ beta),
           "selection_leak_diag": {"test_auc_at_dev_choice": sel_dev["test_auc_diag"],
                                   "test_auc_if_chosen_on_test": sel_te["test_auc_diag"]},
           "history": hist}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{kind}_seed{seed}.json").write_text(json.dumps(res, indent=2))
    print(f"[{kind} s{seed}] controlled AUROC {res['controlled']['auroc']:.3f}  raw {res['raw']['auroc']:.3f}  "
          f"head {res['head_auroc']:.3f}  ({res['minutes']:.1f} min)", flush=True)


def aggregate():
    from scipy import stats
    R = {m: {int(p.stem.split("seed")[1]): json.loads(p.read_text()) for p in OUT.glob(f"{m}_seed*.json")} for m in MODELS}
    print("\nP9 — end-to-end, test split never used for selection (mean ± sd over seeds)")
    print(f"{'model':<5}{'n':>3}  {'ctl AUROC':>14}{'ctl AUPRC':>14}{'ctl f1_B':>13}{'raw AUROC':>14}{'head AUROC':>14}")
    for m in MODELS:
        v = list(R[m].values())
        if not v: continue
        f = lambda g: f"{np.mean([g(x) for x in v]):.3f}±{np.std([g(x) for x in v]):.3f}"
        print(f"{m:<5}{len(v):>3}  {f(lambda x: x['controlled']['auroc']):>14}{f(lambda x: x['controlled']['auprc']):>14}"
              f"{f(lambda x: x['controlled']['f1_B']):>13}{f(lambda x: x['raw']['auroc']):>14}{f(lambda x: x['head_auroc']):>14}")
    for other in ["MP", "AP", "APS"]:
        seeds = sorted(set(R["F"]) & set(R[other]))
        if len(seeds) < 2: continue
        d = np.array([R["F"][s]["controlled"]["auroc"] - R[other][s]["controlled"]["auroc"] for s in seeds])
        lo, hi = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
        tag = "  <- PRIMARY" if other == "MP" else ""
        print(f"F − {other}: controlled AUROC diff {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  (n={len(d)}){tag}")
        if other == "MP":
            ok = d.mean() >= 0.02 and lo > 0
            print("  PRE-REGISTERED VERDICT: " + ("per-step architecture claim SURVIVES" if ok else
                  "claim DROPPED — Step-SDAE is a demonstration vehicle, not a necessary architecture"))
    lk = [x["selection_leak_diag"] for x in R["F"].values()]
    if lk:
        print(f"Selection-leak diagnostic (F): test AUROC at dev choice {np.mean([x['test_auc_at_dev_choice'] for x in lk]):.3f}"
              f" vs if chosen on test {np.mean([x['test_auc_if_chosen_on_test'] for x in lk]):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS)); ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--device", default="cuda")
    ap.add_argument("--cache", default=str(ROOT / "data/step_cache.pt"))
    ap.add_argument("--data_dir", default=str(ROOT / "data/processed_pb"))
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="smoke test only: first N records, separate output dir")
    a = ap.parse_args()
    if a.limit: OUT = ROOT / "experiments/icml/results_p9_smoke"
    if a.aggregate: aggregate(); sys.exit()
    recs = torch.load(a.cache, weights_only=False)
    if a.limit: recs = recs[:a.limit]
    C = build_confounds(recs, a.data_dir); y = np.array([r["chain"] for r in recs])
    for s in [int(x) for x in a.seeds.split(",")]:
        for m in a.models.split(","):
            if (OUT / f"{m}_seed{s}.json").exists(): print(f"skip {m} s{s} (done)"); continue
            run(m, s, recs, C, y, a)
    aggregate()
