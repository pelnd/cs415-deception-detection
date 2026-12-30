"""Statistics and examples for the final report. CPU only, trains nothing, reads the saved predictions."""
import glob, os, textwrap, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score, average_precision_score
IN, OUT = os.environ.get("CS_IN", "/kaggle/input"), os.environ.get("CS_OUT", "/kaggle/working")
def one(p):
    h = glob.glob(f"{IN}/**/{p}", recursive=True); assert h, p + " not found"; return h[0]
d = pd.read_csv(one("features_llm.csv"), keep_default_na=False).sort_values(["conv_id", "pos"]).reset_index(drop=True)
y, g, split = d.lie.values.astype(int), d.game_id.values, d.split.values; te = split == "test"; dg = np.unique(g[~te]); nw = d.text.str.split().str.len().values
P = pd.read_csv(one("Qwen3-4B_predictions.csv")); assert (P.conv_id.values == d.conv_id.values).all() and (P.pos.values == d.pos.values).all() and (P.lie.values == y).all()
R = {c: P[c].values.astype(float) for c in P.columns if c not in ("conv_id", "pos", "lie", "split")}
Z = lambda p: (p - np.nanmean(p)) / np.nanstd(p)
Lr = {}
for v in ("msg", "full_moves", "full_moves_sent", "inbox"):
    f = [q for q in sorted(glob.glob(f"{IN}/**/Qwen3-1.7B_{v}_seed*.npy", recursive=True))]
    if f: Lr[v] = [np.load(q) for q in f]; print(f"LoRA {v}: {len(f)} seeds")
bins = np.full(len(d), -1)
for m in (te, ~te): bins[m] = pd.qcut(pd.Series(nw[m]).rank(method="first"), 5, labels=False).values
def binauc(p, m): return np.average([roc_auc_score(y[m & (bins == b)], p[m & (bins == b)]) for b in range(5)], weights=[(m & (bins == b)).sum() for b in range(5)])
def gauc(p): return np.array([roc_auc_score(y[g == q], p[g == q]) for q in dg])
conv = [v.index.to_numpy() for _, v in d[te].groupby("conv_id")]; rng = np.random.default_rng(0); B = [np.concatenate([conv[k] for k in rng.integers(0, len(conv), len(conv))]) for _ in range(2000)]
def boot(a, b):
    D = np.array([roc_auc_score(y[s], a[s]) - roc_auc_score(y[s], b[s]) for s in B if y[s].any()]); return D.mean(), np.percentile(D, 2.5), np.percentile(D, 97.5)
def holm(p):
    p = np.array(p); o = np.argsort(p); q = np.empty(len(p)); m = 0
    for r, i in enumerate(o): m = max(m, min(1, (len(p) - r) * p[i])); q[i] = m
    return q
print("\n=== A. LLM reading (Qwen3-4B, frozen): AUC per held-out development game ===")
T = pd.DataFrame({k: gauc(p) for k, p in R.items() if np.isfinite(p[~te]).all()}, index=[f"g{q}" for q in dg]); T.loc["mean"] = T.mean(); print(T.round(3).T.to_string())
print("\n=== B. Planned comparisons (dev: Wilcoxon over 10 games, Holm; test: bootstrap over conversations) ===")
L0 = "length+power (no LLM)"; C = [("msg", L0), ("last5", "msg"), ("full", "msg"), ("full", "last5"), ("full_moves", "full"), ("everything", "full_moves"), ("inbox", "full_moves"), ("full", L0)]
rows = []
for a, b in C:
    D = gauc(R[a]) - gauc(R[b]); m, lo, hi = boot(R[a], R[b]); rows.append(dict(comparison=f"{a} - {b}", dev_gain=D.mean(), games_up=f"{(D > 0).sum()}/10", p=wilcoxon(D).pvalue, dev_binauc=binauc(R[a], ~te) - binauc(R[b], ~te), test_gain=m, ci=f"[{lo:+.3f}, {hi:+.3f}]"))
T = pd.DataFrame(rows); T.insert(4, "p_holm", holm(T.p)); print(T.round(4).to_string(index=False)); T.to_csv(f"{OUT}/stats_reading.csv", index=False)
print("\n=== C. Fine-tuned LLM (Qwen3-1.7B, LoRA): test games ===")
E = {v: np.mean([Z(p) for p in s], 0) for v, s in Lr.items()}
for v, s in Lr.items(): print(f"{v:16s} seeds {[round(roc_auc_score(y[te], p[te]), 3) for p in s]} ensemble AUC {roc_auc_score(y[te], E[v][te]):.3f} binAUC {binauc(E[v], te):.3f} AP {average_precision_score(y[te], E[v][te]):.3f}")
def cmp(a, b, pa, pb): m, lo, hi = boot(pa, pb); print(f"{a} - {b}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
for a, b in (("full_moves", "msg"), ("inbox", "full_moves"), ("full_moves_sent", "full_moves")):
    if a in E and b in E: cmp("LoRA " + a, "LoRA " + b, E[a], E[b])
cmp("LoRA full_moves", "length+power", E["full_moves"], R[L0]); mix = Z(np.where(te, E["full_moves"], np.nan)) + Z(np.where(te, R["full"], np.nan)); print(f"exploratory: LoRA full_moves + reading full, averaged: test AUC {roc_auc_score(y[te], mix[te]):.3f}")
print("\n=== D. Fine-tuned RoBERTa ensembles: test games ===")
Q = {}
for f in sorted(glob.glob(f"{IN}/**/*_ensemble_test.npy", recursive=True)):
    p = np.load(f); k = os.path.basename(f).replace("_ensemble_test.npy", "")
    if len(p) == te.sum(): Q[k] = np.full(len(d), np.nan); Q[k][te] = p; print(f"{k:9s} AUC {roc_auc_score(y[te], p):.3f} binAUC {binauc(Q[k], te):.3f}")
for k in Q:
    if k != "base" and "base" in Q: cmp("RoBERTa " + k, "base", Q[k], Q["base"])
print("\n=== E. AUC by test game and by message length ===")
S = {"length+power": R[L0], "reading msg": R["msg"], "reading full": R["full"], "LoRA msg": E["msg"], "LoRA full_moves": E["full_moves"]}
for k, p in S.items(): print(f"{k:16s}", {f"game {q}": round(roc_auc_score(y[g == q], p[g == q]), 3) for q in np.unique(g[te])}, "| short->long bins", [round(roc_auc_score(y[te & (bins == b)], p[te & (bins == b)]), 3) for b in range(5)])
print("\n=== F. Examples from the test games (percentile = share of test messages ranked less suspicious) ===")
pc = lambda p: pd.Series(np.where(te, p, np.nan)).rank(pct=True).values * 100; f_, m_ = pc(E["full_moves"]), pc(E["msg"]); i = np.arange(len(d)); ok = te & (nw >= 5) & (nw <= 60)
def show(t, ix):
    print("\n--", t)
    for k in ix:
        r = d.loc[k]; prev = d.loc[k - 1] if k and d.conv_id[k - 1] == r.conv_id else None
        print(f"* game {r.game_id} {r.season} {r.year} {r.speaker}->{r.receiver} | {'LIE' if r.lie else 'TRUTH'} | receiver thought: {r.recv_label} | full {f_[k]:.0f}, msg-only {m_[k]:.0f}")
        if prev is not None: print("    before:", prev.speaker + ":", textwrap.shorten(prev.text, 200))
        print("    MESSAGE:", textwrap.shorten(r.text, 400))
def top(mask, key, n=6): j = i[mask]; return j[np.argsort(-key[j])][:n]
show("lies caught with high confidence", top(ok & (y == 1), f_)); show("lies missed completely", top(ok & (y == 1), -f_)); show("false alarms: honest but ranked very suspicious", top(ok & (y == 0), f_)); show("lies that only the conversation reveals (full >> msg-only)", top(ok & (y == 1), f_ - m_))
print("\nDONE")
