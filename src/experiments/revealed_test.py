"""What if the receiver has learned something about the sender's past? Everything comes from EARLIER, resolved turns.
 suspect : receiver's own earlier 'I think this is a lie' marks (available in reality to the receiver)
 broken  : earlier messages naming a province the sender then attacked (visible on the board afterwards)
 oracle  : true labels of the sender's earlier lies to this receiver (NOT realistic; upper bound)"""
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
d = pd.read_csv("out/features.csv", keep_default_na=False).sort_values(["conv_id", "pos"]).reset_index(drop=True)
d["t"] = [int(y) * 2 + {"spring": 0, "fall": 1, "winter": 2}[s.lower()] for y, s in zip(d.year, d.season)]
d["susp"] = d.recv_label.str.lower().eq("false").astype(int)
d["brk"] = pd.to_numeric(d.mention_att).astype(int); d["one"] = 1
def past(col, other=False):
    out = np.zeros(len(d)); cnt = np.zeros(len(d))
    for _, g in d.groupby(["game_id", "speaker"]):
        t, r, v = g.t.to_numpy(), g.receiver.astype("category").cat.codes.to_numpy(), g[col].to_numpy()
        M = (t[None, :] < t[:, None]) & ((r[None, :] != r[:, None]) if other else (r[None, :] == r[:, None]))
        out[g.index] = M @ v; cnt[g.index] = M.sum(1)
    return np.log1p(out), out / np.maximum(cnt, 1), np.log1p(cnt)
for n, c, o in (("susp", "susp", 0), ("brk", "brk", 0), ("orc", "lie", 0), ("others", "lie", 1)):
    d[n + "_n"], d[n + "_r"], d["cnt" + str(o)] = past(c, o)
for n in ("susp", "brk", "orc"):
    k = d[n + "_n"] > 0; print(f"{n}: lie rate if any earlier {d[k].lie.mean():.1%} (n={k.sum()}) else {d[~k].lie.mean():.1%}")
B = ["loglen", "cnt0", "cnt1"]
S = {"length + amount of history": B, "+ suspect (realistic)": B + ["susp_n", "susp_r"], "+ broken (realistic)": B + ["brk_n", "brk_r"],
     "+ suspect + broken": B + ["susp_n", "susp_r", "brk_n", "brk_r"], "+ oracle, own lies": B + ["orc_n", "orc_r"]}
dev, te = d[d.split != "test"], d[d.split == "test"]; base = None
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
for k, c in S.items():
    a = np.array([roc_auc_score(h.lie, mk().fit(dev[dev.game_id != g][c], dev[dev.game_id != g].lie).predict_proba(h[c])[:, 1]) for g, h in dev.groupby("game_id")])
    p = mk().fit(dev[c], dev.lie).predict_proba(te[c])[:, 1]
    if base is None: base = a
    e = "" if a is base else f"gain {np.mean(a-base):+.3f} up {(a>base).sum()}/10 p={wilcoxon(a-base).pvalue:.3f}"
    print(f"{k:28s} dev AUC {a.mean():.3f} | test AUC {roc_auc_score(te.lie,p):.3f} AP {average_precision_score(te.lie,p):.3f} | {e}")
