"""Length-matched test of H1: every lie is paired with one truth of the same game and (nearly) the same number of words.
Mean AUC over 200 random pairings.  python length_matched.py out/features_promised.csv"""
import sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as auc

d = pd.read_csv(sys.argv[1], keep_default_na=False)
y, g, te = d.lie.to_numpy().astype(int), d.game_id.to_numpy(), (d.split == "test").to_numpy()
n = d.text.astype(str).str.split().str.len().to_numpy()
cols = ["vader_compound", "rob_score", "rob_neu", "T_vader_compound_dlg", "T_rob_score_dlg", "T_rob_neu_dlg"]
X = np.column_stack([d[cols].astype(float).to_numpy(), n])
rng = np.random.default_rng(0)


def draw(mask):
    lies, truths = [], []
    for q in np.unique(g[mask]):
        li = rng.permutation(np.where(mask & (g == q) & (y == 1))[0])
        tr = np.where(mask & (g == q) & (y == 0))[0]
        free, jitter = np.ones(len(tr), bool), rng.random(len(tr)) * .5
        for i in li:
            k = np.where(free, np.abs(n[tr] - n[i]) + jitter, 1e9).argmin()
            free[k] = False
            lies.append(i); truths.append(tr[k])
    return np.array(lies), np.array(truths)


for name, m in (("10 development games", ~te), ("2 test games", te)):
    res = []
    for _ in range(200):
        a, b = draw(m)
        lab = np.r_[np.ones(len(a)), np.zeros(len(b))]
        res.append([auc(lab, X[np.r_[a, b], j]) for j in range(X.shape[1])])
    res = np.array(res).mean(0)
    print(name)
    for j, c in enumerate(cols + ["word count"]):
        print(f"  {c:22s} all messages {auc(y[m], X[m, j]):.3f}   length-matched {res[j]:.3f}")
