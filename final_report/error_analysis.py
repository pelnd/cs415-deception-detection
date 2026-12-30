"""Numbers of the error analysis and of the length + power comparison in the final report (needs outputs/combine/).

    python -X utf8 final_report/error_analysis.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "combine"))
from combine import OUT, cutoff, d, dev, g, game_auc, games, score, te, y  # noqa: E402

s = pd.read_csv(OUT / "scores.csv")
assert (s.is_lie.values == y).all() and (s.msg_index.values == d.abs_idx.values).all()
X = {k: s[k].values for k in ("LSTM", "Llama", "LSTM + Llama")}

# length + power: the class-balanced ridge of combine.py without the Llama state
sd = d.score_delta.astype(float)
F = np.column_stack([d.loglen, sd > 4, sd < -4]).astype(float)
F = np.hstack([(F - F[dev].mean(0)) / F[dev].std(0), np.ones((len(d), 1))])


def fit(train, alpha):
    k1, k0 = F[train & (y == 1)], F[train & (y == 0)]
    return np.linalg.solve(k1.T @ k1 / len(k1) + k0.T @ k0 / len(k0) + alpha * np.eye(4), k1.mean(0) - k0.mean(0))


def baseline(alpha):
    p = np.zeros(len(d))
    for q in games:
        p[g == q] = F[g == q] @ fit(dev & (g != q), alpha)
    p[te] = F[te] @ fit(dev, alpha)
    return p


X["length + power"] = max(map(baseline, np.logspace(-4, 1, 6)), key=lambda p: game_auc(p).mean())
flag = {k: p >= cutoff(p) for k, p in X.items()}
for k, p in X.items():
    print(f"{k:16s} development AUC {game_auc(p).mean():.3f} | test AUC {roc_auc_score(y[te], p[te]):.3f}", {a: round(b, 1) for a, b in score(y[te], flag[k][te]).items()})

convs = [i.to_numpy() for i in d[te].groupby("conv_id").groups.values()]
rng = np.random.default_rng(0)
boot = [np.concatenate([convs[j] for j in rng.integers(0, len(convs), len(convs))]) for _ in range(2000)]
b = "length + power"
for a in ("LSTM + Llama", "Llama", "LSTM"):
    D = game_auc(X[a]) - game_auc(X[b])
    auc = np.percentile([roc_auc_score(y[i], X[a][i]) - roc_auc_score(y[i], X[b][i]) for i in boot], [2.5, 97.5])
    lie = np.percentile([score(y[i], flag[a][i])["lie_f1"] - score(y[i], flag[b][i])["lie_f1"] for i in boot], [2.5, 97.5])
    print(f"{a} vs {b}: development AUC {D.mean():+.3f}, {(D > 0).sum()}/10 games, p = {wilcoxon(D).pvalue:.3f} | test 95% interval: AUC {auc.round(3)}, lie F1 {lie.round(1)}")

t = d[te].assign(p=X["LSTM + Llama"][te], flag=flag["LSTM + Llama"][te], words=d.text.str.split().str.len())
for q in (4, 12):
    u = t[t.game_id == q]
    print(f"game {q}:", {a: round(v, 1) for a, v in score(u.lie, u.flag).items()}, f"flagged {u.flag.sum()}, caught {(u.flag & (u.lie == 1)).sum()} of {u.lie.sum()}")
print("median words:", t.groupby(["lie", "flag"]).words.median().to_dict(), "| Spearman score-length", round(t[["p", "words"]].corr("spearman").iloc[0, 1], 2))
lies = t[(t.lie == 1) & t.recv_label.isin(["True", "False"])]
print("lies with a receiver label (False = the receiver suspected it):\n", pd.crosstab(lies.recv_label, lies.flag))
