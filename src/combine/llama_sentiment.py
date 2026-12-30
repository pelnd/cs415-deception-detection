"""Do sentiment and tone change help the best Llama setup (last 5 messages, layer 11)?

Same class-balanced ridge as combine.py; the sentiment features are added next to length and power.
All sets and comparisons were fixed before running, and nothing is selected on test.
    python -X utf8 src/combine/llama_sentiment.py      (after llama_last5.py)
"""
import sys

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

from combine import OUT, ROOT, cutoff, d, dev, g, game_auc, games, score, te, y

sys.path[:0] = [str(ROOT / "src" / "test_post_progress")]
from data_loader import load_all  # noqa: E402
from features_new import TONE_NEW, new_features  # noqa: E402
from sentiment import KEY, roberta_scores, vader_scores  # noqa: E402
from tone import tone_columns, tone_features  # noqa: E402

SENT = [f"vader_{k}" for k in ("neg", "neu", "pos", "compound")] + [f"roberta_{k}" for k in ("neg", "neu", "pos", "score")]
SETS = {"Llama": [], "+ sentiment": SENT, "+ sentiment + tone change": SENT + tone_columns(),
        "+ new tone change": TONE_NEW, "+ all": SENT + tone_columns() + TONE_NEW}
PAIRS = [(k, "Llama") for k in list(SETS)[1:]] + [("+ sentiment + tone change", "+ sentiment")]
ALPHAS = np.logspace(-4, 1, 6)


def features():
    m = load_all()
    m = m.merge(vader_scores(m), on=KEY).merge(roberta_scores(m), on=KEY)
    m = m.merge(tone_features(m), on=KEY).merge(new_features(m), on=KEY).set_index(KEY)
    m = m.reindex(pd.MultiIndex.from_arrays([d.game_id, d.abs_idx]))
    assert (m.is_lie.values == y).all() and not m[SETS["+ all"]].isna().any().any()
    m["loglen"], sd = d.loglen.values, d.score_delta.astype(float).values
    m["ahead"], m["behind"] = (sd > 4) * 1.0, (sd < -4) * 1.0
    return m


def scores(X, S, cols):
    """Out-of-game development scores (penalty per held-out game chosen on the other games) and test scores."""
    ix = np.ix_(cols, cols)

    def solve(train):
        M = b = 0
        for k in (0, 1):
            n = sum(S[q, k][2] for q in train)
            M = M + sum(S[q, k][0][ix] for q in train) / n
            b = b + (1 if k else -1) * sum(S[q, k][1][cols] for q in train) / n
        return np.stack([cho_solve(cho_factor(M + a * np.eye(len(cols)), check_finite=False), b) for a in ALPHAS], 1)

    P = np.zeros((len(d), len(ALPHAS)))
    for q in games:
        P[g == q] = X[np.ix_(g == q, cols)] @ solve([o for o in games if o != q])
    P[te] = X[np.ix_(te, cols)] @ solve(games)
    P = (P - P[dev].mean(0)) / P[dev].std(0)
    auc = np.array([game_auc(P[:, j]) for j in range(len(ALPHAS))])
    p = P[:, auc.mean(1).argmax()].copy()
    for i, q in enumerate(games):
        p[g == q] = P[g == q, np.delete(auc, i, 1).mean(1).argmax()]
    return p


if __name__ == "__main__":
    m = features()
    names = ["loglen", "ahead", "behind"] + SETS["+ all"]
    F = m[names].values.astype(float)
    F = 0.3 * (F - F[dev].mean(0)) / (F[dev].std(0) + 1e-9)
    H = np.load(OUT / "llama_last5.npz")["H"].astype(np.float64)
    H -= H[dev].mean(0)
    H /= np.linalg.norm(H, axis=1, keepdims=True) + 1e-9
    X, h = np.hstack([H, np.ones((len(d), 1)), F]), H.shape[1] + 1
    S = {(q, k): (x.T @ x, x.sum(0), len(x)) for q in games for k in (0, 1) for x in [X[(g == q) & (y == k)]]}
    P = {k: scores(X, S, np.r_[np.arange(h + 3), [h + names.index(c) for c in v]].astype(int)) for k, v in SETS.items()}
    rows = []
    for k, p in P.items():
        c = cutoff(p)
        a, b = score(y[dev], p[dev] >= c), score(y[te], p[te] >= c)
        rows.append({"model": k, "features": len(SETS[k]), "dev_auc": game_auc(p).mean(), "dev_macro": a["macro_f1"], "dev_lie": a["lie_f1"],
                     "test_auc": roc_auc_score(y[te], p[te]), "test_macro": b["macro_f1"], "test_lie": b["lie_f1"]})
    print(pd.DataFrame(rows).round(3).to_string(index=False), "\n")
    convs = [i.to_numpy() for i in d[te].groupby("conv_id").groups.values()]
    rng = np.random.default_rng(0)
    boot = [np.concatenate([convs[j] for j in rng.integers(0, len(convs), len(convs))]) for _ in range(1000)]
    for a, b in PAIRS:
        D = game_auc(P[a]) - game_auc(P[b])
        t = [roc_auc_score(y[i], P[a][i]) - roc_auc_score(y[i], P[b][i]) for i in boot]
        gain = roc_auc_score(y[te], P[a][te]) - roc_auc_score(y[te], P[b][te])
        print(f"{a} vs {b}: development AUC {D.mean():+.3f}, {(D > 0).sum()}/10 games, p = {wilcoxon(D).pvalue:.3f} | "
              f"test AUC {gain:+.3f} [{np.percentile(t, 2.5):+.3f}, {np.percentile(t, 97.5):+.3f}]")
