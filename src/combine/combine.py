"""Combine the message-only LSTM, Llama 3.1 8B (last 5 messages) and fine-tuned RoBERTa (c).

Rules, fixed before looking at any combined score:
- development scores are out-of-game: the scored game was never trained on
- every model's score is standardised with its own development mean and std, then averaged with equal weights
- the mix (3 pairs or all three) with the best mean AUC over the 10 development games is chosen
- its cutoff maximises macro F1 on the pooled development scores; only this mix is scored on test
    python -X utf8 src/combine/combine.py            # development games only
    python -X utf8 src/combine/combine.py --test     # also scores the chosen mix on test (once)
"""
import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from lstm_msg import OUT, ROOT, messages

sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "test")]
from scoring import score  # noqa: E402

d = messages().sort_values(["conv_id", "pos"]).reset_index(drop=True)
y, g, te = d.lie.values, d.game_id.values, (d.split == "test").values
dev = ~te
games = sorted(set(g[dev]))
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731


def game_auc(p):
    return np.array([roc_auc_score(y[g == q], p[g == q]) for q in games])


def lstm():
    p = np.full(len(d), np.nan)
    for q in games:
        p[g == q] = np.mean([np.load(OUT / "lstm" / f"g{q}_s{s}.npz")["ev"] for s in range(3)], 0)
    p[te] = np.mean([np.load(OUT / "lstm" / f"test_s{s}.npz")["ev"] for s in range(5)], 0)
    return p


def roberta():
    files = [ROOT / "outputs" / "new" / "logo" / f"c_hold{q}_seed0.csv" for q in games]
    r = pd.concat([pd.read_csv(f).query("split == 'held'") for f in files])
    t = pd.concat([pd.read_csv(ROOT / "outputs" / f"c_seed{s}.csv").query("split == 'test'") for s in range(5)])
    r = pd.concat([r, t])
    r["z"] = logit(r.p_lie.values)
    z = r.groupby(["game_id", "msg_index"]).agg(z=("z", "mean"), is_lie=("is_lie", "first"))
    z = z.reindex(pd.MultiIndex.from_arrays([d.game_id, d.abs_idx]))
    assert (z.is_lie.values == y).all()
    return z.z.values


def llama():
    """Class-balanced ridge on the layer-11 state + length + power, as in colab_llm_history.py; the penalty for
    each held-out game is chosen on the other games."""
    sd = d.score_delta.astype(float)
    F = np.column_stack([d.loglen, sd > 4, sd < -4]).astype(float)
    F = (F - F[dev].mean(0)) / (F[dev].std(0) + 1e-9)
    H = np.load(OUT / "llama_last5.npz")["H"].astype(np.float64)
    H -= H[dev].mean(0)
    H /= np.linalg.norm(H, axis=1, keepdims=True) + 1e-9
    X = np.hstack([H, 0.3 * F, np.ones((len(d), 1))])
    S = {(q, k): (x.T @ x, x.sum(0), len(x)) for q in games for k in (0, 1) for x in [X[(g == q) & (y == k)]]}
    alphas = np.logspace(-4, 1, 6)

    def solve(train):
        M = b = 0
        for k in (0, 1):
            n = sum(S[q, k][2] for q in train)
            M = M + sum(S[q, k][0] for q in train) / n
            b = b + (1 if k else -1) * sum(S[q, k][1] for q in train) / n
        ev, U = np.linalg.eigh(M)
        z = U.T @ b
        return np.stack([U @ (z / (ev.clip(0) + a)) for a in alphas], 1)

    P = np.zeros((len(d), len(alphas)))
    for q in games:
        P[g == q] = X[g == q] @ solve([o for o in games if o != q])
    P[te] = X[te] @ solve(games)
    auc = np.array([game_auc(P[:, j]) for j in range(len(alphas))])  # penalty x game
    p = P[:, auc.mean(1).argmax()].copy()
    for i, q in enumerate(games):
        c = P[:, np.delete(auc, i, 1).mean(1).argmax()]
        p[g == q] = (c[g == q] - c[dev].mean()) / c[dev].std() * p[dev].std() + p[dev].mean()
    return p


def cutoff(p):
    return max(np.quantile(p[dev], np.linspace(.5, .999, 200)), key=lambda c: f1_score(y[dev], p[dev] >= c, average="macro"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    X = {"LSTM": lstm(), "Llama": llama(), "RoBERTa": roberta()}
    for k, p in X.items():
        assert np.isfinite(p).all(), k
        X[k] = (p - p[dev].mean()) / p[dev].std()
    single = list(X)
    mixes = [c for n in (2, 3) for c in combinations(single, n)]
    for c in mixes:
        X[" + ".join(c)] = np.mean([X[k] for k in c], 0)
    names = list(X)[3:]
    print("rank correlation, development:\n", pd.DataFrame({k: X[k][dev] for k in single}).corr("spearman").round(2), "\n")
    rows = []
    for k, p in X.items():
        s = score(y[dev], p[dev] >= cutoff(p))
        rows.append({"model": k, "auc": game_auc(p).mean(), "pooled_ap": average_precision_score(y[dev], p[dev]), **s})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    base = max(single, key=lambda k: game_auc(X[k]).mean())
    best = max(names, key=lambda k: game_auc(X[k]).mean())
    D = game_auc(X[best]) - game_auc(X[base])
    print(f"\nchosen: {best}; vs best single ({base}): AUC {D.mean():+.3f}, {(D > 0).sum()}/10 games, p = {wilcoxon(D).pvalue:.3f}")
    pd.DataFrame(X).assign(game_id=g, msg_index=d.abs_idx, split=d.split, is_lie=y).to_csv(OUT / "scores.csv", index=False)
    if a.test:
        print("\nTEST (single models for reference; of the mixes, only the chosen one)")
        convs = [i.to_numpy() for i in d[te].groupby("conv_id").groups.values()]
        rng = np.random.default_rng(0)
        boot = [np.concatenate([convs[j] for j in rng.integers(0, len(convs), len(convs))]) for _ in range(1000)]
        for k in single + [best]:
            h = X[k] >= cutoff(X[k])
            ci = {m: np.percentile([score(y[b], h[b])[m] for b in boot], [2.5, 97.5]).round(1) for m in ("macro_f1", "lie_f1")}
            s = score(y[te], h[te])
            print(f"{k:26s} macro {s['macro_f1']:.1f} {ci['macro_f1']}  lie {s['lie_f1']:.1f} {ci['lie_f1']}  "
                  f"AUC {roc_auc_score(y[te], X[k][te]):.3f}  flagged {h[te].sum()}  caught {(h & (y == 1))[te].sum()}")
