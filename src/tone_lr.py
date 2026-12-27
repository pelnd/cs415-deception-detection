"""Is tone change useful WITHOUT the sentiment scores?  Logistic regression, leave-one-game-out + official test games.
S = 8 sentiment scores, T = the report's 13 tone-change features, L = log word count.
python tone_lr.py out/features_promised.csv"""
import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score as auc
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

d = pd.read_csv(sys.argv[1], keep_default_na=False)
y, g, te = d.lie.to_numpy().astype(int), d.game_id.to_numpy(), (d.split == "test").to_numpy()
dev, games = ~te, np.unique(g[~te])
S = ["vader_neg", "vader_neu", "vader_pos", "vader_compound", "rob_neg", "rob_neu", "rob_pos", "rob_score"]
T = [c for c in d if c.startswith("T_") and "pol" not in c]
SETS = {"T": T, "S": S, "S+T": S + T, "L": ["loglen"], "L+T": ["loglen"] + T, "L+S": ["loglen"] + S, "L+S+T": ["loglen"] + S + T}


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))


def best_cut(yy, p):          # cutoff with the best macro F1 on out-of-game predictions of the development games
    cuts = np.unique(np.quantile(p, np.linspace(.5, .995, 100)))
    return cuts[np.argmax([f1_score(yy, p >= c, average="macro") for c in cuts])]


G = {}
print(f"{'features':9s} dev AUC  games>.5  test AUC  macro F1  lie F1")
for name, cols in SETS.items():
    X, oof = d[cols].astype(float).to_numpy(), np.zeros(len(d))
    for q in games:
        tr = dev & (g != q)
        oof[g == q] = model().fit(X[tr], y[tr]).predict_proba(X[g == q])[:, 1]
    G[name] = np.array([auc(y[g == q], oof[g == q]) for q in games])
    p, c = model().fit(X[dev], y[dev]).predict_proba(X[te])[:, 1], best_cut(y[dev], oof[dev])
    print(f"{name:9s} {G[name].mean():.3f}    {(G[name] > .5).sum():2d}/10     {auc(y[te], p):.3f}     {100 * f1_score(y[te], p >= c, average='macro'):.1f}      {100 * f1_score(y[te], p >= c):.1f}")
for a, b in (("T", "S"), ("S+T", "S"), ("L+T", "L"), ("L+T", "L+S"), ("T", "L")):
    D = G[a] - G[b]
    print(f"{a} - {b}: {D.mean():+.3f}, better in {(D > 0).sum()}/10 games, p={wilcoxon(D).pvalue:.3f}")
