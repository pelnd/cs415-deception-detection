import numpy as np, pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, average_precision_score
m = pd.read_csv("out/messages_with_moves.csv", keep_default_na=False)
m["loglen"] = np.log1p(m.text.str.split().str.len())
MV = ["s_attacks_r", "s_supports_r", "r_attacks_s", "r_supports_s"]
for c in MV: m[c] = pd.to_numeric(m[c], errors="coerce").fillna(0)
dev = m[m.split != "test"]; te = m[m.split == "test"]
def run(cols, bow=False):
    def X(d, v=None):
        parts = [csr_matrix(d[cols].values.astype(float))] if cols else []
        if bow: parts.append(v.transform(d.text))
        return hstack(parts).tocsr()
    # LOGO over the 10 dev games: pooled out-of-game probabilities
    oof = pd.Series(0.0, index=dev.index)
    for g in dev.game_id.unique():
        tr, ho = dev[dev.game_id != g], dev[dev.game_id == g]
        v = CountVectorizer(min_df=2).fit(tr.text) if bow else None
        clf = LogisticRegression(C=0.1 if bow else 1, class_weight="balanced", max_iter=3000).fit(X(tr, v), tr.lie)
        oof[ho.index] = clf.predict_proba(X(ho, v))[:, 1]
    v = CountVectorizer(min_df=2).fit(dev.text) if bow else None
    clf = LogisticRegression(C=0.1 if bow else 1, class_weight="balanced", max_iter=3000).fit(X(dev, v), dev.lie)
    p = clf.predict_proba(X(te, v))[:, 1]
    return roc_auc_score(dev.lie, oof), average_precision_score(dev.lie, oof), roc_auc_score(te.lie, p), average_precision_score(te.lie, p)
print(f"{'features':28s} LOGO-AUC LOGO-AP  test-AUC test-AP   (AP chance: dev {dev.lie.mean():.3f}, test {te.lie.mean():.3f})")
for name, cols, bow in [("length", ["loglen"], False), ("moves (4 flags)", MV, False),
                        ("length + moves", ["loglen"] + MV, False), ("BoW", [], True),
                        ("BoW + moves", MV, True), ("BoW + length + moves", ["loglen"] + MV, True)]:
    r = run(cols, bow); print(f"{name:28s} {r[0]:.3f}    {r[1]:.3f}    {r[2]:.3f}    {r[3]:.3f}")
