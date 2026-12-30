import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
d = pd.read_csv("out/features_promised.csv", keep_default_na=False); y = d.lie.to_numpy(); g = d.game_id.to_numpy(); te = (d.split == "test").to_numpy()
nw = d.text.str.split().str.len().to_numpy(); d["power_up"] = (pd.to_numeric(d.score_delta) > 4) * 1.; d["power_down"] = (pd.to_numeric(d.score_delta) < -4) * 1.
S = ["vader_neg", "vader_neu", "vader_pos", "vader_compound", "rob_neg", "rob_neu", "rob_pos", "rob_score"]; L = ["loglen", "power_up", "power_down"]
c = list(d.columns); isp = lambda q: "pol_score" in q
T = [q for q in c if q.startswith("T_") and not isp(q)]; R = [q for q in c if q.startswith("R_") and not isp(q)]; P = [q for q in c if q.startswith("pol_") and q != "pol_score"]; dP = [q for q in c if q[:2] in ("T_", "R_") and isp(q)]
M = ["has_prev", "prev_s_att", "prev_s_sup", "prev_r_att", "prev_r_sup"]
SETS = {"length+power": L, "+S sentiment": L + S, "+S+T own tone change (report)": L + S + T, "+S+R two-sided tone": L + S + R, "+S+T+R": L + S + T + R, "+P politeness": L + P, "+P+dP politeness change": L + P + dP, "+everything+past moves": L + S + T + R + P + dP + M}
rng = np.random.default_rng(0)
def matched(mask):                       # each lie with up to 5 truths of the same game and (nearly) the same length
    keep = []
    for q in np.unique(g[mask]):
        tr = list(rng.permutation(np.flatnonzero(mask & (g == q) & (y == 0))))
        for i in np.flatnonzero(mask & (g == q) & (y == 1)):
            k = [j for j in tr if abs(nw[j] - nw[i]) <= max(1, .05 * nw[i])][:5]
            if k: keep += [i] + k; s = set(k); tr = [j for j in tr if j not in s]
    return np.array(keep)
md, mt = matched(~te), matched(te); print("length-matched: dev", len(md), "test", len(mt), "| AUC of length there:", round(roc_auc_score(y[md], nw[md]), 3), round(roc_auc_score(y[mt], nw[mt]), 3))
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=.05, class_weight="balanced", max_iter=2000))
conv = [v.to_numpy() for _, v in d[te].groupby("conv_id").apply(lambda x: x.index.to_series()).groupby(level=0)]; out, G, Pt = [], {}, {}
for k, f in SETS.items():
    Xx = d[f].astype(float).to_numpy(); p = np.zeros(len(d))
    for q in np.unique(g[~te]): a = (~te) & (g != q); p[g == q] = mk().fit(Xx[a], y[a]).predict_proba(Xx[g == q])[:, 1]
    p[te] = mk().fit(Xx[~te], y[~te]).predict_proba(Xx[te])[:, 1]; Pt[k] = p
    G[k] = np.array([roc_auc_score(y[g == q], p[g == q]) for q in np.unique(g[~te])]); D = G[k] - G["length+power"]
    B = []
    if k != "length+power":
        for _ in range(500):
            s = np.concatenate([conv[j] for j in rng.integers(0, len(conv), len(conv))]); B.append(roc_auc_score(y[s], p[s]) - roc_auc_score(y[s], Pt["length+power"][s]))
    out.append(dict(features=k, dev_auc=G[k].mean(), gain=D.mean(), up=f"{(D>0).sum()}/10", p=wilcoxon(D).pvalue if D.any() else np.nan, dev_matched=roc_auc_score(y[md], p[md]), test_auc=roc_auc_score(y[te], p[te]), test_matched=roc_auc_score(y[mt], p[mt]), ci=f"[{np.percentile(B,2.5):+.3f}, {np.percentile(B,97.5):+.3f}]" if B else ""))
O = pd.DataFrame(out); O.to_csv("out/promised_results.csv", index=False); print(O.round(3).to_string(index=False))
D = G["+S+T+R"] - G["+S+T own tone change (report)"]; print("two-sided on top of own tone change:", round(D.mean(), 3), (D > 0).sum(), "p", round(wilcoxon(D).pvalue, 3))
print("\npoliteness strategies, dev games, lie rate with / without:")
q = d[~te]; r = [(k, (q[k] > 0).sum(), q[q[k] > 0].lie.mean(), q[q[k] == 0].lie.mean()) for k in P]
for k in sorted(r, key=lambda z: -abs(z[2] - z[3]))[:8]: print(f"  {k[0]:32s} n={k[1]:5d} {k[2]:.1%} / {k[3]:.1%}")
