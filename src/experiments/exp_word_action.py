"""Ideas 1 + 4: does word-action information add to message length?  python3 -I exp_word_action.py
Protocol (same as the progress report): 10 development games (train + val) with leave-one-game-out (LOGO);
decision cutoff chosen by an inner LOGO over the 9 training games (max macro F1); the 2 official test
games are used once, with a model fit on all 10 development games.
Length control: besides the usual AUC we report the within-length-bin AUC (5 equal-sized bins of word
count, AUC computed inside each bin, averaged by bin size). A length-only model scores ~0.5 there."""
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

d = pd.read_csv("out/features.csv", keep_default_na=False)
d["vpos"] = (d.vader_compound >= 0.5).astype(float)
for c in ["hist_s_att", "hist_s_sup", "hist_r_att", "hist_r_sup"]: d[c] = np.log1p(d[c])
d["sc_diff"] = d.sc_s - d.sc_r
for a in ["prev_s_att", "next_s_att"]:
    d[f"vpos_x_{a}"] = d.vpos * d[a]; d[f"robpos_x_{a}"] = d.rob_pos * d[a]
d["lenbin"] = pd.qcut(d.text.str.split().str.len().rank(method="first"), 5, labels=False)

L = ["loglen"]
S = ["vader_neg", "vader_neu", "vader_pos", "vader_compound", "rob_neg", "rob_neu", "rob_pos", "rob_score"]
AS_FULL = ["has_prev", "prev_s_att", "prev_s_sup", "prev_r_att", "prev_r_sup",
           "hist_s_att", "hist_s_sup", "hist_r_att", "hist_r_sup", "sc_s", "sc_r", "sc_diff"]
# lean send-time set: only last turn's relational flags (game-specific counts overfit under LOGO)
AS = ["has_prev", "prev_s_att", "prev_s_sup", "prev_r_att", "prev_r_sup"]
AP = ["has_next", "next_s_att", "next_s_sup", "next_r_att", "next_r_sup", "onset", "mention_att"]
SxAS = ["vpos_x_prev_s_att", "robpos_x_prev_s_att"]
SxAP = ["vpos_x_next_s_att", "robpos_x_next_s_att"]
SETS = {
    "L  length": L,
    "L+S  + sentiment": L + S,
    "send-time: L+A(full, with history/SC)": L + AS_FULL,
    "send-time: L+A": L + AS,
    "send-time: L+A+S+SxA": L + AS + S + SxAS,
    "post-hoc:  L+A": L + AP,
    "post-hoc:  L+A+S+SxA": L + AP + S + SxAP,
    "all: L+A(send+post)+S+SxA": L + AS + AP + S + SxAS + SxAP,
}
dev, te = d[d.split != "test"].copy(), d[d.split == "test"].copy()
model = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))


def best_cut(y, p):
    qs = np.quantile(p, np.linspace(0.5, 0.999, 120))
    return max(qs, key=lambda c: f1_score(y, (p >= c).astype(int), average="macro"))


def logo_oof(df, cols):
    oof = pd.Series(np.nan, index=df.index)
    for g in df.game_id.unique():
        tr, ho = df[df.game_id != g], df[df.game_id == g]
        oof[ho.index] = model().fit(tr[cols], tr.lie).predict_proba(ho[cols])[:, 1]
    return oof


def binned_auc(df, p):
    tot, w = 0.0, 0
    for _, b in df.assign(p=p).groupby("lenbin"):
        if b.lie.nunique() == 2: tot += roc_auc_score(b.lie, b.p) * len(b); w += len(b)
    return tot / w


rows, per_game, test_p = [], {}, {}
for name, cols in SETS.items():
    # outer LOGO with nested cutoff
    oof, pred = pd.Series(np.nan, index=dev.index), pd.Series(0, index=dev.index)
    for g in dev.game_id.unique():
        tr, ho = dev[dev.game_id != g], dev[dev.game_id == g]
        cut = best_cut(tr.lie, logo_oof(tr, cols)[tr.index])
        p = model().fit(tr[cols], tr.lie).predict_proba(ho[cols])[:, 1]
        oof[ho.index], pred[ho.index] = p, (p >= cut).astype(int)
    per_game[name] = dev.assign(p=oof).groupby("game_id").apply(lambda x: roc_auc_score(x.lie, x.p))
    # test: fit on all dev, cutoff from dev LOGO predictions
    cut = best_cut(dev.lie, logo_oof(dev, cols))
    pt = model().fit(dev[cols], dev.lie).predict_proba(te[cols])[:, 1]; test_p[name] = pt
    yt = (pt >= cut).astype(int)
    rows.append(dict(model=name,
                     logo_auc=roc_auc_score(dev.lie, oof), logo_binAUC=binned_auc(dev, oof),
                     logo_macroF1=100 * f1_score(dev.lie, pred, average="macro"),
                     logo_lieF1=100 * f1_score(dev.lie, pred),
                     test_auc=roc_auc_score(te.lie, pt), test_binAUC=binned_auc(te, pt),
                     test_AP=average_precision_score(te.lie, pt),
                     test_macroF1=100 * f1_score(te.lie, yt, average="macro"), test_lieF1=100 * f1_score(te.lie, yt)))
R = pd.DataFrame(rows)
R.to_csv("out/exp_word_action_results.csv", index=False)
pd.set_option("display.width", 200)
print(R.round(3).to_string(index=False))

print("\nPaired comparisons (LOGO: per-held-out-game AUC, Wilcoxon over 10 games; "
      "test: paired bootstrap over messages, 2000 resamples)")
rng = np.random.default_rng(0)
B = [rng.integers(0, len(te), len(te)) for _ in range(2000)]
yt = te.lie.values
def boot(a, b):
    g = []
    for i in B:
        if yt[i].sum() == 0: continue
        g.append(roc_auc_score(yt[i], test_p[a][i]) - roc_auc_score(yt[i], test_p[b][i]))
    g = np.array(g); return g.mean(), np.percentile(g, 2.5), np.percentile(g, 97.5), (g <= 0).mean()
comps = [("L+S  + sentiment", "L  length"), ("send-time: L+A", "L  length"),
         ("send-time: L+A+S+SxA", "send-time: L+A"), ("post-hoc:  L+A", "L  length"),
         ("post-hoc:  L+A+S+SxA", "post-hoc:  L+A"), ("all: L+A(send+post)+S+SxA", "post-hoc:  L+A")]
out = []
for a, b in comps:
    diff = per_game[a] - per_game[b]
    p = wilcoxon(diff).pvalue
    m, lo, hi, pb = boot(a, b)
    out.append(dict(comparison=f"{a}  vs  {b}", logo_gain=diff.mean(), games_up=f"{(diff>0).sum()}/10",
                    wilcoxon_p=p, test_gain=m, ci_low=lo, ci_high=hi, boot_p=pb))
C = pd.DataFrame(out); C.to_csv("out/exp_word_action_comparisons.csv", index=False)
print(C.round(3).to_string(index=False))

# interpretable coefficients of the post-hoc model with sentiment interaction
cols = SETS["post-hoc:  L+A+S+SxA"]
mdl = model().fit(dev[cols], dev.lie)
coef = pd.Series(mdl[-1].coef_[0], index=cols).sort_values()
print("\nStandardised coefficients, post-hoc L+A+S+SxA (fit on 10 dev games):")
print(coef.round(3).to_string())
