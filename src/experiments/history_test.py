"""Does the state of the whole relationship matter? No look-ahead, no gold labels at prediction time.
Stage 1: message-level model (BoW or length), out-of-game probabilities.
Stage 2: summarise the model's OWN past scores for the same conversation (causal), then refit.
python3 -I history_test.py"""
import numpy as np, pandas as pd
from scipy.sparse import hstack, csr_matrix
from scipy.stats import wilcoxon
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

d = pd.read_csv("out/features.csv", keep_default_na=False).sort_values(["conv_id", "pos"]).reset_index(drop=True)
dev = d[d.split != "test"]; te = d[d.split == "test"]
PREV = ["has_prev", "prev_s_att", "prev_s_sup", "prev_r_att", "prev_r_sup"]
SENT = ["vader_compound", "rob_neg", "rob_pos"]

# --- clustering of gold labels, compared with shuffling inside each (conversation, sender) ---
def lag_rates(x):
    prev = x.groupby([d.conv_id, d.speaker]).transform(lambda s: s.shift().rolling(5, min_periods=1).max())
    return x[prev == 1].mean(), x[prev == 0].mean()
a, b = lag_rates(d.lie)
rng = np.random.default_rng(0); sh = []
for _ in range(50):
    x = d.groupby(["conv_id", "speaker"]).lie.transform(lambda s: rng.permutation(s.values)); sh.append(lag_rates(x)[0])
print(f"lie rate after a lie in sender's last 5 msgs: {a:.1%}; otherwise {b:.1%}; "
      f"shuffled within conversation+sender: {np.mean(sh):.1%} (max {np.max(sh):.1%})")

def stage1(tr, ho):
    v = CountVectorizer(min_df=2).fit(tr.text)
    X = lambda q: hstack([v.transform(q.text), csr_matrix(q[["loglen"]].values)]).tocsr()
    m = LogisticRegression(C=0.05, class_weight="balanced", max_iter=3000).fit(X(tr), tr.lie)
    return m.decision_function(X(ho))

def oof1(df):
    s = pd.Series(0.0, index=df.index)
    for g in df.game_id.unique():
        s[df.index[df.game_id == g]] = stage1(df[df.game_id != g], df[df.game_id == g])
    return s

def hist(df, s):
    q = df[["conv_id", "speaker"]].assign(s=s)
    own = q.groupby(["conv_id", "speaker"]).s
    allm = q.groupby("conv_id").s
    out = pd.DataFrame(dict(
        s=s, own5=own.transform(lambda z: z.shift().rolling(5, min_periods=1).mean()),
        ownall=own.transform(lambda z: z.shift().expanding().mean()),
        any5=allm.transform(lambda z: z.shift().rolling(5, min_periods=1).mean()),
        anyall=allm.transform(lambda z: z.shift().expanding().mean()),
        npos=np.log1p(df.pos)), index=df.index)
    return out.fillna(s.mean()).join(df[["loglen"] + PREV + SENT])

SETS = {"message only": ["s", "loglen"], "+ last-5 history": ["s", "loglen", "own5", "any5"],
        "+ full history": ["s", "loglen", "own5", "any5", "ownall", "anyall"],
        "+ previous moves": ["s", "loglen"] + PREV,
        "+ full history + prev moves": ["s", "loglen", "own5", "any5", "ownall", "anyall"] + PREV,
        "+ full hist + moves + sentiment": ["s", "loglen", "own5", "any5", "ownall", "anyall"] + PREV + SENT}
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
oof = {k: pd.Series(0.0, index=dev.index) for k in SETS}
for g in dev.game_id.unique():                       # fully nested: stage 1 never sees the held-out game
    tr, ho = dev[dev.game_id != g], dev[dev.game_id == g]
    Htr, Hho = hist(tr, oof1(tr)), hist(ho, pd.Series(stage1(tr, ho), index=ho.index))
    for k, c in SETS.items(): oof[k][ho.index] = mk().fit(Htr[c], tr.lie).predict_proba(Hho[c])[:, 1]
Hd, Ht = hist(dev, oof1(dev)), hist(te, pd.Series(stage1(dev, te), index=te.index))
pg = {}
for k, c in SETS.items():
    p = mk().fit(Hd[c], dev.lie).predict_proba(Ht[c])[:, 1]
    pg[k] = np.array([roc_auc_score(x.lie, oof[k][x.index]) for _, x in dev.groupby("game_id")])
    diff = pg[k] - pg["message only"]
    w = "" if k == "message only" else f" gain {diff.mean():+.3f}, up {(diff > 0).sum()}/10, p={wilcoxon(diff).pvalue:.3f}"
    print(f"{k:34s} LOGO per-game AUC {pg[k].mean():.3f} AP {average_precision_score(dev.lie, oof[k]):.3f} | "
          f"test AUC {roc_auc_score(te.lie, p):.3f} AP {average_precision_score(te.lie, p):.3f} |{w}")
