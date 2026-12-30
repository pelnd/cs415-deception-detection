"""Steps 1, 3, 4 promised in the progress report. No look-ahead: only messages up to and including the current one.
T : the report's 13 sender-vs-self tone-change features
R : NEW two-sided tone: sender vs the RECEIVER's recent tone, and change of that imbalance (Niculae et al.)
P : NEW politeness strategies (ConvoKit, Danescu-Niculescu-Mizil et al. 2013)   dP: their change / imbalance"""
import numpy as np, pandas as pd, spacy, os, warnings; warnings.filterwarnings("ignore")
d = pd.read_csv("out/features.csv", keep_default_na=False).sort_values(["conv_id", "pos"]).reset_index(drop=True)
f = "out/politeness_raw.csv"
if not os.path.exists(f):
    from convokit import Corpus, Utterance, Speaker, TextParser, PolitenessStrategies
    us = [Utterance(id=str(i), speaker=Speaker(id=r.speaker), conversation_id="0" if False else str(i), text=r.text or ".") for i, r in enumerate(d.itertuples())]
    c = Corpus(utterances=us); c = TextParser(verbosity=0, spacy_nlp=spacy.load("en_core_web_sm", disable=["ner"])).transform(c)
    c = PolitenessStrategies().transform(c)
    P = pd.DataFrame([c.get_utterance(str(i)).meta["politeness_strategies"] for i in range(len(d))]); P.to_csv(f, index=False)
P = pd.read_csv(f); P.columns = ["pol_" + q.replace("feature_politeness_==", "").replace("==", "").strip("@_").replace(" ", "") for q in P.columns]
P = P.loc[:, (P.mean() > .002) & (P.mean() < .998)].astype(float); print("politeness strategies kept:", P.shape[1])
pos = [c for c in P if any(k in c.lower() for k in ("gratitude", "deference", "greeting", "apolog", "please", "indirect", "haspositive", "hedge", "btw", "subjunctive"))]
neg = [c for c in P if any(k in c.lower() for k in ("direct_question", "directquestion", "directstart", "hasnegative", "factuality", "2nd_person_start", "2ndpersonstart", "please_start", "pleasestart"))]
pos = [c for c in pos if c not in neg]; print("polite:", pos, "\nimpolite:", neg)
P["pol_score"] = P[pos].sum(axis=1) - P[neg].sum(axis=1); d = pd.concat([d, P], axis=1)
X = ["vader_compound", "rob_score", "rob_neu", "pol_score"]
T, R = {}, {}
def put(D, k, i, v): D.setdefault(k, np.zeros(len(d)))[i] = v
allm = {}
for _, g in d.sort_values(["game_id", "abs_idx"]).groupby(["game_id", "speaker"]):
    for x in X: allm.update({(x, i): v for i, v in (g[x] - g[x].shift().expanding().mean()).fillna(0).items()})
for _, g in d.groupby("conv_id", sort=False):
    V = {x: g[x].to_numpy() for x in X}; sp = g.speaker.to_numpy(); ix = g.index.to_numpy()
    for n, i in enumerate(ix):
        me = np.flatnonzero(sp[:n] == sp[n]); you = np.flatnonzero(sp[:n] != sp[n])
        for x in X:
            v = V[x][n]; a = V[x][me[-5:]]; b = V[x][you[-5:]]
            put(T, x + "_prev", i, v - V[x][me[-1]] if len(me) else 0); put(T, x + "_dlg", i, v - a.mean() if len(a) else 0)
            put(T, x + "_z", i, np.clip((v - a.mean()) / a.std(), -5, 5) if len(a) > 1 and a.std() > 1e-6 else 0); put(T, x + "_game", i, allm[x, i])
            put(R, x + "_vs_last", i, v - V[x][you[-1]] if len(you) else 0); put(R, x + "_vs_recv5", i, v - b.mean() if len(b) else 0)
            now = (np.append(a[-4:], v).mean() - b.mean()) if len(b) else 0; put(R, x + "_balance", i, now)
            old = V[x][me[:-4]].mean() - V[x][you[:-5]].mean() if len(me) > 4 and len(you) > 5 else now; put(R, x + "_balance_shift", i, now - old)
T, R = pd.DataFrame(T).add_prefix("T_"), pd.DataFrame(R).add_prefix("R_"); d = pd.concat([d, T, R], axis=1)
d["T_has_prev"] = (d.groupby(["conv_id", "speaker"]).cumcount() > 0).astype(float)
d.to_csv("out/features_promised.csv", index=False); print("saved", d.shape)
