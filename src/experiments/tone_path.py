"""TONE-CHANGE version of sent_path.py: every score is replaced by (score - mean of the speaker's last 5 messages in this chat).
Does the sentiment PATH of one two-player conversation (up to now) reveal lies?  A GRU reads one conversation, message by message.
Each step: who wrote it (me = sender of the judged message / them), new-season flag, and (optionally) 8 sentiment scores. No future messages.
rhythm = same GRU without sentiment (control).  message = text of the current message only (TF-IDF -> SVD) + its length."""
import sys, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.decomposition import TruncatedSVD; from sklearn.feature_extraction.text import TfidfVectorizer; from sklearn.metrics import roc_auc_score
torch.set_num_threads(1); K, N = int(sys.argv[1]), int(sys.argv[2])
d = pd.read_csv("out/features_llm.csv", keep_default_na=False).sort_values(["conv_id", "pos"]).reset_index(drop=True)
y, g, te = d.lie.values.astype(int), d.game_id.values, (d.split == "test").values
S = d[["vader_neg","vader_neu","vader_pos","vader_compound","rob_neg","rob_neu","rob_pos","rob_score"]].values.astype(np.float32); L = d[["loglen"]].values.astype(np.float32)
_c = ["vader_neg","vader_neu","vader_pos","vader_compound","rob_neg","rob_neu","rob_pos","rob_score"]
_o = [d.conv_id, d.speaker]
S = np.column_stack([(d[c].astype(float) - d[c].astype(float).groupby(_o).transform(lambda x: x.shift().rolling(5, min_periods=1).mean())).fillna(0).values for c in _c]).astype(np.float32)
turn = (d.season + d.year.astype(str)); new = ((turn != turn.groupby(d.conv_id).shift()) & (d.pos > d.groupby("conv_id").pos.transform("min"))).values.astype(np.float32)
SEQ = [(x.index.values, (x.speaker == p).values) for _, x in d.groupby("conv_id") for p in x.speaker.unique()]
# config: (GRU input, use text, use current sentiment directly)
CFG = {"tone_now": (None, 0, 1), "tone_path": ("s", 0, 1), "pure_tone": ("p", 0, 1), "message+tone_path": ("s", 1, 1)}
EP = (5, 10, 20, 30)
class Net(nn.Module):
    def __init__(s, c):
        super().__init__(); s.c = c; n = 0
        if c[0]: s.gru = nn.GRU({"s": 11, "p": 8, "r": 3}[c[0]], 32, batch_first=True); n += 32
        n += (201 if c[1] else 0) + (8 if c[2] else 0); s.out = nn.Sequential(nn.Dropout(.3), nn.Linear(n, 32), nn.ReLU(), nn.Dropout(.3), nn.Linear(32, 1))
    def forward(s, b):
        x, q, k = b["x"], b["row"], b["k"]; f = []
        if s.c[0]: f.append(s.gru(x if s.c[0] == "s" else x[..., 3:] if s.c[0] == "p" else x[..., :3])[0][k])
        if s.c[1]: f.append(s.T[q])
        if s.c[2]: f.append(s.S[q])
        return s.out(torch.cat(f, 1)).squeeze(-1)
def batches(seqs, Sz):
    seqs = sorted(seqs, key=lambda q: len(q[0])); B = []
    for a in range(0, len(seqs), 16):
        c = seqs[a:a + 16]; M = max(len(i) for i, _ in c); x = torch.zeros(len(c), M, 11); r, t, row = [], [], []
        for j, (i, me) in enumerate(c):
            x[j, :len(i)] = torch.tensor(np.column_stack([me, ~me, new[i], Sz[i]]).astype(np.float32)); w = np.where(me)[0]; r += [j] * len(w); t += list(w); row += list(i[w])
        B.append(dict(x=x, k=(torch.tensor(r), torch.tensor(t)), row=torch.tensor(row)))
    return B
folds = [(f"g{q}", (g != q) & ~te, g == q) for q in np.unique(g[~te])] + [("test", ~te, te)]
for fi, (name, tr, ev) in enumerate(folds):
    if fi % N != K: continue
    z = lambda a: ((a - a[tr].mean(0)) / (a[tr].std(0) + 1e-6)).astype(np.float32); Sz = z(S)
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit(d.text[tr]); X = v.transform(d.text); T = TruncatedSVD(200, random_state=0).fit(X[np.where(tr)[0]]).transform(X)
    T = torch.tensor(np.column_stack([z(T) , z(L)])); St = torch.tensor(Sz); Y = torch.tensor(y, dtype=torch.float32)
    A = batches([q for q in SEQ if tr[q[0][0]]], Sz); E = batches([q for q in SEQ if ev[q[0][0]]], Sz); w1 = float((y[tr] == 0).sum() / y[tr].sum()); per = tr.sum() / len(A)
    for cn, c in CFG.items():
        P = {e: np.zeros(len(d)) for e in EP}
        for sd in range(3):
            torch.manual_seed(sd); rng = np.random.default_rng(sd); net = Net(c); net.T, net.S = T, St; o = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=.05)
            for ep in range(1, max(EP) + 1):
                net.train()
                for b in rng.permutation(len(A)):
                    b = A[b]; l = nn.functional.binary_cross_entropy_with_logits(net(b), Y[b["row"]], pos_weight=torch.tensor(w1), reduction="sum") / (2 * per)
                    o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); o.step()
                if ep in EP:
                    net.eval()
                    with torch.no_grad():
                        for b in E: P[ep][b["row"].numpy()] += net(b).sigmoid().numpy() / 3
        for e in EP: np.save(f"out/sp_{cn}_{name}_{e}.npy", P[e][ev].astype(np.float32))
        print(name, cn, {e: round(roc_auc_score(y[ev], P[e][ev]), 3) for e in EP}, flush=True)
