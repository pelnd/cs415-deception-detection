# README steps 27, 28, 30: (27) RoBERTa + new length-free tone change, no sentiment  (28) RoBERTa with a longer context  (30) LSTM over the conversation
import glob, os, shutil, subprocess, sys, time
IN, W = os.environ.get('CS_IN', '/kaggle/input'), os.environ.get('CS_OUT', '/kaggle/working'); C = '/tmp/cs415p'; os.makedirs(C, exist_ok=True)
def one(p): h = glob.glob(f'{IN}/**/{p}', recursive=True); assert h, p + ' not found'; return h[0]
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'vaderSentiment', 'transformers>=4.56'], check=False)
FEAT = r'''
import os, sys, numpy as np, pandas as pd, spacy, torch
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
d = pd.read_csv(sys.argv[1], keep_default_na=False).sort_values(["conv_id", "pos"]).reset_index(drop=True); sia = SentimentIntensityAnalyzer(); w = d.text.str.split().str.len().clip(lower=1)
c = np.array([sia.polarity_scores(t)["compound"] for t in d.text]); d["vader_pw"] = c * np.sqrt(15 / (1 - c ** 2)) / w
nlp = spacy.blank("en"); nlp.add_pipe("sentencizer"); S = [(i, t) for i, doc in enumerate(nlp.pipe(d.text, batch_size=256)) for t in ([s.text.strip() for s in doc.sents if s.text.strip()] or [d.text[i]])]
name = os.environ.get("CS_SENT", "cardiffnlp/twitter-roberta-base-sentiment-latest"); dev = "cuda" if torch.cuda.is_available() else "cpu"
if name == "none": lab = np.random.default_rng(0).integers(0, 3, len(S))
else:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name); m = AutoModelForSequenceClassification.from_pretrained(name).to(dev).eval(); assert [m.config.id2label[i].lower() for i in range(3)] == ["negative", "neutral", "positive"]
    T = [" ".join("@user" if x.startswith("@") and len(x) > 1 else "http" if x.startswith("http") else x for x in t.split()) for _, t in S]; order = np.argsort([len(t) for t in T]); lab = np.empty(len(T), int)
    with torch.no_grad():
        for b in range(0, len(T), 64): q = order[b:b + 64]; lab[q] = m(**tok([T[j] for j in q], padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)).logits.argmax(-1).cpu().numpy()
d["pos_share"] = pd.Series(lab == 2).groupby([i for i, _ in S]).mean().reindex(range(len(d))).values
turn = d.year.astype(int) * 3 + d.season.map({"Spring": 0, "Fall": 1, "Winter": 2}).astype(int)
for x in ("vader_pw", "pos_share"):                    # hist / season / imbalance exactly as in notebook 24
    out = np.full((len(d), 3), np.nan)
    for _, q in d.groupby("conv_id", sort=False):       # one conversation = the two directions of one pair, in time order
        P, Q = {}, {}
        for i in q.index:
            s, r, k, v = d.speaker[i], d.receiver[i], turn[i], d[x][i]; ps, pn = P.get(s, (0., 0)); ss, sn = Q.get((s, k), (0., 0)); this = (ss + v) / (sn + 1)
            if pn: out[i, 0] = v - ps / pn
            if pn - sn > 0: out[i, 1] = this - (ps - ss) / (pn - sn)
            rs, rn = Q.get((r, k), (0., 0))
            if rn: out[i, 2] = this - rs / rn
            P[s] = (ps + v, pn + 1); Q[s, k] = (ss + v, sn + 1)
    for j, n in enumerate(("hist", "season", "imbalance")): d[f"N_{x}_{n}"] = np.nan_to_num(out[:, j]); d[f"N_has_{n}"] = np.isfinite(out[:, j]) * 1.
from sklearn.metrics import roc_auc_score
dv = (d.split != "test").values; y = d.lie.astype(int).values
for n in [q for q in d if q.startswith("N_") and "has" not in q]: h = (d["N_has_" + n.rsplit("_", 1)[1]] > 0).values; print(n, "AUC development", round(roc_auc_score(y[dv & h], d[n][dv & h]), 3), "test", round(roc_auc_score(y[~dv & h], d[n][~dv & h]), 3), "messages with a value", round(h.mean(), 3))
d.to_csv(sys.argv[2], index=False)
'''
open(f'{C}/feat.py', 'w').write(FEAT); s = open(one('roberta_soz.py')).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
rep('"tone": SENT_F + TONE_F,', '"tone": SENT_F + TONE_F, "newtone": [c for c in d.columns if c.startswith("N_")],'); rep('"--seeds", nargs="+"', '"--seeds", nargs="*"')
rep('ap.add_argument("--msg_len"', 'ap.add_argument("--ctx", type=int, default=5)\nap.add_argument("--msg_len"'); rep('max(0, i - 5):i', 'max(0, i - args.ctx):i'); open(f'{C}/rob.py', 'w').write(s)
LSTM = r'''
# word LSTM -> message vector -> conversation LSTM (left to right, so no future messages) -> lie?   "msg" = the same model without the conversation LSTM
import json, os, sys, time, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from scipy.stats import wilcoxon
from transformers import AutoModel, AutoTokenizer
O = sys.argv[2]; os.makedirs(O, exist_ok=True); NAME = os.environ.get("CS_MODEL") or "FacebookAI/roberta-base"; EP = int(os.environ.get("CS_EP", 12)); dev = "cuda" if torch.cuda.is_available() else "cpu"
d = pd.read_csv(sys.argv[1], keep_default_na=False).sort_values(["conv_id", "pos"]).reset_index(drop=True); y = d.lie.astype(int).values; g = d.game_id.values; te = (d.split == "test").values
tok = AutoTokenizer.from_pretrained(NAME); ids = [t[:100] or [tok.unk_token_id or 3] for t in tok(list(d.text), add_special_tokens=False)["input_ids"]]; EMB = AutoModel.from_pretrained(NAME).get_input_embeddings().weight.detach().float()
turn = d.season + d.year.astype(str); sd = pd.to_numeric(d.score_delta).values; first = d.groupby("conv_id").speaker.transform("first")
F = np.column_stack([sd > 4, sd < -4, d.loglen.astype(float), d.speaker == first, turn != turn.groupby(d.conv_id).shift()]).astype(np.float32); F[:, 2] = (F[:, 2] - F[~te, 2].mean()) / F[~te, 2].std(); conv = [q.index.to_numpy() for _, q in d.groupby("conv_id", sort=False)]
class Net(nn.Module):
    def __init__(s, ctx):
        super().__init__(); s.e = nn.Embedding.from_pretrained(EMB, freeze=True); s.w = nn.LSTM(EMB.shape[1], 100, batch_first=True, bidirectional=True); s.c = nn.LSTM(205, 200, batch_first=True) if ctx else None; s.o = nn.Linear(205 + (200 if ctx else 0), 1); s.p = nn.Dropout(.3)
    def forward(s, rows):
        n = torch.tensor([len(ids[i]) for i in rows]); X = torch.zeros(len(rows), int(n.max()), dtype=torch.long)
        for k, i in enumerate(rows): X[k, :len(ids[i])] = torch.tensor(ids[i])
        h, _ = s.w(nn.utils.rnn.pack_padded_sequence(s.p(s.e(X.to(dev))), n, batch_first=True, enforce_sorted=False)); h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, padding_value=-1e4); v = torch.cat([s.p(h.max(1).values), torch.tensor(F[rows]).to(dev)], 1)
        return s.o(torch.cat([v, s.p(s.c(v[None])[0][0])], 1) if s.c is not None else v)[:, 0]
def run(tag, kind, seed, trg, vg, eg):
    f = f"{O}/{tag}.npz"
    if os.path.exists(f): return
    t0 = time.time(); torch.manual_seed(seed); r = np.random.default_rng(seed); net = Net(kind == "ctx").to(dev); opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-3, weight_decay=.01)
    A = [c for c in conv if g[c[0]] in trg]; tr = np.isin(g, list(trg)); pw = torch.tensor((tr & (y == 0)).sum() / (tr & (y == 1)).sum(), dtype=torch.float32).to(dev); best = (-1,)
    def pred(gs):
        net.eval(); p = np.zeros(len(d))
        with torch.no_grad():
            for c in conv:
                if g[c[0]] in gs: p[c] = net(c).cpu().numpy()
        return p[np.isin(g, list(gs))]
    for ep in range(EP):
        net.train(); L = 0; opt.zero_grad(); k = 0
        for j in r.permutation(len(A)):
            c = A[j]; loss = nn.functional.binary_cross_entropy_with_logits(net(c), torch.tensor(y[c], dtype=torch.float32).to(dev), pos_weight=pw, reduction="sum") / 64; loss.backward(); k += len(c)
            if k >= 128: nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); opt.zero_grad(); k = 0
        v = pred(vg); a = average_precision_score(y[np.isin(g, list(vg))], v)
        if a > best[0]: best = (a, v, pred(eg), ep + 1)
    np.savez(f, val=best[1], ev=best[2]); print(tag, "epoch", best[3], "val AP", round(best[0], 3), "AUC", round(roc_auc_score(y[np.isin(g, list(eg))], best[2]), 3), f"({time.time() - t0:.0f}s)", flush=True)
G = sorted(set(g[~te])); V = sorted(set(g[(d.split == "val").values])); T = sorted(set(g[te])); R = {}
SEEDS = range(int(os.environ.get("CS_SEEDS", 5)))
for kind in ("msg", "ctx"):
    for s in SEEDS: run(f"lstm_{kind}_s{s}", kind, s, set(G) - set(V), set(V), set(T))
    for k, q in enumerate(G): v = G[(k + 1) % len(G)]; run(f"lstm_{kind}_g{q}", kind, 0, set(G) - {q, v}, {v}, {q})
    Z = [np.load(f"{O}/lstm_{kind}_s{s}.npz") for s in SEEDS]; sg = lambda x: 1 / (1 + np.exp(-x)); one = []
    def f1s(v, p): yv = y[np.isin(g, V)]; c = max(np.quantile(v, np.linspace(.5, .999, 120)), key=lambda c: f1_score(yv, v >= c, average="macro")); h = p >= c; return 100 * f1_score(y[te], h, average="macro"), 100 * f1_score(y[te], h), int(h.sum()), int((h & (y[te] == 1)).sum())
    for z in Z: one.append(f1s(sg(z["val"]), sg(z["ev"]))[:2])
    p = np.mean([sg(z["ev"]) for z in Z], 0); R[kind] = np.array([roc_auc_score(y[g == q], np.load(f"{O}/lstm_{kind}_g{q}.npz")["ev"]) for q in G])
    print("LSTM", kind, "| development AUC", R[kind].mean().round(3), R[kind].round(3).tolist(), "| test AUC", round(roc_auc_score(y[te], p), 3), "| ensemble macro, lie, flagged, caught", np.round(f1s(np.mean([sg(z["val"]) for z in Z], 0), p), 1), "| single mean", np.mean(one, 0).round(1), "std", np.std(one, 0, ddof=1).round(1), flush=True)
D = R["ctx"] - R["msg"]; print("LSTM ctx - msg", D.mean().round(3), int((D > 0).sum()), "p", round(wilcoxon(D).pvalue, 3))
'''
open(f'{C}/lstm.py', 'w').write(LSTM); ENV = lambda q: {**os.environ, 'CUDA_VISIBLE_DEVICES': str(q), 'PYTHONUNBUFFERED': '1', 'TOKENIZERS_PARALLELISM': 'false'}
def sh(c, q=0): r = subprocess.run(f'{sys.executable} {c}', shell=True, cwd=C, env=ENV(q), capture_output=True, text=True); print(c[:90], '->', r.returncode, r.stdout[-1500:], r.stderr[-1500:] if r.returncode else '', flush=True); return r.returncode
if sh(f'feat.py {one("features_promised.csv")} new.csv'): raise SystemExit('features failed')
M = os.environ.get('CS_MODEL', ''); X = os.environ.get('CS_EXTRA', ''); R = 'rob.py --data new.csv' + (f' --model {M}' if M else ''); LONG = '--ctx 20 --max_len ' + os.environ.get('CS_LEN', '512')
if sh(f'{R} --smoke --epochs 1 --seeds 0 --configs newtone --out /tmp/chk1') or sh(f'{R} {LONG} --smoke --epochs 1 --seeds 0 --configs base --out /tmp/chk2'): raise SystemExit('short check failed')
t0 = time.time(); J = {0: [f'{R} --out {W}/new --configs newtone --logo newtone', f'lstm.py new.csv {W}/lstm'], 1: [f'{R} {LONG} --out {W}/long --configs base --logo base']}
P = {q: subprocess.Popen(' ; '.join(f'{sys.executable} {c} {X if c.startswith("rob") else ""}' for c in j), shell=True, cwd=C, env=ENV(q), stdout=open(f'{W}/log{q}.txt', 'w'), stderr=subprocess.STDOUT) for q, j in J.items()}; last = 0
while any(p.poll() is None for p in P.values()):
    time.sleep(5)
    if time.time() - last > 900: last = time.time(); print(f'[{(last - t0) / 60:.0f} min]', [open(f'{W}/log{q}.txt', errors='ignore').read().strip().split('\n')[-1][:120] for q in P], flush=True)
for q in P: t = open(f'{W}/log{q}.txt', errors='ignore').read(); print('=====', q, P[q].poll()); print('\n'.join(x for x in t.split('\n') if ' epoch ' not in x or 'lstm' in x)[-9000:])
print('DONE', round((time.time() - t0) / 60), 'min')
