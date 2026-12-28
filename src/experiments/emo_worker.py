import glob, json, math, os, sys, time, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score as AUC
MODE, K, N = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); W = os.environ['CS_W']; IN = os.environ['CS_I']; SM = 'CS_SMOKE' in os.environ; cuda = torch.cuda.is_available()
M = {'base': 'FacebookAI/roberta-base', 'emo': 'SamLowe/roberta-base-go_emotions', 'strong': 'siebert/sentiment-roberta-large-english'}
if SM: M = {k: os.environ['CS_SMOKE'] for k in M}
d = pd.read_csv(glob.glob(f'{IN}/**/features_llm.csv', recursive=True)[0], keep_default_na=False).sort_values(['conv_id', 'pos']).reset_index(drop=True)
y, g, te, val = d.lie.values.astype(int), d.game_id.values, (d.split == 'test').values, (d.split == 'val').values; dg = [int(q) for q in np.unique(g[~te])]
OLD = ['vader_neg', 'vader_neu', 'vader_pos', 'vader_compound', 'rob_neg', 'rob_neu', 'rob_pos', 'rob_score']; nw = d.text.str.split().str.len().values
if MODE == 'score':
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    out = {}
    for k in ('emo', 'strong'):
        tok = AutoTokenizer.from_pretrained(M[k]); m = AutoModelForSequenceClassification.from_pretrained(M[k]).eval(); m = m.cuda() if cuda else m
        o = np.argsort(-d.text.str.len().values, kind='stable'); z = np.zeros((len(d), m.config.num_labels), np.float32)
        with torch.no_grad():
            for b in range(0, len(o), 64):
                q = o[b:b + 64]; t = tok(list(d.text.values[q]), padding=True, truncation=True, max_length=256, return_tensors='pt').to(m.device); z[q] = m(**t).logits.float().cpu().numpy()
        print(k, M[k], z.shape, m.config.id2label, flush=True)
        if k == 'strong': out['strong_logodds'] = z[:, 1] - z[:, 0]
        else: out.update({'emo_' + str(m.config.id2label[j]): z[:, j] for j in range(z.shape[1])})
    pd.concat([d[['conv_id', 'pos']], pd.DataFrame(out)], axis=1).to_csv(f'{W}/emotion_scores.csv', index=False); sys.exit()
E = pd.read_csv(f'{W}/emotion_scores.csv'); assert (E.conv_id.values == d.conv_id.values).all() and (E.pos.values == d.pos.values).all()
EM = [c for c in E if c.startswith('emo_')]; sg = lambda a: 1 / (1 + np.exp(-a))
SET = {'old': d[OLD].values.astype(np.float32), 'strong': np.column_stack([E.strong_logodds, sg(E.strong_logodds)]).astype(np.float32), 'emo': E[EM].values.astype(np.float32), None: np.zeros((len(d), 0), np.float32)}
turn = d.season + d.year.astype(str); first = d.groupby('conv_id').pos.transform('min'); new = ((turn != turn.groupby(d.conv_id).shift()) & (d.pos > first)).values.astype(np.float32)
start = d.groupby('conv_id').pos.transform('size').index - d.groupby('conv_id').cumcount().values; spk = d.speaker.values
z = lambda a, tr: ((a - a[tr].mean(0)) / (a[tr].std(0) + 1e-6)).astype(np.float32)
def seed(s): np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
bins = np.zeros(len(d), int)
for m_ in (te, ~te): bins[m_] = pd.qcut(pd.Series(nw[m_]).rank(method='first'), 5, labels=False).values
if MODE == 'gru':      # small CPU model, same as the local experiment: sentiment path (+ TF-IDF of the current message)
    from sklearn.decomposition import TruncatedSVD; from sklearn.feature_extraction.text import TfidfVectorizer
    torch.set_num_threads(1); L = d[['loglen']].values.astype(np.float32); SEQ = [(x.index.values, (x.speaker == p).values) for _, x in d.groupby('conv_id') for p in x.speaker.unique()]
    CFG = {f'{a}_{k}': (k, a) for k in ('strong', 'emo') for a in ('now', 'pure', 'path', 'message+path')}; EP = (5, 10, 20, 30) if not SM else (1, 2)
    class G(nn.Module):
        def __init__(s, a, n):
            super().__init__(); s.a = a; f = n + (32 if a != 'now' else 0) + (201 if '+' in a else 0)
            if a != 'now': s.gru = nn.GRU(n if a == 'pure' else n + 3, 32, batch_first=True)
            s.out = nn.Sequential(nn.Dropout(.3), nn.Linear(f, 32), nn.ReLU(), nn.Dropout(.3), nn.Linear(32, 1))
        def forward(s, b):
            f = [s.S[b['row']]]
            if s.a != 'now': f.append(s.gru(b['x'][..., 3:] if s.a == 'pure' else b['x'])[0][b['k']])
            if '+' in s.a: f.append(s.T[b['row']])
            return s.out(torch.cat(f, 1)).squeeze(-1)
    def batches(q, S):
        q = sorted(q, key=lambda c: len(c[0])); B = []
        for a in range(0, len(q), 16):
            c = q[a:a + 16]; x = torch.zeros(len(c), max(len(i) for i, _ in c), 3 + S.shape[1]); r, t, w = [], [], []
            for j, (i, me) in enumerate(c): x[j, :len(i)] = torch.tensor(np.column_stack([me, ~me, new[i], S[i]]).astype(np.float32)); p = np.where(me)[0]; r += [j] * len(p); t += list(p); w += list(i[p])
            B.append(dict(x=x, k=(torch.tensor(r), torch.tensor(t)), row=torch.tensor(w)))
        return B
    folds = [(f'g{q}', (g != q) & ~te, g == q) for q in dg] + [('test', ~te, te)]
    for fi, (name, tr, ev) in enumerate(folds):
        if fi % N != K: continue
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit(d.text[tr]); X = v.transform(d.text); T = TruncatedSVD(200, random_state=0).fit(X[np.where(tr)[0]]).transform(X)
        T = torch.tensor(np.column_stack([z(T, tr), z(L, tr)])); Y = torch.tensor(y, dtype=torch.float32); w1 = torch.tensor(float((y[tr] == 0).sum() / y[tr].sum()))
        for cn, (k, a) in CFG.items():
            S = z(SET[k], tr); A = batches([q for q in SEQ if tr[q[0][0]]], S); V = batches([q for q in SEQ if ev[q[0][0]]], S); per = tr.sum() / len(A); P = {e: np.zeros(len(d)) for e in EP}
            for sd in range(3):
                seed(sd); net = G(a, S.shape[1]); net.S, net.T = torch.tensor(S), T; o = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=.05); rng = np.random.default_rng(sd)
                for ep in range(1, max(EP) + 1):
                    net.train()
                    for b in rng.permutation(len(A)): b = A[b]; l = nn.functional.binary_cross_entropy_with_logits(net(b), Y[b['row']], pos_weight=w1, reduction='sum') / (2 * per); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); o.step()
                    if ep in EP:
                        net.eval()
                        with torch.no_grad():
                            for b in V: P[ep][b['row'].numpy()] += net(b).sigmoid().numpy() / 3
            for e in EP: np.save(f'{W}/p/gru_{cn}_{name}_{e}.npy', P[e][ev].astype(np.float32))
            print(name, cn, {e: round(AUC(y[ev], P[e][ev]), 3) for e in EP}, flush=True)
if MODE == 'roberta':  # RoBERTa reads ONLY the current message; a GRU reads the path of the whole conversation up to that message
    from transformers import AutoModel, AutoTokenizer
    dev = torch.device('cuda' if cuda else 'cpu'); tok = AutoTokenizer.from_pretrained(M['base']); IDS = [tok.cls_token_id if tok.cls_token_id is not None else 0]; I = [IDS + q[:200] + [tok.sep_token_id or 2] for q in tok(list(d.text), add_special_tokens=False)['input_ids']]
    sd_ = pd.to_numeric(d.score_delta).values; BF = np.column_stack([sd_ > 4, sd_ < -4, d.loglen.astype(float)]).astype(np.float32); PATH = {'msg': '-', 'rhythm': None, 'old': 'old', 'strong': 'strong', 'emo': 'emo'}; EPOCHS = 1 if SM else 6
    class R(nn.Module):
        def __init__(s, n):
            super().__init__(); s.enc = AutoModel.from_pretrained(M['base']); h = s.enc.config.hidden_size; s.gru = nn.GRU(n + 3, 32, batch_first=True) if n is not None else None; s.drop = nn.Dropout(.1); s.head = nn.Linear(h + 3 + (32 + n if n is not None else 0), 2)
        def forward(s, b):
            with torch.autocast(dev.type, dtype=torch.float16, enabled=cuda): h = s.enc(input_ids=b['ids'], attention_mask=b['mask']).last_hidden_state[:, 0]
            f = [s.drop(h.float()), b['f']]
            if s.gru is not None: f += [s.drop(s.gru(b['x'])[0][torch.arange(len(h), device=dev), b['n'] - 1]), b['s']]
            return s.head(torch.cat(f, 1))
    def coll(q, F, S):
        L = max(len(I[i]) for i in q); ids = torch.full((len(q), L), tok.pad_token_id or 1); mask = torch.zeros((len(q), L), dtype=torch.long)
        for j, i in enumerate(q): ids[j, :len(I[i])] = torch.tensor(I[i]); mask[j, :len(I[i])] = 1
        b = dict(ids=ids, mask=mask, f=torch.tensor(F[q]), y=torch.tensor(y[q]))
        if S is not None:
            n = np.array([i - start[i] + 1 for i in q]); x = np.zeros((len(q), n.max(), 3 + S.shape[1]), np.float32)
            for j, i in enumerate(q): c = slice(start[i], i + 1); me = spk[c] == spk[i]; x[j, :n[j]] = np.column_stack([me, ~me, new[c], S[c]])
            b.update(x=torch.tensor(x), n=torch.tensor(n), s=torch.tensor(S[q]))
        return {k: v.to(dev) for k, v in b.items()}
    def pred(net, r, F, S):
        net.eval(); o = r[np.argsort([len(I[i]) for i in r])]; p = np.zeros(len(d))
        with torch.no_grad():
            for b in range(0, len(o), 64): p[o[b:b + 64]] = net(coll(o[b:b + 64], F, S)).softmax(1)[:, 1].cpu().numpy()
        return p[r]
    def run(cfg, s, tr, va, ev, tag):
        f = f'{W}/p/rob_{tag}.npz'
        if os.path.exists(f): return
        seed(s); rng = np.random.default_rng(s); t0 = time.time(); F = z(BF, tr); S = None if cfg == 'msg' else (z(SET[PATH[cfg]], tr) if PATH[cfg] else SET[None]); net = R(None if S is None else S.shape[1]).to(dev)
        lies, truths = tr[y[tr] == 1], tr[y[tr] == 0]
        if SM: lies, truths, va = lies[:8], truths[:40], va[:200] if len(set(y[va[:200]])) == 2 else va
        nt = 3 * len(lies); steps = EPOCHS * math.ceil((nt + len(lies)) / 16); enc = [p for n, p in net.named_parameters() if n.startswith('enc.')]; oth = [p for n, p in net.named_parameters() if not n.startswith('enc.')]
        o = torch.optim.AdamW([dict(params=enc, lr=2e-5), dict(params=oth, lr=1e-3)], weight_decay=.01); sch = torch.optim.lr_scheduler.LambdaLR(o, lambda k: min((k + 1) / (.1 * steps), max(0., (steps - k) / (.9 * steps)))); sc = torch.amp.GradScaler(enabled=cuda); w = torch.tensor([2 / 3, 2.], device=dev); best = (-1,)
        for ep in range(EPOCHS):
            r = np.concatenate([lies, rng.choice(truths, nt, False)]); rng.shuffle(r); net.train()
            for b in range(0, len(r), 16):
                b = coll(r[b:b + 16], F, S); l = nn.functional.cross_entropy(net(b), b['y'], weight=w); o.zero_grad(); sc.scale(l).backward(); sc.unscale_(o); nn.utils.clip_grad_norm_(net.parameters(), 1.); sc.step(o); sc.update(); sch.step()
            pv = pred(net, va, F, S); a = average_precision_score(y[va], pv)
            if a > best[0]: best = (a, pv, pred(net, ev, F, S), ep + 1)
        np.savez(f, val=best[1], ev=best[2]); print(f'{tag}: best epoch {best[3]} val AP {best[0]:.3f} AUC {AUC(y[ev], best[2]):.3f} ({time.time() - t0:.0f}s)', flush=True); del net; torch.cuda.empty_cache()
    ix = lambda m: np.where(m)[0]; J = []
    for s in range(5): J += [(c, s, ix(~te & ~val), ix(val), ix(te), f'{c}_test_s{s}') for c in PATH]
    G_ = [(c, 0, ix(~te & (g != q) & (g != dg[(k + 1) % 10])), ix(g == dg[(k + 1) % 10]), ix(g == q), f'{c}_g{q}') for k, q in enumerate(dg) for c in PATH]; J = J[:5] + G_ + J[5:]
    if SM: J = J[:5] + G_[:5]
    for j in J[K::N]: run(*j)
if MODE == 'report':
    from scipy.stats import wilcoxon
    pd.set_option('display.width', 220); T = []
    for c in EM + ['strong_logodds']: a = np.array([AUC(y[g == q], E[c][g == q]) for q in dg]); T.append((c, a.mean(), (a > .5).sum(), AUC(y[te], E[c][te]), sg(E[c]).mean()))
    print('=== one score of the current message alone: AUC (0.5 = useless) ===\n' + pd.DataFrame(T, columns=['score', 'dev_auc', 'games_above_half', 'test_auc', 'mean_prob']).sort_values('dev_auc').round(3).to_string(index=False))
    def binauc(p, m): return np.average([AUC(y[m & (bins == b)], p[m & (bins == b)]) for b in range(5)])
    conv = [v.index.to_numpy() for _, v in d[te].groupby('conv_id')]; r = np.random.default_rng(0); B = [np.concatenate([conv[k] for k in r.integers(0, len(conv), len(conv))]) for _ in range(1000)]; GA, F = {}, {}
    for c in ['msg', 'rhythm', 'old', 'strong', 'emo']:
        fs = [f'{W}/p/rob_{c}_g{q}.npz' for q in dg]; ts = sorted(glob.glob(f'{W}/p/rob_{c}_test_s*.npz'))
        if not ts or not all(map(os.path.exists, fs)): print('roberta', c, 'incomplete'); continue
        p = np.full(len(d), np.nan)
        for q, f in zip(dg, fs): u = np.load(f)['ev']; p[g == q] = (u - u.mean()) / u.std()
        GA['rob_' + c] = np.array([AUC(y[g == q], p[g == q]) for q in dg]); s = [np.load(f) for f in ts]; one = [AUC(y[te], q['ev']) for q in s]; p[te] = np.mean([q['ev'] for q in s], 0); v = np.mean([q['val'] for q in s], 0)
        cut = max(np.quantile(v, np.linspace(.5, .999, 120)), key=lambda t: f1_score(y[val], v >= t, average='macro')); h = p[te] >= cut; F['rob_' + c] = p
        print(f'RoBERTa {c:7s} dev AUC {GA["rob_" + c].mean():.3f} binAUC {binauc(p, ~te):.3f} | test ({len(s)} seeds) AUC {AUC(y[te], p[te]):.3f} seeds {np.mean(one):.3f}+-{np.std(one):.3f} binAUC {binauc(p, te):.3f} AP {average_precision_score(y[te], p[te]):.3f} macro {100 * f1_score(y[te], h, average="macro"):.1f} lie {100 * f1_score(y[te], h):.1f}')
    for c in [f'{a}_{k}' for k in ('strong', 'emo') for a in ('now', 'pure', 'path', 'message+path')]:
        EP = sorted({int(f.rsplit('_', 1)[1][:-4]) for f in glob.glob(f'{W}/p/gru_{c}_test_*.npy')})
        try: X = {e: np.array([AUC(y[g == q], np.load(f'{W}/p/gru_{c}_g{q}_{e}.npy')) for q in dg]) for e in EP}; b = max(EP, key=lambda e: X[e].mean())
        except Exception: print('gru', c, 'incomplete'); continue
        GA[c] = np.array([X[max(EP, key=lambda e: np.delete(X[e], i).mean())][i] for i in range(10)]); p = np.full(len(d), np.nan); p[te] = np.load(f'{W}/p/gru_{c}_test_{b}.npy'); F[c] = p
        for q in dg: u = np.load(f'{W}/p/gru_{c}_g{q}_{b}.npy'); p[g == q] = (u - u.mean()) / u.std()
        print(f'small   {c:20s} dev AUC {GA[c].mean():.3f} binAUC {binauc(p, ~te):.3f} | test AUC {AUC(y[te], p[te]):.3f} binAUC {binauc(p, te):.3f}', GA[c].round(3).tolist())
    for a, b in (('rhythm', 'msg'), ('old', 'msg'), ('strong', 'msg'), ('emo', 'msg'), ('old', 'rhythm'), ('strong', 'rhythm'), ('emo', 'rhythm'), ('emo', 'old')):
        a, b = 'rob_' + a, 'rob_' + b
        if a in F and b in F: D = GA[a] - GA[b]; t = [AUC(y[s], F[a][s]) - AUC(y[s], F[b][s]) for s in B if y[s].any()]; print(f'{a} - {b}: dev {D.mean():+.3f} {(D > 0).sum()}/10 p={wilcoxon(D).pvalue:.3f} | test {np.mean(t):+.3f} [{np.percentile(t, 2.5):+.3f}, {np.percentile(t, 97.5):+.3f}]')
