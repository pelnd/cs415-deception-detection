# Final analysis, CPU only: (1) models vs the human receivers, (2) how many of the most suspicious messages are lies, (3) combining models
import glob, os, shutil, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score as AUC
from scipy.stats import wilcoxon
IN, OUT = os.environ.get('CS_IN', '/kaggle/input'), os.environ.get('CS_OUT', '/kaggle/working'); pd.set_option('display.width', 250); pd.set_option('display.max_columns', 50)
find = lambda p: sorted(glob.glob(f'{IN}/**/{p}', recursive=True))
for f in find('api_gemma*_nothink.jsonl')[:1]: shutil.copy(f, OUT); print('saved', os.path.basename(f), sum(1 for _ in open(f)))
d = pd.read_csv(find('features_llm.csv')[0], keep_default_na=False).sort_values(['conv_id', 'pos']).reset_index(drop=True); y, g, te = d.lie.values.astype(int), d.game_id.values, (d.split == 'test').values; dg = np.unique(g[~te])
Q = pd.read_csv(find('Qwen3-4B_predictions.csv')[0]); assert (Q.conv_id.values == d.conv_id.values).all() and (Q.pos.values == d.pos.values).all() and (Q.lie.values == y).all()
def norm(p):          # standardise inside each development game and inside the test set, without labels
    p = p.astype(float).copy()
    for m in [g == q for q in dg] + [te]:
        if np.isfinite(p[m]).all(): p[m] = (p[m] - p[m].mean()) / (p[m].std() + 1e-9)
    return p
X = {'length+power': norm(Q['length+power (no LLM)'].values), 'LLM reading, message': norm(Q['msg'].values), 'LLM reading, history': norm(Q['full'].values)}
for c in ('base', 'social'):
    p = np.full(len(d), np.nan)
    for q in dg: p[g == q] = np.load(find(f'cs415_soz/logo_{c}_g{q}_test.npy')[0])
    p[te] = np.load(find(f'cs415_soz/{c}_ensemble_test.npy')[0]); X['RoBERTa ' + c] = norm(p)
for v in ('msg', 'full_moves'):
    f = {os.path.basename(q): q for q in find(f'Qwen3-1.7B_{v}_seed*.npy')}; p = np.mean([norm(np.where(te, np.load(q), np.nan)) for q in f.values()], 0); X['trained LLM, ' + ('message' if v == 'msg' else 'history')] = p; print(v, 'seeds', len(f))
pd.DataFrame(X).assign(conv_id=d.conv_id, pos=d.pos).to_csv(f'{OUT}/all_scores.csv', index=False)
gauc = lambda p: np.array([AUC(y[g == q], p[g == q]) for q in dg])
print('\n=== check ==='); print(pd.DataFrame([(k, gauc(p).mean() if np.isfinite(p).all() else np.nan, AUC(y[te], p[te])) for k, p in X.items()], columns=['model', 'dev_auc', 'test_auc']).round(3).to_string(index=False))
# 3 combinations: fixed list of equal-weight averages, chosen on the development games only
C = {'reading+length': ['LLM reading, history', 'length+power'], 'reading+RoBERTa base': ['LLM reading, history', 'RoBERTa base'], 'reading+RoBERTa social': ['LLM reading, history', 'RoBERTa social'], 'reading+RoBERTa social+length': ['LLM reading, history', 'RoBERTa social', 'length+power']}
for k, v in C.items(): X[k] = norm(np.mean([X[q] for q in v], 0))
conv = [v.index.to_numpy() for _, v in d[te].groupby('conv_id')]; r = np.random.default_rng(0); B = [np.concatenate([conv[k] for k in r.integers(0, len(conv), len(conv))]) for _ in range(2000)]; B = [b for b in B if y[b].any()]
def ci(f): t = np.array([f(b) for b in B]); return f'[{np.nanpercentile(t, 2.5):+.3f}, {np.nanpercentile(t, 97.5):+.3f}]'
def cut(p): v, t = y[~te], p[~te]; return max(np.quantile(t, np.linspace(.5, .999, 200)), key=lambda c: f1_score(v, t >= c, average='macro'))
R = 'LLM reading, history'; rows = []
for k in [R] + list(C):
    D = gauc(X[k]) - gauc(X[R]); h = X[k][te] >= cut(X[k]); rows.append((k, gauc(X[k]).mean(), f'{(D > 0).sum()}/10', wilcoxon(D).pvalue if D.any() else 1, AUC(y[te], X[k][te]), AUC(y[te], X[k][te]) - AUC(y[te], X[R][te]), ci(lambda b: AUC(y[b], X[k][b]) - AUC(y[b], X[R][b])), average_precision_score(y[te], X[k][te]), 100 * f1_score(y[te], h, average='macro'), 100 * f1_score(y[te], h)))
T = pd.DataFrame(rows, columns=['combination', 'dev_auc', 'games_better', 'p', 'test_auc', 'test_gain', 'ci', 'test_ap', 'test_macro', 'test_lie']); print('\n=== 3. combinations (vs LLM reading, history) ===\n' + T.round(3).to_string(index=False)); best = max(C, key=lambda k: gauc(X[k]).mean()); print('chosen on development games:', best)
X['+ trained LLM (exploratory)'] = np.where(te, X[best] + X['trained LLM, history'], np.nan); q = X['+ trained LLM (exploratory)']; h = X['length+power']; print(f'exploratory, test only: {best} + trained LLM: AUC {AUC(y[te], q[te]):.3f} AP {average_precision_score(y[te], q[te]):.3f} | vs length+power {AUC(y[te], q[te]) - AUC(y[te], h[te]):+.3f}', ci(lambda b: AUC(y[b], q[b]) - AUC(y[b], h[b])))
print(f'{best} vs length+power on test {AUC(y[te], X[best][te]) - AUC(y[te], h[te]):+.3f}', ci(lambda b: AUC(y[b], X[best][b]) - AUC(y[b], h[b])))
print('rank correlation of models on test:'); print(pd.DataFrame({k: X[k][te] for k in list(X)[:7]}).corr('spearman').round(2).to_string())
# 1 humans
lab = d.recv_label.astype(str).values; has = np.isin(lab, ['True', 'False']); sus = lab == 'False'; print('\n=== 1. models vs human receivers (only messages the receiver labelled) ===')
for name, m in (('development', ~te & has), ('test', te & has)):
    n = int((sus & m).sum()); L = y[m] == 1; print(f'\n{name}: {m.sum()} messages, {L.sum()} lies ({100 * L.mean():.1f}%). Humans suspected {n}; {(sus & m & (y == 1)).sum()} of these were lies: precision {100 * y[m & sus].mean():.1f}%, recall {100 * sus[m & (y == 1)].mean():.1f}%'); rows = []
    for k, p in X.items():
        if not np.isfinite(p[m]).all(): continue
        i = np.where(m)[0]; top = i[np.argsort(-p[i], kind='stable')[:n]]; f = np.zeros(len(d), bool); f[top] = True; fool = m & (y == 1) & ~sus; seen = m & (y == 1) & sus; tr = m & (y == 0)
        a = lambda s: AUC(np.r_[np.ones(s.sum()), np.zeros(tr.sum())], np.r_[p[s], p[tr]])
        rows.append((k, 100 * y[top].mean(), 100 * f[m & (y == 1)].mean(), int(f[fool].sum()), int(fool.sum()), a(fool), a(seen)))
    print(pd.DataFrame(rows, columns=['model (flags as many as humans)', 'precision%', 'recall%', 'lies_caught_that_fooled_humans', 'of', 'auc_fooling_lies', 'auc_noticed_lies']).round(3).to_string(index=False))
    if name == 'test':
        p = X[best]; hp = lambda b: (lambda b: np.nan if not sus[b].any() else y[b[np.argsort(-p[b], kind='stable')[:sus[b].sum()]]].mean() - y[b[sus[b]]].mean())(b[has[b]]); print('precision, chosen combination - humans:', ci(hp))
print('\n=== 2. share of real lies among the most suspicious N ==='); rows = []
for k, p in X.items():
    o = [k]
    for m in (~te, te):
        i = np.where(m)[0]; j = i[np.argsort(-p[i], kind='stable')] if np.isfinite(p[m]).all() else None
        o += [np.nan if j is None else 100 * y[j[:n]].mean() for n in (20, 50, 100, 200)]
    rows.append(o)
print(f'by chance: development {100 * y[~te].mean():.1f}%, test {100 * y[te].mean():.1f}%'); print(pd.DataFrame(rows, columns=['model'] + [f'{s}@{n}' for s in ('dev', 'test') for n in (20, 50, 100, 200)]).round(1).to_string(index=False))
i = np.where(te & has & (y == 1) & ~sus)[0]; print('\nlies that fooled the receiver but rank highest for the chosen combination:')
for k in i[np.argsort(-X[best][i])][:8]: print(f'* game {g[k]} {d.season[k]} {d.year[k]} {d.speaker[k]}->{d.receiver[k]} (top {100 * (X[best][te] >= X[best][k]).mean():.1f}%):', d.text[k][:220].replace(chr(10), ' '))
print('DONE')
