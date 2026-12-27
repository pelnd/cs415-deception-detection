# Why does even another pair's chat help? (1) add simple timing facts to the message-only model  (2) final comparisons with confidence intervals
import glob, os, sys, numpy as np, pandas as pd, torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from scipy.stats import wilcoxon
IN = os.environ.get('CS_IN', '/kaggle/input'); find = lambda p: sorted(glob.glob(f'{IN}/**/{p}', recursive=True)); pd.set_option('display.width', 250); pd.set_option('display.max_columns', 50); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
d = pd.read_csv(find('features_llm.csv')[0], keep_default_na=False).sort_values(['conv_id', 'pos']).reset_index(drop=True); src = open(find('colab_llm_history.py')[0]).read()
exec(src[src.index('# ---------------------------------------------------------------- numeric features'):src.index('evaluate("length+power')])
# timing facts, all known when the message is sent
c = d.groupby('conv_id'); turn = d.season + d.year.astype(str); new = (turn != turn.groupby(d.conv_id).shift()).astype(int)
d['t_pos'] = np.log1p(c.cumcount()); d['t_own'] = np.log1p(d.groupby(['conv_id', 'speaker']).cumcount()); d['t_turns'] = new.groupby(d.conv_id).cumsum(); d['t_inturn'] = np.log1p(d.groupby(['conv_id', new.groupby(d.conv_id).cumsum()]).cumcount()); d['t_year'] = d.year.astype(int) - 1901
for q in ('Spring', 'Fall', 'Winter'): d['t_' + q] = (d.season == q) * 1.0
d['t_same'] = (d.speaker == c.speaker.shift()) * 1.0; d['t_first'] = (c.cumcount() == 0) * 1.0; TIME = [q for q in d if q.startswith('t_')]
Z = {0: np.zeros((len(d), 1), np.float32)}; evaluate('length+power', Z, BASE); evaluate('length+power+timing', Z, BASE + TIME)
if 'CS_LOCAL' not in os.environ:
    for v in ('msg_w8192', 'other1', 'real'):
        f = np.load([q for q in find(f'Qwen3-4B_{v}.npz') if 'control' in q][0]); st = {int(k): f[k] for k in f.files}; n = v.split('_')[0]; print(n, {k: s.shape for k, s in st.items()}, flush=True)
        evaluate(n, st, BASE); evaluate(n + '+timing', st, BASE + TIME)
    L = pd.read_csv(find('Meta-Llama-3.1-8B-Instruct_predictions.csv')[0]); assert (L.conv_id.values == d.conv_id.values).all() and (L.pos.values == d.pos.values).all()
    for k in ('msg', 'last5', 'full', 'full_moves', 'inbox'): final['Llama ' + k] = L[k].values
R = pd.DataFrame(res); print('\n' + R.round(3).to_string(index=False)); gs = np.unique(games[is_dev]); gm = lambda k: np.array([roc_auc_score(y[games == g], final[k][games == g]) for g in gs])
rng = np.random.default_rng(0); conv = [g.index.to_numpy() for _, g in d[~is_dev].groupby('conv_id')]; B = [np.concatenate([conv[k] for k in rng.integers(0, len(conv), len(conv))]) for _ in range(2000)]; B = [b for b in B if y[b].any()]
for a, b in (('length+power+timing', 'length+power'), ('msg+timing', 'msg'), ('other1', 'msg+timing'), ('real', 'msg+timing'), ('other1+timing', 'msg+timing'), ('real+timing', 'msg+timing'), ('real+timing', 'other1+timing'), ('real', 'length+power'), ('Llama last5', 'Llama msg'), ('Llama full', 'Llama msg'), ('Llama full_moves', 'Llama msg'), ('Llama inbox', 'Llama full_moves'), ('Llama msg', 'length+power'), ('Llama full', 'length+power'), ('Llama full_moves', 'length+power'), ('Llama full', 'real'), ('Llama full', 'length+power+timing')):
    if a in final and b in final: D = gm(a) - gm(b); t = [roc_auc_score(y[s], final[a][s]) - roc_auc_score(y[s], final[b][s]) for s in B]; print(f'{a} - {b}: development {D.mean():+.3f} {(D > 0).sum()}/10 p={wilcoxon(D).pvalue:.3f} | test {np.mean(t):+.3f} [{np.percentile(t, 2.5):+.3f}, {np.percentile(t, 97.5):+.3f}]')
print('DONE')
