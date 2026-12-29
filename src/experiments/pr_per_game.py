# Precision / recall per test game and AUC per held-out development game for the saved predictions (README step 26)
import glob, os, numpy as np, pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
IN = os.environ.get('CS_IN', '/kaggle/input'); find = lambda p: sorted(glob.glob(f'{IN}/**/{p}', recursive=True)); pd.set_option('display.width', 250); pd.set_option('display.max_columns', 50); pd.set_option('display.max_rows', 200)
d = pd.read_csv(find('features_llm.csv')[0], keep_default_na=False).sort_values(['conv_id', 'pos']).reset_index(drop=True); y = d.lie.astype(int).values; g = d.game_id.values; te = (d.split == 'test').values; val = (d.split == 'val').values
def best(yy, p, hi, n): q = np.quantile(p, np.linspace(.5, hi, n)); return max(q, key=lambda c: f1_score(yy, p >= c, average='macro'))
M = {}
for f, names in (('Meta-Llama-3.1-8B-Instruct_predictions.csv', {'length+power (no LLM)': 'length+power', 'msg': 'Llama message', 'last5': 'Llama last 5', 'full': 'Llama chat', 'full_moves': 'Llama chat+orders', 'inbox': 'Llama inbox'}), ('Qwen3-4B_predictions.csv', {'msg': 'Qwen message', 'other1': 'Qwen wrong chat 1', 'other2': 'Qwen wrong chat 2', 'real': 'Qwen chat'})):
    L = pd.read_csv([q for q in find(f)][0]); assert (L.conv_id.values == d.conv_id.values).all() and (L.pos.values == d.pos.values).all()
    for c, n in names.items(): p = L[c].values; M[n] = (p, best(y[~te], p[~te], .999, 150))
for c, n in (('msg', 'RoBERTa message'), ('emo', 'RoBERTa + emotion path')):
    Z = [np.load(q) for q in find(f'rob_{c}_test_s*.npz')]
    if Z: p = np.full(len(d), np.nan); p[te] = np.mean([z['ev'] for z in Z], 0); v = np.mean([z['val'] for z in Z], 0); M[n] = (p, best(y[val], v, .999, 120))
R = []
for n, (p, c) in M.items():
    h = p >= c
    for t, m in (('both', te), *((f'game {q}', g == q) for q in np.unique(g[te]))):
        R.append(dict(model=n, test=t, lies=int(y[m].sum()), flagged=int(h[m].sum()), caught=int((h & (y == 1))[m].sum()), precision=100 * precision_score(y[m], h[m], zero_division=0), recall=100 * recall_score(y[m], h[m]), macro=100 * f1_score(y[m], h[m], average='macro'), lie=100 * f1_score(y[m], h[m]), auc=roc_auc_score(y[m], p[m])))
R = pd.DataFrame(R); print(R.round(3).to_string(index=False)); print('\nAUC per held-out development game'); G = np.unique(g[~te])
print(pd.DataFrame({n: [roc_auc_score(y[g == q], p[g == q]) for q in G] for n, (p, c) in M.items() if np.isfinite(p[~te]).all()}, index=[f'g{q}' for q in G]).T.round(3).to_string()); print('DONE')
