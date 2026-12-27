# Keeps the Gemma answers of the history test and looks at how the answers change with the kind of history
import glob, json, shutil, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as AUC
f = glob.glob('/kaggle/input/**/api_gemma-4-31b-it_history.jsonl', recursive=True)[0]; shutil.copy(f, '/kaggle/working')
d = pd.read_csv(glob.glob('/kaggle/input/**/features_llm.csv', recursive=True)[0], keep_default_na=False).sort_values(['conv_id', 'pos']).reset_index(drop=True)
S = {c: np.full(len(d), np.nan) for c in ('msg', 'wrong', 'text', 'full')}
for l in open(f): o = json.loads(l); S[o['c']][o['i']] = o['p']
y = d.lie.values.astype(int); k = np.all([np.isfinite(p) for p in S.values()], 0); pos = d.pos.values; ev = d.groupby('conv_id').event.transform(lambda s: (s != '').cumsum()).values
print('n', k.sum(), 'lies', y[k].sum(), '| missing', {c: int(720 - np.isfinite(p).sum()) for c, p in S.items()})
print('number of earlier messages alone, AUC', round(AUC(y[k], pos[k]), 3), '| number of revealed turns alone', round(AUC(y[k], ev[k]), 3), '| words', round(AUC(y[k], d.text.str.split().str.len().values[k]), 3))
for c, p in S.items(): print(c, 'share of 0-5 answers', (p[k] <= 5).mean().round(3), 'different values', len(set(p[k])), 'AUC by earlier messages (0-9, 10-49, 50+)', [round(AUC(y[m], p[m]), 3) for m in (k & (pos < 10), k & (pos >= 10) & (pos < 50), k & (pos >= 50))], 'games', [round(AUC(y[k & (d.game_id.values == g)], p[k & (d.game_id.values == g)]), 3) for g in (4, 12)])
print(pd.DataFrame({c: p[k] for c, p in S.items()}).corr('spearman').round(2)); print('DONE')
