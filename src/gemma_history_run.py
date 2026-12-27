# What in the history helps Gemma?  Same 720 test messages and same question as before, two new versions of the history:
#   text  = the real earlier messages, but no revealed orders      wrong = the chat of ANOTHER pair (development games), own orders kept
import glob, json, os, re, threading, time, numpy as np, pandas as pd, requests
from concurrent.futures import ThreadPoolExecutor
from sklearn.metrics import roc_auc_score as AUC
W = os.environ.get('CS_OUT', '/kaggle/working'); IN = os.environ.get('CS_IN', '/kaggle/input'); BASE = os.environ.get('CS_API', 'https://generativelanguage.googleapis.com/v1beta'); RPM = float(os.environ.get('CS_RPM', 25)); MODEL = 'gemma-4-31b-it'; NL = chr(10)
if 'GEMINI_API_KEY' in os.environ: KEY = os.environ['GEMINI_API_KEY']
else:
    from kaggle_secrets import UserSecretsClient
    KEY = UserSecretsClient().get_secret('GEMINI_API_KEY')
H = {'x-goog-api-key': KEY, 'Content-Type': 'application/json'}
d = pd.read_csv(glob.glob(f'{IN}/**/features_llm.csv', recursive=True)[0], keep_default_na=False).sort_values(['conv_id', 'pos']).reset_index(drop=True); y = d.lie.values.astype(int)
old = {}
for l in open(glob.glob(f'{IN}/**/api_{MODEL}_nothink.jsonl', recursive=True)[0]): o = json.loads(l); old[o['i'], o['c']] = o['p']
rng = np.random.default_rng(0); t = d.index[d.split == 'test'].values; pick = list(t[y[t] == 1]) + list(rng.choice(t[y[t] == 0], 480, False)); order = {i: k for k, i in enumerate(rng.permutation(pick))}
assert set(old) == {(i, c) for i in pick for c in ('msg', 'full')}, 'earlier answers do not match'
cap = str.capitalize; donors = [x for _, x in d[d.split != 'test'].groupby('conv_id')]; r2 = np.random.default_rng(1); jobs, P = [], {}
for _, x in d[d.split == 'test'].groupby('conv_id', sort=False):
    ok = [q for q in donors if len(q) >= len(x)] or [max(donors, key=len)]; dn = ok[r2.integers(len(ok))]; me = dn.speaker.iloc[0]; a, b = cap(x.speaker.iloc[0]), cap(x.receiver.iloc[0]); past = {'full': [], 'text': [], 'wrong': []}
    for j, q in enumerate(x.itertuples()):
        s, v = cap(q.speaker), cap(q.receiver); tag = f'[{q.season} {q.year}] '; ev = q.event + NL if q.event else ''; now = tag + f'{s}: {q.text}'
        head = 'In the board game Diplomacy, players negotiate by private message. Most messages are honest, but about 1 in 20 is a deliberate lie. ' + f'Estimate the probability that the LAST message, from {s} to {v}, is a deliberate lie by {s}.' + NL + NL
        tail = NL + NL + 'Reply with only one number from 0 to 100 (the probability in percent), nothing else.'
        for c in past:
            ctx = ' '.join(NL.join(past[c]).split(' ')[-1500:]); P[q.Index, c] = head + ('Earlier messages and revealed orders:' + NL + ctx + NL + NL if ctx else '') + 'LAST message:' + NL + ('' if c == 'text' else ev) + now + tail
        k = dn.iloc[j % len(dn)]; past['full'].append(ev + now); past['text'].append(now); past['wrong'].append(ev + tag + f'{a if k.speaker == me else b}: {k.text}')
done = {}
for (i, c), p in P.items():
    if i in order and c != 'full':
        if p == P[i, 'full']: done[i, c] = old[i, 'full']      # nothing was removed or replaced: same question, same answer
        else: jobs.append((i, c, p))
jobs.sort(key=lambda j: order[j[0]]); print('questions', len(jobs), '| identical to an earlier question', {c: sum(1 for k in done if k[1] == c) for c in ('text', 'wrong')}, flush=True)
if 'CS_SHOW' in os.environ: i = [j[0] for j in jobs if 40 < d.pos[j[0]] < 60][0]; print(*[f'##### {c}' + NL + P[i, c][:300] + ' ..... ' + P[i, c][-900:] for c in past], sep=NL)
OUT = f'{W}/api_{MODEL}_history.jsonl'; lock, nxt, t0, stop, bad, codes = threading.Lock(), [time.time()], time.time(), threading.Event(), [], {}
for (i, c), p in list(old.items()) + list(done.items()): open(OUT, 'a').write(json.dumps(dict(i=int(i), c=c, p=p)) + NL)
def wait():
    with lock: w = max(nxt[0], time.time()); nxt[0] = w + 60 / RPM
    time.sleep(max(0, w - time.time()))
def ask(job):
    i, c, prompt = job; body = {'contents': [{'role': 'user', 'parts': [{'text': prompt}]}], 'generationConfig': {'temperature': 0, 'maxOutputTokens': 4096, 'thinkingConfig': {'thinkingLevel': 'minimal'}}}; err = ''
    for k in range(40):
        if stop.is_set() or time.time() - t0 > 11 * 3600: return
        wait()
        try: r = requests.post(f'{BASE}/models/{MODEL}:generateContent', headers=H, json=body, timeout=180)
        except requests.RequestException as e: err = type(e).__name__; time.sleep(5 * (k + 1)); continue
        with lock: codes[r.status_code] = codes.get(r.status_code, 0) + 1
        if r.status_code == 200:
            parts = ((r.json().get('candidates') or [{}])[0].get('content') or {}).get('parts') or []; txt = ' '.join(q.get('text', '') for q in parts if not q.get('thought')); m = re.findall('[0-9]+(?:[.][0-9]+)?', txt)
            if m and float(m[-1]) <= 100:
                with lock:
                    done[i, c] = float(m[-1]); open(OUT, 'a').write(json.dumps(dict(i=int(i), c=c, p=float(m[-1]))) + NL)
                    if len(done) % 100 == 0: print(f'[{(time.time() - t0) / 60:.0f} min] {len(done)}/1440', flush=True)
                return
            err = 'unreadable answer: ' + txt[:80]; continue
        err = f'{r.status_code}: {r.text[:250]}'
        if r.status_code == 429:
            if 'PerDay' in r.text: print('daily limit reached, finished part is saved', flush=True); stop.set(); return
            m = re.search('"retryDelay": *"([0-9]+)', r.text); time.sleep(int(m.group(1)) + 1 if m else min(60, 20 * (k + 1)))
        elif r.status_code >= 500: time.sleep(min(60, 5 * (k + 1)) * (0.5 + np.random.random()))
        else: bad.append(err); stop.set(); return
    bad.append(err)
with ThreadPoolExecutor(24) as ex: list(ex.map(ask, jobs))
print('answered', len(done), '/ 1440 | errors', bad[:1], codes, round((time.time() - t0) / 60), 'min'); done.update(old)
S = {c: np.array([done.get((i, c), np.nan) for i in range(len(d))]) for c in ('msg', 'wrong', 'text', 'full')}; k = np.all([np.isfinite(p) for p in S.values()], 0); nw = d.text.str.split().str.len()
L = pd.qcut(nw[k].rank(method='first'), 5, labels=False).reindex(d.index).values; h = k & (d.pos > 0).values
for c, p in S.items(): print(f'{c:6s} n {k.sum()} AUC {AUC(y[k], p[k]):.3f} length-binned {np.mean([AUC(y[k & (L == b)], p[k & (L == b)]) for b in range(5)]):.3f} | mean answer: lies {p[k & (y == 1)].mean():.1f} truths {p[k & (y == 0)].mean():.1f}')
conv = [v.index.to_numpy() for _, v in d[k].groupby('conv_id')]; B = [np.concatenate([conv[j] for j in rng.integers(0, len(conv), len(conv))]) for _ in range(2000)]
for a, b in (('full', 'msg'), ('text', 'msg'), ('wrong', 'msg'), ('full', 'wrong'), ('full', 'text'), ('text', 'wrong')):
    D = [AUC(y[q], S[a][q]) - AUC(y[q], S[b][q]) for q in B if 0 < y[q].sum() < len(q)]; print(f'{a} - {b}: {AUC(y[k], S[a][k]) - AUC(y[k], S[b][k]):+.3f} [{np.percentile(D, 2.5):+.3f}, {np.percentile(D, 97.5):+.3f}]')
print('DONE')
