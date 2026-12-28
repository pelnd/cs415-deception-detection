# LLM (LoRA) + sentiment + tone change. Patches the training script of the dataset, short check first, then the full runs.
import glob, hashlib, os, shutil, subprocess, sys, time
IN, W = os.environ.get('CS_IN', '/kaggle/input'), os.environ.get('CS_OUT', '/kaggle/working'); CODE = '/tmp/cs415'; os.makedirs(CODE, exist_ok=True); os.makedirs(f'{W}/cs415_lora', exist_ok=True)
def one(p): h = glob.glob(f'{IN}/**/{p}', recursive=True); assert h, p + ' not found'; return h[0]
shutil.copy(one('features_llm.csv'), CODE); s = open(one('colab_llm_lora.py')).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
rep('def header(r):', '''# sentiment and the report's tone-change features (sender vs own EARLIER messages only)
SENT = ["vader_neg", "vader_neu", "vader_pos", "vader_compound", "rob_neg", "rob_neu", "rob_pos", "rob_score"]
X = d[SENT].astype(float).copy(); own = [d.conv_id, d.speaker]
for c in ("vader_compound", "rob_score", "rob_neu"):
    past = d.groupby(own)[c].shift(); g5 = past.groupby(own).rolling(5, min_periods=1)
    m5 = g5.mean().droplevel([0, 1]).reindex(d.index); s5 = past.groupby(own).rolling(5, min_periods=2).std(ddof=0).droplevel([0, 1]).reindex(d.index)
    o = d.sort_values(["game_id", "abs_idx"]); game = o.groupby(["game_id", "speaker"])[c].transform(lambda z: z.shift().expanding().mean()).reindex(d.index)
    X[c + "_prev"] = d[c] - past; X[c + "_dlg"] = d[c] - m5; X[c + "_z"] = ((d[c] - m5) / s5.where(s5 > 1e-6)).clip(-5, 5); X[c + "_game"] = d[c] - game
X["has_prev_msg"] = d.groupby(own)["vader_compound"].shift().notna().astype(float); X = X.fillna(0.0)
SF = ((X - X[split == "train"].mean()) / (X[split == "train"].std() + 1e-9)).values.astype(np.float32); print("sentiment + tone features:", SF.shape[1])
def header(r):''')
rep('    out, short = [], []; q =', '    variant = variant.replace("_sent", ""); out, short = [], []; q =')
rep('    def __init__(s):\n        super().__init__()', '    def __init__(s, sent=False):\n        super().__init__(); s.sent = sent')
rep('nn.Linear(m.config.hidden_size, 1)', 'nn.Linear(m.config.hidden_size + (SF.shape[1] if sent else 0), 1)')
rep('        return s.head(s.norm(h[bi, ti].float())).squeeze(-1), np.array(mi)', '        z = s.norm(h[bi, ti].float())\n        if s.sent: z = torch.cat([z, torch.tensor(SF[mi], device=z.device)], 1)\n        return s.head(z).squeeze(-1), np.array(mi)')
rep('net = Net().to(dev)', 'net = Net(v.endswith("_sent")).to(dev)'); rep('for v in ["msg", "full", "full_moves", "inbox"]:', 'for v in ["msg", "full", "full_moves", "full_moves_sent", "inbox"]:')
print('code', hashlib.sha256(s.encode()).hexdigest()[:16]); assert hashlib.sha256(s.encode()).hexdigest()[:16] == '010e437ad9748a6b', 'code differs from the tested version'
open(f'{CODE}/llm_lora_sent.py', 'w').write(s)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.56', 'peft'])
print(subprocess.run('nvidia-smi -L', shell=True, capture_output=True, text=True).stdout, flush=True)
M = os.environ.get('CS_MODEL', ''); lora = f'{sys.executable} llm_lora_sent.py --data features_llm.csv' + (f' --model {M}' if M else '') + os.environ.get('CS_EXTRA', '')
ENV = lambda g: {**os.environ, 'CUDA_VISIBLE_DEVICES': str(g), 'PYTHONUNBUFFERED': '1', 'TOKENIZERS_PARALLELISM': 'false'}
r = subprocess.run(lora + ' --out /tmp/check --limit 3 --seeds 0 --epochs 1 --variants full_moves_sent', shell=True, cwd=CODE, env=ENV(0), capture_output=True, text=True)
print('SHORT CHECK', r.returncode, '\n', (r.stdout + r.stderr)[-2500:], flush=True)
if r.returncode: raise SystemExit('short check failed, long runs not started')
for p in glob.glob(f'{IN}/**/cs415_lora/*.npy', recursive=True):      # earlier runs without sentiment, for one common table
    if '_lim' not in p: shutil.copy(p, f'{W}/cs415_lora/')
print('earlier runs:', sorted(os.listdir(f'{W}/cs415_lora')), flush=True)
jobs = {0: ' --variants full_moves_sent --seeds 0 1', 1: ' --variants full_moves_sent inbox --seeds 2'}; t0 = time.time(); procs = {}; last = 0
for g, x in jobs.items(): procs[g] = subprocess.Popen(f'{lora} --out {W}/cs415_lora' + x, shell=True, cwd=CODE, stdout=open(f'{W}/log_gpu{g}.txt', 'w'), stderr=subprocess.STDOUT, start_new_session=True, env=ENV(g))
def tail(g, n): return [q[:300] for q in open(f'{W}/log_gpu{g}.txt', errors='ignore').read().replace('\r', '\n').split('\n') if q.strip() and '%|' not in q][-n:]
while any(p.poll() is None for p in procs.values()):
    time.sleep(5)
    if time.time() - last > 900:
        last = time.time()
        for g in procs: print(f'[{(time.time() - t0) / 60:.0f} min] GPU{g}:', ' '.join(tail(g, 1)), flush=True)
    if time.time() - t0 > 10.5 * 3600:
        for p in procs.values():
            if p.poll() is None: os.killpg(p.pid, 15)
        print('TIME LIMIT: finished parts are saved'); break
for g in procs: print(f'===== GPU{g} exit {procs[g].poll()}\n' + '\n'.join(tail(g, 40)))
import pandas as pd; pd.set_option('display.width', 250); pd.set_option('display.max_columns', 50)
for f in glob.glob(f'{W}/cs415_lora/*_results.csv'): print(pd.read_csv(f).round(3).to_string(index=False))
print('DONE', round((time.time() - t0) / 60), 'min')
