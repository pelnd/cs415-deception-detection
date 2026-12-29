# Same reading experiment with Llama 3.1 8B (split over two GPUs). Patches the script of the dataset; short check first.
import glob, hashlib, os, shutil, signal, subprocess, sys, time
IN, W = os.environ.get('CS_IN', '/kaggle/input'), os.environ.get('CS_OUT', '/kaggle/working'); CODE = '/tmp/cs415'; os.makedirs(CODE, exist_ok=True); os.makedirs(f'{W}/cs415_llm', exist_ok=True)
def one(p): h = glob.glob(f'{IN}/**/{p}', recursive=True); assert h, p + ' not found'; return h[0]
shutil.copy(one('features_llm.csv'), CODE); s = open(one('colab_llm_history.py')).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
rep('import AutoModelForCausalLM, AutoTokenizer', 'import AutoModelForCausalLM, AutoTokenizer, DynamicCache')
rep('attn_implementation="sdpa").to(dev).eval()\n', '''attn_implementation="sdpa", **({"device_map": "auto", "max_memory": {0: "9GiB", 1: "13GiB"}} if torch.cuda.device_count() > 1 else {})).eval()
if torch.cuda.device_count() < 2: model = model.to(dev)
''')
rep('    return enc(f"Private messages', '    return BOS + enc(f"Private messages'); rep('def inbox_header(p): return enc(', 'def inbox_header(p): return BOS + enc(')
i = s.index('def '); s = s[:i] + 'BOS = [tok.bos_token_id] if tok.bos_token_id is not None and "Qwen" not in a.model else []      # Llama expects a start token\n' + '''def forward_long(ids, want, step=512):
    # same result as one long forward pass, in pieces with a key/value cache
    cache, out, want = DynamicCache(), {l: [] for l in LAYERS}, np.array(want)
    with torch.no_grad():
        for b in range(0, len(ids), step):
            e = min(b + step, len(ids)); base(input_ids=torch.tensor([ids[b:e]], device=dev), past_key_values=cache, use_cache=True); w = want[(want >= b) & (want < e)] - b
            for l in LAYERS: out[l].append(grab[l][0, w].float().cpu().numpy())
    return {l: np.concatenate(out[l]) for l in LAYERS}
''' + s[i:]
rep('''                forward(torch.tensor([h + ids[start:start + W]], device=dev))
                while done < len(end) and end[done] < start + W:
                    for l in LAYERS: store(c[done], l, grab[l][0, len(h) + end[done] - start].float().cpu().numpy())
                    done += 1
''', '''                k = done
                while k < len(end) and end[k] < start + W: k += 1
                if k > done:
                    st = forward_long(h + ids[start:start + W], [len(h) + q - start for q in end[done:k]])
                    for l in LAYERS: H[l][c[done:k]] = st[l]
                    done = k
''')
rep('    np.savez(f, **{str(l): H', '    grab.clear(); torch.cuda.empty_cache()\n    np.savez(f, **{str(l): H')
open(f'{CODE}/llm_history_llama.py', 'w').write(s); print('code', hashlib.sha256(s.encode()).hexdigest()[:16], flush=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.56,<5.40', 'accelerate']); print(subprocess.run('nvidia-smi -L', shell=True, capture_output=True, text=True).stdout, flush=True)
llm = f"{sys.executable} llm_history_llama.py --data features_llm.csv --batch_tokens 4096 --model {os.environ.get('CS_MODEL', 'unsloth/Meta-Llama-3.1-8B-Instruct')}" + os.environ.get('CS_EXTRA', ''); ENV = {**os.environ, 'PYTHONUNBUFFERED': '1', 'TOKENIZERS_PARALLELISM': 'false'}
r = subprocess.run(llm + ' --out /tmp/check --limit 10 --variants msg full_moves inbox zeroshot', shell=True, cwd=CODE, env=ENV, capture_output=True, text=True); print('SHORT CHECK', r.returncode, '\n', r.stdout[-2500:], r.stderr[-1500:], flush=True)
if r.returncode: raise SystemExit('short check failed, long run not started')
if 'CS_STOP' in os.environ: raise SystemExit
L = f'{W}/log.txt'; tail = lambda n: [q[:300] for q in open(L, errors='ignore').read().replace('\r', '\n').split('\n') if q.strip() and '%|' not in q][-n:]
t0 = time.time(); last = 0; p = subprocess.Popen(llm + f' --out {W}/cs415_llm', shell=True, cwd=CODE, stdout=open(L, 'w'), stderr=subprocess.STDOUT, start_new_session=True, env=ENV)
while p.poll() is None:
    time.sleep(5)
    if time.time() - last > 900: last = time.time(); print(f'[{(last - t0) / 60:.0f} min]', ' '.join(tail(1)), flush=True)
    if time.time() - t0 > 10.5 * 3600: os.killpg(p.pid, signal.SIGTERM); print('TIME LIMIT: finished parts are saved'); break
print('exit', p.poll()); print('\n'.join(tail(60)))
import pandas as pd; pd.set_option('display.width', 250); pd.set_option('display.max_columns', 50)
for f in glob.glob(f'{W}/cs415_llm/*_results.csv'): print(pd.read_csv(f).round(3).to_string(index=False))
print('DONE', round((time.time() - t0) / 60), 'min')
