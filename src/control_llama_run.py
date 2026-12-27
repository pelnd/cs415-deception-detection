# Control for "history helps": the same LLM reads the message after (a) the real earlier chat, (b) the same number of messages from ANOTHER pair.
import glob, hashlib, os, shutil, subprocess, sys, time
IN, W = os.environ.get('CS_IN', '/kaggle/input'), os.environ.get('CS_OUT', '/kaggle/working'); CODE = '/tmp/cs415'; O = f'{W}/cs415_control'; os.makedirs(CODE, exist_ok=True); os.makedirs(O, exist_ok=True)
def one(p): h = glob.glob(f'{IN}/**/{p}', recursive=True); assert h, p + ' not found'; return h[0]
shutil.copy(one('features_llm.csv'), CODE); s = open(one('colab_llm_history.py')).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
rep('attn_implementation="sdpa").to(dev).eval()\n', '''attn_implementation="sdpa", **({"device_map": "auto", "max_memory": {0: "9GiB", 1: "13GiB"}} if torch.cuda.device_count() > 1 else {})).eval()
if torch.cuda.device_count() < 2: model = model.to(dev)
''')
rep('    return enc(f"Private messages', '    return BOS + enc(f"Private messages'); rep('def inbox_header(p): return enc(', 'def inbox_header(p): return BOS + enc(')
i = s.index('def '); s = s[:i] + 'BOS = [tok.bos_token_id] if tok.bos_token_id is not None and "Qwen" not in a.model else []      # Llama expects a start token\n' + s[i:]
rep('# ---------------------------------------------------------------- numeric features', '''def extract_ctx(variant):
    # history = first j messages of this chat ("real") or of another pair's chat from another game ("other1", "other2"); then the real message j
    from transformers import DynamicCache
    f = os.path.join(a.out, f"{tag}_{variant}.npz")
    if os.path.exists(f): z = np.load(f); return {l: z[str(l)] for l in LAYERS}
    H = {l: np.zeros((len(d), model.config.hidden_size), np.float32) for l in LAYERS}; rows = list(d.itertuples()); convs = [g.index.to_numpy() for _, g in d.groupby("conv_id", sort=False)]
    r = np.random.default_rng({"real": 0, "other1": 1, "other2": 2}[variant]); W = a.window
    def feed(ids, cache):
        for b in range(0, len(ids), 512):
            with torch.no_grad(): base(input_ids=torch.tensor([ids[b:b + 512]], device=dev), past_key_values=cache, use_cache=True)
    for n, c in enumerate(convs):
        h = header(rows[c[0]]); q = c
        if variant != "real":
            far = [x for x in convs if rows[x[0]].game_id != rows[c[0]].game_id]; ok = [x for x in far if len(x) >= len(c)]; q = ok[r.integers(len(ok))] if ok else max(far, key=len)
        me, A, B = rows[q[0]].speaker, rows[c[0]].speaker.capitalize(), rows[c[0]].receiver.capitalize(); past, cache, n_in = [], DynamicCache(), len(h); feed(h, cache)
        for j, i in enumerate(c):
            m = line(rows[i])[-1200:]; k = rows[q[j % len(q)]]
            p = m if variant == "real" else enc(f"[{rows[i].season} {rows[i].year}] {A if k.speaker == me else B}: {k.text}\\n")[-1200:]
            if n_in + max(len(m), len(p)) > W:                      # long chats: keep the most recent half
                keep = []
                while past and len(keep) + len(past[-1]) <= W // 2: keep = past.pop() + keep
                past = [keep]; cache = DynamicCache(); feed(h + keep, cache); n_in = len(h) + len(keep)
            feed(m, cache)
            for l in LAYERS: H[l][i] = grab[l][0, -1].float().cpu().numpy()
            if variant != "real": cache.crop(-len(m)); feed(p, cache)
            past.append(p); n_in += len(p)
        if n % 20 == 0: print(f"  {variant}: conversation {n}/{len(convs)}", flush=True)
    if not all(np.isfinite(v).all() for v in H.values()): raise SystemExit("non-finite states")
    np.savez(f, **{str(l): H[l].astype(np.float16) if np.abs(H[l]).max() < 6e4 else H[l] for l in LAYERS}); return H

# ---------------------------------------------------------------- numeric features''')
rep('for v in ("msg", "last5", "full", "full_moves", "inbox"):\n    if v in a.variants:\n        st = extract(v); evaluate(v, st, BASE)', 'for v in ("msg", "real", "other1", "other2"):\n    if v in a.variants:\n        st = extract(v) if v == "msg" else extract_ctx(v)\n        if a.only_extract: continue\n        evaluate(v, st, BASE)')
rep('a = ap.parse_args()', 'ap.add_argument("--only_extract", action="store_true"); a = ap.parse_args()')
rep('R = pd.DataFrame(res);', 'if a.only_extract: raise SystemExit(0)\nR = pd.DataFrame(res);')
rep('for hi, lo in (("last5", "msg"), ("full", "last5"), ("full_moves", "full"), ("inbox", "full_moves"), ("everything", "full_moves")):', 'final["other"] = (final["other1"] + final["other2"]) / 2; from scipy.stats import wilcoxon; gm = lambda k: np.array([roc_auc_score(y[games == g], final[k][games == g]) for g in np.unique(games[is_dev])]); print({k: gm(k).round(3).tolist() for k in final})\nfor hi, lo in (("real", "msg"), ("other1", "msg"), ("other2", "msg"), ("real", "other1"), ("real", "other2")):\n    print(f"{hi} - {lo}: development {np.mean(gm(hi) - gm(lo)):+.3f} p={wilcoxon(gm(hi) - gm(lo)).pvalue:.3f}")')
h = hashlib.sha256(s.encode()).hexdigest()[:16]; print('code', h, flush=True); assert h == '2b6ef345323b2646', 'code differs from the tested version'; open(f'{CODE}/control.py', 'w').write(s)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.56,<5.40', 'accelerate']); print(subprocess.run('nvidia-smi -L', shell=True, capture_output=True, text=True).stdout, flush=True)
M = f"{sys.executable} control.py --data features_llm.csv --batch_tokens 4096 --model {os.environ.get('CS_MODEL', 'unsloth/Meta-Llama-3.1-8B-Instruct')}"; X = os.environ.get('CS_EXTRA', ''); ENV = lambda g: {**os.environ, 'PYTHONUNBUFFERED': '1', 'TOKENIZERS_PARALLELISM': 'false'}
r = subprocess.run(M + ' --out /tmp/check --limit 6 --variants msg real other1 other2', shell=True, cwd=CODE, env=ENV(0), capture_output=True, text=True); print('SHORT CHECK', r.returncode, '\n', r.stdout[-2500:], r.stderr[-1500:], flush=True)
if r.returncode: raise SystemExit('short check failed, long run not started')
t0 = time.time(); last = 0; tail = lambda g, n: [q[:400] for q in open(f'{W}/log{g}.txt', errors='ignore').read().replace('\r', '\n').split('\n') if q.strip() and '%|' not in q][-n:]
P = {0: subprocess.Popen(f'{M} --out {O} {X} --only_extract --variants msg real other1 other2', shell=True, cwd=CODE, env=ENV(0), stdout=open(f'{W}/log0.txt', 'w'), stderr=subprocess.STDOUT)}
while any(p.poll() is None for p in P.values()):
    time.sleep(5)
    if time.time() - last > 600: last = time.time(); print(f'[{(last - t0) / 60:.0f} min]', [' '.join(tail(g, 1)) for g in P], flush=True)
print('exit', [p.poll() for p in P.values()], [tail(g, 4) for g in P])
r = subprocess.run(f'{M} --out {O} {X} --variants msg real other1 other2', shell=True, cwd=CODE, env=ENV(0), capture_output=True, text=True); print(r.stdout[-6000:], r.stderr[-1500:]); print('DONE', round((time.time() - t0) / 60), 'min')
