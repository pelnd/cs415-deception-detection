import os, subprocess, sys, time
W = os.environ.get('CS_OUT', '/kaggle/working'); os.makedirs(f'{W}/p', exist_ok=True); PY = sys.executable + ' ' + os.path.join(os.path.dirname(os.path.abspath(__file__)), 'emo_worker.py')
ENV = lambda g: {**os.environ, 'CS_W': W, 'CS_I': os.environ.get('CS_IN', '/kaggle/input'), 'CUDA_VISIBLE_DEVICES': g, 'PYTHONUNBUFFERED': '1', 'TOKENIZERS_PARALLELISM': 'false'}
r = subprocess.run(f'{PY} score 0 1', shell=True, env=ENV('0'), capture_output=True, text=True); print(r.stdout[-3000:], r.stderr[-1500:], flush=True)
if r.returncode: raise SystemExit('scoring failed')
t0 = time.time(); P = {n: subprocess.Popen(f'{PY} {a}', shell=True, env=ENV(g), stdout=open(f'{W}/log_{n}.txt', 'w'), stderr=subprocess.STDOUT) for n, a, g in (('rob0', 'roberta 0 2', '0'), ('rob1', 'roberta 1 2', '1'), ('gru0', 'gru 0 2', ''), ('gru1', 'gru 1 2', ''))}; last = 0
while any(p.poll() is None for p in P.values()):
    time.sleep(3)
    if time.time() - last > 600: last = time.time(); print(f'[{(last - t0) / 60:.0f} min]', {n: (open(f'{W}/log_{n}.txt', errors='ignore').read().strip().split(chr(10)) or [''])[-1][:90] for n in P}, flush=True)
    if time.time() - t0 > 6 * 3600: [p.kill() for p in P.values()]; print('TIME LIMIT'); break
for n in P: print('=====', n, P[n].poll()); print(open(f'{W}/log_{n}.txt', errors='ignore').read()[-1500:])
r = subprocess.run(f'{PY} report 0 1', shell=True, env=ENV(''), capture_output=True, text=True); print(r.stdout, r.stderr[-1500:]); print('DONE', round((time.time() - t0) / 60), 'min')
