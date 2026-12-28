# RoBERTa + power + length + tone change, WITHOUT the sentiment scores (same recipe as the earlier base / sent / tone runs).
import glob, os, shutil, subprocess, sys, time
IN, W = os.environ.get('CS_IN', '/kaggle/input'), os.environ.get('CS_OUT', '/kaggle/working'); CODE = '/tmp/cs415'; O = f'{W}/cs415_tone'; os.makedirs(CODE, exist_ok=True); os.makedirs(O, exist_ok=True)
def one(p): h = glob.glob(f'{IN}/**/{p}', recursive=True); assert h, p + ' not found'; return h[0]
shutil.copy(one('features_promised.csv'), CODE); s = open(one('roberta_soz.py')).read()
a = '"tone": SENT_F + TONE_F,'; assert s.count(a) == 1; s = s.replace(a, a + ' "toneonly": TONE_F,'); b = '"--seeds", nargs="+"'; assert s.count(b) == 1; s = s.replace(b, '"--seeds", nargs="*"'); open(f'{CODE}/tone_only.py', 'w').write(s)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.56'], check=False)
M = os.environ.get('CS_MODEL', ''); R = f'{sys.executable} tone_only.py --data features_promised.csv' + (f' --model {M}' if M else '') + os.environ.get('CS_EXTRA', '')
ENV = lambda g: {**os.environ, 'CUDA_VISIBLE_DEVICES': str(g), 'PYTHONUNBUFFERED': '1', 'TOKENIZERS_PARALLELISM': 'false'}
r = subprocess.run(R + ' --smoke --epochs 1 --seeds 0 --configs toneonly --out /tmp/check', shell=True, cwd=CODE, env=ENV(0), capture_output=True, text=True); print('SHORT CHECK', r.returncode, r.stdout[-1200:], r.stderr[-1200:], flush=True)
if r.returncode: raise SystemExit('short check failed')
t0 = time.time(); J = {0: '--configs toneonly --seeds 0 1 2 3 4', 1: '--configs toneonly --seeds --logo toneonly'}
P = {g: subprocess.Popen(f'{R} --out {O} {x}', shell=True, cwd=CODE, env=ENV(g), stdout=open(f'{W}/log{g}.txt', 'w'), stderr=subprocess.STDOUT) for g, x in J.items()}
while any(p.poll() is None for p in P.values()): time.sleep(5)
print('exit', [p.poll() for p in P.values()], [open(f'{W}/log{g}.txt').read()[-700:] for g in P])
r = subprocess.run(f'{R} --out {O} --configs toneonly --seeds 0', shell=True, cwd=CODE, env=ENV(0), capture_output=True, text=True); print(r.stdout[-5000:], r.stderr[-1000:]); print('DONE', round((time.time() - t0) / 60), 'min')
