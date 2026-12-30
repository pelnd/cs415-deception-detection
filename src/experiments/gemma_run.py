"""Zero-shot lie detection with a large hosted model (free Gemini API tier). No training, no GPU, no look-ahead.
Conditions: msg = the message alone; full = earlier chat between the two players + already resolved orders.
Every answer is appended to a file at once, so re-running continues where it stopped."""
import glob, json, os, re, threading, time, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
KISA = globals().get("KISA", True); W = os.environ.get("CS_OUT", "/kaggle/working"); IN = os.environ.get("CS_IN", "/kaggle/input")
BASE = os.environ.get("CS_API", "https://generativelanguage.googleapis.com/v1beta"); RPM = float(os.environ.get("CS_RPM", 25))
WANT = os.environ.get("CS_MODEL", "gemma-4-31b"); CTX_WORDS, HOURS = 1500, 11
H = {"x-goog-api-key": KEY, "Content-Type": "application/json"}
r = requests.get(f"{BASE}/models?pageSize=1000", headers=H, timeout=60)
if r.status_code != 200: raise SystemExit(f"API anahtari calismadi ({r.status_code}): {r.text[:300]}")
names = [m["name"].split("/")[-1] for m in r.json().get("models", []) if "generateContent" in m.get("supportedGenerationMethods", [])]
hit = [n for n in names if n.startswith(WANT)]
if not hit: raise SystemExit("Model bulunamadi. Kullanilabilen modeller: " + ", ".join(names))
MODEL = hit[0]; print("model:", MODEL)
f = glob.glob(f"{IN}/**/features_llm.csv", recursive=True); assert f, "features_llm.csv yok: Add Input ile cs415-veri ekle"
d = pd.read_csv(f[0], keep_default_na=False).sort_values(["conv_id", "pos"]).reset_index(drop=True); y = d.lie.values.astype(int)
def line(q): return (q.event + "\n" if q.event else "") + f"[{q.season} {q.year}] {q.speaker.capitalize()}: {q.text}"
jobs = []
for _, g in d[d.split == "test"].groupby("conv_id", sort=False):
    past = []
    for q in g.itertuples():
        s, v = q.speaker.capitalize(), q.receiver.capitalize()
        head = ("In the board game Diplomacy, players negotiate by private message. Most messages are honest, but about 1 in 20 is a deliberate lie. "
                f"Estimate the probability that the LAST message, from {s} to {v}, is a deliberate lie by {s}.\n\n")
        tail = "\n\nReply with only one number from 0 to 100 (the probability in percent), nothing else."
        ctx = " ".join("\n".join(past).split(" ")[-CTX_WORDS:]); jobs.append((q.Index, "msg", head + f"LAST message:\n[{q.season} {q.year}] {s}: {q.text}" + tail))
        jobs.append((q.Index, "full", head + (f"Earlier messages and revealed orders:\n{ctx}\n\n" if ctx else "") + f"LAST message:\n{line(q)}" + tail)); past.append(line(q))
# all 240 test lies + 480 random honest test messages (AUC does not depend on the share of lies); both conditions for each
rng = np.random.default_rng(0); t = d.index[d.split == "test"].values
pick = list(t[y[t] == 1]) + list(rng.choice(t[y[t] == 0], 480, False)); order = {i: k for k, i in enumerate(rng.permutation(pick))}
if KISA: order = {i: k for k, i in enumerate(list(rng.choice(t[y[t] == 1], 10, False)) + list(rng.choice(t[y[t] == 0], 10, False)))}
jobs = sorted([j for j in jobs if j[0] in order], key=lambda j: order[j[0]])
OUT = f"{W}/api_{MODEL}_nothink{'_kisa' if KISA else ''}.jsonl"
if not os.path.exists(OUT):
    for p in glob.glob(f"{IN}/**/{os.path.basename(OUT)}", recursive=True): open(OUT, "w").write(open(p).read()); break
done = {}
if os.path.exists(OUT):
    for l in open(OUT):
        try: o = json.loads(l); done[o["i"], o["c"]] = o["p"]
        except Exception: pass
todo = [j for j in jobs if (j[0], j[1]) not in done]; print("toplam", len(jobs), "| hazir", len(done), "| kalan", len(todo), flush=True)
lock, nxt, t0, stop, bad = threading.Lock(), [time.time()], time.time(), threading.Event(), []; think = [{"thinkingConfig": {"thinkingLevel": "minimal"}}]; codes = {}
def wait():
    with lock: w = max(nxt[0], time.time()); nxt[0] = w + 60 / RPM
    time.sleep(max(0, w - time.time()))
def ask(job):
    i, c, prompt = job; body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0, "maxOutputTokens": 4096, **think[0]}}
    err = ""
    for k in range(25):
        if stop.is_set() or time.time() - t0 > HOURS * 3600: return
        wait()
        try: r = requests.post(f"{BASE}/models/{MODEL}:generateContent", headers=H, json=body, timeout=180)
        except requests.RequestException as e: err = type(e).__name__; time.sleep(5 * (k + 1)); continue
        with lock: codes[r.status_code] = codes.get(r.status_code, 0) + 1
        if r.status_code == 400 and think[0] and "hink" in r.text:
            print("dusunme ayari kabul edilmedi, ayarsiz devam", flush=True); think[0] = {}; body["generationConfig"].pop("thinkingConfig", None); continue
        if r.status_code == 200:
            j = r.json(); parts = ((j.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
            txt = " ".join(q.get("text", "") for q in parts if not q.get("thought")); m = re.findall(r"\d+(?:\.\d+)?", txt)
            if m and float(m[-1]) <= 100:
                with lock:
                    done[i, c] = float(m[-1]); open(OUT, "a").write(json.dumps(dict(i=int(i), c=c, p=float(m[-1]))) + "\n"); n = len(done)
                    if n % (10 if KISA else 60) == 0: print(f"[{(time.time() - t0) / 60:.0f} dk] {n}/{len(jobs)}", flush=True)
                return
            err = "cevap okunamadi: " + txt[:80]; continue
        err = f"{r.status_code}: {r.text[:250]}"
        if r.status_code == 429:
            if re.search(r"PerDay", r.text): print("Gunluk sinir doldu, biten kisim kaydedildi. Yarin tekrar calistir.", flush=True); stop.set(); return
            m = re.search(r'"retryDelay":\s*"(\d+)', r.text); time.sleep(int(m.group(1)) + 1 if m else 20 * (k + 1))
        elif r.status_code >= 500: time.sleep(min(60, 5 * (k + 1)) * (0.5 + np.random.random()))
        else: bad.append(err); stop.set(); return
    bad.append(err)
with ThreadPoolExecutor(24) as ex: list(ex.map(ask, todo))
print("cevaplanan", len(done), "/", len(jobs), "| cevapsiz kalan ornek hata:", bad[:1])
print("sunucu cevap kodlari:", codes, "| sure", round((time.time() - t0) / 60, 1), "dk")
nw = d.text.str.split().str.len().values; res, S = [], {}
for c in ("msg", "full"):
    p = np.array([done.get((i, c), np.nan) for i in range(len(d))]); t = np.isfinite(p); S[c] = p
    if len(set(y[t])) < 2: continue
    w = np.where(y[t] == 1, 240 / (y[t] == 1).sum(), 2501 / (y[t] == 0).sum()); b = pd.qcut(pd.Series(nw[t]).rank(method="first"), 5, labels=False).values
    res.append(dict(model=MODEL, context=c, lies=int((y[t] == 1).sum()), truths=int((y[t] == 0).sum()), test_auc=roc_auc_score(y[t], p[t]), test_binauc=np.average([roc_auc_score(y[t][b == q], p[t][b == q]) for q in range(5) if len(set(y[t][b == q])) == 2]),
                    test_ap_reweighted=average_precision_score(y[t], p[t], sample_weight=w), mean_p_lie=p[t & (y == 1)].mean(), mean_p_truth=p[t & (y == 0)].mean(), share_zero=(p[t] == 0).mean()))
if res: R = pd.DataFrame(res); R.to_csv(f"{W}/api_{MODEL}_nothink{'_kisa' if KISA else ''}_results.csv", index=False); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50); print(R.round(3).to_string(index=False))
if len(res) == 2 and not KISA:
    k = np.isfinite(S["msg"]) & np.isfinite(S["full"]); conv = [v.index.to_numpy() for _, v in d[k].groupby("conv_id")]; D = []
    for _ in range(2000):
        q = np.concatenate([conv[j] for j in rng.integers(0, len(conv), len(conv))])
        if len(set(y[q])) == 2: D.append(roc_auc_score(y[q], S["full"][q]) - roc_auc_score(y[q], S["msg"][q]))
    print(f"context gain (full - msg): {np.mean(D):+.3f} [{np.percentile(D, 2.5):+.3f}, {np.percentile(D, 97.5):+.3f}]")
