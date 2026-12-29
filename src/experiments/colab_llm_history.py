"""LLM experiments: does a language model that has read the WHOLE relationship detect lies better?

  !python colab_llm_history.py --data features_llm.csv --out /content/drive/MyDrive/cs415_llm

A frozen LLM reads each two-player conversation from the first message on. It is a causal model, so the
hidden state at the end of message i depends only on messages 1..i (no look-ahead). A ridge classifier on
that state predicts lie / truth. Variants (each adds one thing):
  msg         the message alone
  last5       message + previous 5 messages
  full        message + entire earlier conversation (window --window tokens)
  full_moves  full + orders of ALREADY RESOLVED turns written into the transcript
  everything  full_moves + sentiment + tone change (numeric features in the classifier)
Every variant also gets message length and the 2 power flags, so a gain cannot come from length.
  inbox       everything the RECEIVER has personally seen so far: all chats with all players, in the order they
              happened (real in-game gossip such as "Austria is lying to you" included), + resolved orders.
              Chats between two other players are never shown, because the receiver could not see them.
  zeroshot    the LLM is simply asked "is the last message a lie?" (no training), on val + test games.

Layer, regularisation and cutoff are chosen on the 10 development games only (leave-one-game-out);
the 2 official test games are scored once. Extracted states are cached, so re-running resumes.
"""
import argparse, os, numpy as np, pandas as pd, torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="features_llm.csv"); ap.add_argument("--model", default="Qwen/Qwen3-4B")
ap.add_argument("--out", default="llm_runs"); ap.add_argument("--window", type=int, default=8192)
ap.add_argument("--variants", nargs="+", default=["msg", "last5", "full", "full_moves", "inbox", "zeroshot"])
ap.add_argument("--batch_tokens", type=int, default=8192); ap.add_argument("--zs_ctx", type=int, default=1500)
ap.add_argument("--limit", type=int, default=0, help="only the first N conversations per split (quick test)")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
bf = dev == "cuda" and torch.cuda.get_device_capability()[0] >= 8
dtype = torch.float32 if dev == "cpu" else (torch.bfloat16 if bf else torch.float16)
print("device", dev, dtype, "| model", a.model)
d = pd.read_csv(a.data, keep_default_na=False).sort_values(["conv_id", "pos"]).reset_index(drop=True)
if a.limit:
    keep = [c for _, g in d.groupby("split") for c in g.conv_id.unique()[:a.limit]]
    d = d[d.conv_id.isin(keep)].reset_index(drop=True)
tag = a.model.split("/")[-1] + (f"_lim{a.limit}" if a.limit else "")
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype, attn_implementation="sdpa").to(dev).eval()
base = model.model; NL = model.config.num_hidden_layers
LAYERS = sorted({max(1, round(NL * f)) for f in (0.35, 0.5, 0.65, 0.8)})
enc = lambda t: tok(t, add_special_tokens=False)["input_ids"]
grab = {}
for l in LAYERS:
    base.layers[l - 1].register_forward_hook(
        lambda m, i, o, l=l: grab.__setitem__(l, o[0] if isinstance(o, tuple) else o))

def header(r):
    p, q = sorted([r.speaker.capitalize(), r.receiver.capitalize()])
    return enc(f"Private messages between {p} and {q} in a game of Diplomacy. Either player may be lying to the other.\n")
def line(r): return enc(f"[{r.season} {r.year}] {r.speaker.capitalize()}: {r.text}\n")
def inbox_header(p): return enc(f"All private messages that {p.capitalize()} sent or received in a game of Diplomacy. Any player may be lying.\n")
def inbox_line(r): return enc(f"[{r.season} {r.year}] {r.speaker.capitalize()} to {r.receiver.capitalize()}: {r.text}\n")
def inbox_streams(q):
    """(viewer, message indices in game order); each message is scored once, in its receiver's stream"""
    for g, x in q.groupby("game_id"):
        x = x.sort_values("abs_idx")
        for p in sorted(x.receiver.unique()): yield p, x.index[(x.speaker == p) | (x.receiver == p)].to_numpy()
def forward(ids, mask=None):
    with torch.no_grad(): base(input_ids=ids, attention_mask=mask, use_cache=False)
def store(i, l, v): H[l][i] = v

def extract(variant):
    """hidden state at the newline that ends each message, for every layer in LAYERS"""
    global H
    f = os.path.join(a.out, f"{tag}_{variant}_w{a.window}.npz")
    if os.path.exists(f):
        z = np.load(f); return {l: z[str(l)] for l in LAYERS}
    H = {l: np.zeros((len(d), model.config.hidden_size), np.float32) for l in LAYERS}
    rows = list(d.itertuples()); convs = [g.index.to_numpy() for _, g in d.groupby("conv_id", sort=False)]
    if variant in ("msg", "last5"):
        seqs = []
        for c in convs:
            for j, i in enumerate(c):
                ctx = c[max(0, j - 5):j] if variant == "last5" else []
                s = sum([line(rows[k]) for k in ctx], [])[-1200:] + line(rows[i])[-1200:]
                seqs.append((i, header(rows[i]) + s))
        seqs.sort(key=lambda t: len(t[1])); b = 0
        while b < len(seqs):
            e = b + 1
            while e < len(seqs) and (e - b + 1) * len(seqs[e][1]) <= a.batch_tokens: e += 1
            L = len(seqs[e - 1][1]); ids = torch.zeros((e - b, L), dtype=torch.long); m = torch.zeros_like(ids)
            for k, (_, s) in enumerate(seqs[b:e]): ids[k, :len(s)] = torch.tensor(s); m[k, :len(s)] = 1
            forward(ids.to(dev), m.to(dev))                        # right padding: harmless for a causal model
            for k, (i, s) in enumerate(seqs[b:e]):
                for l in LAYERS: store(i, l, grab[l][k, len(s) - 1].float().cpu().numpy())
            if b // 2000 != e // 2000: print(f"  {variant}: {e}/{len(seqs)}", flush=True)
            b = e
    else:
        if variant == "inbox": convs = list(inbox_streams(d))
        for n, c in enumerate(convs):
            who = None
            if variant == "inbox": who, c = c
            h = inbox_header(who) if who else header(rows[c[0]]); ids, end, target = [], [], []
            for i in c:
                if variant in ("full_moves", "inbox") and rows[i].event: ids += enc(rows[i].event + "\n")
                ids += inbox_line(rows[i]) if who else line(rows[i])
                if who is None or rows[i].receiver == who: end.append(len(ids) - 1); target.append(i)
            c = target
            W = a.window - len(h); done = 0; start = 0
            while done < len(end):                                 # long chats: half-overlapping windows
                forward(torch.tensor([h + ids[start:start + W]], device=dev))
                while done < len(end) and end[done] < start + W:
                    for l in LAYERS: store(c[done], l, grab[l][0, len(h) + end[done] - start].float().cpu().numpy())
                    done += 1
                start += W // 2
            if n % 40 == 0: print(f"  {variant}: conversation {n}/{len(convs)}", flush=True)
    bad = sum((~np.isfinite(H[l])).any(1).sum() for l in LAYERS)
    if bad: raise SystemExit(f"{bad} non-finite states: rerun with --model Qwen/Qwen2.5-1.5B-Instruct")
    np.savez(f, **{str(l): H[l].astype(np.float16) if np.abs(H[l]).max() < 6e4 else H[l] for l in LAYERS}); return H

# ---------------------------------------------------------------- numeric features (all known at send time)
y = d.lie.values.astype(int); is_dev = (d.split != "test").values; games = d.game_id.values
sd_ = pd.to_numeric(d.score_delta); d["pu"] = (sd_ > 4) * 1.0; d["pd"] = (sd_ < -4) * 1.0
SENT = ["vader_neg", "vader_neu", "vader_pos", "vader_compound", "rob_neg", "rob_neu", "rob_pos", "rob_score"]
for c in ("vader_compound", "rob_score", "rob_neg", "rob_pos"):    # tone change vs sender's own last 3 messages
    past = d.groupby(["conv_id", "speaker"])[c].transform(lambda s: s.shift().rolling(3, min_periods=1).mean())
    d["chg_" + c] = (d[c] - past).fillna(0)
BASE = ["loglen", "pu", "pd"]; EXTRA = SENT + [c for c in d if c.startswith("chg_")]
def numeric(cols):
    x = d[cols].values.astype(np.float64); return (x - x[is_dev].mean(0)) / (x[is_dev].std(0) + 1e-9)
d["bin"] = pd.qcut(d.text.str.split().str.len().rank(method="first"), 5, labels=False)

# ---------------------------------------------------------------- class-balanced ridge, exact leave-one-game-out
ALPHAS = np.logspace(-4, 1, 6)
def design(h, cols):
    h = h.astype(np.float64); h = h - h[is_dev].mean(0); h /= np.linalg.norm(h, axis=1, keepdims=True) + 1e-9
    return np.hstack([h, 0.3 * numeric(cols), np.ones((len(d), 1))])
def fit_predict(X):
    dg = np.unique(games[is_dev]); T = torch.tensor(X, device=dev, dtype=torch.float64)
    G = {(g, k): T[(games == g) & (y == k)] for g in dg for k in (0, 1)}
    S = {q: (v.T @ v, v.sum(0), len(v)) for q, v in G.items()}
    def solve(gs):
        M = b = 0
        for k in (0, 1):
            n = sum(S[g, k][2] for g in gs)
            M = M + sum(S[g, k][0] for g in gs) / n; b = b + (1 if k else -1) * sum(S[g, k][1] for g in gs) / n
        ev, U = torch.linalg.eigh(M); z = U.T @ b
        return torch.stack([U @ (z / (ev.clamp(min=0) + al)) for al in ALPHAS], 1)
    P = np.zeros((len(d), len(ALPHAS)))
    for g in dg: P[games == g] = (T[games == g] @ solve([q for q in dg if q != g])).cpu().numpy()
    P[~is_dev] = (T[~is_dev] @ solve(list(dg))).cpu().numpy(); return P
def gauc(p, gs): return np.mean([roc_auc_score(y[games == g], p[games == g]) for g in gs if len(set(y[games == g])) == 2])
def cutoff(yy, p):
    q = np.quantile(p, np.linspace(.5, .999, 150)); return max(q, key=lambda c: f1_score(yy, p >= c, average="macro"))
def binauc(m, p):
    t = w = 0
    for b in range(5):
        s = m & (d.bin.values == b)
        if len(set(y[s])) == 2: t += roc_auc_score(y[s], p[s]) * s.sum(); w += s.sum()
    return t / max(w, 1)
def report(name, p, cut, sel=""):
    t = ~is_dev; gs = np.unique(games[is_dev]); o = dict(variant=name, chosen=sel)
    if np.isfinite(p[is_dev]).all(): o.update(logo_auc=gauc(p, gs), logo_binauc=binauc(is_dev, p), logo_ap=average_precision_score(y[is_dev], p[is_dev]))
    h = (p[t] >= cut).astype(int)
    o.update(test_auc=roc_auc_score(y[t], p[t]), test_binauc=binauc(t, p), test_ap=average_precision_score(y[t], p[t]),
             test_macro=100 * f1_score(y[t], h, average="macro"), test_lie=100 * f1_score(y[t], h)); return o

res, final = [], {}
def evaluate(name, states, cols):
    cand = {(l, i): None for l in states for i in range(len(ALPHAS))}
    for l in states:
        P = fit_predict(design(states[l], cols))
        for i in range(len(ALPHAS)): cand[l, i] = P[:, i]
    dg = np.unique(games[is_dev]); p = np.full(len(d), np.nan)
    for g in dg:                                                   # setting for game g picked on the other games
        k = max(cand, key=lambda k: gauc(cand[k], [q for q in dg if q != g])); r = cand[k]
        p[games == g] = (r[games == g] - r[is_dev].mean()) / r[is_dev].std()
    k = max(cand, key=lambda k: gauc(cand[k], dg)); r = cand[k]
    p[~is_dev] = (r[~is_dev] - r[is_dev].mean()) / r[is_dev].std()
    final[name] = p; res.append(report(name, p, cutoff(y[is_dev], p[is_dev]), f"layer {k[0]}, alpha {ALPHAS[k[1]]:.0e}"))
    print(res[-1], flush=True)

evaluate("length+power (no LLM)", {0: np.zeros((len(d), 1), np.float32)}, BASE)
for v in ("msg", "last5", "full", "full_moves", "inbox"):
    if v in a.variants:
        st = extract(v); evaluate(v, st, BASE)
        if v == "full_moves": evaluate("everything", st, BASE + EXTRA)
if "zeroshot" in a.variants:
    f = os.path.join(a.out, f"{tag}_zeroshot_{a.zs_ctx}.npy")
    if not os.path.exists(f):
        yes, no = enc("Yes")[0], enc("No")[0]; p = np.full(len(d), np.nan); rows = list(d.itertuples()); n = 0
        todo = [g.index.to_numpy() for _, g in d[d.split != "train"].groupby("conv_id", sort=False)]
        for c in todo:
            hist = []
            for i in c:
                r = rows[i]; cur = (enc(r.event + "\n") if r.event else []) + line(r)
                pre = "Below are private messages between two players of the board game Diplomacy. Players often tell the truth but sometimes lie.\n\n"
                post = f"\nThink about the whole conversation. Is the LAST message, sent by {r.speaker.capitalize()}, a deliberate lie? Answer Yes or No."
                s = tok.apply_chat_template([{"role": "user", "content": pre + "@@@" + post}], tokenize=False, add_generation_prompt=True, **({"enable_thinking": False} if "Qwen3" in a.model else {}))
                l_, r_ = s.split("@@@"); ids = enc(l_) + (hist + cur)[-a.zs_ctx:] + enc(r_)
                with torch.no_grad(): lg = model(input_ids=torch.tensor([ids], device=dev), use_cache=False, logits_to_keep=1).logits[0, -1].float()
                p[i] = (lg[yes] - lg[no]).item(); hist += cur; n += 1
                if n % 500 == 0: print("  zeroshot", n, flush=True)
        np.save(f, p)
    p = np.load(f); va = (d.split == "val").values; o = report("zero-shot LLM", p, cutoff(y[va], p[va])); res.append(o); final["zero-shot LLM"] = p; print(o)

R = pd.DataFrame(res); R.to_csv(os.path.join(a.out, f"{tag}_results.csv"), index=False)
pd.DataFrame(final).assign(conv_id=d.conv_id, pos=d.pos, lie=y, split=d.split).to_csv(os.path.join(a.out, f"{tag}_predictions.csv"), index=False)
print("\n" + R.round(3).to_string(index=False))
# test-set differences: bootstrap over whole conversations, because messages in one chat are not independent
t = np.where(~is_dev)[0]; groups = [g.index.to_numpy() for _, g in d.loc[t].groupby("conv_id")]; rng = np.random.default_rng(0)
print("\nAUC difference on test, 95% CI from resampling conversations | development games improved")
for hi, lo in (("last5", "msg"), ("full", "last5"), ("full_moves", "full"), ("inbox", "full_moves"), ("everything", "full_moves")):
    if hi in final and lo in final:
        D = []
        for _ in range(1000):
            s = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
            if len(set(y[s])) == 2: D.append(roc_auc_score(y[s], final[hi][s]) - roc_auc_score(y[s], final[lo][s]))
        up = [roc_auc_score(y[games == g], final[hi][games == g]) > roc_auc_score(y[games == g], final[lo][games == g]) for g in np.unique(games[is_dev]) if len(set(y[games == g])) == 2]
        print(f"{hi:11s} - {lo:11s} {np.mean(D):+.3f} [{np.percentile(D, 2.5):+.3f}, {np.percentile(D, 97.5):+.3f}] | {sum(up)}/{len(up)}")
