"""Fine-tune an LLM (LoRA) to detect lies while it reads the whole conversation.

  !python colab_llm_lora.py --data features_llm.csv --out /content/drive/MyDrive/cs415_lora

The transcript is fed once; at the newline that ends each message a linear head predicts lie / truth.
The model is causal, so prediction i sees messages 1..i only. Transcript variants:
  msg         each message alone
  full        the whole earlier conversation (up to --window tokens)
  full_moves  full + orders of already resolved turns
  inbox       all chats the RECEIVER has personally seen so far, in game order, + resolved orders
Fixed number of epochs (no epoch picking on the tiny validation game); the cutoff comes from validation.
Finished (variant, seed) runs are skipped, so re-run the same line after a disconnect.
"""
import argparse, json, os, random, time, numpy as np, pandas as pd, torch, torch.nn as nn
from peft import LoraConfig, get_peft_model
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from transformers import AutoModel, AutoTokenizer
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="features_llm.csv"); ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
ap.add_argument("--out", default="lora_runs"); ap.add_argument("--variants", nargs="+", default=["msg", "full_moves", "inbox"])
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2]); ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--window", type=int, default=3072); ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"; amp = dev == "cuda"
d = pd.read_csv(a.data, keep_default_na=False).sort_values(["conv_id", "pos"]).reset_index(drop=True)
if a.limit:
    keep = [c for _, g in d.groupby("split") for c in g.conv_id.unique()[:a.limit]]; d = d[d.conv_id.isin(keep)].reset_index(drop=True)
y = d.lie.values.astype(int); split = d.split.values; tag0 = a.model.split("/")[-1] + ("_lim" if a.limit else "")
tok = AutoTokenizer.from_pretrained(a.model); enc = lambda t: tok(t, add_special_tokens=False)["input_ids"]
rows = list(d.itertuples())
def header(r):
    p, q = sorted([r.speaker.capitalize(), r.receiver.capitalize()])
    return enc(f"Private messages between {p} and {q} in a game of Diplomacy. Either player may be lying to the other.\n")
def line(r): return enc(f"[{r.season} {r.year}] {r.speaker.capitalize()}: {r.text}\n")
def examples(variant, sp):
    """list of batches; a batch = list of (ids, [(token position, message index)])"""
    out, short = [], []; q = d[d.split == sp]
    if variant == "inbox":
        S = [(p, x.sort_values("abs_idx")) for _, x in q.groupby("game_id") for p in sorted(x.receiver.unique())]
        S = [(p, x[(x.speaker == p) | (x.receiver == p)]) for p, x in S]
    else: S = [(None, g) for _, g in q.groupby("conv_id", sort=False)]
    for who, g in S:
        h = enc(f"All private messages that {who.capitalize()} sent or received in a game of Diplomacy. Any player may be lying.\n") if who else header(rows[g.index[0]])
        if variant == "msg":
            for i in g.index:
                s = h + line(rows[i])[-600:]; short.append((s, [(len(s) - 1, i)]))
            continue
        ids, end = [], []
        for i in g.index:
            r = rows[i]
            if variant in ("full_moves", "inbox") and r.event: ids += enc(r.event + "\n")
            ids += (enc(f"[{r.season} {r.year}] {r.speaker.capitalize()} to {r.receiver.capitalize()}: {r.text}\n") if who else line(r))[-1200:]
            if who is None or r.receiver == who: end.append((len(ids) - 1, i))
        W = a.window - len(h); start = done = 0
        while done < len(end):                         # half-overlapping windows; each message is scored once
            t = []
            while done < len(end) and end[done][0] < start + W: t.append((len(h) + end[done][0] - start, end[done][1])); done += 1
            if t: out.append([(h + ids[start:start + W], t)])
            start += W // 2
    short.sort(key=lambda s: len(s[0])); return out + [short[k:k + 16] for k in range(0, len(short), 16)]
class Net(nn.Module):
    def __init__(s):
        super().__init__()
        m = AutoModel.from_pretrained(a.model, dtype=torch.float16 if amp else torch.float32, attn_implementation="sdpa")
        m.config.use_cache = False; m.enable_input_require_grads(); m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        s.m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.1, target_modules=["q_proj", "v_proj", "up_proj", "down_proj"]))
        s.norm = nn.LayerNorm(m.config.hidden_size); s.head = nn.Linear(m.config.hidden_size, 1)
        nn.init.zeros_(s.head.weight); nn.init.constant_(s.head.bias, 0.0)
        for p in s.parameters():
            if p.requires_grad: p.data = p.data.float()
    def forward(s, batch):
        L = max(len(q) for q, _ in batch); ids = torch.zeros((len(batch), L), dtype=torch.long); mask = torch.zeros_like(ids); bi, ti, mi = [], [], []
        for k, (q, t) in enumerate(batch):
            ids[k, :len(q)] = torch.tensor(q); mask[k, :len(q)] = 1
            for pos, i in t: bi.append(k); ti.append(pos); mi.append(i)
        with torch.autocast(dev, dtype=torch.float16, enabled=amp):
            h = s.m(input_ids=ids.to(dev), attention_mask=mask.to(dev) if len(batch) > 1 else None).last_hidden_state
        return s.head(s.norm(h[bi, ti].float())).squeeze(-1), np.array(mi)
def predict(net, B):
    net.eval(); p = np.full(len(d), np.nan)
    with torch.no_grad():
        for b in B: z, i = net(b); p[i] = z.cpu().numpy()
    return p
def cutoff(yy, p):
    q = np.quantile(p, np.linspace(.5, .999, 150)); return max(q, key=lambda c: f1_score(yy, p >= c, average="macro"))
nw = d.text.str.split().str.len().values
def scores(p):
    v, t = split == "val", split == "test"; h = (p[t] >= cutoff(y[v], p[v])).astype(int); yt = y[t]
    b = pd.qcut(pd.Series(nw[t]).rank(method="first"), 5, labels=False).values; s = w = 0
    for k in range(5):
        q = b == k
        if len(set(yt[q])) == 2: s += roc_auc_score(yt[q], p[t][q]) * q.sum(); w += q.sum()
    return dict(val_auc=roc_auc_score(y[v], p[v]), test_auc=roc_auc_score(yt, p[t]), test_binauc=s / max(w, 1), test_ap=average_precision_score(yt, p[t]),
                test_macro=100 * f1_score(yt, h, average="macro"), test_lie=100 * f1_score(yt, h))
DATA = {v: (examples(v, "train"), examples(v, "val") + examples(v, "test")) for v in a.variants}
for sd in a.seeds:                                    # seed by seed, so an interrupted run still has every variant
    for v in a.variants:
        tr, ev = DATA[v]; print(f"{v}: {len(tr)} training batches", flush=True)
        f = os.path.join(a.out, f"{tag0}_{v}_seed{sd}.npy")
        if os.path.exists(f): print("skip", f); continue
        random.seed(sd); np.random.seed(sd); torch.manual_seed(sd); net = Net().to(dev)
        P = [p for p in net.parameters() if p.requires_grad]; head = list(net.norm.parameters()) + list(net.head.parameters()); hid = {id(p) for p in head}
        opt = torch.optim.AdamW([dict(params=[p for p in P if id(p) not in hid], lr=a.lr), dict(params=head, lr=10 * a.lr)], weight_decay=0.01)
        acc = 4; steps = a.epochs * (len(tr) // acc + 1); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (0.1 * steps + 1), max(0.0, (steps - s) / steps)))
        sc = torch.amp.GradScaler(dev, enabled=amp); n1 = y[split == "train"].mean(); w = torch.tensor([0.5 / (1 - n1), 0.5 / n1], device=dev, dtype=torch.float32)
        per = (split == "train").sum() / len(tr); t0 = time.time()          # average messages per batch, for a stable loss scale
        for ep in range(a.epochs):
            net.train(); random.shuffle(tr); tot = 0
            for k, b in enumerate(tr):
                z, i = net(b); yy = torch.tensor(y[i], device=dev, dtype=torch.float32)
                loss = (nn.functional.binary_cross_entropy_with_logits(z, yy, reduction="none") * w[yy.long()]).sum() / per
                if not torch.isfinite(loss): raise SystemExit("loss is not finite: send this message to Claude")
                sc.scale(loss / acc).backward(); tot += loss.item()
                if (k + 1) % acc == 0 or k + 1 == len(tr):
                    sc.unscale_(opt); nn.utils.clip_grad_norm_(P, 1.0); sc.step(opt); sc.update(); opt.zero_grad(set_to_none=True); sch.step()
                if k % 50 == 0: print(f"  {v} seed {sd} epoch {ep + 1} batch {k}/{len(tr)} ({time.time() - t0:.0f}s)", flush=True)
            print(f"  {v} seed {sd} epoch {ep + 1}: loss {tot / len(tr):.4f}", flush=True)
        p = predict(net, ev); np.save(f, p); print({k: round(float(q), 3) for k, q in scores(p).items()}, flush=True)
        del net, opt, P, head
        if amp: torch.cuda.empty_cache()
res = []
for v in ["msg", "full", "full_moves", "inbox"]:
    fs = [os.path.join(a.out, q) for q in sorted(os.listdir(a.out)) if q.startswith(f"{tag0}_{v}_seed") and q.endswith(".npy")]
    if not fs: continue
    Q = [np.load(q) for q in fs]; S = pd.DataFrame([scores(q) for q in Q])
    for n, q in S.iterrows(): res.append(dict(variant=v, run=os.path.basename(fs[n]).split("_")[-1][:-4], **q))
    res.append(dict(variant=v, run="ENSEMBLE", **scores(np.mean(Q, 0))))
R = pd.DataFrame(res); R.to_csv(os.path.join(a.out, f"{tag0}_lora_results.csv"), index=False); print("\n" + R.round(3).to_string(index=False))
