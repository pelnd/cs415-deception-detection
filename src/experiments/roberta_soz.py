"""Ideas 2 + 3 + 4 for the fine-tuned model.  Run in Colab with a GPU (T4 is fine).

    !python colab_roberta_next.py --data features.csv --out /content/drive/MyDrive/cs415_runs \
            --configs base aux --seeds 0 1 2 3 4

Configs (all share the same encoder input and training recipe as the progress report):
  base      RoBERTa(message + up to 5 previous messages) + extra features [2 power flags, log length]
  aux       base + an auxiliary head that predicts the sender's NEXT-turn orders towards the receiver
            (attacks? supports?). The moves are used ONLY as training targets: at test time the model
            sees text + send-time features only, so there is no look-ahead.        (idea 2)
  tapt      base, but the encoder is first trained further with masked-language modelling on the
            development-game messages (task-adaptive pretraining).                 (idea 3)
  tapt_aux  tapt + aux
  all       base + PAST-turn orders + the 8 sentiment scores, i.e. message, context, moves and sentiment together.
  post      (not run by default) base + post-hoc action features (next-turn orders) as extra inputs. Uses look-ahead:
            it answers "how much do actions help once the turn has resolved?", not comparable to Peskov.
Length (idea 4): log word count is an extra feature in every config, so a gain cannot come from length,
and the summary also reports AUC inside 5 length bins.

Recipe copied from the report: AdamW lr 2e-5, wd 0.01, batch 16, 6 epochs, 10% warm-up then linear
decay, grad clip 1.0, fp16; each epoch = all training lies + 3x as many freshly sampled truths, with
class weights balanced for that sample; best epoch by validation average precision; decision cutoff
chosen on validation (max macro F1); 5 seeds + seed ensemble. Finished runs are skipped, so the script
can be re-run after a Colab disconnect.
"""
import argparse, json, math, os, random, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="features.csv")
ap.add_argument("--model", default="FacebookAI/roberta-base")
ap.add_argument("--out", default="runs")
ap.add_argument("--configs", nargs="+", default=["base", "aux", "tapt", "tapt_aux", "all"])
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
ap.add_argument("--epochs", type=int, default=6)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--aux_weight", type=float, default=0.5)
ap.add_argument("--tapt_epochs", type=int, default=20)
ap.add_argument("--tapt_lr", type=float, default=1e-4)
ap.add_argument("--max_len", type=int, default=256)
ap.add_argument("--msg_len", type=int, default=160)
ap.add_argument("--logo", nargs="*", default=[], help="configs for leave-one-game-out over the 10 development games")
ap.add_argument("--smoke", action="store_true", help="tiny subset, for testing the code path")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
amp = dev.type == "cuda"
print("device:", dev, "| torch", torch.__version__)

# ------------------------------------------------------------------ data
d = pd.read_csv(args.data, keep_default_na=False)
d = d.sort_values(["conv_id", "pos"]).reset_index(drop=True)
if args.smoke:  # keep whole conversations so the context is still meaningful
    keep = d.groupby("split").conv_id.unique().apply(lambda c: list(c[:3])).sum()
    d = d[d.conv_id.isin(keep)].reset_index(drop=True)
d["power_up"] = (pd.to_numeric(d.score_delta) > 4).astype(float)
d["power_down"] = (pd.to_numeric(d.score_delta) < -4).astype(float)
d["nwords"] = d.text.str.split().str.len()
BASE_F = ["power_up", "power_down", "loglen"]
POST_F = ["has_next", "next_s_att", "next_s_sup", "next_r_att", "next_r_sup", "onset", "mention_att"]
ALL_F = ["has_prev", "prev_s_att", "prev_s_sup", "prev_r_att", "prev_r_sup", "vader_neg", "vader_neu",
         "vader_pos", "vader_compound", "rob_neg", "rob_neu", "rob_pos", "rob_score"]   # all known at send time
SENT_F = ["vader_neg", "vader_neu", "vader_pos", "vader_compound", "rob_neg", "rob_neu", "rob_pos", "rob_score"]
TONE_F = [c for c in d.columns if c.startswith("T_") and "pol_score" not in c]          # sender vs own past (report)
SOC_F = [c for c in d.columns if (c.startswith("R_") or c.startswith("pol_") or "pol_score" in c) and c != "pol_score"] \
    + ["has_prev", "prev_s_att", "prev_s_sup", "prev_r_att", "prev_r_sup"]                # two-sided tone, politeness, past moves
EXTRA = {"post": POST_F, "all": ALL_F, "sent": SENT_F, "tone": SENT_F + TONE_F, "social": SENT_F + TONE_F + SOC_F}
AUX_T = ["next_s_att", "next_s_sup"]

tok = AutoTokenizer.from_pretrained(args.model)
CLS, SEP, PAD = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id


def ids_of(texts):
    return tok(list(texts), add_special_tokens=False)["input_ids"]


msg_ids = ids_of(d.text)
ctx_text = []
for _, g in d.groupby("conv_id", sort=False):
    rows = list(g.itertuples())
    for i, r in enumerate(rows):
        prev = rows[max(0, i - 5):i]
        ctx_text.append(" ".join(("Me: " if p.speaker == r.speaker else "Them: ") + p.text for p in prev))
ctx_ids = ids_of(ctx_text)
INPUT = []
for m, c in zip(msg_ids, ctx_ids):
    m = m[:args.msg_len]
    budget = args.max_len - len(m) - 4
    c = c[-budget:] if (budget > 0 and c) else []
    INPUT.append([CLS] + m + [SEP, SEP] + c + [SEP] if c else [CLS] + m + [SEP])
print(f"inputs: mean {np.mean([len(x) for x in INPUT]):.0f} tokens, "
      f"{np.mean([len(x) >= args.max_len for x in INPUT]):.1%} at the limit")

idx = {s: np.where(d.split.values == s)[0] for s in ("train", "val", "test")}
y = d.lie.values.astype(int)


def collate(rows, feats, aux=None):
    L = max(len(INPUT[i]) for i in rows)
    ids = torch.full((len(rows), L), PAD, dtype=torch.long)
    mask = torch.zeros((len(rows), L), dtype=torch.long)
    for k, i in enumerate(rows):
        ids[k, :len(INPUT[i])] = torch.tensor(INPUT[i]); mask[k, :len(INPUT[i])] = 1
    out = dict(ids=ids.to(dev), mask=mask.to(dev), f=torch.tensor(feats[rows], dtype=torch.float32).to(dev),
               y=torch.tensor(y[rows]).to(dev))
    if aux is not None:
        out["aux"] = torch.tensor(aux[rows], dtype=torch.float32).to(dev)
        out["aux_m"] = torch.tensor(d.has_next.values[rows], dtype=torch.float32).to(dev)
    return out


# ------------------------------------------------------------------ task-adaptive pretraining
def tapt_dir():
    path = os.path.join(args.out, "tapt_encoder")
    if os.path.exists(os.path.join(path, "done.txt")):
        return path
    print("TAPT: masked-LM on development-game messages (test games excluded)")
    torch.manual_seed(0); random.seed(0)
    mlm = AutoModelForMaskedLM.from_pretrained(args.model).to(dev)
    texts = [msg_ids[i][:126] for i in np.concatenate([idx["train"], idx["val"]]) if msg_ids[i]]
    opt = torch.optim.AdamW(mlm.parameters(), lr=args.tapt_lr, weight_decay=0.01)
    steps = args.tapt_epochs * math.ceil(len(texts) / 32)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (0.06 * steps), max(0.0, (steps - s) / (0.94 * steps))))
    scaler = torch.amp.GradScaler(enabled=amp)
    vocab = len(tok)
    for ep in range(args.tapt_epochs):
        random.shuffle(texts); tot = 0.0; mlm.train()
        for b in range(0, len(texts), 32):
            batch = [[CLS] + t + [SEP] for t in texts[b:b + 32]]
            L = max(map(len, batch))
            ids = torch.full((len(batch), L), PAD); att = torch.zeros_like(ids)
            for k, t in enumerate(batch): ids[k, :len(t)] = torch.tensor(t); att[k, :len(t)] = 1
            special = (ids == CLS) | (ids == SEP) | (ids == PAD)
            pick = (torch.rand(ids.shape) < 0.15) & ~special
            labels = torch.where(pick, ids, torch.full_like(ids, -100))
            r = torch.rand(ids.shape)
            ids = torch.where(pick & (r < 0.8), torch.full_like(ids, tok.mask_token_id), ids)
            ids = torch.where(pick & (r >= 0.8) & (r < 0.9), torch.randint(vocab, ids.shape), ids)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                loss = mlm(input_ids=ids.to(dev), attention_mask=att.to(dev), labels=labels.to(dev)).loss
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(mlm.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
            tot += loss.item()
        print(f"  TAPT epoch {ep + 1}/{args.tapt_epochs}: MLM loss {tot / math.ceil(len(texts) / 32):.3f}")
    mlm.save_pretrained(path); tok.save_pretrained(path)
    open(os.path.join(path, "done.txt"), "w").write("ok")
    del mlm; torch.cuda.empty_cache()
    return path


# ------------------------------------------------------------------ classifier
class Clf(nn.Module):
    def __init__(self, enc_path, n_feat, n_aux):
        super().__init__()
        self.enc = AutoModel.from_pretrained(enc_path)
        h = self.enc.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(h + n_feat, 2)
        self.aux = nn.Linear(h, n_aux) if n_aux else None

    def forward(self, ids, mask, f):
        h = self.drop(self.enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0])
        return self.head(torch.cat([h, f], 1)), (self.aux(h) if self.aux is not None else None)


def predict(model, rows, feats):
    model.eval(); out = []
    with torch.no_grad():
        for b in range(0, len(rows), 64):
            batch = collate(rows[b:b + 64], feats)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                logit, _ = model(batch["ids"], batch["mask"], batch["f"])
            out.append(torch.softmax(logit.float(), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def best_cut(yv, p):
    qs = np.quantile(p, np.linspace(0.5, 0.999, 120))
    return float(max(qs, key=lambda c: f1_score(yv, (p >= c).astype(int), average="macro")))


def binned_auc(rows, p):
    df = pd.DataFrame(dict(y=y[rows], p=p, n=d.nwords.values[rows]))
    df["bin"] = pd.qcut(df.n.rank(method="first"), 5, labels=False)
    tot = w = 0
    for _, b in df.groupby("bin"):
        if b.y.nunique() == 2: tot += roc_auc_score(b.y, b.p) * len(b); w += len(b)
    return tot / w


def scores(rows, p, cut):
    yy, pr = y[rows], (p >= cut).astype(int)
    return dict(macro_f1=100 * f1_score(yy, pr, average="macro"), lie_f1=100 * f1_score(yy, pr),
                auc=roc_auc_score(yy, p), ap=average_precision_score(yy, p), bin_auc=binned_auc(rows, p),
                flagged=int(pr.sum()))


def run(cfg, seed, tag=None):
    tag = tag or f"{cfg}_seed{seed}"
    if os.path.exists(os.path.join(args.out, tag + ".json")):
        print("skip", tag, "(already done)"); return
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    cols = BASE_F + EXTRA.get(cfg, [])
    F = d[cols].values.astype(np.float32)
    mu, sd = F[idx["train"]].mean(0), F[idx["train"]].std(0) + 1e-6
    F = (F - mu) / sd
    use_aux = cfg in ("aux", "tapt_aux")
    A = d[AUX_T].values.astype(np.float32) if use_aux else None
    enc = tapt_dir() if cfg.startswith("tapt") else args.model
    model = Clf(enc, len(cols), len(AUX_T) if use_aux else 0).to(dev)
    lies, truths = idx["train"][y[idx["train"]] == 1], idx["train"][y[idx["train"]] == 0]
    n_ep = 3 * len(lies) + len(lies)
    steps = args.epochs * math.ceil(n_ep / args.bs)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (0.1 * steps), max(0.0, (steps - s) / (0.9 * steps))))
    scaler = torch.amp.GradScaler(enabled=amp)
    rng = np.random.default_rng(seed)
    best = (-1, None, 0); t0 = time.time()
    for ep in range(args.epochs):
        rows = np.concatenate([lies, rng.choice(truths, 3 * len(lies), replace=False)])
        rng.shuffle(rows)
        w = torch.tensor([n_ep / (2 * 3 * len(lies)), n_ep / (2 * len(lies))], dtype=torch.float32).to(dev)
        model.train()
        for b in range(0, len(rows), args.bs):
            batch = collate(rows[b:b + args.bs], F, A)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                logit, aux = model(batch["ids"], batch["mask"], batch["f"])
            loss = nn.functional.cross_entropy(logit.float(), batch["y"], weight=w)
            if aux is not None:
                bce = nn.functional.binary_cross_entropy_with_logits(aux.float(), batch["aux"], reduction="none")
                loss = loss + args.aux_weight * (bce.mean(1) * batch["aux_m"]).sum() / batch["aux_m"].sum().clamp(min=1)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
        pv = predict(model, idx["val"], F)
        vap = average_precision_score(y[idx["val"]], pv)
        print(f"  {tag} epoch {ep + 1}: val AP {vap:.4f}  ({time.time() - t0:.0f}s)")
        if vap > best[0]:
            best = (vap, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep + 1)
    model.load_state_dict(best[1])
    pv, pt = predict(model, idx["val"], F), predict(model, idx["test"], F)
    cut = best_cut(y[idx["val"]], pv)
    res = dict(config=cfg, seed=seed, best_epoch=best[2], val_ap=best[0], cutoff=cut,
               **{f"test_{k}": v for k, v in scores(idx["test"], pt, cut).items()},
               **{f"test05_{k}": v for k, v in scores(idx["test"], pt, 0.5).items() if k in ("macro_f1", "lie_f1")})
    np.save(os.path.join(args.out, tag + "_val.npy"), pv); np.save(os.path.join(args.out, tag + "_test.npy"), pt)
    json.dump(res, open(os.path.join(args.out, tag + ".json"), "w"), indent=1)
    print("  ->", {k: round(v, 3) if isinstance(v, float) else v for k, v in res.items()})
    del model; torch.cuda.empty_cache()


for s in args.seeds:
    for cfg in args.configs:
        run(cfg, s)
official, gid = dict(idx), d.game_id.values
dgames = sorted(set(gid[d.split.values != "test"]))
for k, g in enumerate(dgames):                      # held-out game g; the next game picks the epoch; the other 8 train
    for cfg in args.logo:
        v = dgames[(k + 1) % len(dgames)]
        idx = {"train": np.where((d.split.values != "test") & (gid != g) & (gid != v))[0], "val": np.where(gid == v)[0], "test": np.where(gid == g)[0]}
        if min(y[idx[q]].sum() for q in idx) == 0: print("fold", g, "skipped: no lies"); continue
        run(cfg, 0, tag=f"logo_{cfg}_g{g}")
idx = official

# ------------------------------------------------------------------ summary (all runs found in --out)
res = [json.load(open(os.path.join(args.out, f))) for f in sorted(os.listdir(args.out))
       if f.endswith(".json") and "_seed" in f]
if res:
    R = pd.DataFrame(res)
    keys = ["val_ap", "test_macro_f1", "test_lie_f1", "test_auc", "test_bin_auc", "test_ap"]
    print("\nMean ± std over seeds:")
    print(R.groupby("config")[keys].agg(["mean", "std"]).round(3).to_string())
    ens = []
    for cfg, g in R.groupby("config"):
        pv = np.mean([np.load(os.path.join(args.out, f"{cfg}_seed{s}_val.npy")) for s in g.seed], 0)
        pt = np.mean([np.load(os.path.join(args.out, f"{cfg}_seed{s}_test.npy")) for s in g.seed], 0)
        np.save(os.path.join(args.out, f"{cfg}_ensemble_test.npy"), pt)
        ens.append(dict(config=cfg, n_seeds=len(g), **scores(idx["test"], pt, best_cut(y[idx["val"]], pv))))
    E = pd.DataFrame(ens)
    print("\nSeed ensembles (test, cutoff chosen on validation):")
    print(E.round(3).to_string(index=False))
    R.to_csv(os.path.join(args.out, "summary_runs.csv"), index=False)
    E.to_csv(os.path.join(args.out, "summary_ensembles.csv"), index=False)

# ------------------------------------------------------------------ leave-one-game-out summary + cutoff from out-of-game scores
L = []
for cfg in sorted({f[5:].rsplit("_g", 1)[0] for f in os.listdir(args.out) if f.startswith("logo_") and f.endswith("_test.npy")}):
    pg, P, Y = {}, [], []
    for g in dgames:
        f = os.path.join(args.out, f"logo_{cfg}_g{g}_test.npy")
        if os.path.exists(f):
            p, r = np.load(f), np.where(gid == g)[0]; pg[g] = roc_auc_score(y[r], p); P.append(p); Y.append(y[r])
    P, Y = np.concatenate(P), np.concatenate(Y); cut = best_cut(Y, P); row = dict(config=cfg, games=len(pg), logo_auc=np.mean(list(pg.values())), logo_macro=100 * f1_score(Y, P >= cut, average="macro"), logo_lie=100 * f1_score(Y, P >= cut), cutoff=cut)
    e = os.path.join(args.out, f"{cfg}_ensemble_test.npy")
    if os.path.exists(e): row.update({"test_" + k: v for k, v in scores(idx["test"], np.load(e), cut).items() if k in ("macro_f1", "lie_f1", "auc")})
    row.update({f"g{g}": v for g, v in pg.items()}); L.append(row)
if L:
    L = pd.DataFrame(L); L.to_csv(os.path.join(args.out, "summary_logo.csv"), index=False); print("\nLeave-one-game-out (AUC per held-out game):"); print(L.round(3).to_string(index=False))
