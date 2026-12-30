"""Peskov et al. (2020), Context LSTM + power (ACTUAL LIE), ported from AllenNLP 0.9 to plain PyTorch.

    python src/peskov_rerun/train.py --glove PATH/glove-twitter-200.gz   # once: caches the vectors we need
    python src/peskov_rerun/train.py --seeds 0 1 2                       # finished seeds are skipped

Settings are those of their configs/actual_lie/contextlstm+power.jsonnet. Details kept from their code:
- vocabulary from train + validation + test; words without a GloVe vector get a fixed random one
- gradients are clipped by VALUE at 1 (AllenNLP's `grad_clipping`), not by norm
- the loss is divided by batch x longest conversation, padding included
- the raw score difference is appended after the conversation LSTM and goes through dropout too
- best epoch = highest validation macro F1; a lie is predicted by argmax (cutoff 0.5)
Run one job at a time on an 8 GB GPU. Test is scored at that epoch only. Writes outputs/peskov/seed<N>.csv (p_lie per message) and .json.
"""
import argparse
import gzip
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import spacy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from data_loader import DATA_DIR, FILES  # noqa: E402
from scoring import score  # noqa: E402

VECTORS = ROOT / "cache" / "glove_twitter200_diplomacy.npz"
OUT = ROOT / "outputs" / "peskov"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def read_split(split, nlp):
    """One dict per non-empty conversation: tokens per message, labels, score difference, keys."""
    convs = []
    with open(DATA_DIR / FILES[split], encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if not c["messages"]:
                continue
            convs.append({
                "split": split, "game_id": c["game_id"], "msg_index": c["absolute_message_index"],
                "tokens": [[t.text.lower() for t in nlp(m) if not t.is_space] for m in c["messages"]],
                "y": torch.tensor([int(x is False) for x in c["sender_labels"]]),  # 1 = lie
                "delta": torch.tensor([float(x) for x in c["game_score_delta"]]),
            })
    return convs


def cache_vectors(path, vocab):
    words, vecs = [], []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            w, _, rest = line.rstrip().partition(" ")
            if w in vocab:
                v = np.array(rest.split(), dtype=np.float32)
                if len(v) == 200:
                    words.append(w)
                    vecs.append(v)
    VECTORS.parent.mkdir(exist_ok=True)
    np.savez_compressed(VECTORS, words=np.array(words), vecs=np.stack(vecs))


def embedding_matrix(vocab):
    """Row 0 = padding. Missing words: normal noise with the mean / std of the found vectors, as in AllenNLP."""
    z = np.load(VECTORS)
    found = dict(zip(z["words"].tolist(), z["vecs"]))
    m = torch.empty(len(vocab) + 1, 200).normal_(float(z["vecs"].mean()), float(z["vecs"].std()))
    m[0] = 0
    for w, i in vocab.items():
        if w in found:
            m[i] = torch.from_numpy(found[w])
    return m


class ContextLSTM(nn.Module):
    def __init__(self, emb):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(emb, freeze=True, padding_idx=0)
        self.msg = nn.LSTM(200, 100, batch_first=True, bidirectional=True)
        self.conv = nn.LSTM(200, 200, batch_first=True)
        self.out = nn.Linear(201, 2)
        self.drop = nn.Dropout(0.3)

    def forward(self, batch):
        ids = [x for c in batch for x in c["ids"]]  # real messages only; padded ones never reach the loss
        n = torch.tensor([len(x) for x in ids])
        x = self.drop(self.emb(pad_sequence(ids, batch_first=True).to(DEV)))
        h, _ = self.msg(pack_padded_sequence(x, n, batch_first=True, enforce_sorted=False))
        h, _ = pad_packed_sequence(h, batch_first=True, padding_value=float("-inf"))
        v = self.drop(h.max(1).values)
        k = [len(c["ids"]) for c in batch]
        h, _ = self.conv(pack_padded_sequence(pad_sequence(v.split(k), batch_first=True), torch.tensor(k),
                                              batch_first=True, enforce_sorted=False))
        h, _ = pad_packed_sequence(h, batch_first=True)
        h = torch.cat([h[i, :m] for i, m in enumerate(k)])
        d = torch.cat([c["delta"] for c in batch]).to(DEV)
        return self.out(self.drop(torch.cat([h, d[:, None]], 1)))  # logits: truth, lie


@torch.no_grad()
def predict(net, convs):
    net.eval()
    return torch.cat([net(convs[i:i + 4]).softmax(1)[:, 1] for i in range(0, len(convs), 4)]).cpu().numpy()


def labels(convs):
    return torch.cat([c["y"] for c in convs]).numpy()


def run(seed, data, vocab, epochs=15, patience=10):
    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    net = ContextLSTM(embedding_matrix(vocab)).to(DEV)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=0.003)
    weight = torch.tensor([1.0, 10.0], device=DEV)
    train, yv = list(data["train"]), labels(data["val"])
    best, history = None, []
    for epoch in range(1, epochs + 1):
        net.train()
        random.shuffle(train)
        total = 0.0
        for i in range(0, len(train), 4):
            b = train[i:i + 4]
            y = torch.cat([c["y"] for c in b]).to(DEV)
            loss = F.cross_entropy(net(b), y, weight=weight, reduction="sum") / (len(b) * max(len(c["ids"]) for c in b))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_value_(params, 1.0)
            opt.step()
            total += loss.item()
        s = score(yv, predict(net, data["val"]) > 0.5)
        history.append({"epoch": epoch, "train_loss": total / (i // 4 + 1), **{f"val_{k}": v for k, v in s.items()}})
        print(f"  seed {seed} epoch {epoch}/{epochs}: val {s['macro_f1']:.1f} / {s['lie_f1']:.1f} ({time.time() - t0:.0f}s)", flush=True)
        if best is None or s["macro_f1"] > best["val"]["macro_f1"]:
            best = {"epoch": epoch, "val": s, "state": {k: v.clone() for k, v in net.state_dict().items()}}
        elif epoch - best["epoch"] >= patience:
            break
    net.load_state_dict(best["state"])
    rows = []
    for split in ("val", "test"):
        p = predict(net, data[split])
        keys = [(split, c["game_id"], j) for c in data[split] for j in c["msg_index"]]
        rows.append(pd.DataFrame(keys, columns=["split", "game_id", "msg_index"]).assign(is_lie=labels(data[split]), p_lie=p))
    rows = pd.concat(rows)
    t = rows[rows.split == "test"]
    return rows, {"seed": seed, "best_epoch": best["epoch"], "val": best["val"], "test": score(t.is_lie, t.p_lie > 0.5),
                  "history": history, "minutes": (time.time() - t0) / 60}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--glove")
    ap.add_argument("--seeds", type=int, nargs="*", default=[])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    nlp = spacy.blank("en")  # same tokeniser rules as the spaCy model AllenNLP used
    data = {s: read_split(s, nlp) for s in FILES}
    words = sorted({w for cs in data.values() for c in cs for m in c["tokens"] for w in m})
    vocab = {w: i + 1 for i, w in enumerate(words)}
    if a.glove:
        cache_vectors(a.glove, vocab)
        print(f"{len(np.load(VECTORS)['words'])} of {len(vocab)} words have a GloVe vector")
    for cs in data.values():
        for c in cs:
            c["ids"] = [torch.tensor([vocab[w] for w in m]) for m in c["tokens"]]
    a.out.mkdir(parents=True, exist_ok=True)
    if DEV == "cuda":  # batch sizes vary a lot, so cached memory grows until an 8 GB GPU stalls; cap it
        torch.cuda.set_per_process_memory_fraction(0.6)
    for seed in a.seeds:
        if (a.out / f"seed{seed}.json").exists():
            continue
        rows, info = run(seed, data, vocab, a.epochs)
        rows.to_csv(a.out / f"seed{seed}.csv", index=False)
        (a.out / f"seed{seed}.json").write_text(json.dumps(info, indent=2))
        print(f"seed {seed}: epoch {info['best_epoch']}, val {info['val']['macro_f1']:.1f} / {info['val']['lie_f1']:.1f}, "
              f"test {info['test']['macro_f1']:.1f} / {info['test']['lie_f1']:.1f} ({info['minutes']:.1f} min)", flush=True)
