"""Llama 3.1 8B reads each message with the 5 before it (variant `last5` of src/experiments/colab_llm_history.py).

Only the first 11 of 32 layers are loaded: layer 11 is the one chosen on the development games in
src/experiments/llama.txt, and 11 layers fit on an 8 GB GPU. Saves the state at the end of each message.
    python -X utf8 src/combine/llama_last5.py [--limit N]
"""
import argparse
import json
import time

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, LlamaModel
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

from lstm_msg import OUT, messages

REPO, LAYER = "unsloth/Meta-Llama-3.1-8B-Instruct", 11


def load_model():
    cfg = AutoConfig.from_pretrained(REPO)
    cfg.num_hidden_layers = LAYER
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = LlamaModel(cfg)
    model.norm = torch.nn.Identity()  # the raw layer output is what the original hook reads
    index = json.load(open(hf_hub_download(REPO, "model.safetensors.index.json")))["weight_map"]
    want = {f"model.{k}": k for k in model.state_dict()}
    state = {}
    for shard in sorted({index[k] for k in want}):
        with safe_open(hf_hub_download(REPO, shard), "pt") as f:
            for k in f.keys():
                if k in want:
                    state[want[k]] = f.get_tensor(k).to("cuda", torch.bfloat16)
    model.load_state_dict(state, strict=True, assign=True)
    model.rotary_emb = LlamaRotaryEmbedding(cfg).to("cuda")
    return model.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch_tokens", type=int, default=4096)
    a = ap.parse_args()
    d = messages().sort_values(["conv_id", "pos"]).reset_index(drop=True)
    tok = AutoTokenizer.from_pretrained(REPO)
    enc = lambda t: tok(t, add_special_tokens=False)["input_ids"]  # noqa: E731
    lines = [enc(f"[{r.season} {r.year}] {r.speaker.capitalize()}: {r.text}\n") for r in d.itertuples()]
    seqs = []
    for _, c in d.groupby("conv_id", sort=False):
        p, q = sorted([c.speaker.iloc[0].capitalize(), c.receiver.iloc[0].capitalize()])
        head = [tok.bos_token_id] + enc(f"Private messages between {p} and {q} in a game of Diplomacy. "
                                        "Either player may be lying to the other.\n")
        for j, i in enumerate(c.index):
            ctx = sum((lines[k] for k in c.index[max(0, j - 5):j]), [])
            seqs.append((i, head + ctx[-1200:] + lines[i][-1200:]))
    seqs = sorted(seqs, key=lambda t: len(t[1]))[-a.limit:] if a.limit else sorted(seqs, key=lambda t: len(t[1]))
    model = load_model()
    H, b, t0 = np.zeros((len(d), model.config.hidden_size), np.float32), 0, time.time()
    while b < len(seqs):
        e = b + 1
        while e < len(seqs) and (e - b + 1) * len(seqs[e][1]) <= a.batch_tokens:
            e += 1
        n = [len(s) for _, s in seqs[b:e]]
        ids = torch.zeros((e - b, max(n)), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for k, (_, s) in enumerate(seqs[b:e]):
            ids[k, :n[k]], mask[k, :n[k]] = torch.tensor(s), 1
        with torch.no_grad():
            h = model(input_ids=ids.cuda(), attention_mask=mask.cuda(), use_cache=False).last_hidden_state
        H[[i for i, _ in seqs[b:e]]] = h[torch.arange(e - b), torch.tensor(n) - 1].float().cpu().numpy()
        if b // 1000 != e // 1000:
            print(f"{e}/{len(seqs)} ({time.time() - t0:.0f}s)", flush=True)
        b = e
    assert np.isfinite(H).all()
    print("done", H.shape, f"{time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    if not a.limit:
        np.savez(OUT / "llama_last5.npz", H=H)
