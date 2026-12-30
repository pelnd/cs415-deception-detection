"""Spread of the paper's model over seeds, next to its published 57.2 macro F1 / 27.0 lie F1.

    python src/peskov_rerun/summary.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "test")]
from results import bootstrap_ci, receiver_labels  # noqa: E402
from scoring import score  # noqa: E402

PAPER = {"macro_f1": 57.2, "lie_f1": 27.0}
KEY = ["game_id", "msg_index"]

rec = receiver_labels("test")
rows, probs = [], []
for path in sorted((ROOT / "outputs" / "peskov").glob("seed*.json"), key=lambda p: int(p.stem[4:])):
    info = json.loads(path.read_text())
    t = pd.read_csv(path.with_suffix(".csv")).query("split == 'test'").merge(rec, on=KEY, validate="one_to_one")
    pred = (t.p_lie > 0.5).astype(int)
    sub = t.receiver_label != "none"  # the 2,475 messages the paper reports
    s, s2 = score(t.is_lie, pred), score(t.is_lie[sub], pred[sub])
    rows.append({"seed": info["seed"], "epoch": info["best_epoch"], "val_macro": info["val"]["macro_f1"],
                 "val_lie": info["val"]["lie_f1"], **s, "macro_2475": s2["macro_f1"], "lie_2475": s2["lie_f1"],
                 "flagged": pred.sum(), "caught": (pred * t.is_lie).sum(),
                 "auc": 100 * roc_auc_score(t.is_lie, t.p_lie), "ap": 100 * average_precision_score(t.is_lie, t.p_lie)})
    probs.append(t.set_index(KEY)[["is_lie", "p_lie"]])
r = pd.DataFrame(rows).set_index("seed")
print(r.round(1).to_string())
print("\n" + r.agg(["mean", "std", "min", "median", "max"]).round(1).to_string())
for k, v in PAPER.items():
    x = r[k]
    half = 1.96 * x.std() / np.sqrt(len(x))
    print(f"\n{k}: mean {x.mean():.1f} +- {half:.1f} (95% interval of the mean), paper {v}; "
          f"{(x >= v).sum()} of {len(x)} seeds reach it; paper is {(v - x.mean()) / x.std():+.1f} sd from the mean")
y = probs[0].is_lie
p = pd.concat([q.p_lie for q in probs], axis=1).mean(axis=1)
pred = (p > 0.5).astype(int)
ci = bootstrap_ci(y, pred, n=1000)
print(f"\n{len(r)}-seed ensemble, cutoff 0.5:", {k: f"{v:.1f} [{ci[k][0]:.1f}, {ci[k][1]:.1f}]" for k, v in score(y, pred).items()})
