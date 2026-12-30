"""Peskov et al.'s own code (run_original.sh) next to our port (train.py), same seeds.

    python src/peskov_rerun/compare_original.py
"""
import json
from pathlib import Path

import pandas as pd
from scipy.stats import mannwhitneyu

OUT = Path(__file__).resolve().parents[2] / "outputs"
PAPER = {"macro": 57.2, "lie": 27.0}


def table(folder, read):
    files = {int(p.stem[4:]): json.loads(p.read_text()) for p in (OUT / folder).glob("seed*.json")}
    return pd.DataFrame({s: read(m) for s, m in files.items()}).T.sort_index()


runs = {
    # AllenNLP's label "False" = not truthful = lie; its epochs count from 0
    "original": table("peskov_original", lambda m: {"epoch": m["best_epoch"] + 1, "val_macro": 100 * m["best_validation_macro_fscore"],
                                                    "macro": 100 * m["test_macro_fscore"], "lie": 100 * m["test_False_fscore"]}),
    "port": table("peskov", lambda m: {"epoch": m["best_epoch"], "val_macro": m["val"]["macro_f1"],
                                       "macro": m["test"]["macro_f1"], "lie": m["test"]["lie_f1"]}),
}
print(runs["original"].round(1).to_string())
for name, r in runs.items():
    print(f"\n{name}, {len(r)} seeds\n" + r.agg(["mean", "std", "min", "median", "max"]).round(1).to_string())
    for k, v in PAPER.items():
        print(f"  {k}: {(r[k] >= v).sum()} of {len(r)} seeds reach the published {v} ({(v - r[k].mean()) / r[k].std():+.1f} sd from the mean)")
for k in PAPER:
    print(f"\n{k}, original vs port: Mann-Whitney p = {mannwhitneyu(runs['original'][k], runs['port'][k]).pvalue:.3f}")
