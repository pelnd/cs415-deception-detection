"""Figures of the final report, from the saved runs in outputs/ and the log src/experiments/length_matched.txt.

    python -X utf8 final_report/make_figures.py
"""
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = Path(__file__).resolve().parent / "figures"
sys.path.insert(0, str(ROOT / "src" / "test"))
from figures import AQUA, BLUE, GREY, INK2, ORANGE  # noqa: E402  (also sets the plot style)

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5})


def seeds():
    read = lambda folder, f: [f(json.loads(p.read_text())) for p in sorted((ROOT / "outputs" / folder).glob("seed*.json"))]  # noqa: E731
    lie = {"Authors' code": read("peskov_original", lambda m: 100 * m["test_False_fscore"]),
           "Our port": read("peskov", lambda m: m["test"]["lie_f1"])}
    fig, ax = plt.subplots(figsize=(3.5, 1.55))
    rng = np.random.default_rng(1)
    for y, (k, color) in enumerate([("Our port", AQUA), ("Authors' code", BLUE)]):
        v = np.array(lie[k])
        assert len(v) == 20
        ax.scatter(v, y + rng.uniform(-.16, .16, len(v)), s=15, color=color, alpha=.8, lw=0, zorder=3)
        ax.plot([v.mean()] * 2, [y - .32, y + .32], color="black", lw=1.6, zorder=4)
        ax.text(v.mean(), y + .36, f"mean {v.mean():.1f}", ha="center", va="bottom", fontsize=7)
    ax.axvline(27.0, color=ORANGE, lw=1.4, ls="--")
    ax.text(27.3, .5, "published\n27.0", color=ORANGE, fontsize=7, va="center")
    ax.set(yticks=[0, 1], yticklabels=["Our port", "Authors' code"], ylim=(-.5, 1.65), xlim=(2, 31.5), xlabel="lie F1 on the test games (one dot per seed)")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "seeds.pdf")


def length():
    text = (ROOT / "src/experiments/length_matched.txt").read_text(encoding="utf8").split("2 test games")[0]
    v = {k: (float(a), float(b)) for k, a, b in re.findall(r"^\s+(.+?)\s+all messages ([\d.]+)\s+length-matched ([\d.]+)", text, re.M)}
    names = [("word count", "Word count"), ("vader_compound", "VADER compound"), ("rob_score", "RoBERTa polarity"), ("rob_neu", "RoBERTa neutral"),
             ("T_vader_compound_dlg", "Tone: VADER"), ("T_rob_score_dlg", "Tone: polarity"), ("T_rob_neu_dlg", "Tone: neutral")][::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 1.95), gridspec_kw={"width_ratios": [1, 1.45], "wspace": .2})
    for y, (k, _) in enumerate(names):
        a.plot(v[k], [y, y], color=GREY, lw=1, zorder=2)
    a.scatter([v[k][0] for k, _ in names], range(len(names)), s=24, color=ORANGE, zorder=3, label="all messages")
    a.scatter([v[k][1] for k, _ in names], range(len(names)), s=24, color=BLUE, zorder=4, label="length-matched")
    a.axvline(.5, color=INK2, lw=.8, ls="--")
    a.set(yticks=range(len(names)), yticklabels=[n for _, n in names], xlim=(.44, .65), xlabel="AUC, lies vs. truths (0.5 = no difference)")
    a.set_title("(a) Single scores, development", loc="left")
    a.legend(loc="lower right", handletextpad=.2)
    a.grid(axis="y", visible=False)

    s = pd.read_csv(ROOT / "outputs/combine/scores.csv")
    m = pd.read_csv(ROOT / "outputs/combine/messages.csv", keep_default_na=False)
    m = m.sort_values(["conv_id", "pos"]).reset_index(drop=True)
    assert (m.abs_idx.values == s.msg_index.values).all() and (m.lie.values == s.is_lie.values).all()
    p, y, dev = s["LSTM + Llama"].values, s.is_lie.values, (s.split != "test").values
    from sklearn.metrics import f1_score
    cut = max(np.quantile(p[dev], np.linspace(.5, .999, 200)), key=lambda c: f1_score(y[dev], p[dev] >= c, average="macro"))
    t = pd.DataFrame({"w": m.text.str.split().str.len(), "y": y, "h": p >= cut})[~dev]
    assert (t.h.sum(), (t.h & (t.y == 1)).sum()) == (349, 77)
    lab = ["1–6", "7–11", "12–18", "19–31", "32+"]
    g = t.groupby(pd.cut(t.w, [0, 6, 11, 18, 31, 9999], labels=lab), observed=True)
    lies, flag, hit = g.y.sum().values, g.h.sum().values, g.apply(lambda q: (q.h & (q.y == 1)).sum(), include_groups=False).values
    x = np.arange(5)
    for off, num, den, color, name in [(-.2, hit, lies, BLUE, "recall (caught / lies)"), (.2, hit, flag, ORANGE, "precision (caught / flagged)")]:
        h = 100 * num / den
        b.bar(x + off, h, .38, color=color, label=name, zorder=2)
        for i in range(5):
            b.text(x[i] + (off - .19 if off > 0 else off + .19), h[i] + 1, f"{num[i]}/{den[i]}", ha="left" if off > 0 else "right", fontsize=6.2, color=INK2)
    b.set(xticks=x, xticklabels=lab, xlabel="message length (words)", ylabel="%", ylim=(0, 64))
    b.set_title("(b) LSTM + Llama, test games", loc="left")
    b.legend(loc="upper left")
    b.grid(axis="x", visible=False)
    fig.savefig(FIG / "length.pdf")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    seeds()
    length()
