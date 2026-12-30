"""Message-only LSTM for the combination: the model and training loop of src/experiments/plan27_28_30.py,
with 3 seeds per leave-one-game-out fold and 5 seeds for the test games. Run from anywhere; finished runs are skipped."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "experiments"))
from load_data import load  # noqa: E402

OUT = ROOT / "outputs" / "combine"


def messages():
    d = load(str(ROOT))
    d["loglen"] = np.log1p(d.text.str.split().str.len())
    return d


if __name__ == "__main__":
    assert sys.flags.utf8_mode, "run with python -X utf8 (load_data.py opens the files without an encoding)"
    OUT.mkdir(parents=True, exist_ok=True)
    messages().to_csv(OUT / "messages.csv", index=False)
    src = (ROOT / "src" / "experiments" / "plan27_28_30.py").read_text(encoding="utf-8")
    code = src.split("LSTM = r'''")[1].split("'''")[0].split("G = sorted(set(g[~te]))")[0]
    sys.argv = ["lstm", str(OUT / "messages.csv"), str(OUT / "lstm")]
    ns = {}
    exec(compile(code, "plan27_28_30.LSTM", "exec"), ns)
    ns["torch"].cuda.set_per_process_memory_fraction(0.6)
    d, g, te, run = ns["d"], ns["g"], ns["te"], ns["run"]
    dev, test = sorted(set(g[~te])), set(g[te])
    val = set(g[(d.split == "val").values])
    for s in range(5):
        run(f"test_s{s}", "msg", s, set(dev) - val, val, test)
    for k, q in enumerate(dev):
        v = dev[(k + 1) % len(dev)]
        for s in range(3):
            run(f"g{q}_s{s}", "msg", s, set(dev) - {q, v}, {v}, {q})
