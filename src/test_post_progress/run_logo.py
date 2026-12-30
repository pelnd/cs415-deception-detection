"""Step 27c: leave-one-game-out (LOGO) RoBERTa runs, for L_long and LT_long.

Each fold holds out one of the 10 development games (scored), uses the next game as the
validation game (best epoch and cutoff), and trains on the other 8. The test games are not used.
2 setups x 10 folds x 1 seed = 20 runs, about 7 minutes each on an RTX 3070-class GPU.

Run from src/test_post_progress/ (works in PowerShell):   python run_logo.py
Finished runs (outputs/new/logo/<name>_hold<game>_seed0.json) are skipped, so it can be restarted.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs" / "new" / "logo"
GAMES = [1, 2, 3, 5, 6, 7, 8, 9, 10, 11]   # the 10 development games (train + val)
SEED = 0
LONG = ["--n_prev", "15", "--max_len", "512", "--batch_size", "8", "--grad_accum", "2"]
SETUPS = {
    "L_long": ["--features", "power,length"] + LONG,
    "LT_long": ["--features", "power,length,tone_new"] + LONG,
}

(OUT / "logs").mkdir(parents=True, exist_ok=True)
for game in GAMES:
    for name, extra in SETUPS.items():
        run = f"{name}_hold{game}_seed{SEED}"
        if (OUT / f"{run}.json").exists():
            continue
        print(f"{name}, held-out game {game}", flush=True)
        cmd = [sys.executable, str(HERE / "finetune_new.py"), "--name", name, "--seed", str(SEED),
               "--holdout", str(game)] + extra
        with open(OUT / "logs" / f"{run}.log", "w") as log:
            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=HERE).returncode
        last = (OUT / "logs" / f"{run}.log").read_text().strip().splitlines()
        print("  " + (last[-1] if last else "(no output)"), flush=True)
        if code != 0:
            sys.exit(f"run failed: see {OUT / 'logs' / (run + '.log')}")
print("all LOGO runs done")
