#!/usr/bin/env bash
# Step 27: post-progress RoBERTa runs, 5 setups x 5 seeds. Compare them on validation only
# (notebook 26); test is scored once, at the very end.
# Run from src/test_post_progress/:   bash run_new.sh
# Finished runs (outputs/new/<name>_seed<seed>.json) are skipped, so it can be restarted.
set -e
OUT=../../outputs/new
mkdir -p "$OUT/logs"

run() {
  name=$1; shift
  for seed in 0 1 2 3 4; do
    [ -f "$OUT/${name}_seed${seed}.json" ] && continue
    echo "$name, seed $seed"
    python finetune_new.py --name "$name" --seed "$seed" "$@" > "$OUT/logs/${name}_seed${seed}.log" 2>&1
    tail -1 "$OUT/logs/${name}_seed${seed}.log"
  done
}

# 5 earlier messages, 256 tokens (as in the progress report)
run L        --features power,length
run LT       --features power,length,tone_new
run LST      --features power,length,sentiment,tone_new
# longer context: 15 earlier messages, 512 tokens; batch 8 x 2 keeps the effective batch at 16
run L_long   --features power,length          --n_prev 15 --max_len 512 --batch_size 8 --grad_accum 2
run LT_long  --features power,length,tone_new --n_prev 15 --max_len 512 --batch_size 8 --grad_accum 2
