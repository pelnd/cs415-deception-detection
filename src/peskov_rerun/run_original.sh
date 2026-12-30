#!/bin/bash
# Runs Peskov et al.'s own code (AllenNLP 0.9, unmodified) for the given seeds, on Linux / WSL.
#   bash run_original.sh OUT_DIR SEED [SEED ...]
# Expects $PESKOV_ENV (default ~/peskov_orig) with venv/ (Python 3.7), code/ (their repository) and
# glove/glove.twitter.27B.zip. Only the seed and the local GloVe path are overridden. Finished seeds are skipped.
B=${PESKOV_ENV:-$HOME/peskov_orig}
OUT=$1; shift
mkdir -p "$OUT" "$B/runs"
cd "$B/code" || exit 1
for S in "$@"; do
  [ -f "$OUT/seed$S.json" ] && continue
  T=$(date +%s)
  "$B/venv/bin/python" -m allennlp.run train -f --include-package diplomacy -s "$B/runs/seed$S" \
    configs/actual_lie/contextlstm+power.jsonnet \
    -o "{\"pytorch_seed\": $S, \"numpy_seed\": $S, \"random_seed\": $S, \"model\": {\"embedder\": {\"tokens\": {\"pretrained_file\": \"($B/glove/glove.twitter.27B.zip)#glove.twitter.27B.200d.txt\"}}}}" \
    > "$B/runs/seed$S.log" 2>&1 || { echo "seed $S FAILED"; tail -25 "$B/runs/seed$S.log"; exit 1; }
  cp "$B/runs/seed$S/metrics.json" "$OUT/seed$S.json"
  "$B/venv/bin/python" -c "
import json,sys
m=json.load(open(sys.argv[1]))
print('seed %s: epoch %d, val macro %.1f, test %.1f / %.1f (%ss)' % (sys.argv[2], m['best_epoch']+1, 100*m['best_validation_macro_fscore'], 100*m['test_macro_fscore'], 100*m['test_False_fscore'], sys.argv[3]))" \
    "$OUT/seed$S.json" "$S" $(($(date +%s) - T))
done
