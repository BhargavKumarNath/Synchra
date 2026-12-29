#!/bin/bash
# Gate 3: anchors first for given seeds at one count: lm_pair.sh COUNT SEED...
# Goes on from its restart points if started again.
cd "$(dirname "$0")/../../.." || exit 1
export OMP_NUM_THREADS=1
export MALLOC_MMAP_THRESHOLD_=1073741824 MALLOC_TRIM_THRESHOLD_=4294967296
n=$1
for s in "${@:2}"; do
  [ -f "activations/adapters/n${n}_s$s.pt" ] ||
    uv run python -m experiments.language_models.lm_handoff full --count "$n" --seed "$s" >>"results/logs/lm_n${n}_s$s.log" 2>&1 &
done
wait
