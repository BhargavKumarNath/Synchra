#!/bin/bash
# Experiment 13, in order. One core per process, 4 at a time. Finished adapters are
# skipped, so it can be started again after a stop. About an hour per training.
cd "$(dirname "$0")/../../.." || exit 1
export OMP_NUM_THREADS=1
# Keep freed memory: mapping it again for every tensor cost a fifth of the time.
export MALLOC_MMAP_THRESHOLD_=1073741824 MALLOC_TRIM_THRESHOLD_=4294967296
run() { # tag, seed, arguments
  [ -f "activations/adapters/$1_s$2.pt" ] ||
    uv run python -m experiments.language_models.lm_handoff "${@:3}" --seed "$2" >>"results/logs/lm_$1_s$2.log" 2>&1
}
export -f run
{
  for s in 1 2 4 5 6 7; do echo "base $s base"; done
  echo "nolm 3 nolm"
  for n in ${1:-128}; do
    for s in 1 2 4 5 6 7; do echo "n$n $s full --count $n"; done
  done
} | xargs -P 4 -L 1 bash -c 'run "$@"' _
