#!/bin/bash
# Experiment 15: meaning_runs.sh PROCESSES "CODE BRAIN SEED" ... Resumable.
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1
export MALLOC_MMAP_THRESHOLD_=1073741824 MALLOC_TRIM_THRESHOLD_=4294967296
run() {
  [ -f "activations/adapters/meaning_$1_$2_s$3.pt" ] ||
    uv run lm_meaning.py train --code "$1" --brain "$2" --seed "$3" \
      >>"results/meaning_$1_$2_s$3.log" 2>&1
}
export -f run
printf '%s\n' "${@:2}" | xargs -P "$1" -L 1 bash -c 'run "$@"' _
