#!/bin/bash
# Experiment 14: leftover_runs.sh curves|confirm [PROCESSES]. Resumable.
cd "$(dirname "$0")/../../.." || exit 1
export OMP_NUM_THREADS=1
export MALLOC_MMAP_THRESHOLD_=1073741824 MALLOC_TRIM_THRESHOLD_=4294967296
printf '%s\n' 1 2 4 5 6 7 | xargs -P "${2:-4}" -I{} \
  uv run python -m experiments.language_models.leftover "$1" --seed {}
