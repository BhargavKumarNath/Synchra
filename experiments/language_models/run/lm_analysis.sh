#!/bin/bash
# Gate 3: bridges, late refit and the anchors stage alone, most important counts first.
# One thread. Rows that exist are skipped, so it can be started again.
cd "$(dirname "$0")/../../.." || exit 1
export OMP_NUM_THREADS=1
export MALLOC_MMAP_THRESHOLD_=1073741824 MALLOC_TRIM_THRESHOLD_=4294967296
for n in "$@"; do
  for s in 1 4 6; do uv run python -m experiments.language_models.lm_handoff after --seed $s --count "$n"; done
  for s in 1 2 4 5 6 7; do uv run python -m experiments.language_models.lm_handoff only --seed $s --count "$n"; done
done
