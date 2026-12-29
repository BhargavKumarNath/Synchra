#!/bin/bash
# Experiments 14 to 16 in order of importance, at most 4 at a time, one core each.
# Finished work is skipped and stopped work goes on, so it can be started again.
cd "$(dirname "$0")/../../.." || exit 1
export OMP_NUM_THREADS=1

A=activations/adapters
meaning() { # code brain seed
  [ -f "$A/meaning_$1_$2_s$3.pt" ] || uv run python -m experiments.language_models.lm_meaning train --code "$1" \
    --brain "$2" --seed "$3" >>"results/logs/meaning_$1_$2_s$3.log" 2>&1
}
read_swap() { # code brain seed: waits for the adapter it needs
  until [ -f "$A/meaning_$1_$2_s$3.pt" ]; do sleep 20; done
  uv run python -m experiments.language_models.lm_meaning swap --code "$1" --brain "$2" --seed "$3" >>results/logs/meaning_swap.log 2>&1
}
late() { uv run python -m experiments.language_models.lm_meaning late --seed "$1" >>results/logs/meaning_swap.log 2>&1; }
confirm() { uv run python -m experiments.language_models.leftover confirm --seed "$1" >>results/logs/leftover_decay.log 2>&1; }
family() { # model count seed
  [ -f "$A/family_$1_n$2_s$3.pt" ] || uv run python -m experiments.language_models.lm_family train --model "$1" \
    --count "$2" --seed "$3" >>"results/logs/family_$1_n$2_s$3.log" 2>&1
}
cross() { # model partner seed
  uv run python -m experiments.language_models.lm_family swap --model "$1" --partner "$2" --seed "$3" >>results/logs/family_swap.log 2>&1
}
export A; export -f meaning read_swap late confirm family cross
xargs -P 4 -L 1 bash -c '"$@"' _
