# Reproducibility

Three tiers. The first needs no model and checks every headline number.

| Tier | What it shows | Needs | Time |
|---|---|---|---|
| **1. Evidence** | The numbers follow from the raw rows | Nothing beyond `uv sync` | Under a minute |
| **2. Method** | The listener asks the same questions again | 0.35 GB of downloads | Minutes |
| **3. Full rerun** | The rows themselves | Up to 2 GB of downloads per track | Hours to a day |

Python 3.12, all versions fixed in `uv.lock`. No CUDA anywhere. On Linux `uv sync` installs the CPU build of PyTorch.

## Tier 1: the evidence

```bash
uv run pytest -q tests/test_claims.py                         # headline numbers, also run in CI
uv run python scripts/check_docs.py                           # links and numbers in the documents
uv run python -m experiments.hash_until_heard.exp18_report    # Experiments 17 and 18
uv run python -m experiments.hash_until_heard.exp19_report    # Experiment 19, and two figures
uv run python -m experiments.hash_until_heard.exp18_audit maths   # the bound G, on 400 random beliefs
uv run python -m experiments.shared_codes.price report        # Experiment 12, also: fresh
uv run python -m experiments.shared_codes.effective_bits      # Experiment 2, from the stored model
uv run python -m experiments.language_models.leftover report  # Experiment 14
```

**Every figure** comes from stored rows. The scripts write to `docs/figures/`.

| Script, after `uv run python -m experiments.` | Figures |
|---|---|
| `hash_until_heard.huh_plots` | huh_conversation, huh_positions, huh_price, huh_cases, huh_pace |
| `hash_until_heard.huh_audit_plots` | huh_audit_rules, huh_audit_threshold, huh_audit_theory |
| `hash_until_heard.exp19_report` | huh_safe, huh_outcomes |
| `language_models.lm_plots` | leftover, meaning, family |
| `shared_codes.anchor_plots` | capacity, structured |
| `shared_codes.price_plots` | length, price_rules |
| `research_map` | research_map |

`alignment`, `width_sweep` and `anchors` are drawn by `plot`, `plot_widths` and `plot_anchors` in `shared_codes/bridges.py`, at the end of a run.

## Tier 2: the method

```bash
uv run python scripts/fetch_assets.py method     # SmolLM2-135M and the news texts
uv run pytest -q                                 # now with the tests of the listener
uv run python -m scripts.replay --quick          # four stored conversations again
uv run python scripts/fetch_assets.py huh        # GPT-2 and Qwen2.5-0.5B too, about 2 GB
uv run python -m scripts.replay                  # 28 conversations, 1 to 2 hours on one core
```

`replay` compares every question and every bit with the stored row. **Another kind of processor can round differently and then ask other questions.** The text must still be right, and only a wrong text counts as a failure.

## Tier 3: full reruns

Runs are resumable: finished rows are skipped. To run something again from zero, move its row file away first, or use `--out` where a script has it.

```bash
# Experiments 1 to 6, CPU, about 450 MB of memory
uv run python -m experiments.shared_codes.receiver                        # 1, about 1 minute
uv run python -m experiments.shared_codes.bridges                         # 3 to 6, over an hour
uv run python -m experiments.shared_codes.anchor_check --first 16 20 32   # 6, anchors first
uv run python -m experiments.shared_codes.anchor_check 64:4 256:2         # 6, anchors:seed

# Experiments 7 to 12. The first three lines took 2 to 3 hours on a Mac GPU, about 500 MB
uv run python -m experiments.shared_codes.anchor_study capacity refine fixed_code --gpu   # 7
uv run python -m experiments.shared_codes.anchor_study seeds draws draws_mlp --gpu        # 8
uv run python -m experiments.shared_codes.anchor_study structured spanning receiver --gpu # 9
uv run python -m experiments.shared_codes.anchor_study teachers --workers 4               # 10
uv run python -m experiments.shared_codes.anchor_study length chosen --workers 4          # 11, 12c
uv run python -m experiments.shared_codes.price predict    # 12, also: unexplained, measure
uv run python -m experiments.shared_codes.anchor_rank      # 7, the counting bound
uv run python -m experiments.shared_codes.code_complexity  # 7, how simple the codes are

# Experiments 13 to 16. First: uv run python scripts/fetch_assets.py codes
uv run python -m experiments.language_models.lm_substrate cache 1 2 3     # 13
experiments/language_models/run/lm_runs.sh 128                            # 13, about 1 hour
experiments/language_models/run/lm_pair.sh 384 1 2                        # 13, chosen seeds
uv run python -m experiments.language_models.lm_handoff swap --seed 1 --count 384     # 13, scores one pair
experiments/language_models/run/lm_analysis.sh 128 256                    # 13, bridges and refits
uv run python -m experiments.language_models.leftover curves --seed 1     # 14, seeds 1 to 7 without 3
uv run python -m experiments.language_models.lm_family cache --model distil                  # 16
experiments/language_models/run/queue.sh < experiments/language_models/run/queue.txt         # 15, 16

# Experiments 17 to 19. First: uv run python scripts/fetch_assets.py huh
uv run python -m experiments.hash_until_heard.exp17_run --split test --first 24 --n 48 --minds smol,gpt2
uv run python -m experiments.hash_until_heard.exp17_run --split test --first 24 --n 36 --minds smol --stream 7 --cases article   # ablation
uv run python -m experiments.hash_until_heard.exp17_table        # the trained table
uv run python -m experiments.hash_until_heard.exp17_trace 28     # whole conversations
uv run python -m experiments.hash_until_heard.exp18_audit run replay   # also: replay_qwen, decoys, papers, rules, sizes, endings
uv run python -m experiments.hash_until_heard.exp19_run endings        # also: news, news_gpt2, news_qwen, inside, gibberish, careless
```

| Experiments | Time then |
|---|---|
| 7 to 9 | 2 to 3 hours in total, Mac GPU |
| 14 to 16 | About 10 hours, 4 cores |
| 17 | About 3 hours of one core per listener |
| 19 | About 4 hours, 4 cores |

`--part 0 --parts 4` shares the work of Experiments 17 to 19 between processes.

## Known gaps

- **Trained adapters of Experiments 13 to 16 are not in the repository.** They stayed on the machine that ran the experiments, which could not be reached when the repository was put in order. To score those models again, they must be trained again. The scores themselves are in the rows.
- **Model revisions were not recorded at the time.** `scripts/fetch_assets.py` pins the ones online on 29 December 2026. None of the repositories had changed since January 2026, so these should be the same files.
- **The `codes` downloads were not tested** after the reorganisation. The scripts of Experiments 13 to 16 changed only in imports and paths, and their tests pass, but no training was run again.
- **One table was recorded by hand.** The recipes tried for the codebook in Experiment 3 have no rows and no logs.
- **The CPU and the Mac GPU draw different random numbers.** Compare runs of the same engine only.

## What was checked when the repository was reorganised

- All 156 raw files (rows, logs, checkpoints), the predictions and the research plan are identical to the last bit to those at the tag `research-log-final`.
- All 12 report scripts print the same numbers as before. Two of them now also draw new figures. All figures were drawn again in one style.
- 316 of 361 functions and class bodies are identical in structure. The others differ in names, paths, imports and comments, in two variables that were only noted down, and in a guard against repeated rows.
- **Old and new code on the same machine: 20 of 28 conversations checked, all 20 the same.** Each one ran with the code at `research-log-final` and with the package, on the same CI machine. Every question and every bit agreed, and every text was right.
- **8 of the 28 are not checked.** Their two jobs ran on a slow processor and were stopped after 60 minutes, without a result.
- **9 of the 20 differ from the stored rows,** and the old code differs from them in the same way. So the machine makes the difference there, and not the reorganisation.
