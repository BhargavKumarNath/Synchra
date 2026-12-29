# The record

Two documents that are kept exactly as they were, and a map from old file names to new ones.

| File | What it is |
|---|---|
| [predictions.md](predictions.md) | The predictions of Experiments 7 to 19, written before the runs that they concern. Added to, never edited |
| [research-plan.md](research-plan.md) | The plan with its gates, and what became of each stage |

**How to check that predictions came first:** from Experiment 10 on, the commit order shows it. (Experiments 1 to 9 were committed together.) `git log --follow -- docs/record/predictions.md` lists the commits, and each experiment page names the commit of its prediction and of its result. For this reason the history must not be squashed or rebased again (see below). The tag `research-log-final` marks the last commit before the repository was reorganised. The tag `huh-v1` marks the first listener (17a).

## The history was rewritten once

When the project was wrapped up, the owner had the history rewritten to put it under one name. The experiments had been committed by the AI agent that ran them, under the agent's name. Those commits now carry the owner's name, and the agent's attribution lines were removed from the messages. **Files, dates, order and the rest of each message are the same in every commit,** which was checked one by one. Only the hashes changed, from the third commit on.

A rewritten history is weaker evidence than an untouched one, because dates in git can be set freely. These are the commits that the documents cite. Old versions of the files, for example at the tag `research-log-final`, still name the old hashes.

| Old hash | Now | Date | Commit |
|---|---|---|---|
| `87489b3` | `a29b466` | 2026-12-26 02:59 | Add the engine check of Experiment 10 and its prediction |
| `ceb9620` | `e8c71bf` | 2026-12-26 03:05 | Prior work, plan changes after Stage 1, and code plus rules for the price prediction |
| `bd2b097` | `43b080a` | 2026-12-26 03:18 | Experiment 10: a second teacher gives the same price, CPU and GPU agree |
| `58d5446` | `a449663` | 2026-12-26 04:15 | Experiment 12 fails its gate; new rules fixed for 14 unseen conditions |
| `31acf26` | `ee82766` | 2026-12-26 11:09 | Predictions for the language model handoff, before any student is trained |
| `7a49580` | `d4b5c0a` | 2026-12-26 12:01 | Experiment 12b: a code-free kernel rule predicts 13 of 14 unseen prices |
| `64ccb76` | `87e0547` | 2026-12-26 12:25 | Experiment 12c: anchors chosen with the kernel, and the Stage 2 log |
| `2d575db` | `d4bbec3` | 2026-12-26 20:09 | Experiment 13: two frozen language models share a code from 384 sentences |
| `938da78` | `79129e7` | 2026-12-27 02:47 | Experiment 14: predictions and code for the leftover test |
| `abdc379` | `c1e9892` | 2026-12-27 03:11 | Experiment 15: predictions, gate and code for the meaning test |
| `9de0b32` | `ea4d4b5` | 2026-12-27 03:36 | Experiment 16: predictions, gate and code for other model families |
| `99ae559` | `8ffc0f2` | 2026-12-27 05:40 | Experiment 14: the leftover sets the price, 96 sentences without it against more than 1,024 |
| `f399e85` | `5ac07ff` | 2026-12-27 07:16 | Experiment 15: the frozen language model uses a stranger's message, gate failed on one part |
| `9d2136c` | `ebb6c74` | 2026-12-27 16:55 | Experiment 16: gate passed with GPT-2 and failed with SmolLM2, write-up of all three tests |
| `e2c78d4` | `2ec2211` | 2026-12-28 07:09 | Experiment 17: Hash Until Heard, frozen settings, plan and predictions before the test messages |
| `1045de7` | `5b3fc5f` | 2026-12-28 09:17 | Experiment 17a: first listener on test messages, gate failed (rough copy, 12% not heard) |
| `0b44337` | `575a3ab` | 2026-12-28 12:38 | Experiment 17b: repaired listener, frozen settings, plan and predictions before the new messages |
| `fbcf164` | `94a51cb` | 2026-12-28 13:15 | Experiment 17b: first rows on new messages, report by version |
| `6839f07` | `b544db6` | 2026-12-28 20:03 | Experiment 17: README, ablation, plots |
| `a17ac89` | `bada0c1` | 2026-12-29 03:11 | Experiment 18: audit script and predictions before the runs |
| `542d22b` | `ed5e687` | 2026-12-29 07:52 | Experiment 18: audit of Hash Until Heard, case study, README and plan |
| `75562de` | `d765873` | 2026-12-29 14:14 | Experiment 19: safe version of Hash Until Heard, frozen settings and predictions before the test |
| `06f749c` | `6aec9ac` | 2026-12-29 19:32 | Experiment 19 written up: the safe version finds every surprising ending, but costs too much. Project wrapped up |

## Where the old files are now

The record, the case study and the experiment pages use the names of the time.

| Old name | Now |
|---|---|
| `huh.py` | `src/huh/protocol.py`, `model.py`, `listener.py`. Texts and contexts: `experiments/hash_until_heard/data.py`. Runs: `exp17_run.py` in the same folder |
| `huh_safe.py` | `src/huh/safe.py`. Runs: `experiments/hash_until_heard/exp19_run.py` |
| `huh_table.py`, `huh_trace.py` | `experiments/hash_until_heard/exp17_table.py`, `exp17_trace.py` |
| `huh_audit.py`, `huh_audit_report.py` | `experiments/hash_until_heard/exp18_audit.py`, `exp18_report.py` |
| `huh_safe_report.py`, `huh_safe_fault.py` | `experiments/hash_until_heard/exp19_report.py`, `exp19_fault.py` |
| `huh_plots.py`, `huh_audit_plots.py` | `experiments/hash_until_heard/`, same names |
| `experiment.py` | `experiments/shared_codes/bridges.py` |
| `sender.py`, `receiver.py`, `effective_bits.py`, `batched.py`, `price.py`, `code_complexity.py`, `anchor_*.py` | `experiments/shared_codes/`, same names |
| `lm_*.py`, `leftover.py` | `experiments/language_models/`, same names |
| `scripts/lm_*.sh`, `scripts/leftover_runs.sh`, `scripts/queue.*` | `experiments/language_models/run/` |
| `test_*.py` | `tests/` |
| `model.pt`, `results/teachers/` | `results/checkpoints/` |
| `results/*.jsonl`, `results/results.json` | `results/rows/`, bytes unchanged |
| `results/*.log`, `results/anchor_study_tables.txt` | `results/logs/` |
| `results/*.png` | `docs/figures/` |
| `results/predictions.md`, `RESEARCH_PLAN.md` | this folder, bytes unchanged |
| `CASE_STUDY.md` | `docs/case-study.md` |
| `README.md`, the log | `docs/experiments/`, `docs/journey.md`, `docs/claims.md`, `docs/related-work.md`, `docs/limits.md` |
| `research_papers/` | links in `docs/related-work.md` |

Scripts now run as modules: `uv run huh_audit_report.py` is `uv run python -m experiments.hash_until_heard.exp18_report`.
