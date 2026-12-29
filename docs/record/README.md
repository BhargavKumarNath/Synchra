# The record

Two documents that are kept exactly as they were, and a map from old file names to new ones.

| File | What it is |
|---|---|
| [predictions.md](predictions.md) | The predictions of Experiments 7 to 19, written before the runs that they concern. Added to, never edited |
| [research-plan.md](research-plan.md) | The plan with its gates, and what became of each stage |

**How to check that predictions came first:** from Experiment 10 on, the commit order shows it. (Experiments 1 to 9 were committed together.) `git log --follow -- docs/record/predictions.md` lists the commits, and each experiment page names the commit of its prediction and of its result. For this reason the history must never be squashed or rebased. The tag `research-log-final` marks the last commit before the repository was reorganised. The tag `huh-v1` marks the first listener (17a).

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
