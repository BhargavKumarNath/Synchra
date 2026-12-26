# AI to AI communication

**Goal:** a better communication pipeline between two AI models: as little friction as possible, a lot of information transferred, and both models understanding each other. We are looking for a result that is new, not a rebuild of a known one.

Read `README.md` (every experiment so far) and `RESEARCH_PLAN.md` (what to do next, with gates) before doing anything.

## Research rules
- **One variable per run.** Everything else stays at the value of the experiment it is compared with.
- **Predict first.** Write the prediction, with a number and what would refute it, in `results/predictions.md` and commit it before the run starts. Never edit an old prediction.
- **At least 3 seed pairs** for any claim. Report the median and the worst score, not the best.
- **Log failures next to wins:** stuck seeds, stopped runs, wrong predictions, bugs that changed a number.
- **Controls before claims:** zero anchors, shuffled `m`, and for language models the ceiling and floor in the plan.
- **Do not call anything new** until its closest prior work is named in the README.
- **No unneeded development.** Write code only for the next gate. Reuse `anchor_study.py`. No frameworks, config systems or dashboards.
- Compare numbers from the same engine: the CPU and the Mac GPU use different random streams.

## Documentation
- `README.md` is the log. Add each experiment (question, setup, result table, failures, caveats) in the same commit as its data, and update "Findings so far", "Limits" and "What to test next" when they change.
- Raw rows go to `results/*.jsonl`, appended and never rewritten. Every number in the README must come from them.
- Plain language, short sentences, result first. **No em dashes anywhere.**

## Commands
- `uv` only: `uv add`, `uv run`. Never pip or conda. Commit `uv.lock`.
- Before each commit: `uv run ruff check . && uv run ruff format . && uv run pytest -q`
- Experiments: `uv run anchor_study.py <name> --workers 4`. Runs are resumable: finished pairs are skipped.

## Cloud machine
- About 4 vCPUs, 16 GB of RAM, 30 GB of disk, **no GPU**. Never use `--gpu`: `batched.py` is for the Mac (MPS). There is no CUDA anywhere in this project.
- Allowed domains needed: `download.pytorch.org`, `huggingface.co`, `*.huggingface.co`, `*.hf.co`, `arxiv.org`, `*.arxiv.org`. If one is blocked, do the work that does not need it and say so.
- Before a heavy run, state the estimated peak memory and time. Time one small job first. Keep the total under 12 GB.
- Background commands are stopped after 30 minutes unless started with a longer `timeout` (2 hours at most). Start long runs with `timeout: 7200000`, write to a log file, and restart them if they are stopped.
- An idle VM pauses, so do not end the turn while a run is going. Wait in the foreground in steps of up to 9 minutes, or do useful work meanwhile.
- Unpushed work can be lost. **Commit and push after every finished experiment**, and at least every hour of running.

## Git
- Work on the session's branch. Never push to `main`, force-push or merge.
- Commit model weights only for small teachers (`results/teachers/`). Never commit language model weights or cached activations.
- `research_papers/` holds other people's papers: read only.

## On the Mac
- 8 GB shared by CPU and GPU. Stop a run if swap passes 2 GB (`sysctl vm.swapusage`).
