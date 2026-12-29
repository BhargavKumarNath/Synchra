# Results

Raw evidence. Rows are appended and never rewritten. Every number in the documents comes from here.

| Folder | What it holds |
|---|---|
| `rows/` | One JSON object per run, or one per table entry |
| `logs/` | Training logs and printed tables |
| `checkpoints/` | The first pair (`model.pt`) and the 26 small teachers of Experiments 7 to 12. No language model weights |

## Row files

"Key" is the set of fields that names one run.

| File | Rows | Experiment | Key | Written by |
|---|---|---|---|---|
| `results.json` | 1 object | 3 to 6 | channel | `shared_codes/bridges.py` |
| `anchor_study.jsonl` | 490 | 7 to 12 | exp, hidden, count, pair, teacher, data, draw, mode | `shared_codes/anchor_study.py` |
| `price.jsonl` | 2,124 | 12 | kind, condition, count | `shared_codes/price.py` |
| `lm_substrate.jsonl` | 3 | 13 | seed | `language_models/lm_substrate.py` |
| `lm_handoff.jsonl` | 321 | 13 | kind, from, to, count | `language_models/lm_handoff.py` |
| `leftover.jsonl` | 1,048 | 14 | from, to, state, code, count, rate, held | `language_models/leftover.py` |
| `lm_meaning.jsonl` | 157 | 15 | kind, brain, from, to, count | `language_models/lm_meaning.py` |
| `lm_family.jsonl` | 550 | 16 | kind, model, from, to, count | `language_models/lm_family.py` |
| `huh.jsonl` | 780 | 17, test texts | version, split, mind, case, i, stream | `hash_until_heard/exp17_run.py` |
| `huh_dev.jsonl` | 108 | 17, development texts | the same | the same |
| `huh_table.jsonl` | 48 | 17, trained table | i | `hash_until_heard/exp17_table.py` |
| `huh_trace.jsonl` | 5 | 17, whole conversations | i, mind, case | `hash_until_heard/exp17_trace.py` |
| `huh_audit.jsonl` | 322 | 18 | job, split, mind, kind, case, i | `hash_until_heard/exp18_audit.py` |
| `huh_prompts.jsonl` | 108 | 18, ideal prices with other prompts | split, mind, i, prompt | the same |
| `huh_papers.jsonl` | 12 | 18, the new texts (arXiv abstracts) | id | the same |
| `huh_safe.jsonl` | 390 | 19, test texts | job, kind, split, mind, case, i | `hash_until_heard/exp19_run.py` |
| `huh_safe_dev.jsonl` | 136 | 19, development texts | the same | the same |
| `huh_safe_fault.jsonl` | 14 | 19, the rounding fault | source, i | `hash_until_heard/exp19_fault.py` |

## Reading them right

- **Repeated rows.** `lm_family.jsonl` holds 12 rows twice and `lm_meaning.jsonl` holds one twice, because a few runs were scored again. The copies are exact. `experiments/rows.py` counts them once. A plain median over the raw file gives 99.1% for Pythia with distilgpt2, where 99.0% is right.
- **One real conflict.** `lm_handoff.jsonl` has two different rows for `predict, 1, 3, 16`. Both score near 0%. No reported number depends on them.
- **Rows of 17a have no `version`.** In `huh.jsonl`, version 2 is 17b. Messages 0 to 23 with version 2 are the check of the repair, and messages 24 to 47 are the main result.
- **`stream`** is 0 when the listener asks. Any other value is the fixed pace of the ablation, in bytes.
- **Old rows of Experiment 14** have no `rate`. They come from runs with a flaw in the last training steps, and the tables leave them out.
- **Price of a text** is `answer_bits + question_bits`, and for a text that was not found also 8 bits and `brotli_bits`.
- **"distil" is distilgpt2** (Experiment 16). "gpt2" is the full GPT-2 (Experiments 17 to 19).

## Third-party text

`huh_papers.jsonl` holds arXiv abstracts. `huh_trace.jsonl` and `huh_safe*.jsonl` hold excerpts of CNN/DailyMail summaries. Their rights stay with their owners, and the licence of this repository does not cover them.
