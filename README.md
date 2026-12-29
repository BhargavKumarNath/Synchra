# Building a Better Communication Pipeline Between Two AI Models

**The idea:** make two AI models understand each other. That means removing as much friction as possible between them while transferring a lot of information.

**How it is tested here:** a small, fully measurable version of the problem. A sender compresses a private 16-bit message `x` into a small channel vector `m`, and a receiver rebuilds `x` from `m`. Each sender and receiver pair is trained together and learns its own private code. The experiments then ask what it takes for a receiver from one pair to understand a sender from another. Experiments 13 to 16 repeat the test with small frozen language models, also of different families. Experiment 17 asks the opposite question: can two sides talk with no agreement at all, if only the listener has a model? Friction is measured as the number of shared examples needed, and information as how much of the message gets through a channel of a given width.

**Status, 2026-12-29: wrapped up after Experiment 19.** The short version:

- **Shared codes (Experiments 1 to 16).** Two models that never met can share a narrow code after 96 to 384 shared examples, also across two model families, and also between frozen language models. What sets the price is the part of a model's state that is not a sum of its facts. A price rule that worked on toy data failed on language models.
- **No shared code at all (Experiments 17 to 19).** A listener with a language model can recover an exact text from a sender without one, by asking for short hashes. The price follows what the listener does not know yet. The principle is known since 2010. The working system with private context, and its measured price, were not found elsewhere.
- **What it is not:** a new principle, a better compressor, or a tested gain for AI agents. The honest review is in [`CASE_STUDY.md`](CASE_STUDY.md).

This file is the running log of every experiment, including the ones that failed. The next experiments, with the rule that decides whether each one is worth running, are in [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md).

## Research log

Three lines per stage of [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md): what we learned, what it does to the main claim, what comes next.

**Stage 0, baseline. Gate passed.**
- A second teacher gives the same price, 96 anchors at 64 and at 256 hidden units, and the CPU agrees with the Mac GPU.
- The claim is slightly stronger: "not its size" no longer rests on one teacher.
- Next: check that the idea is new, then test what does set the price.

**Stage 1, novelty.**
- Fixing a shared code before training and swapping strangers is published (2611.31670). So is predicting a number of pairs, from a pilot (2611.20000).
- The claim is **narrower**, not dead: a price predicted from the sender alone, with no pilot and no student trained.
- Next: Stage 2 must beat trivial guesses, and Stage 3 must be compared with the published pair formula.

**Stage 2, what sets the price. Gate 2b failed, then a second attempt on unseen conditions passed.**
- The price grows faster than the message: 16, 48, 128 and 160 anchors for 8, 12, 16 and 20 bits. A rule that needs only an untrained sender and the messages predicts 13 of 14 unseen prices within a factor of 1.5.
- The claim is slightly stronger, but "kernel" is not the important word: counting single bits and bit pairs does nearly as well (12 of 14).
- Next: language models, where the three rules disagree by a factor of 13 and cannot all be right.

**Stage 3, two language models. Gate passed, price claim only partly confirmed.**
- Two frozen language models that never met pass 16 bits through 8 floats at 99% with 384 shared sentences. A bridge gets 1% from the same sentences, and a late refit 98.7%.
- The claim is **weaker**. The rule that won Stage 2 said 128 for the anchors stage, and the truth is 1,024. A price predicted without looking at the shared code does not survive the move to language models.
- Next: find out which part of the state costs the extra sentences, before trying larger models.

**After the plan, 1: the leftover (Experiment 14). Both registered criteria met.**
- The part of the state that is not a sum of its facts sets the price. Without it, 96 shared sentences do what took more than 1,024.
- The claim is **stronger, and sharper**: the price of agreement follows what varies, but the leftover counts as something that varies. A clean-up learned alone brings it to 192 to 256.
- Next: does the receiver's language model use the message, or does the adapter only decode it?

**After the plan, 2: meaning or decoding (Experiment 15). Three of four gate parts met, so the gate is not passed.**
- The frozen language model combines a stranger's message with a private rule, and flips its answer when either one changes. A stranger is as good as the own sender from 384 sentences. The failed part: three of six receivers score 88 to 90%, not 90% or more.
- The claim is **stronger on one side and weaker on another**. The message is used, not only decoded. But a small attention head does the task too, and with the clean-up, agreeing late is as good as sharing before training.
- Next: two models of different families.

**After the plan, 3: different families (Experiment 16). Gate passed with GPT-2, failed with SmolLM2.**
- Pythia and GPT-2 talk at 99% after 384 shared sentences. With SmolLM2 the median is 91%, and a plain swap gives 0% everywhere. The order of difficulty follows the leftover, which was measured first.
- The claim **holds beyond one family, at a higher price**. Anchors first is best into a model that is hard to train. The late refit with the clean-up is best out of a model with much leftover.
- Next: both together, and a clean-up that needs no labels.

**After the plan, 4: no agreement at all (Experiment 17). Gate failed twice, on one of its four parts the second time.**
- A speaker without a model, which only answers with hashes, gets a text across at 81 bits plus 1.57 per bit of the listener's surprise. 300 of 300 new runs were right, with three model families.
- This opens a **second claim**: understanding without a shared code. The price is what the listener does not know. The principle is known since 2010; the working version and the measured line are ours. It is not a better compressor.
- Next: fewer round trips, a faster listener, and a slope closer to 1.

**After the plan, 5: audit of Hash Until Heard (Experiment 18). The result stands, two of its explanations do not.**
- No leak: 60 of 60 runs repeat exactly with the listener walled off. New texts give nearly the same price line. But two simpler rules for asking cost the same as the formula G, G is a textbook bound, and 8 of 40 texts with a random code at the end are not found.
- The second claim is **narrower**: a working demonstration of a known principle. The full case study is in [`CASE_STUDY.md`](CASE_STUDY.md).
- Next: a separate final check, an escape for unlikely text, and a comparison with the closest system.

**After the plan, 6: the safe version (Experiment 19). Gate passed on reliability, failed on price.**
- A 20-bit tag that is never used to search bounds wrong texts at 4 in a million (proved for an ideal hash). With an escape for unlikely text, all 160 test runs on news texts were right, and 40 of 40 surprising endings against 34 before.
- The second claim is **safer, and dearer**: 33 bits more on ordinary news, where 25 was the limit. The tag is worth it. The escape fires too often.
- Next, if anyone continues: a less eager escape on new texts, and the comparison with the closest system. **The project is wrapped up here.**

## Findings so far

1. One linear layer into 4 floats can carry all 16 bits exactly (Experiment 1).
2. Separately trained pairs cannot read each other at all, on any channel tested (Experiment 3).
3. Binary channels are cheapest to align: a linear bridge needs 32 paired examples (Experiment 3).
4. Continuous channels are also cheap to align if they are wide enough: 64 pairs at 16 floats (Experiment 4).
5. Below 16 floats the linear bridge fails completely, while a deep bridge still works at a cost of thousands of pairs (Experiment 5).
6. About 20 shared anchors, learned before the task, give two 8-float pairs the same code. They then read each other with no bridge (Experiment 6). This holds across seeds and anchor sets, while 16 anchors is a lottery (Experiment 8).
7. **The price does not follow the sender's size.** Growing the sender from 408 to 6,408 weights leaves the anchors needed at 96 to 128, against 801 if every weight had to be pinned down (Experiment 7). A second teacher gives the same answer (Experiment 10).
8. For a linear sender, the price is the number of dimensions the messages span, plus one. Anchors chosen to cover those dimensions reach that minimum exactly: 17, or 13 when four bits are copies (Experiment 9).
9. Sharing the code works better than sharing a receiver, which often leaves the sender stuck in a nearly right code (Experiment 9).
10. The price grows faster than the message: 16 anchors at 8 bits, 160 at 20 bits (Experiment 11).
11. The price before the task stage can be predicted within a factor of 1.5 from an untrained sender and the messages: 13 of 14 unseen conditions. Counting bits and bit pairs gets 12 (Experiment 12). An earlier rule failed its gate.
12. Anchors chosen with an untrained sender make the worst swap much better at 64 anchors, but lower the strict price at only one of two sizes (Experiment 12).
13. Two frozen language models can share a narrow code from 384 sentences and talk with no bridge. Below that, sharing before training beats every repair afterwards that was tested (Experiment 13).
14. **The code-free price rule fails on language models,** by 8 times. Only a rule that also looks at the shared code came out right, on one condition (Experiment 13).
15. **The leftover sets the price.** Take out the 2% of the state that is not a sum of its facts, and 96 shared sentences do the work of more than 1,024. A clean-up learned without any shared data gets to 192 to 256. PCA makes it worse (Experiment 14).
16. **A stranger's message is used inside the frozen language model,** not only decoded. The model combines it with a private rule at 90.6%, the same as with its own sender, and follows a change in either one. With random weights it falls to 21%. The own score missed its 90% bar in three of six models (Experiment 15).
17. **With the clean-up, agreeing late is as good as agreeing before training,** at 128 sentences and above (Experiment 15). The exception is a model that does not learn well alone (Experiment 16).
18. **Different families can share a code, at a higher price.** Pythia and GPT-2 reach 99.0% after 384 sentences, Pythia and SmolLM2 only 91.0% (Experiment 16).
19. **A sender with more leftover needs more sentences,** across three families: 2%, 7% and 13% leftover give 79%, 37% and 12% at 128 sentences. The clean-up lifts these to 99.6%, 98% and 71% (Experiment 16).
20. **Copying a shared code first can make training easier.** SmolLM2 alone reaches 54 to 64% on its own code, and 95 to 97% after copying (Experiment 16).
21. **Two sides can talk with no agreement at all, if the listener asks.** A speaker with no model answers with 8-bit hashes, and the price follows the listener's surprise: 81 + 1.57 bits per bit, R2 0.953, for three model families (Experiment 17).
22. **What the listener knows sets the price,** and the speaker need not know it: 479 bits with nothing, 350 with the article, 274 with a rough copy, 67 with an exact copy (Experiment 17).
23. **It is not a better compressor.** It fails its gate on rough copies, and with nothing known it saves only 4 to 12% against a trained table (Experiment 17).
24. **An unlikely word must never be forgotten.** A listener that dropped rare words lost 12% of the texts. One that can bring them back lost none (Experiment 17).
25. **The formula is not what makes it work.** Asking by entropy or by a collision bound costs the same as asking by G: 1.000 and 0.996 times the price. A rule that ignores the listener's belief costs 2.1 times as much and loses 13 of 24 texts (Experiment 18).
26. **It is not reliable on every text.** With 8 random letters and digits at the end, 8 of 40 texts were not found. None was wrong, but no guarantee exists either (Experiment 18).
27. **Longer answers do not help.** 12 bits instead of 8 cost 1.10 times as much, because the listener cannot see enough rival versions before it asks. Small test (Experiment 18).
28. **A separate tag makes it safe.** 20 bits that are never used to search bound wrong texts at 4 in a million for an ideal hash. In a stress test a careless listener accepted 10 wrong texts of 20 without the tag and none with it (Experiment 19).
29. **Surprising text can be found.** 40 of 40 endings with a random code, against 34 with the old listener. Three of the old losses in Experiment 18 were a rounding fault and not hard text (Experiment 19).
30. **Safety has a price.** 33 bits more on ordinary news in the median: about 22 for the tag, and 82 in the third of the runs where the listener asked for bytes without need (Experiment 19).

## Setup

| Part | Definition |
|---|---|
| Message `x` | 16 random bits, so 65,536 possible messages |
| Sender | `tanh(Linear(16, d))`, plus Gaussian noise (std 0.01) during training |
| Receiver | MLP with 3 hidden layers of 256, GELU, 16 output logits |
| Training | AdamW, peak learning rate 3e-3, OneCycle over 20,000 steps, batch 1,024 |
| Stopping rule | Check every 1,000 steps, stop at the first 100% exact match |
| Exact match | Share of messages where all 16 bits are right. Chance is 1/65,536 = 0.0015% |

The `tanh` bounds the channel. Without a bound, the sender could scale up its weights until the noise no longer mattered.

**Bridge experiments.** Pair A and Pair B are trained separately and frozen. A bridge is fitted on `n` paired examples `(m_A, m_B)` to map A's code onto B's. The score is the exact match of `receiver_B(bridge(sender_A(x)))` on messages that were not used for fitting.

| Bridge | Definition | Draws per point |
|---|---|---|
| Linear | Closed-form ridge regression with a bias | 3 |
| MLP 64 / MLP 1,024 | One hidden layer, 3,000 steps | 3 |
| Deep | 3 hidden layers of 256, 10,000 steps, a capacity control | 1 |

Pair counts tested: 4, 8, 16, 32, 64, 128, 256, 1,024, 4,096, 16,384 and 61,440 (the deep bridge skips 4, 8, 32 and 128). "Pairs needed" always means the smallest tested count that reaches 99% and stays there. Scores are noise-free unless stated.

## How to run

```bash
uv run receiver.py                              # Experiment 1, saves model.pt (about 1 min)
uv run pytest -v                                # tests on model.pt
uv run test_communication.py                    # sample outputs, then the tests
uv run effective_bits.py                        # Experiment 2
uv run experiment.py --channels analog16        # one channel of Experiments 3 to 6
uv run anchor_check.py --first 16 20 32         # Experiment 6, anchors fitted first
uv run anchor_check.py 64:4 256:2               # Experiment 6, seed checks (anchors:seed)
uv run experiment.py                            # every channel (over an hour)

# Experiments 7 to 9: resumable, finished pairs are skipped (about 2 to 3 hours in total)
uv run anchor_study.py capacity refine fixed_code --gpu            # Experiment 7
uv run anchor_study.py seeds draws draws_mlp --gpu                 # Experiment 8
uv run anchor_study.py structured spanning receiver --gpu          # Experiment 9
uv run anchor_study.py teachers --workers 4                        # Experiment 10, on CPU
uv run anchor_study.py length chosen --workers 4                   # Experiments 11 and 12c
uv run price.py predict                         # Experiment 12, also: unexplained, measure, report, fresh
uv run lm_substrate.py cache 1 2 3              # Experiment 13, needs the models in hf_cache/
scripts/lm_runs.sh 128                          # Experiment 13, about 1 hour for 4 students
scripts/lm_pair.sh 384 1 2                      # the same for chosen seeds, goes on if stopped
scripts/lm_analysis.sh 128 256                  # bridges, late refit, anchors alone
uv run lm_handoff.py swap --seed 1 --count 384  # scores one pair, both ways
uv run anchor_plots.py                          # tables and plots for 7 to 9
uv run anchor_rank.py                           # the counting bound
uv run code_complexity.py                       # how simple the codes are

# Experiments 14 to 16: resumable, 4 jobs at a time, about 10 hours in total on 4 cores
uv run leftover.py curves --seed 1              # Experiment 14, seeds 1 to 7 without 3, then confirm
uv run leftover.py report                       # Experiment 14, tables
uv run lm_family.py cache --model distil        # Experiment 16, states of another family
scripts/queue.sh < scripts/queue.txt            # Experiments 15 and 16, unfinished jobs
uv run lm_plots.py                              # plots for Experiments 14 to 16

# Experiment 17: resumable, about 3 hours of one core per listener. Needs the CNN/DailyMail test split
uv run huh.py --split test --first 24 --n 48 --minds smol,gpt2     # add --part 0 --parts 4 to share the work
uv run huh.py --split test --first 24 --n 36 --minds smol --stream 7 --cases article    # the ablation
uv run huh_table.py                             # the speaker with a trained table
uv run huh_trace.py 28                          # one message, whole conversations
uv run huh_plots.py                             # tables and plots

# Experiment 18, the audit. The first three need no model
uv run huh_audit_report.py                      # every number of the audit, from the raw rows
uv run huh_audit.py maths                       # checks the bound on 400 random beliefs
uv run huh_audit_plots.py                       # plots
uv run huh_audit.py run replay --part 0 --parts 4    # also: replay_qwen, decoys, papers, rules, sizes, endings

# Experiment 19, the safe version. About 4 hours on 4 cores for all jobs
uv run huh_safe_report.py                       # numbers and plot, needs no model
uv run huh_safe.py endings --part 0 --parts 4   # also: news, news_gpt2, news_qwen, inside, gibberish, careless
```

| File | Purpose |
|---|---|
| `sender.py` | Message generator and sender |
| `receiver.py` | Receiver and the joint training loop |
| `test_communication.py` | Tests, plus a printout of sample messages |
| `effective_bits.py` | Noise and rounding checks on `m` |
| `experiment.py` | All cross-pair experiments and plots |
| `anchor_check.py` | Anchor reliability by seed, and the anchors-first recipe |
| `anchor_study.py` | Experiments 7 to 12: senders, message types, anchors and scoring |
| `price.py` | Experiment 12: predicting the price without training |
| `lm_substrate.py`, `lm_handoff.py`, `scripts/lm_*.sh` | Experiment 13: two frozen language models |
| `leftover.py`, `lm_meaning.py`, `lm_family.py` | Experiments 14, 15 and 16 |
| `scripts/queue.sh`, `scripts/queue.txt` | Runs the jobs of Experiments 14 to 16, resumable |
| `lm_plots.py` | Plots for Experiments 14 to 16 |
| `test_lm_next.py` | Tests of Experiments 14 to 16 |
| `results/leftover.jsonl`, `results/lm_meaning.jsonl`, `results/lm_family.jsonl` | Rows for Experiments 14, 15 and 16 |
| `huh.py`, `test_huh.py` | Experiment 17: speaker, listener, runs and tests |
| `huh_table.py`, `huh_trace.py`, `huh_plots.py` | Experiment 17: the trained table, whole conversations, tables and plots |
| `results/huh.jsonl`, `results/huh_dev.jsonl` | Rows for Experiment 17, test and development. `version` 1 is 17a and `version` 2 is 17b |
| `CASE_STUDY.md` | The audit of Hash Until Heard: proofs, results, failures, novelty, verdict |
| `huh_audit.py`, `huh_audit_report.py`, `huh_audit_plots.py` | Experiment 18: runs, numbers and plots |
| `results/huh_audit.jsonl`, `results/huh_prompts.jsonl`, `results/huh_papers.jsonl` | Rows for Experiment 18, and the 12 new texts |
| `huh_safe.py`, `huh_safe_report.py`, `test_huh_safe.py` | Experiment 19: the safe version, its numbers and plot, and its tests |
| `huh_safe_fault.py`, `results/huh_safe_fault.jsonl` | Experiment 19: watches the rounding fault of the old listener |
| `results/huh_safe.jsonl`, `results/huh_safe_dev.jsonl` | Rows for Experiment 19, test and development |
| `batched.py` | GPU engine that trains several pairs at once |
| `anchor_plots.py` | Tables and plots for Experiments 7 to 9 |
| `anchor_rank.py`, `code_complexity.py` | The two analyses behind Experiment 7 |
| `test_anchor_study.py` | Tests of the message types, the anchors and the training schedule |
| `results/anchor_study.jsonl` | One row per trained pair for Experiments 7 to 12 |
| `results/price.jsonl`, `results/lm_substrate.jsonl`, `results/lm_handoff.jsonl` | Rows for Experiments 12 and 13 |
| `test_lm_handoff.py` | Tests of the language model handoff |
| `results/predictions.md` | Predictions, written before the results they concern |
| `research_papers/` | Reference papers |
| `RESEARCH_PLAN.md` | What comes next, with predictions and gates |
| `CLAUDE.md`, `.claude/`, `scripts/cloud_setup.sh` | Rules and setup for autonomous cloud sessions |
| `.github/workflows/check.yml` | Tests, plus one linear pair trained end to end, on every push |
| `results/results.json` | Numbers for Experiments 3 to 5 and the joint anchor sweep |
| `results/anchors_first.log`, `results/anchor_check.log` | Numbers for the other two parts of Experiment 6 |

Experiments 1 to 6 run on CPU, at about 450 MB of memory for `receiver.py`. Experiments 7 to 9 use the Mac GPU with `--gpu`, at about 500 MB. On Linux, leave `--gpu` out: `uv sync` installs the CPU build of PyTorch there.

## Experiment 1: can 16 bits fit through 4 floats?

**Result: yes.** All 65,536 messages are decoded exactly.

| Seed | Exact match | Step reached |
|---|---|---|
| 0 | 100% | 10,000 |
| 1 | 100% | 9,000 |
| 2 | 100% | 6,000 |

```
x = 0010000111000100
m = [+0.7513, -0.2906, -0.1468, +0.3395]
y = 0010000111000100  match: True
```

**Tests** (all pass on the seed 0 model):

| Test | What it checks |
|---|---|
| `test_test_set_covers_every_message` | The evaluation set holds all 65,536 distinct messages |
| `test_bottleneck_is_four_bounded_numbers` | `m` is 4 numbers in [-1, 1] |
| `test_output_matches_every_message` | Every message decodes exactly |
| `test_receiver_depends_on_m` | Shuffling `m` drops bit accuracy to about 50% |

## Experiment 2: how many bits are really inside the 4 floats?

**Result: 16 effective bits, about 4 per float**, not the 128 bits that four float32 values occupy.

| Noise std on `m` | Information recovered (lower bound, bits) | Exact match |
|---|---|---|
| 0 | 16.00 | 100% |
| 0.005 | 15.99 | 99.96% |
| 0.01 (training level) | 15.93 | 98.90% |
| 0.02 | 13.89 | 79.6% |
| 0.03 | 5.14 | 48.0% |

| Rounding each float to | Total bits | Exact match |
|---|---|---|
| 4 bits | 16 | 19.9% |
| 5 bits | 20 | 86.3% |
| 6 bits | 24 | 99.66% |
| 7 bits | 28 | 99.98% |
| 8 bits | 32 | 100% |

- The bound comes from this receiver's cross-entropy, so it measures what this decoder can extract.
- Each float is the main carrier for exactly 4 input bits, holding 61% of a bit's weight on average.
- In theory, four values in [-1, 1] at this noise level could carry roughly 22 bits.

## Experiment 3: swapping receivers, and the cost of a bridge

**Question:** does `receiver_B` understand `sender_A`, and how many paired examples fix it?

Channels: analog (4 floats), binary (16 values of ±1, straight-through gradient) and codebook (8 slots of 4 one-hot symbols). Four slots of 4 symbols would hold only 8 bits, so 8 slots were used.

**Zero-shot swap: 0 of 65,536 messages right on all three channels**, with about 50% of bits correct.

| Bridge | Binary, 16 bits | Codebook, 8 × 4 | Analog, 4 floats |
|---|---|---|---|
| Linear | 32 | 1,024 (98.7% at 256) | never (0%) |
| MLP 64 | 64 | 128 | never (0%) |
| MLP 1,024 | 32 | 256 | never (0%) |
| Deep | 256 (95% at 64) | 256 | never (50% at 61,440) |

![Alignment cost by channel](results/alignment.png)

- **Binary:** the linear bridge's error goes to about zero. For ±1 codes, that means B's code is A's with bits reordered or flipped.
- **Analog:** the relation between the codes is strongly nonlinear. The deep bridge starts working at about 4,096 pairs.

**What went wrong on the way:** the codebook first failed to learn its own task, so its first bridge results were thrown out.

| Codebook training attempt | Seed 1 | Seed 2 |
|---|---|---|
| Plain straight-through softmax | 29.4% | 54.5% |
| Gumbel noise, temperature 2 to 0.3 | **100%** | 75.0% |
| Same, plus a symbol-balance penalty | 75.0% | 62.5% |
| Gumbel noise, fixed temperature 1 | 81.3% | 67.2% |
| Temperature 2 to 0.3, sender learning rate 3e-2 | 66.4% | 81.3% |
| Temperature 4 to 0.5, sender learning rate 1e-2 | 100% | 48.2% |
| Soft Gumbel, sender learning rate 3e-3 | 70.5% | 51.6% |
| Soft Gumbel, sender learning rate 1e-2 | 65.3% | 76.6% |

With the second recipe, seeds 3, 4 and 5 stalled at 44.4%, 60.9% and 49.9% after 12,000 steps, and seed 6 reached 100%. The codebook therefore uses **seeds 1 and 6**, while every other channel uses seeds 1 and 2.

## Experiment 4: is it discreteness or width?

**Question:** binary had 16 channel values and analog had 4. Does a 16-float analog channel also align cheaply?

**Result: yes.** The linear bridge reaches 99.6% at 64 pairs, so dense packing was the main problem, not continuous values.

| Bridge | Binary, 16 bits | Analog, 16 floats | Analog, 4 floats |
|---|---|---|---|
| Linear | 32 | 64 (94% at 32) | never |
| MLP 64 | 64 | 1,024 (96% at 256) | never |
| MLP 1,024 | 32 | 1,024 | never |
| Deep | 256 | 1,024 (98% at 256) | never |

- The code stayed continuous: median |m| is 0.38, and only 0.05% of values exceed 0.95.
- Zero-shot swap still fails, with 3 of 65,536 messages right.
- Discrete values still help: fewer pairs, and 100% instead of a 99.8% plateau with the linear bridge.

## Experiment 5: how narrow can the channel get?

**Question:** as the channel narrows from 16 to 4 floats, does alignment cost rise smoothly or jump?

**Result: both, depending on the bridge.** The linear bridge jumps from 64 pairs to never somewhere between 12 and 16 floats. The deep bridge gets gradually more expensive.

Pairs needed for 99%, with the best score reached if it never got there:

| Floats | Linear | MLP 64 | MLP 1,024 | Deep |
|---|---|---|---|---|
| 16 | 64 | 1,024 | 1,024 | 1,024 |
| 12 | never (13.6%) | never (65.6%) | never (96.1%) | 4,096 |
| 8 | never (0.04%) | never (0.4%) | never (2.8%) | 16,384 |
| 6 | never (0.01%) | never (0.1%) | never (0.4%) | 16,384 |
| 4 | never (0%) | never (0.01%) | never (0.01%) | never (50%) |

![Alignment cost by channel width](results/width_sweep.png)

**Why the linear bridge jumps:** below 16 floats, each sender keeps only some directions of the input, and two seeds keep different ones.

| Floats | Overlap of the directions A and B keep | Messages a linear readout recovers from A's `m` |
|---|---|---|
| 16 | 100% | 99.98% |
| 12 | 73% | 21.1% |
| 8 | 46% | 0.7% |
| 6 | 29% | 0.1% |
| 4 | 23% | 0.02% |

Two random subspaces would overlap by width/16, which is close to what was measured.

**Prediction made before the run:** a sharp jump for the linear bridge just below 16 floats. The jump was right. The theoretical ceilings behind it (98.9% at 12 floats, 59.8% at 8) turned out to be far above what the codes reached.

**Caveats:** 13 to 15 floats were not tested, so the exact threshold is unknown. "Never" for the one-hidden-layer MLPs partly reflects their short training: at 12 floats the wide MLP hit 96% at 1,024 pairs, then fell to about 50% with more data.

## Experiment 6: do shared anchors rescue a narrow channel?

**Question:** at 8 floats, a linear bridge never works and a deep bridge needs 16,384 pairs. Does a small set of shared examples during training fix that?

**Result: yes, from about 20 anchors, if they are learned before the task.** The two pairs end up with the same code, so no bridge is needed.

**Setup.** A third pair (seed 3) that solves the task supplies the shared spec: its codes for N fixed messages, as pairs `(x, m_anchor)`. A (seed 1) and B (seed 2) train separately and see only those N anchors. Anchor messages are never used to fit or score a bridge. Re-training the control after the code change gave identical results.

### 6a. Anchors and task trained together

Loss: task loss + 10 × mean squared error on the anchors.

| Anchors | Overlap | A to B, no bridge | B to A, no bridge | Linear bridge, best | Pairs for 99% |
|---|---|---|---|---|---|
| 0 (control) | 46% | 0% | 0% | 0.04% | never |
| 4 | 55% | 0.006% | 0.01% | 0.09% | never |
| 8 | 49% | 0.02% | 0.02% | 0.10% | never |
| 16 | 90% | 44.6% | 25.3% | 54% | never |
| 20 | 98% | 51.0% | 85.0% | 62% | never |
| 32 | 99% | 60.4% | 99.3% | 70% | never |
| 64 | 99.98% | 99.997% | 100% | 99.996% | 16 (0 with no bridge) |
| 256 | 98% | 50.0% | 60.7% | 50% | never |

![Effect of shared anchors](results/anchors.png)

256 anchors did worse than 64, so more seeds were tested. The score is how well the new receiver reads the shared code with no bridge:

| Anchors | Seed 2 | Seed 4 | Seed 5 |
|---|---|---|---|
| 32 | not run | 73.8% | not run |
| 64 | not run | 100% | 79.9% |
| 256 | 50.0% | 50.0% | 100% |

So success is a matter of luck. In both 256-anchor failures, the sender's weights are clearly off for two of the 16 input bits and close to the shared code elsewhere. The likely cause is that the pair settles into a nearly right code that already solves its own task.

### 6b. Anchors first, then the task

The sender is fitted to the anchors alone for 3,000 steps, then trained as in 6a.

| Anchors | Overlap | A to B, no bridge | B to A, no bridge |
|---|---|---|---|
| 8 | 52% | 0.05% | 0.07% |
| 16 | 97% | 86.1% | 70.0% |
| 20 | 99.9% | 99.998% | 100% |
| 32 | 99.99% | 100% | 100% |
| 64 | 99.97% | 100% | 100% |
| 256 | 99.99% | 100% | 99.998% |

- **The threshold matches a parameter count.** The sender has 17 parameters per output (16 weights and a bias), so about 17 anchors are enough to determine it. 16 falls just short and 20 works.
- **This is a shared code, not a cheaper translation.** Anchors replace the bridge instead of making it easier to learn.
- **Overlap is a poor success measure.** In 6a, 99% overlap still left one direction at 60%.

**Caveats:** 6b used one seed pair per anchor count. The low threshold depends on the sender being one linear layer, and a larger sender should need more anchors (tested in Experiments 7 and 8). Anchors also have to be shared before training, so this doesn't help two models that are already trained.

## Experiment 7: does the price of a shared code grow with the sender?

**Question:** Experiment 6 needed about 20 anchors for a sender with 17 weights per output. Do anchors just pin down weights, one equation at a time? If so, real models would need millions.

**Result: no.** From 408 to 6,408 weights, the number of anchors needed stays between 96 and 128.

**Setup.** Same anchors-first recipe, 8 floats and 16-bit messages as Experiment 6b. The only variable is the sender: `tanh(Linear(H, 8)(GELU(Linear(16, H)(x))))` with `H` hidden units. The teacher (seed 3) has the same size as the students. Each point trains 3 pairs of students: seeds (1, 2), (4, 5) and (6, 7).

**The counting bound.** One anchor fixes 8 numbers, so P weights need at least P/8 anchors to be pinned down. `anchor_rank.py` confirms it at 0, 16, 32 and 64 hidden units: the anchors determine every weight at exactly P/8 (rounded up) and not one anchor earlier.

**Two ratios.** Anchors / P is the ratio asked for, but it looks small even when counting explains everything: the linear sender needs only 0.15 anchors per weight. Numbers shared per weight (8 × anchors / P) is the fair test, because pure counting predicts a value of about 1 or more.

### 7a. Bigger senders

Anchors needed means the smallest tested count where every run scores at least 99%, and stays there at larger counts.

| Hidden units | Weights P | P/8 | Anchors needed | Anchors / P | Numbers per weight | Needed before the task stage |
|---|---|---|---|---|---|---|
| linear | 136 | 17 | 20 | 0.147 | 1.18 | 20 |
| 16 | 408 | 51 | 96 | 0.235 | 1.88 | 128 |
| 32 | 808 | 101 | 96 | 0.119 | 0.95 | 192 |
| 64 | 1,608 | 201 | 96 | 0.060 | 0.48 | 192 |
| 128 | 3,208 | 401 | 128 | 0.040 | 0.32 | 192 |
| 256 | 6,408 | 801 | 96 | 0.015 | 0.12 | 256 |

![Anchors needed against sender size](results/capacity.png)

Exact match between two students with no bridge, median of 6 scores (3 pairs, both directions), lowest in brackets:

| Anchors | 16 hidden | 32 hidden | 64 hidden | 128 hidden | 256 hidden |
|---|---|---|---|---|---|
| 16 | 0.2% (0.2%) | 0.9% (0.1%) | 0.3% (0.1%) | 0.3% (0.2%) | not run |
| 32 | 16.8% (3.0%) | 43.3% (23.5%) | 18.6% (14.0%) | 37.7% (25.1%) | not run |
| 48 | 52.2% (30.1%) | 98.0% (93.6%) | 66.3% (59.5%) | 90.4% (34.0%) | not run |
| 64 | 99.4% (78.5%) | 99.2% (98.5%) | 73.5% (66.8%) | 95.8% (93.6%) | 95.7% (82.8%) |
| 96 | 99.98% (99.8%) | 99.7% (99.4%) | 99.7% (99.6%) | 97.6% (78.9%) | 99.9% (99.2%) |
| 128 | 99.99% (99.99%) | 99.9% (99.6%) | 99.9% (99.9%) | 99.9% (99.7%) | 99.99% (99.97%) |
| 192 | >99.99% (99.99%) | 99.99% (99.8%) | 99.99% (99.9%) | >99.99% (99.99%) | >99.99% (99.99%) |
| 256 | >99.99% (99.99%) | >99.99% (99.8%) | 100% (>99.99%) | 100% (>99.99%) | 100% (>99.99%) |
| 512 | 100% (99.99%) | 99.98% (99.9%) | 100% (100%) | 100% (100%) | not run |
| 1,024 | 100% (99.99%) | 100% (>99.99%) | 100% (>99.99%) | 100% (>99.99%) | 100% (100%) |

- **Anchors alone also flatten out,** at 192 to 256. The last column of the first table shows this: it tests whether the teacher's receiver can read a student that has only seen the anchors.
- **The task does part of the work.** At 128 hidden units and 96 anchors, students score 30 to 41% after the anchors alone. After the task stage, the median swap is 97.6%. Being forced to encode every message pulls the students towards the same code.
- **The task cannot do it alone.** With no anchors, swaps stay at 0.005% or lower.
- Every student solved its own task (100%).

### 7b. Same senders, but a linear shared code

**Question:** is the price set by how complex the shared code is? Here the teacher is always the linear sender, and only the students are MLPs.

| Anchors | 32 hidden | 64 hidden |
|---|---|---|
| 16 | 0.6% (0.3%) | 0.2% (0.1%) |
| 20 | 1.4% (0.4%) | 2.7% (2.3%) |
| 32 | 23.1% (16.9%) | 17.8% (12.9%) |
| 64 | 98.3% (73.9%) | 39.2% (30.9%) |
| 128 | >99.99% (99.99%) | 99.96% (87.1%) |

**Result: a simpler code is not cheaper.** A linear student learns this code from 20 anchors. MLP students need about 128, and one of six scores at 64 hidden units was still 87% there. So the price depends on what the student could have learned, not on what it has to learn.

### What sets the price

`code_complexity.py` fits each teacher's code, before the `tanh`, with simple terms:

| Teacher | Single bits (17 coefficients per float) | Plus bit pairs (137 per float) |
|---|---|---|
| 16 hidden | 91.6% | 99.95% |
| 32 hidden | 85.9% | 99.94% |
| 64 hidden | 83.0% | 99.8% |
| 128 hidden | 85.5% | 99.9% |
| 256 hidden | 86.0% | 99.7% |

Small MLPs at these sizes behave almost like functions of single bits and bit pairs. Pinning down 137 coefficients takes about 137 anchors, close to the measured plateau, and the task stage lowers that slightly.

**Working hypothesis:** the price of a shared code follows the *effective* complexity of the sender, not its parameter count. It is a hypothesis because the 137 was noticed after seeing the results up to 128 hidden units.

**Predictions** (all logged in `results/predictions.md` before the data):

| Prediction | Outcome |
|---|---|
| Threshold tracks P/8 | Wrong from 64 hidden units up |
| 256 hidden units stays at or below about 137, not 801 | Right: 96 |
| MLP students need clearly fewer than 128 anchors for a linear code | Wrong: about 128 |

**What went wrong on the way:** training one pair at a time on the CPU would have taken about four hours, so `batched.py` trains several models at once on the GPU. It was checked against the CPU version first: the scores after the anchor stage were identical, and the final ones differed by at most 5 points at 16 anchors and 0.04 at 20. Its first version used 3.5 GB of memory and pushed swap past 2 GB. Smaller batches brought that down to about 0.5 GB.

**Caveats:** one teacher per size, and 16-bit inputs only. More input bits mean more bit pairs, so the plateau should rise with message length (tested in Experiment 11).

## Experiment 8: is 20 anchors a real threshold or a lucky draw?

**Result: real.** Experiment 6b used one seed pair and one set of anchors. This repeats the boundary for the linear sender.

### 8a. Three seed pairs, same anchors

| Anchors | Seeds 1, 2 | Seeds 4, 5 | Seeds 6, 7 |
|---|---|---|---|
| 16 | 86.6% / 70.9% | 45.5% / 30.4% | 100% / 99.9% |
| 20 | 99.99% / 100% | 99.8% / 100% | 100% / 100% |
| 32 | 100% / 100% | 99.97% / 100% | 100% / 100% |
| 64 | 100% / 100% | 100% / 100% | 100% / 100% |

Each cell shows A to B / B to A.

### 8b. Three anchor draws, same seeds (1, 2)

| Anchors | Draw 1 (as in 6b) | Draw 2 | Draw 3 |
|---|---|---|---|
| 16 | 86.6% / 70.9% | 50.2% / 60.7% | 96.1% / 87.6% |
| 20 | 99.99% / 100% | 100% / 100% | 100% / 100% |
| 32 | 100% / 100% | 100% / 100% | 100% / 100% |
| 64 | 100% / 100% | 100% / 100% | 100% / 100% |

- **20 works every time** (99.84% or better in 10 scores), and **16 is a lottery** (30% to 100%).
- The reason is the counting bound: 17 anchors determine a linear sender, and 16 leave one direction per output free. Whether that direction matters depends on the run.
- Before the task stage there is no luck at all: every student scores 24 to 46% at 16 anchors and 100% at 20.
- 17 to 19 anchors were not tested.

**The MLP sender has a threshold too, but a softer one.** The same three draws at 128 hidden units, seeds (1, 2):

| Anchors | Draw 1 | Draw 2 | Draw 3 |
|---|---|---|---|
| 64 | 96.0% / 94.7% | 91.6% / 83.0% | 99.6% / 99.4% |
| 96 | 94.4% / 78.9% | 99.8% / 99.7% | 99.4% / 99.4% |
| 128 | 99.7% / 99.9% | 99.9% / 99.97% | 99.96% / 99.9% |
| 192 | >99.99% / >99.99% | >99.99% / >99.99% | 100% / 99.99% |

Two of the three draws already work at 96 or below. The drop to 78.9% in the first draw is the reason Experiment 7 lists 128 for this size.

## Experiment 9: do structured messages change the picture?

**Question:** random bits have no redundancy. When messages have structure, do anchors still lock two senders together, and is anchoring to a shared receiver cleaner than anchoring the code?

**Setup.** Linear sender, 8 floats, the same 3 seed pairs. Only the messages change, and each message type has its own teacher (seed 3).

| Messages | Rule | Information | Dimensions spanned |
|---|---|---|---|
| Random | 16 free bits | 16 bits | 16 |
| Copied | 12 free bits, then bits 1 to 4 repeated | 12 bits | 12 |
| Parity | 12 free bits, then the parity of each group of three | 12 bits | 16 |
| Correlated | each bit repeats the previous one with probability 0.9 | 8.03 bits | 16 |

Copied and parity messages carry the same information. They differ only in whether the redundancy is visible to a linear sender.

For correlated bits, exact match is weighted by how likely each message is, and training stops at 99.99% instead of 100%, because the rarest messages have a probability near 1e-15. Always guessing the most common message would score 10.3%.

### 9a. Anchoring the code

Exact match between two students with no bridge, median of 6 scores, lowest in brackets:

| Anchors | Copied | Parity | Correlated |
|---|---|---|---|
| 0 | 0.0% (0.0%) | 0.0% (0.0%) | 0.0% (0.0%) |
| 8 | 6.2% (4.0%) | 0.4% (0.3%) | 43.9% (33.3%) |
| 12 | 51.4% (43.1%) | 2.8% (1.9%) | 61.0% (55.0%) |
| 14 | 100% (99.95%) | 46.6% (24.6%) | 96.5% (80.5%) |
| 16 | 100% (100%) | 99.1% (97.9%) | 92.4% (76.9%) |
| 20 | 100% (100%) | 100% (99.8%) | 91.9% (90.1%) |
| 32 | 100% (100%) | 100% (100%) | 99.99% (99.99%) |
| 64 | 100% (100%) | 100% (100%) | 99.99% (99.99%) |

- **Anchors still work on structured messages.** With none, swaps score 0.05% or lower.
- **Dimensions set the price, not information.** Copied and parity messages both hold 12 bits, but need 14 and 20 anchors. Correlated bits hold only 8 bits and need the most, 32.
- **Correlated bits missed my prediction of 17.** Typical messages look alike, so random anchors repeat themselves. The first 20 span only 15 of the 17 directions (16 plus a bias), while 32 span all 17.

**Anchors chosen on purpose.** If spanning is what matters, picking anchors that differ as much as possible should reach the minimum. This was predicted before the run.

| Messages | Anchors | Exact match, median of 6 (lowest) |
|---|---|---|
| Random | 17 | 100% (99.99%) |
| Copied | 13 | 100% (100%) |
| Parity | 17 | 100% (100%) |
| Correlated | 17 | 99.99% (99.99%) |

**It does, in all 24 scores.** Correlated bits go from 32 random anchors to 17 chosen ones. For a linear sender this is the counting bound, so no smaller set can determine the code.

![Structured messages](results/structured.png)

### 9b. Anchoring to a frozen receiver instead

The student never sees the teacher's codes. It gets N messages and the teacher's frozen receiver, and must make that receiver output the right bits. Then it trains with its own receiver as usual, with this loss kept on.

| Shared messages | Random | Copied | Parity |
|---|---|---|---|
| 20 | 0.0% (0.0%) | 5.4% (2.5%) | 0.5% (0.1%) |
| 64 | 1.6% (0.7%) | 99.5% (84.4%) | 21.8% (10.4%) |
| 256 | 38.4% (28.2%) | 100% (99.95%) | 58.9% (38.1%) |
| 1,024 | 98.4% (44.8%) | 100% (98.6%) | 40.5% (29.5%) |
| 4,096 | 48.9% (30.9%) | 100% (99.7%) | 51.1% (38.5%) |

**Result: it is worse in every case.**

- **It gets stuck.** Many students settle where the shared receiver reads only 58 to 77% of their messages. This happened to 20 of 36 students on random and parity messages with 256 or more shared messages, and going from 256 to 4,096 did not help. A correct bit only says that `m` is somewhere in the right region, so there are many nearly right solutions.
- **It costs more to share.** 20 code anchors are 160 numbers plus the messages. The receiver alone is 138,000 weights.
- **It does work when the problem is easier:** copied messages reach 98.6% or better in every run from 256 messages.
- **What was not tried:** a longer first stage, restarts, or using both losses together. The two losses are also on different scales (10 × squared error against cross-entropy).

**Caveats for Experiment 9:** a linear sender only, one teacher per message type, and small embeddings were not tested. Four of the pairs contain a student that ran out of steps just short of its own target (99.99% instead of 100%, or a hair under 99.99% for correlated bits). They are kept in the tables.

## Experiment 10: does the plateau survive a second teacher?

**Result: yes.** With a new teacher, 64 and 256 hidden units both need 96 anchors again. Growing the sender from 1,608 to 6,408 weights does not raise the price.

**Question:** Experiment 7 used one teacher per sender size. If that teacher happened to have an easy code, the plateau at 96 to 128 anchors could be luck.

**Setup.** As in Experiment 7a, at 64 and 256 hidden units with 64, 96 and 128 anchors and the same 3 seed pairs. The only change is the teacher: seed 8 instead of seed 3. The old teacher was then repeated on the CPU, because Experiment 7 ran on the Mac GPU.

Exact match between two students with no bridge, median of 6 scores, lowest in brackets:

| Anchors | 64 hidden, new teacher | 256 hidden, new teacher | 64 hidden, old teacher, CPU | 64 hidden, old teacher, Mac GPU |
|---|---|---|---|---|
| 64 | 76.5% (67.4%) | 96.3% (94.5%) | not run | 73.5% (66.8%) |
| 96 | 99.9% (99.7%) | 99.96% (99.9%) | 99.7% (99.4%) | 99.7% (99.6%) |
| 128 | 99.97% (99.8%) | >99.99% (99.97%) | 99.96% (99.94%) | 99.94% (99.91%) |

- **The prediction was right:** 99% in all 6 scores by 128 anchors at both sizes, and at neither size with 64.
- **The engine does not matter here.** The lowest CPU score is 0.2 points below the lowest GPU score at 96 anchors, and slightly above it at 128. The limit set in advance was 2 points.
- **The task stage still does part of the work.** At 96 anchors, the teacher's receiver reads students at 35 to 36% (median) before the task.
- One linear pair was also checked with the new teacher and 20 anchors, by the automatic check: 99.98% and 100%.

**Failures and caveats:** all 48 students solved their own task. At 64 hidden units and 64 anchors, one seed pair already reached 98% while the other two stayed at 67 to 77%, so below the price the result depends on the seed. Two teachers are few, and all runs used the same anchor draw.

## Experiment 11: how does the price grow with message length?

**Result: faster than the message.** From 8 to 20 bits the message grows 2.5 times and the price grows 10 times, from 16 to 160 anchors. Longer messages get relatively more expensive to agree on.

**Question:** if the plateau of Experiment 7 comes from bit pairs, the price should grow with the square of the message length. If it comes from the messages' dimensions alone, it should grow in a straight line. If it comes from weights, it should hardly move.

**Setup.** 128 hidden units, 8 floats, 3 seed pairs, a new teacher per length. The only variable is the number of bits.

| Bits | Anchors needed | Anchors per bit | Needed before the task stage | Pairs, 1 + n + n(n-1)/2 | Linear, from 16 bits | Counting, P/8 |
|---|---|---|---|---|---|---|
| 8 | 16 | 2 | 24 | 37 | 68 | 273 |
| 12 | 48 | 4 | 136 | 79 | 98 | 337 |
| 16 | 128 | 8 | 192 | 137 | 128 | 401 |
| 20 | 160 | 8 | 384 | 211 | 158 | 465 |

Exact match between two students with no bridge, median of 6 scores, lowest in brackets:

| Anchors | 8 bits | 12 bits | 16 bits | 20 bits |
|---|---|---|---|---|
| 8 | 69.5% (44.1%) | | | |
| 12 | 98.0% (93.0%) | | | |
| 16 | 100% (99.2%) | | | |
| 24 | 100% (100%) | 87.5% (72.8%) | | |
| 32 | 100% (100%) | 97.5% (96.6%) | | |
| 40 | 100% (100%) | 99.6% (98.6%) | | |
| 48 | 100% (100%) | 99.8% (99.4%) | | |
| 64 | 100% (100%) | 99.9% (99.8%) | 95.3% (77.8%) | |
| 96 | 100% (100%) | 99.99% (99.9%) | 99.0% (91.1%) | |
| 128 | | 100% (100%) | 99.96% (99.8%) | 99.97% (76.7%) |
| 160 | | | 99.99% (99.97%) | 99.95% (99.93%) |
| 192 | | 100% (100%) | >99.99% (99.99%) | 99.95% (99.94%) |
| 256 | | | | 99.86% (99.84%) |
| 384 | | | | 99.59% (99.55%) |

- **Counting weights fails again:** it predicts 1.7 times growth, and the price grew 10 times.
- **No simple formula fits the full recipe.** Bit pairs have about the right growth at the top but ask for too many anchors at 8 and 12 bits, where the task stage does more of the work. Before the task stage the growth is 16 times.
- **More anchors slightly hurt at 20 bits,** from 99.95% at 192 to 99.6% at 384. All 20-bit students ran out of steps, so this looks like short training. It was not tested.

**Wrong predictions:** I bet on 32, 80, 128 and 224 anchors. Only 16 bits was right, and the others were too high. The bet that the price at 20 bits is at least 5 times the price at 8 bits held.

**Failures and caveats:** the first grids began too high, at 24 and 48 anchors, so lower counts were added after seeing that. At 20 bits, students solve their own task at 99.98% or better, not 100%, and one seed pair at 128 anchors stayed at 77 to 78% while the other two were above 99.9%. The run was stopped once by a time limit and continued. One teacher per length.

## Experiment 12: can the price be predicted before training?

**Result: the first attempt failed its gate, 11 of 15. A second one, fixed in advance and tested on 14 new conditions, passed with 13 of 14.** The winning rule trains no student and does not look at the shared code. But simply counting bits and bit pairs gets 12 of 14, so the kernel adds little on these messages.

**What is predicted:** the price before the task stage. It is the smallest number of anchors at which the teacher's receiver reads all 6 students at 99%, after the anchors and before the task. A prediction counts as right within a factor of 1.5.

### 12a. The registered rule fails

The rule regresses the teacher's code from the anchors, with the tangent kernel of an untrained sender. The price is where the error falls below a threshold and stays there. One condition set the threshold.

| Rule | Held-out conditions, of 15 | MLP senders only, of 11 |
|---|---|---|
| **Kernel error (registered rule)** | **11, needed 12** | 7 |
| Kernel guess read by the teacher's receiver | 7 | 3 |
| Constant | 7 | 7 |
| P/8 | 9 | 5 |
| Bit pairs, scaled on the same condition | 8 | 8 |

**The gate failed.** The misses were 16, 32 and 256 hidden units and 8 bits. The kernel's error has a bump near its own rank, and a floor for wide senders. Trained students show neither, so "stays there" asked too much.

### 12b. A second attempt on unseen conditions

Three rules were chosen by looking at those 16 conditions, then committed before anything ran on 14 new ones: other sizes, lengths, structured messages with MLP senders, and new teachers.

| Condition | Measured | A: kernel error | B: kernel open | C: bit pairs | Constant | P/8 |
|---|---|---|---|---|---|---|
| 24 hidden | 136 | 160 | 192 | 178 | 155 | 76 ✗ |
| 48 hidden | 160 | 160 | 192 | 178 | 155 | 151 |
| 96 hidden | 192 | 160 | 192 | 178 | 155 | 301 ✗ |
| 512 hidden | 192 | 160 | 192 | 178 | 155 | 1,601 ✗ |
| 64 hidden, 10 bits | 80 | 68 | 68 | 73 | 155 ✗ | 153 ✗ |
| 64 hidden, 14 bits | 160 | 136 | 136 | 138 | 155 | 185 |
| 64 hidden, 18 bits | 272 | 384 | 224 | 224 | 155 ✗ | 217 |
| 64 hidden, copied | 112 | 96 | 112 | 103 | 155 | 201 ✗ |
| 64 hidden, parity | 192 | 136 | 160 | 162 | 155 | 201 |
| 64 hidden, correlated | 112 | 40 ✗ | 96 | 178 ✗ | 155 | 201 ✗ |
| 16 hidden, 12 bits | 80 | 80 | 112 | 103 | 155 ✗ | 43 ✗ |
| 256 hidden, copied | 224 | 96 ✗ | 96 ✗ | 103 ✗ | 155 | 801 ✗ |
| 128 hidden, linear code | 160 | 80 ✗ | 160 | 178 | 155 | 401 ✗ |
| 128 hidden, linear code, parity | 136 | 96 | 160 | 162 | 155 | 401 ✗ |
| **Right, of 14 (12 needed)** | | **11** | **13** | **12** | **11** | **4** |
| **Average factor off** | | 1.39 | 1.22 | 1.24 | 1.32 | not computed |

- **Rule B, "kernel open":** the first count where the anchors leave 1% or less of the untrained kernel's variance unexplained. It needs the sender's architecture and the messages, nothing else.
- **Rule C, "bit pairs":** 1.3 times the number of independent functions among a constant, single bits and bit pairs.
- **The kernel earns its place in one case,** correlated bits, where it sees that typical messages look alike and counting does not. One case out of 14 is weak evidence.
- **The shared code hardly matters.** Rule A looks at it and does worse than rule B, which fits Experiment 7b.
- **The one miss of rule B** is borderline: at 256 hidden units and copied bits, every score is between 98.2% and 99.9% from 96 anchors up to 192.

**Wrong predictions:** I expected 12, 10 and 11 for rules A, B and C, and 7 for the constant. The truth is 11, 13, 12 and 11.

**Caveats:** the conditions are easier than I thought, since one constant gets 11 of 14. The rules predict the price before the task stage, and the full recipe costs 1.2 to 2.8 times less, by an amount that nothing here predicts. Messages are bits, where the kernel and the counting rule nearly agree by construction.

### 12c. Can chosen anchors lower the price?

**Result: they help a typical pair a lot, and the worst pair only a little.** Anchors were picked with the kernel of an untrained sender: each pick is the message that the earlier picks say least about. Full recipe, exact match between two students, median of 6, lowest in brackets:

| Anchors | 64 hidden, random | 64 hidden, chosen | 128 hidden, random | 128 hidden, chosen |
|---|---|---|---|---|
| 40 | not run | 54.8% (42.5%) | not run | 86.5% (83.0%) |
| 48 | not run | 83.3% (57.6%) | not run | 94.7% (59.8%) |
| 64 | 72.7% (62.3%) | 99.2% (96.3%) | 95.3% (77.8%) | 99.5% (97.6%) |
| 80 | 98.1% (94.6%) | 99.8% (98.8%) | 94.0% (77.6%) | 99.2% (98.3%) |
| 96 | 99.7% (99.4%) | 99.8% (99.1%) | 99.0% (91.1%) | 99.97% (99.95%) |

- **By the strict rule** (all 6 scores at 99%), chosen anchors need 96 at both sizes, against 96 and 128 for random ones. I predicted 64, which is wrong: at 64 the median passes and the worst score misses by 1.4 to 2.7 points.
- **They do remove most of the bad luck.** At 64 anchors the worst score rises from 62% and 78% to 96% and 98%.
- The prediction "not below 40" held. Choosing examples with a tangent kernel is known (see "Prior work").

## Experiment 13: do two language models need as few shared examples?

**Result: the recipe works and beats every rival tested, but the price does not carry over cleanly.** Two frozen language models that never met pass a 16-bit fact through 8 floats, with no bridge. That needs 384 shared sentences, not the 61 the sentences' dimensions suggest, and not the 513 weights per float either. **Gate 3 is passed. The low-price claim is only partly confirmed.**

**Question.** The sender adapter has 513 weights per float, but the sentences vary in about 61 directions (1 + 4 x 15). If the price follows what varies, it is near 61. If it follows weights, it is near 513.

**Setup.** Pythia-70m, trained from different seeds, all weights frozen. The pairs are seeds 1 and 2, 4 and 5, 6 and 7. The teacher is seed 3.

```
" Sarah left the red key in the kitchen."   4 slots of 16 values = 16 bits
  -> frozen LM A, state after layer 3 of 6, last token -> Linear(512, 8), tanh, noise 0.01 = m
  -> MLP -> 4 soft prompt vectors -> frozen LM B + one fixed question per slot
  -> forced choice between the 16 values of each slot
```

Exact match means all 4 slots are right, on 8,192 sentences kept out of training and out of the anchors. Chance is 1 in 65,536. Every model gets 3,000 task steps. The only variable is how the pairs come to agree.

**Substrate checks**

| Check | Result |
|---|---|
| Linear probe on A's state, all 4 slots | 100% on seeds 1, 2 and 3 |
| Share of the state that is a plain sum of one vector per slot value | 97.7%, 97.4%, 99.0% |
| LM reads the plain sentence, best to worst slot | 85% to 6%, 85% to 12%, 79% to 8% |
| Own receiver | 100% for all 7 models |
| Shuffled `m`, and no `m` | 0.00%, and 6 to 7% per slot, which is chance |
| Teacher with the language model taken out of the receiver | **100%, the same as with it** |

**Main result.** Exact match from one model to the other, median of 6 directions, lowest in brackets:

| Shared sentences | Anchors first | Late refit | MLP bridge | Linear bridge | Anchors, no task |
|---|---|---|---|---|---|
| 64 | not run | 18.9% (7.9%) | 0.09% (0.02%) | 0.04% (0.00%) | 15.4% (5.7%) |
| 128 | 98.63% (96.5%) | 78.2% (45.6%) | 0.15% (0.06%) | 0.04% (0.00%) | 74.1% (45.6%) |
| 256 | 99.48% (98.25%) | 96.9% (82.7%) | 0.24% (0.09%) | 0.03% (0.00%) | 93.8% (82.3%) |
| 384 | 99.84% (99.16%) | 98.65% (91.5%) | 1.2% (0.48%) | 0.02% (0.00%) | 98.0% (92.8%) |
| 512 | not run | 99.38% (96.1%) | 5.4% (3.2%) | 0.04% (0.00%) | 99.11% (96.9%) |
| 1,024 | not run | 99.90% (98.95%) | 55.7% (20.4%) | 0.04% (0.00%) | 99.76% (99.13%) |

- **Zero-shot swap: 0.01%.** With no shared examples, nothing gets through.
- **Anchors first beats the bridge in all 6 directions,** by more than 95 points at 128 sentences.
- **It also beats the late refit** in all 6 directions at 128, 256 and 384. The late refit trains a new sender for A on B's finished code, from the same N sentences. At 128 the gap is 20 points in the median. At 256 it is 2.6 points in the median and 15.5 in the worst case. At 384 the median gap is only 1.2 points. I had fixed 2 points as the limit for "no advantage", so by that rule **sharing before training pays off only when shared sentences are few.**

**What the price says.** Before any student was trained I fixed the verdicts: 128 or fewer means "the idea carries over", more than 384 means "it does not", in between means "partly". The price is 384, so the verdict is **partly**, at the very edge.

| | Anchors needed, 99% in all 6 |
|---|---|
| Anchors first, then the task | **384** |
| Anchors alone, no task | **1,024** (512 is enough for the median) |
| Late refit | more than 1,024 on the strict rule (worst 98.95%) |
| Predicted for anchors alone: kernel open (rule B, the winner of Experiment 12) | 128, wrong by 8 times |
| Predicted: counting functions (rule C) | 79, wrong by 13 times |
| Predicted: published pair formula, d (1 + 1/r) | 122, wrong by 8 times |
| Predicted: kernel error (rule A, needs the teacher's code) | 1,024, right |

- **The code-free prediction fails here.** Rule B won on bits and is far off on language models. Only the rule that looks at the shared code gets it right. It is one condition on a coarse grid, so it is a hint, not a result.
- **A likely reason, not tested:** the state is not exactly a sum over slots. The other 1 to 3% spreads over many small directions, and after scaling every unit to the same variance the adapter picks those up. Anchors alone must pin them down.
- **The task stage does much of the work,** as in the toy setup. At 128 sentences it lifts the median from 74% to 99%.

**Predictions**

| Prediction | Outcome |
|---|---|
| Price 256 | Wrong: one direction of six is at 98.25% there |
| At 128, median 95% or more and the worst below 99% | Right |
| Zero-shot below 0.1%, linear bridge below 1%, MLP bridge below 10% at 256 | Right |
| Late refit 70 to 92% at 256 | Wrong: 96.9% |
| Anchors alone 70 to 92% at 256 | Wrong: 93.8% |
| 99% of the state's variance in 40 to 70 directions | Wrong for seed 3 as measured (12). After scaling the units: 61, 58 and 55 |
| Seed 1 to seed 2 passes at 384, narrowly | Right: 99.16% |
| At 64, median between 40% and 90% | Not tested: that count was cut |

**Checked, because it was surprising:** a bridge at 0.1% could have been a bug. The same code given 16,384 pairs reaches 37% to 91% with the MLP, and the late refit 99.9%. Bridges on narrow channels need thousands of pairs here too, as in Experiment 5.

**Failures**

- Training in the bf16 number format failed at first: the loss rose. The gradient was wrong (cosine 0.27 with full precision). The final version reaches 0.999. The first failed log is `results/lm_base_s3_attempt1.log`.
- The machine was restarted and four trainings were lost at step 2,750. They were run again from zero with the same seeds, and matched the lost ones at all 11 logged points.
- **Seed 1 is a weak sender everywhere.** It gives the worst anchors-first score at every count. Without that one direction, 256 would be enough.

**Caveats**

- **This does not show understanding.** A receiver without a language model does just as well, so the adapter can do all the decoding. Pythia-70m also reads the plain sentence badly.
- One teacher, one sentence form, one model size. The pairs share architecture, tokenizer and training data, so they are as alike as two strangers can be.
- The anchors-first students also train on many labelled sentences of their own. The bridge and the late refit only see the N shared ones at alignment time.
- No anchors-first run exists above 384, so "stays above 99%" is not checked there. The next counts below 512 and 1,024 for anchors alone are 384 and 512, so that price is only known to lie between 512 and 1,024.
- The channel is noise-free at scoring. The late refit and bridges do not get the task steps again.

## Experiment 14: does the leftover set the price?

**Result: yes.** Experiment 13 needed about 1,024 shared sentences where the idea predicted 128. With the leftover taken out of both ends, **96 are enough**. Taken out of the reading end only, 112. A clean-up that each model learns alone, from its own sentences, gets to 192 to 256. Plain PCA makes things worse.

**Question.** A frozen model's state is almost a sum: one vector for the name, one for the colour, and so on. About 2% of its energy is not. That part is the **leftover**. Does it set the price of agreeing?

**Setup.** The agreement stage of Experiment 13 alone: a new sender copies the teacher's code from N shared sentences, with no task training, and the teacher's receiver reads it. The one variable is the state the student reads, or the state behind the code it copies. Six students. The price is the smallest count where all 6 reach 99%, and stay there at every larger count tested.

![Leftover and price](results/leftover.png)

| State the student reads | Code it copies | Leftover in the state | Price | Worst score one count below |
|---|---|---|---|---|
| as it is | as it is | 2.2% | more than 1,024 | 98.82% at 1,024 |
| leftover halved | as it is | 0.56% | 384 | 97.66% at 256 |
| leftover cut to a quarter | as it is | 0.14% | 192 | 98.89% at 160 |
| leftover removed | as it is | 0 | **112** | 98.73% at 96 |
| as it is | leftover removed | 2.2% | 1,024 | 98.84% at 768 |
| leftover removed | leftover removed | 0 | **96** | 88.40% at 80 |
| learned clean-up | as it is | 0.14% | 256 | 98.72% at 192 |
| learned clean-up | learned clean-up | 0.14% | 192 | 98.62% at 160 |
| PCA, 60 directions | as it is | 1.4% | never: median 87.8%, worst 45.6% at 1,024 | |
| same energy removed at random | as it is | 2.2% | more than 1,024 | 98.78% at 1,024 |

The leftover column is the median of the 6 students. "Halved" means half the size, so a quarter of the energy.

- **The price rises with the leftover,** step by step: 112, 192, 384, more than 1,024.
- **It is the reading end that matters.** Cleaning only the code hardly helps. A student with few sentences cannot tell the leftover from the facts, and builds its code on both.
- **It is not just a matter of less energy.** Taking out as much energy in random directions changes nothing.
- **PCA is the wrong tool.** It keeps the largest directions. Some facts sit in small ones, so PCA throws facts away and keeps most of the leftover.
- **The learned clean-up** is one linear map per model: predict the 4 facts from the state, then keep only what the facts explain. It uses 20,000 labelled sentences of the model's own and nothing shared.
- **It also repairs finished models.** A late refit between two finished students that never met needs 160 shared sentences with the clean-up, and more than 1,024 without (worst 98.63% there).
- Every owner still reads its own cleaned code at 100%.

**The criteria were fixed before the runs.** The leftover explains the miss if exact sums at both ends need 128 or fewer: **met, 96.** The fix is practical if the learned clean-up needs 256 or fewer: **met, 256 and 192.**

| Prediction | Outcome |
|---|---|
| Both ends 96, reading end 128 | Right: 96, and 112 on the finer grid |
| Code end only 512 | Wrong: 1,024 |
| Half 512, quarter 256 | Both too high by one step: 384 and 192 |
| Learned clean-up 192 at both ends, 256 at one, 192 between finished students | Right, right, and 160 |
| PCA never reaches 99%, random removal does not help | Right |

**What this repairs.** The code-free rule of Experiment 12 said 128, and was wrong by 8 times. For a state that is a clean sum it is close to right (96 to 112). The rule did not see the leftover. This is an explanation found afterwards on one task, not a new prediction.

**Failures**

- The first run had a flaw. Adam at a constant rate sometimes jumps in its last steps, so a perfect fit at 128 fell to 97.8% at 192. All arms were run again with a rate that falls to 0. The old rows stay in the data file, without a `rate`.
- Experiment 13 used the same constant rate. Its anchors-only score at 1,024 (worst 99.13%) becomes 98.82% with the falling rate. So the jump did not hurt that row, and its price of 1,024 is not firm: it is about 1,024 or a little more.
- The report script first counted half-scored counts as failures and skipped the finer counts. Fixed, with a test. A few counts scored for only 2 of 6 students are left out: all of those passed 99%.

**Caveats**

- **Removing the leftover exactly is an oracle.** It uses the state of all 65,536 messages. Only the learned clean-up could be used in practice, and it needs labels: you must know what the facts are.
- With the leftover removed from the reading end, all 6 students see the same space and get exactly the same score. Those are not 6 independent results.
- Agreement stage only. The full recipe with task training was not run again on cleaned states.
- One teacher, one sentence form. The counts below and above a price come from a grid, so each price has an error of about one step.

## Experiment 15: is the message used, or only decoded?

**Result: the frozen language model uses the message, also when it comes from a stranger. But the registered gate failed on one of its four parts.** The receivers are a little less accurate than I had asked for. And a small trained attention head does nearly as well with no language model at all. So the language model does this task here, but is not needed for it.

**Question.** In Experiment 13 a receiver without a language model also scored 100%. So the adapter could do all the work. Here the adapter cannot: the answer depends on a private rule that only the language model sees.

**Setup.** The senders are the finished ones of Experiment 13, frozen. Only the receiver's job is new.

```
Private table, plain text, new every time:   " blue apple\n red soup\n tan milk\n pink rice\n"
Message from the other model:                " Sarah left the red key in the kitchen."
                                             -> 8 floats -> adapter -> 4 soft vectors
Frozen LM reads the table, then the 4 soft vectors, and must say "soup"
```

The adapter never sees the table, and the message says nothing about the table. A reader that ignores the message can guess a word of the table: 25%. The score is the share of questions answered right, on 2,048 held-out sentences with new tables and 4 questions each.

**The 2 x 2 intervention.** Change only the rule: two lines trade their words. Change only the message: one fact becomes the key of the other line. Each change alone must move the answer to the other word. Both together must bring it back.

![Meaning or decoding](results/meaning.png)

| 384 shared sentences, 6 directions | Nothing changed | Rule flipped | Message changed | Both | All four right |
|---|---|---|---|---|---|
| Own sender | 90.6% (88.1%) | 90.9% | 90.5% | 90.8% | 73.9% |
| **A stranger's sender** | **90.6% (88.1%)** | 90.7% | 90.2% | 90.4% | 73.1% |

Median, lowest in brackets. "All four right" means that the same question is answered right in all four cells.

**Who does the reading?** A stranger's message, median and lowest:

| Reader | 128 sentences | 384 sentences |
|---|---|---|
| Frozen language model | 88.0% (86.5%) | 90.6% (88.1%) |
| Same architecture, random weights | not run | 20.8% (20.6%) |
| No language model, linear readout | 25.3% (24.1%) | 24.7% (24.4%) |
| No language model, trained MLP | 25.6% (25.0%) | 25.0% (24.9%) |
| No language model, one trained attention head | 87.9% (86.5%) | 85.2% (77.5%) |
| Frozen language model, shuffled messages | | 24.0% |

**How do strangers come to agree?** Median score, and in brackets the largest loss against the receiver's own sender, in points:

| Shared sentences | Anchors first | Late refit | Late refit, cleaned | MLP bridge |
|---|---|---|---|---|
| 0 | 25.4% (66) | | | |
| 64 | not run | 66.5% (24.4) | 78.6% (13.7) | 31.7% (58) |
| 128 | 88.0% (1.8) | 82.2% (7.9) | **88.1% (0.9)** | 34.8% (55) |
| 384 | 90.6% (0.5) | 87.8% (1.6) | 88.4% (0.2) | 51.0% (43) |
| 1,024 | not run | 88.2% (0.6) | 88.4% (0.1) | 79.4% (16) |

Compare the brackets, not the scores: each way has its own receivers. "Cleaned" is the learned clean-up of Experiment 14.

- **A stranger is as good as the own sender.** After 384 shared sentences the two never differ by more than 0.5 points. With no shared sentences a stranger is at the guess level.
- **The answer follows both causes.** No cell of the 2 x 2 moves by more than 0.7 points.
- **The knowledge that does the lookup is in the trained weights.** Random weights and the same adapter: 21%.
- **The clean-up removes the advantage of sharing early.** At 128 sentences, two finished models that agree late, with the clean-up, lose no more than those that agreed before training. This is good news for real use, where models are already trained. It weakens the case for anchors first.

**The gate**

| Part | Result |
|---|---|
| (a) Own score 90% or more in all 6 | **Failed.** Three are at 88.1%, 89.6% and 89.7% |
| (b) Random weights and linear readout at 35% or less | Passed: 22% at most, 25% at most |
| (c) Stranger at 384 within 2 points of the own sender, all 6 | Passed: 0.5 at most |
| (d) All cells of the 2 x 2 within 3 points | Passed: 0.7 at most |

So by the rule fixed before the runs, the gate as a whole is **not passed**. The threshold in (a) was about how good the receiver is, not about what it uses. I keep it as a failure all the same.

**Other predictions**

| Prediction | Outcome |
|---|---|
| MLP without a language model 45% (30 to 70) | Wrong: 25%, it learns nothing |
| Attention head without a language model 90% or more | Wrong: 85% at the end. It was near 91% after 250 steps, then training became unstable |
| Stranger at 128 within 5 points, no anchors 22 to 28% | Right |
| Late refit at 128 at least 15 points below anchors first | Wrong: 6 points in the median |
| Cleaned late refit at 128 within 5 points of anchors first | Right |

**Caveats**

- **This is one step of reasoning:** find the line, give its word. It shows that the message acts inside the language model together with private text. It does not show understanding in any wider sense.
- **Swapping messages to test a receiver is not our idea.** See Draft-KV under Prior work.
- The MLP was a weak rival. The attention head was added after seeing that, and it shows that the task is easy for a part made for it: at 128 sentences it equals the language model (87.9% against 88.0%), and one pair reaches 96%. "The language model does the work here" is supported. "Only a language model can" is not.
- The adapter is trained on this task with many own examples. Only the agreement between the two models is cheap.
- Everything except the 384 row for the language model has 3 directions, not 6. Random weights were not run at 128.

## Experiment 16: does it work between different families?

**Result: yes for GPT-2, only partly for SmolLM2.** The gate is passed with GPT-2 and failed with SmolLM2. After 384 shared sentences, Pythia and GPT-2 pass 16 bits through 8 floats at 99.0% (worst 98.1%), with no bridge. With SmolLM2 it is 91.0% (worst 85.9%). A plain swap gives 0% and a bridge about 1%. **The more leftover a sender has, the more sentences it needs, as Experiment 14 says.**

**Question.** So far both sides were Pythia-70m with different seeds: as alike as two strangers can be. The one variable here is the family of one side.

| Model | Architecture | Layers x width | Leftover | After the clean-up |
|---|---|---|---|---|
| Pythia-70m, 7 seeds | GPT-NeoX | 6 x 512 | 1.8 to 2.9% | 0.11 to 0.19% |
| distilgpt2 | GPT-2 | 6 x 768 | 6.7% | 0.22% |
| SmolLM2-135M | Llama | 30 x 576 | 13.4% | 1.1% |

**Setup.** As in Experiment 13: state after the middle layer, one linear layer to 8 floats, the same shared sentences and the same teacher (Pythia seed 3). The Pythia side is the finished students of Experiment 13, seeds 1, 4 and 6. A linear probe reads all 4 facts from both new families at 100%. Scores use 2,048 held-out sentences.

![All methods on the same axes](results/family.png)

**Pythia with GPT-2**, median of 6 directions, lowest in brackets:

| Shared sentences | Zero-shot | Linear bridge | MLP bridge | Late refit | Late refit, cleaned | Anchors first |
|---|---|---|---|---|---|---|
| 0 | 0.00% | | | | | |
| 64 | | 0.02% | 0.05% | 6.0% (4.4%) | 43.5% (34.0%) | not run |
| 128 | | 0.00% | 0.07% | 38.6% (33.3%) | **97.7% (82.2%)** | 95.1% (88.1%) |
| 256 | | 0.02% | 0.20% | 75.8% (68.5%) | **99.7% (94.5%)** | not run |
| 384 | | 0.00% | 1.1% | 86.5% (78.8%) | 99.9% (95.5%) | 99.0% (**98.1%**) |
| 1,024 | | 0.00% | 32.8% | 98.1% (93.8%) | 99.9% (97.2%) | not run |

- **Anchors first beats the bridge and the plain late refit in all 6 directions,** at 128 and at 384, and every direction reaches 98% at 384. That was the gate.
- **The cleaned late refit has the better median, anchors first the better worst case** at 384. The weak direction of the refit is always into GPT-2 seed 1, whose receiver is the least exact with its own sender (99.85%).
- **Bridges fail** here as they do within a family.

**With SmolLM2 the direction matters,** so the table is split. 384 shared sentences, median of 3 seeds, lowest in brackets:

| From, to | Own sender | Late refit | Late refit, cleaned | Anchors first | Own sender after anchors first |
|---|---|---|---|---|---|
| Pythia to SmolLM2 | 62.0% (54.5%) | 45.6% (34.1%) | 60.5% (48.7%) | **98.0% (95.1%)** | 96.0% (95.3%) |
| GPT-2 to SmolLM2 | 62.0% (54.5%) | 36.4% (29.2%) | 60.0% (49.8%) | **96.7% (95.9%)** | 96.0% (95.3%) |
| SmolLM2 to Pythia | 100% (100%) | 50.3% (44.5%) | **92.3% (89.2%)** | 86.7% (85.9%) | 100% (100%) |
| SmolLM2 to GPT-2 | 100% (99.9%) | 48.2% (36.4%) | **91.1% (72.6%)** | 88.3% (88.2%) | 99.9% (99.9%) |

"Own sender" is what the receiver scores with the model it was trained with. A late method cannot do much better than that.

- **Into SmolLM2, agreeing first wins by far.** Alone, SmolLM2 does not learn a good code in 3,000 steps: three facts reach 94% or more, the colour stays at 60 to 66%. A student that first copied the shared code reaches 95 to 97% with its own sender, for all 3 seeds. **So the shared code also made training easier.** I did not predict this.
- **Out of SmolLM2, the clean-up wins** in the median, and nothing reaches 95%. SmolLM2 has the most leftover, before and after the clean-up.
- **GPT-2 and SmolLM2 read each other** although neither is a Pythia model. All they share is a third model's code.
- The two best methods have opposite strengths. They have not been run together: anchors first **on cleaned states** is the obvious next test.

**A real test of Experiment 14.** The leftover of the new families was measured before any score between families existed. If the leftover sets the price, a model with more of it should be a worse sender. Late refit at 128 sentences, read by a Pythia model:

| Sender | Leftover | Late refit | With the clean-up |
|---|---|---|---|
| Pythia (Experiment 14, 6 directions) | 1.9 to 2.9% | 79.3% | 99.6% |
| GPT-2 | 6.7% | 36.9% | 97.6% |
| SmolLM2 | 13.4% | 12.5% | 70.7% |

- **The order is as predicted,** and the clean-up closes most of the gap. This is the last panel of the plot.
- SmolLM2 keeps 1.1% leftover after its clean-up, five times more than the others, and stays the worst sender.
- The registered test asked for more: in every pair, the new family must lose more against the receiver's own score than Pythia does, at 128 and at 256. That holds in 11 of 12 comparisons. In the last one (GPT-2, seed 1, 256) both lose 31 points. **So as written, that prediction failed by one tie.**
- It is three models. They also differ in size, width and training text, so the leftover is the likely cause and not a proven one. Experiment 14 is the controlled test.

**The gate**

| Part | GPT-2 | SmolLM2 |
|---|---|---|
| At 128, anchors first beats bridge and late refit in every direction | Passed | Not run, cut for time |
| At 384, the same | Passed | Passed |
| At 384, every direction reaches 98% | Passed: 98.1% | **Failed: 85.9%** |

The gate names the late refit of Experiment 13. The cleaned one was added later, and anchors first does **not** beat it everywhere: at 384 it wins 1 of 6 directions with GPT-2 and 3 of 6 with SmolLM2.

**Predictions**

| Prediction | Outcome |
|---|---|
| Own receiver 99% or more for both families | Right for GPT-2. Wrong for SmolLM2: 54 to 64% |
| Zero-shot below 0.1%, MLP bridge below 3% at 384 | Right |
| GPT-2 at 384: median 99% or more, worst 98% or more | Median just missed: 98.97%. Worst right |
| GPT-2 at 128: median 93 to 99% | Right: 95.1% |
| SmolLM2 at 384: median 98% or more | Wrong: 91.0% |
| Late refit 60 to 85% at 128, 97 to 99.5% at 384 | Wrong: 38.6% and 86.5% for GPT-2, far less for SmolLM2 |
| Cleaned late refit at 128 within 3 points of the own score, and as good as anchors first (GPT-2) | Right in the median: 97.7% |
| The clean-up works as well on the new families | Right for GPT-2, wrong for SmolLM2 |
| New family is the worse sender, at 128 and 256, all 3 seeds | 11 of 12 comparisons, one tie. As written, failed |
| SmolLM2 is a worse sender than GPT-2 | Right |
| The clean-up more than halves that gap | Right: from 32 to 1 points for GPT-2, from 48 to 10 for SmolLM2 |

I was too optimistic about other families in general. I had assumed that they would behave like another seed.

**Failures**

- Four SmolLM2 trainings at once ran out of memory, and all six died before their first save. The loss is now computed in four parts, with the same gradient (cosine 0.99999) and 40% less memory.
- That change would have hidden a bug: the shared training loop cleared the gradients after the loss, not before. It was found before any run used it. A test now covers the loss in parts.
- All runs were stopped every 2 hours by a time limit and went on from their last save.

**Caveats**

- **One checkpoint per new family.** Their 3 seeds change the adapters and not the language model.
- The Pythia partner of each new student is one of three finished students, and seed 1 is a weak sender everywhere.
- SmolLM2 is undertrained when it starts alone. With more steps the late methods would have a better receiver to copy, and the gap into SmolLM2 would shrink.
- The matrix products during training use a rougher number format for these families than for Pythia (gradient cosine 0.9999 for GPT-2 and 0.9994 for SmolLM2). All scores use full precision.
- The clean-up uses 20,000 of a model's own labelled sentences. These are the same four-fact sentences as everywhere else.
- As in Experiment 13, a part without a language model could read these facts. This experiment is about agreement, not about use. Use was tested in Experiment 15, on Pythia only.
## Experiment 17: Hash Until Heard, a speaker without a model

**Result: a speaker with no language model, no training and no idea of what the listener knows can send a text at a price set by what the listener does not know yet.** On 300 new runs the listener found the exact text every time. The price follows one line for three model families: about 81 bits plus 1.57 bits per bit of surprise. The same speaker needs 479 bits for a listener that knows nothing, 350 for one that has read the article, and 67 for one that already has the text. Brotli needs about 1,100 for all of them, and a speaker with a large table trained on such summaries about 526.

**But the gate is failed, twice.** I wrote beforehand that the method must also beat the ideal code of two sides that share one model, on 90% of the rough copies. It does so on 50%. I also wrote that I would then call it a curiosity. So: **a working demonstration of a price law, not a practical compressor.**

**Question.** In all experiments before this one, both sides had to agree on something first. Can two sides talk well with no agreement at all, when only the listener has a model, and the speaker cannot see what the listener has read?

![The price follows the surprise of the listener](results/huh_price.png)

### How it works

1. The speaker holds a text. It says how long the text is. After that it only answers questions.
2. A question is a position. The answer is an 8-bit hash of the whole text up to that position. A hash is a short fingerprint: it does not contain the text, but a wrong text rarely has the same one.
3. The listener has a language model and private context. It keeps every story it believes in. Each answer kills about 255 of every 256 wrong stories.
4. The listener picks the next position with one formula. It ends with a 14-bit fingerprint of the whole text, and accepts when its doubt is below 1 in 1,000.

**The formula: expected useful bits.** Take all versions of the text up to position p. Let q be the share of belief in one version. An answer of b bits lifts the share of the true version by `2^b / (1 + q (2^b - 1))`. A story that has not reached p cannot use the answer. So the answer is expected to teach

```
G(p) = sum over versions of   q * ( b - log2( 1 + q (2^b - 1) ) )
```

- If all stories agree up to p, G is 0: nothing to learn.
- If the stories have not got to p yet, G is 0 too: nothing to test.
- G is at most b. With 37 equally likely versions and b = 8 it is 5.
- The listener asks at the nearest position where G reaches 5 bits. While it reads on without finding one, it accepts less.

**One conversation,** SmolLM2 with a rough copy, message 28. The rough copy says "The United Nations **would relief** Works Agency chief will visit Yarmouk camp Saturday. Pierre Krähenbühl will assess **protection** humanitarian situation there. Yarmouk has **armed** engulfed in fighting since December 2012."

| Question: hash up to byte | Answer | G | The leading story just before the question |
|---|---|---|---|
| 3 | 84 | 4.7 | The United Nations would relieve |
| 9, 35, 38 | bb, 28, d6 | 3.4 to 4.1 | The United Nations would relieve ... |
| 54 | 4e | 4.2 | ... chief will visit Yarmouk camp Saturday. Pierre Krähenbühl will assess **protection** humanitarian |
| 64 | 69 | 2.6 | ... **protection** humanitarian situation there. Yarmouk is the site |
| 208, the end | 1873 | 0.0 | ... there. Yarmouk has **armed** engulfed in fighting since 2012. |
| 128, back | 01 | 0.6 | The same start, another end |
| 86, back | d5 | 4.1 | ... will assess **the** humanitarian situation there |
| 166 | 6e | 1.0 | ... situation there. Yarmouk has **armed** |
| 172 | 0c | 5.6 | ... Yarmouk has **been** the scene of a |
| 182 | 25 | 2.5 | ... Yarmouk has been engulfed in fighting since December 2 |

Then one story fits all 12 answers, and it is the text. The conversations for all five kinds of knowledge are in `results/huh_trace.jsonl`. Total: 111 bits of answers with the length, and 51 bits of questions, for 208 bytes. Brotli needs 1,016.

### Setup

| Part | Value |
|---|---|
| The one variable | What the listener has read: nothing, the wrong article, the article, a rough copy of the message (15% of the words changed), an exact copy |
| Messages | Summaries of 200 to 400 bytes, CNN/DailyMail test split, in file order |
| Listeners | SmolLM2-135M and GPT-2 on 24 messages, Qwen2.5-0.5B on 12. Frozen, no training anywhere |
| Counted | Length (9 bits), all answers, all questions (a fixed price table from development messages), the final check. If the listener gives up: all of that plus 8 bits plus the text in brotli |
| Surprise | Ideal bits for the text, given the listener's model and what it has read |
| Same model on both sides | Ideal bits with the same model, when the speaker does not know what the listener has read. No real code can do better with that model |

### 17a: the first version fails its gate

Version 1 is in commit `e2c78d4`. Test messages 0 to 23, 252 runs. No wrong text was accepted and the heard messages follow one line (55 + 1.71 per bit, R2 0.97). **But 31 of 252 runs (12%) were not heard,** and with the fallback R2 falls to 0.39. I stopped the run early for Qwen (15 of 60 runs) because the gate was already decided.

Three flaws, found by following development messages step by step:

- **An unlikely word was forgotten for good.** One word of 21 bits of surprise was enough to lose the text.
- **One text cut into tokens in two ways counted as two rival stories.** The listener asked about differences that did not exist.
- **The first question rule ignored stories that had not reached the position.** It asked about places it could not use.

Version 2 keeps the odds of every next word of every story and looks at all of them again after each answer. It compares texts and not tokens. And it uses the formula above. The speaker did not change.

### 17b: the repaired version, on 24 new messages

![Five kinds of knowledge, three listeners](results/huh_cases.png)

300 of 300 heard and right. Total bits in both directions, median, worst in brackets:

| Listener has read | SmolLM2-135M | GPT-2 | Qwen2.5-0.5B | Brotli against HUH, median |
|---|---|---|---|---|
| Nothing | 498 (767) | 474 (796) | 469 (730) | 2.2 times |
| The wrong article | 496 (729) | 491 (728) | 525 (592) | 2.2 times |
| The article | 358 (566) | 346 (582) | 339 (525) | 3.0 times |
| A rough copy | 290 (512) | 296 (425) | 237 (336) | 3.9 times |
| An exact copy | 72 (121) | 59 (90) | 68 (126) | 17 times |
| *Same model on both sides, ideal* | *272* | *270* | *262* | |
| *Speaker with a trained table* | *526* | *526* | *514* | |

- **One line for all three:** 81 + 1.57 x surprise, R2 0.953. The slopes are 1.55, 1.61 and 1.54. The line is a fit and not exact: exact copies lie below it.
- **The speaker sends little.** Its own share, the length and the answers, is 6 bytes for an exact copy, 33 with the article and 45 with nothing, for texts of 244 bytes. The rest are questions.
- **The wrong article does no harm** beyond the surprise it causes.
- **The listener can meter what it learns.** The sum of G over its questions, which needs no knowledge of the truth, follows the true surprise with R2 0.978. It is a proportional meter and not an exact one: it shows about 65% of the true value.
- **Where the extra 57% goes:** 1.17 bits of answers and 0.40 bits of questions per bit of surprise. The fixed part is the length, the final check and the first questions.

| Beats the ideal shared-model code | SmolLM2 | GPT-2 | Qwen |
|---|---|---|---|
| Exact copy | 24 of 24 | 24 of 24 | 12 of 12 |
| Rough copy | 11 of 24 | 8 of 24 | 11 of 12 |
| The article | 1 of 24 | 0 of 24 | 2 of 12 |

**A harder opponent than brotli, added after the results.** Brotli has never seen news summaries as such. So I gave a speaker a table: an order-5 byte model counted on 13,368 development summaries, with 469,382 contexts. It needs 526 bits in the median (`huh_table.py`, ideal code length). Against that, HUH costs 0.88 to 0.96 times as much when nothing is known, 0.66 to 0.70 with the article, 0.46 to 0.52 with a rough copy and 0.11 to 0.14 with an exact copy. **So with nothing known the gain is small.** The gain comes from what the listener knows.

Private knowledge pays for the missing model on the speaker's side only when it is very close to the message.

### Do the questions matter?

Ablation: the speaker sends an 8-bit hash every 4, 7 or 11 bytes, unasked. No question is counted. Same listener, same check at the end. SmolLM2, messages 24 to 35, median bits with the fallback, and how many of 12 were heard:

| Pace | Exact copy | The article | Nothing |
|---|---|---|---|
| **The listener asks** | **72 (12)** | **382 (12)** | **510 (12)** |
| Every 4 bytes | 519 (12) | 519 (11) | 579 (8) |
| Every 7 bytes | 307 (12) | 720 (6) | 1,289 (1) |
| Every 11 bytes | 203 (12) | 1,249 (2) | 1,289 (0) |

![Asking against a fixed pace](results/huh_pace.png)

- **No fixed pace is good everywhere.** A dense one wastes bits on a listener that knows the text. A sparse one loses a listener that does not.
- **Questions pay for themselves only when the knowledge is not known beforehand.** On the messages that were heard, the pace of 7 bytes costs 303 bits with the article, less than asking. But it hears only 6 of 12, and nobody knows in advance which ones.
- With nothing known, a hash every 4 bytes costs about the same as asking (531 bits when heard), but it loses 4 of 12 texts.

### Did the repair help?

Version 2 on the old messages 0 to 23, SmolLM2, paired with version 1. These messages were used once before, so this is a check and not the main result.

| Listener has read | Heard, version 1 | Heard, version 2 | Median bits, 1 and 2 | Worst, 1 and 2 |
|---|---|---|---|---|
| Nothing | 20 of 24 | 24 of 24 | 522, 490 | 1,707, 699 |
| The wrong article | 19 | 24 | 512, 494 | 1,715, 645 |
| The article | 22 | 24 | 330, 327 | 1,628, 653 |
| A rough copy | 22 | 24 | 240, 278 | 1,451, 334 |
| An exact copy | 24 | 24 | 58, 61 | 76, 82 |

**The repair bought reliability, not a lower price.** All 120 are heard, up from 107. The typical price hardly moves, and the rough copy got 16% dearer.

**The gate, for 17b**

| Part | Outcome |
|---|---|
| No wrong message accepted | Passed: 0 of 300 |
| Beats the ideal shared-model code on 90% of exact copies | Passed: 60 of 60 |
| The same on 90% of rough copies | **Failed: 30 of 60** |
| One line, R2 0.9 or more | Passed: 0.953 |

**Predictions for 17b**

| Prediction | Outcome |
|---|---|
| No wrong message, at least 97% heard | Right: 0 wrong, 100% heard |
| One line with the fallback counted: slope 1.45 to 1.75, constant 50 to 95, R2 0.93 or more, slopes within 20% | Right: 1.57, 81, 0.953, within 4% |
| Medians: exact 50 to 85, rough 200 to 280, article 270 to 350, nothing 430 to 560 | Right for exact copy and nothing. Rough copy too low for two listeners (290 and 296), article too low for one (358) |
| Wrong article within 10% of nothing | Right for two listeners, wrong for Qwen (12% more) |
| Beats the ideal shared-model code on all exact copies, and on 55 to 85% of rough copies, so the gate fails | The gate fails as expected, but at 50%, lower than I said |
| With the article, 1.0 to 1.3 times that ideal | Wrong: 1.36, 1.40 and 1.28 |
| Cheaper than brotli on 98%, and half its price with nothing known | Right: 300 of 300, and 2.2 times |
| The sum of G follows the surprise with R2 of 0.95 or more | Right: 0.978 |
| No fixed pace within 25% of HUH in all three cases. The best pace for the article costs 3 times more on an exact copy | Right: at the best pace for the article (4 bytes) an exact copy costs 7 times more |
| Repair: more messages heard, and 0 to 12% cheaper for nothing, article and rough copy | Heard: right. Price: right for two, wrong for the rough copy (16% dearer) |

The outcomes for 17a are in `results/predictions.md`. One of its five tested predictions held as written.

**Failures**

- Version 1 failed its gate. The numbers above are the second attempt.
- Many runs were killed for lack of memory on development messages: looking at all words again made tens of millions of candidates. They are now tested in small blocks.
- An early version of the ablation gave up too soon, which would have flattered HUH. It was found on development messages.
- The ablation was cut from 24 to 12 messages, and its lost runs stop after 15 minutes. With questions the same messages needed at most 8.
- Tried on development messages without gain: a listener that mixes doubt into its own model, coarser positions, questions like "go on four times", and choosing by the price of a question.


**Caveats**

- **It is slow.** The listener needs 5 to 260 seconds in the median per message on one CPU core, and 21 minutes in the worst case. The speaker's work is close to nothing.
- **It needs many round trips:** 4 to 46 in the median, 70 at most. On a slow link that costs more than the bits.
- **300 runs are 60 pairs of a message and a listener, seen five times.** They are not 300 independent texts. A failure rate of a few percent on other texts is possible.
- **An exact copy is an easy case.** One hash of the whole text would confirm it, for about 40 bits. The point is that the listener does not have to say that it has a copy.
- **"Same model on both sides" is an ideal number,** without the few bits that a real coder adds. That makes the comparison harder for HUH, not easier.
- **Short news summaries in English only,** written from the article. The listener is told the kind of text it will get. All models are small and may have seen such articles in training.
- The hash is a mathematical one and not a secure one. HUH hides nothing.

## Experiment 18: an audit of Hash Until Heard

**Question.** Is Experiment 17 right, is it new, and why does it work? The full answer, with proofs, is in [`CASE_STUDY.md`](CASE_STUDY.md). This is the log.

**Result.** The measurements of Experiment 17 are correct. Two of its explanations are not. The formula G is not what makes it work, and the sum of G is no better as a meter than the number of questions.

**Setup.** `huh.py` and the earlier result files did not change. The listener runs in its own process (`huh_audit.py`) and gets only its context, the length and the answers. SmolLM2-135M unless stated. Predictions were committed before each part ran.

| Part | Runs | Result |
|---|---|---|
| Replay with a wall, messages 24 to 27, three listeners | 60 | All 60 ask the same questions and cost the same bits as the logged runs |
| Decoys: the listener holds the text with one digit changed | 20 | 20 right, median 156 bits, worst 217 |
| New texts: 12 arXiv abstracts of December 2026, four cases | 48 | All right. 72 + 1.69 x surprise, R2 0.945. Median distance to the old line 40 bits |
| Rival rules, messages 48 to 55, three cases | 96 | See below |
| Surprising endings: 8 random letters and digits instead of the last word, 40 development messages | 40 | 32 right, 8 not heard, 0 wrong |
| Three example summaries as a prompt for the ideal shared model | 60 | 0.6% worse in the median. Wins on rough copies 29 instead of 30 of 60 |
| Answer size, 4 development messages, three cases | 36 | See below |
| Positions chosen by the speaker, development messages | 18 | 13 heard, 160 to 2,082 bits against 50 to 610. Dropped |

**When to ask.** Same listener, same 24 pairs of text and context:

| Rule | Heard | Median price against G (95% interval) | Total price |
|---|---|---|---|
| G | 24 of 24 | 1 | 1 |
| Entropy of the versions, at most 8 bits | 24 of 24 | 1.000 (1.000 to 1.019) | 1.001 |
| Collision bound | 24 of 24 | 0.996 (0.982 to 1.033) | 1.004 |
| No belief, about every 10 bytes | 11 of 24 | 2.14 (1.58 to 2.80) | 2.76 |

**How long an answer.**

| Bits per answer, G asked for | Heard | Median price against 8 bits | Gain per answer |
|---|---|---|---|
| 4, 2 | 11 of 12 | 1.09 | 2.5 |
| 8, 5 | 12 of 12 | 1 | 4.3 |
| 12, 8 | 11 of 12 | 1.10 | 5.5 |

![What the rule for asking and the size of an answer change](results/huh_audit_rules.png)

**What Experiment 17 said, and what is right**

- *An answer is expected to teach G.* G is a **lower bound** of that. The proof is in the case study. The bound itself is a textbook result.
- *The listener can meter what it learns.* The number of questions does it as well (R2 0.967 against 0.978, and no difference within one kind of knowledge).
- *No real code can do better with that model.* True on average over texts, not for each text.
- *0 wrong of 300.* The 300 runs are 24 texts. The 95% upper bound for the error rate is 12% per text. The acceptance rule promises nothing once the listener has dropped the true text.
- *The formula was part of the repair.* A rule close to the old one does as well in the new listener. The other two changes probably did the repair.

**The gate, looked at again.** 30 of 60 rough copies, 95% interval 35 to 65% when whole texts are resampled. Asking beats the ideal shared model when reading removes more than about 55% of the surprise. A rough copy removes 64% in the median, so 50% mostly shows where my choice of 15% wrong words falls.

![Asking pays only when reading removes more than half of the surprise](results/huh_audit_threshold.png)

**Predictions**

| Part | Outcome |
|---|---|
| Replay: at least 58 of 60 the same | Right: 60 |
| Decoys: 20 of 20, median 100 to 180 bits | Right: 20, 156 |
| New texts: none wrong, at least 46 heard, distance below 40, slope 1.4 to 1.8 | Right, the distance only just: 39.7 |
| Rules: entropy within 4%, collision 0 to 10% dearer, no formula 10 to 35% dearer | Right for entropy. Collision was not dearer. No formula was far worse |
| Realized gain over G: 1.3 to 1.7 | Wrong: 1.08. The listener is better calibrated than I thought |
| Better prompt: 5 to 15% cheaper, wins fall to 24 or fewer | Wrong: 0.6% dearer, 29 |
| 12-bit answers 5 to 20% cheaper, 4-bit at least 15% dearer | Wrong: 1.10 times and 1.09 times the price |
| Endings: at least one wrong text accepted | Wrong: none of 40. But 8 were not heard, which I did not predict |

**Failures**

- The first four endings ran without a time limit. The fifth had no answer after 20 minutes. All 40 then ran with a limit of 15 minutes, the four again. All 44 rows are in the file.
- The rule without belief and the 4-bit variant first ran without a fitting limit and were stopped by hand after 17 minutes. The changes are noted in `results/predictions.md`.
- A 16-bit variant was dropped after its first run took more than 16 minutes.
- `results/predictions.md` says that ten ladder runs had been seen. The file holds all 18.

**Caveats**

- The audit is **not independent**. The same AI agent built and examined the system.
- The rival rules were tested with one model on 8 texts. The rule without belief is one simple version and was not tuned. All its 13 lost texts ran into the limit of 15 minutes, where G needed at most 6.
- The answer sizes were tested on 4 texts, and what G has to reach moved with the size.

## Experiment 19: Hash Until Heard, safe version

**Question.** Experiment 18 left two holes. The old listener has no guarantee against a wrong text, and it lost 8 of 40 texts with a random code at the end. Can both be closed without a model on the speaker's side, and what does that cost?

**Result. The holes are closed, at a higher price than I allowed.** The safe version was right in all 160 runs on 68 news texts, with and without random codes in them, and never accepted a wrong text. On surprising endings it got 40 of 40, where the old listener got 34. But on ordinary news it costs 33 bits more in the median, and the limit was 25. **So the gate is passed on its first part and failed on its second.**

![Safety costs about 30 bits on easy texts and saves over 1,000 on lost ones](results/huh_safe.png)

**What is new,** all in `huh_safe.py`. `huh.py` did not change.

1. **A tag.** When the listener is ready to accept a text, it asks for a 20-bit hash of the whole text. This hash uses another function than the search, gets a fresh key for every try, and is never used to find a text. If it does not fit, the text is struck out and the search goes on. After 4 tries the listener gives up.
2. **An escape.** The listener looks at what its last 6 questions cost. If it paid more than 24 bits for each byte that became known, it asks for the next 4 bytes as they are. Right after that it compares with 8 bits, the price of a copied byte, and doubles the number of bytes while hashes do not pay. The speaker still has no model. It only copies.
3. **A repaired fault.** When the old listener was lost, it asked for the best question if that taught at least 0 bits. Rounding can make the value a hair less than 0. Then it never asked again and waited until it gave up. **This fault, and not the hard text, caused 3 of the 8 lost endings in Experiment 18.** I ran all 8 again with the old listener under watch (`huh_safe_fault.py`). In these 3 it refused its best question about 1,350 times in a row, for -1.8e-15 bits. The others refused at most twice and really ran out of time.
4. **Less strict hashes elsewhere,** because the tag now carries the safety: the first hash of the whole text has 8 bits and not 14, and a text is worth a tag at a doubt of 1/64 and not 1/1024. This pays for part of the tag.

**What is proved.** Let the tag be an ideal hash: a random function that does not depend on the text, the model or the search. A wrong text then passes one tag with probability `2^-20`, because nothing before the tag tells the listener anything about its value. There are at most 4 tags. So **the chance to accept a wrong text is at most 4 / 2^20, about 4 in a million, for every text, every model and every context.** The old acceptance rule promised nothing once the true text was dropped (case study, section 4.6). The code uses BLAKE2b with a fixed key for each try, which is not a proven random function. The keys are public, so somebody could build a text on purpose that fails: 20 bits stop accidents, not attacks. And the promise is about wrong texts, not about lost ones.

**Setup.** Settings were chosen on development messages and frozen, with the predictions, before any test text was read (commit `75562de`). Test messages 56 to 123 were never used before. The listener runs in its own process, as in Experiment 18. Every run may take 15 minutes. A lost text pays for everything sent plus the text in brotli.

**Surprising endings.** 40 new texts, the last word replaced by 8 random letters and digits, SmolLM2:

| Listener | Right | Not found | Wrong | Median bits (worst) |
|---|---|---|---|---|
| Old, as in Experiment 17 | 34 of 40 | 6 | 0 | 252 (1639) |
| Tag and repaired fault, no escape | 37 of 40 | 3 | 0 | 266 (1638) |
| **Safe: tag, repaired fault and escape** | 40 of 40 | 0 | 0 | 286 (412) |

Of the 6 texts that the old listener lost, the safe one finds all, for 235 to 310 bits. Only one of the 6 (text 84) was the rounding fault. The other 5 ran out of time. The repair and the tag alone find 5 of these 6, but lose 2 others. Safe against old is 6 to 0 (exact test, p = 0.03). Safe against "no escape" is 3 to 0 (p = 0.25), **so this test does not prove that the escape is needed for endings.**

**A code inside the text.** 20 new texts: 20 right, median 382 bits, worst 719. The listener copied 8 bytes in the median, which is the length of the code.

**Ordinary news.** Five kinds of knowledge, SmolLM2 and GPT-2 on 8 texts, Qwen2.5 on 4. 100 pairs, all right with both listeners. Extra price of the safe version:

| | Median extra bits |
|---|---|
| All 100 pairs | **33** (worst 906, more than 80 in 20 pairs) |
| SmolLM2, GPT-2, Qwen2.5 | 31, 33, 33 |
| Exact copy, rough copy, article, nothing, wrong article | 19, 31, 33, 71, 65 |
| Runs where it never asked for bytes (62) | 22 |
| Runs where it did (38) | 82 |

**Why the second part failed.** The tag costs about 22 bits, as planned. The escape is the problem: it fires in 38 of 100 ordinary runs, although the old listener found all of these texts without it. In one run it kept doubling and copied 128 of 261 bytes (1,510 bits instead of 604). **I could have seen this coming.** With the final settings the escape had fired in 3 of the 8 ordinary development runs in the file. I froze it anyway and predicted a price that was too low.

**Is the tag needed?** A careless listener, which accepts at a doubt of 1/2 after a 2-bit hash of the whole text, on 20 of the endings:

| Careless listener | Right | Not found | **Wrong text accepted** | Median bits (worst) |
|---|---|---|---|---|
| Without the tag | 10 of 20 | 0 | 10 | 222 (277) |
| With the tag | 17 of 20 | 3 | 0 | 297 (1774) |

This is the clearest result here. The tag turns 10 wrong texts into 0. A bad search can still lose a text, but it does not make a wrong one pass.

**Gibberish.** 10 texts of 60 random letters and digits: 5 right, 5 not found in 15 minutes, none wrong. The ones that were found cost 636 to 682 bits, where a plain copy needs 488. **HUH is the wrong tool for noise.** The escape should save it there, but it comes too late and too often stops again.

**Gate**

| Part | Outcome |
|---|---|
| At least 39 of 40 surprising endings right, none wrong | **Passed:** 40, none wrong |
| At most 25 bits dearer on ordinary news, median | **Failed:** 33 |
| Comparison with the system of Samoilenko (2026) | **Not done** |

**Predictions**

| Prediction | Outcome |
|---|---|
| Endings: safe 39 or 40, old 30 to 36, no escape 33 to 38, median 260 to 320 | Right: 40, 34, 37, 286 |
| News: all right, 12 to 25 bits dearer, at least one pair over 80 | All right, 20 pairs over 80. Price wrong: 33 |
| Code inside: at least 19 of 20, 300 to 420 bits | Right: 20, 382 |
| Gibberish: at least 8 of 10, 600 to 850 bits | Wrong: 5 of 10. Price right for those |
| Careless: 2 to 8 wrong without the tag, none with it | None with it: right. Without it 10, more than I said |

**Failures and caveats**

- I tried 8 settings on development texts (kinds a to h in `results/huh_safe_dev.jsonl`). The second one asked for bytes in 12 of 12 endings. Some development runs were only printed and are not in the file.
- One change of the rule was not saved by mistake, so a batch of development runs only repeated the rule before it.
- No setting was changed after the first test text. A less eager escape is the obvious next step, but it needs new test texts.
- All 68 news texts are short and English, and 60 of them hold an artificial code. With no error in 68 texts, the measured error rate is below 4% (95%). The 4 in a million is a proof about an ideal hash and not a measurement.
- Codes and noise were tested with one model. The stress texts are artificial.
- The time limit matters: gibberish that was not found in 15 minutes might be found later.

## Prior work: is the idea new?

Checked on 2026-12-26 in about an hour: arXiv and web searches, then the abstract of each paper below, plus the method sections of the two closest (2611.31670 and 2611.20000). **Both halves of our claim are already published separately. The combination was not found, which is a narrow gap and not proof that none exists.**

| Paper | What it already shows | What is left |
|---|---|---|
| *Neural Interoperability Protocols* (Bagheri, 2026, arXiv 2611.31670) | Fix a public interface **before** training, train models separately against it, then swap partners that never met, with no adapter. Without the shared supervision the swap gain disappears | It does not ask how many shared examples are needed |
| *Towards Reusable Network Components* (Gygli et al., 2020, 2004.03898) | Training components to be compatible, then recombining them with no fine-tuning. The oldest of this kind that was found | Same |
| *What Matters for Cross-Modal Alignment* (Sun et al., 2026, 2611.20000) | **Predicts how many pairs** are needed to align two frozen encoders: `n = d (1 + 1/r)`, for `d` kept components and squared correlation `r` | The prediction needs a pilot of 200 pairs and both trained models. It concerns a map fitted afterwards, not a shared code |
| *Relative representations* (Moschella et al., 2022, 2209.15430), *Bootstrapping anchors* (Cannistraci et al., 2023, 2303.00721), *Learned anchors* (Svendsen et al., 2026, 2605.30596), *Semantic channel equalization* (Hüttebräucker et al., 2024, 2411.19719) | Shared anchors let models trained apart talk with no training, and chosen anchors beat random ones | The number of anchors is swept or set, not predicted |
| *Latent Space Communication via K-V Cache Alignment* (Dery et al., 2026, in `research_papers/`), *TransLatent* (Greenhalgh, 2026, 2612.09098), *Universal Neuralese* (Bandyopadhyay, 2026, 2612.08683), *StateBridge* (2608.13317) | Language models that join one shared space with one map each | The number of examples for joining is not predicted |
| *Communicating Activations* (Ramesh et al., 2025, 2501.14082), *Cache-to-Cache* (Fu et al., 2025, 2510.03215) | Passing internal states between language models | No shared code before training |
| *Spectrum dependent learning curves* (Bordelon et al., 2020, 2002.02561; Canatar et al., 2020, 2006.13198) | How many examples a wide network needs, from its kernel | The tool we borrow. Not applied to a code shared by two models |
| *Deep batch active learning* (Holzmüller et al., 2022, 2203.09410) | Choosing training examples with a network's tangent kernel | The tool behind our chosen anchors. Greedy selection is not ours |

### Second search, for Experiments 14 to 16

Checked on 2026-12-27, from search results and abstracts. **The tests of Experiments 15 and 16 are not new ideas.** They are needed here as controls. The one part not found elsewhere is the price of agreement as a function of the leftover (Experiment 14). Two short searches do not prove that nobody has it.

| Paper | What it already shows | What is left |
|---|---|---|
| *PreLat* (2612.02983) | Pairs of **different families** never trained together pass latent messages, with 0.72 to 0.88 of the gain that text gives, and the gain depends on the message's content | No count of shared examples as the measure |
| *Draft-KV* (2609.34754) | A receiver can improve **without using the message**. Tests this by swapping messages and by splitting the evidence between sender and receiver | Same idea as our 2 x 2. Ours is a small, exact version |
| *XKV* (2608.20617), *LatComm* (2610.26840) | Split evidence across different models, and a packet of fixed size read by another frozen language model | Same |
| *Share the Symbol, Not the Vector* (2610.19696) | Facts passed between models with no training | Text-like symbols, not a narrow code |
| *Contrastive PCA with paired observations* (2511.12278) | Paired data separate shared directions from nuisance directions | The tool behind any clean-up. Not linked to how many pairs two models need |
| *Towards a Learning Theory of Representation Alignment* (Insulla et al., 2025, 2502.14047) | Bounds on the error of stitching two models, from their kernels | A bound, with no measured price and no role for a leftover part |

One warning from the first search: *LatentCommBench* (Tao et al., 2026, 2612.03355) compared seven latent methods and none beat plain text on average, partly because receivers ignored the message. Our controls (shuffled `m`, receiver without B) test for exactly that.

### Third search, for Experiment 17

Checked on 2026-12-28, from papers, abstracts and search results. **The principle of Experiment 17 is not new.** It was proved in 2010. The closest working system appeared in November 2026.

| Work | What it already shows | What is left |
|---|---|---|
| *Information Equals Amortized Communication* ([Braverman and Rao](http://www.cs.toronto.edu/~mbraverm/Papers/amortizedcommunication.pdf), 2010) | **The principle:** a receiver with its own beliefs can get a message through hashes and replies, at about the price of its surprise plus a smaller term | A proof about ideal parties. No language model, no real text, no measured price |
| *How far does a hash-only sender go?* ([Samoilenko, 2026, 2611.09848](https://arxiv.org/abs/2611.09848)) | **The closest system:** a sender that only computes hashes, and Qwen2.5-0.5B as the receiver, with a check and a fallback. 192.8 bits per short utterance, 18.4 more than a small trained table | A fixed pace. The author writes that the receiver has a prior and no correlated observation, so no private context |
| *Compression without a common prior* ([Juba, Kalai, Khanna and Sudan, 2011](https://www.cis.upenn.edu/~sanjeev/papers/ICS11_Ambiguity.pdf)) | Compression when both sides expect different things | Assumes a known bound on how different they are |
| Slepian and Wolf (1973), with feedback from the decoder ([He, Lastras-Montaño and Yang](https://www.ideals.illinois.edu/items/138184/bitstreams/449084/data.pdf)), and video coding with a feedback channel ([Girod et al., 2005](https://shantanudrane.github.io/assets/docs/girod05procieee.pdf)) | A sender need not know what the receiver knows. The receiver can ask for more bits until it succeeds | Simple statistical sources, not text and language models. The receiver asks for more, not for a place |
| rsync and *document exchange* ([Haeupler, 2018, 1804.03604](https://arxiv.org/abs/1804.03604)) | Hashes bring a changed file up to date | Needs a similar file. Our article case has none |
| *PMATIC* ([2601.10678](https://arxiv.org/abs/2601.10678)), *Hu and Tang* ([2601.17684](https://arxiv.org/abs/2601.17684)) | Compression with a language model when both sides differ slightly | Both sides have a model |

### Fourth search, for Experiment 18

Checked on 2026-12-29. How closely each source was read is in the case study.

| Work | What it already shows | What is left |
|---|---|---|
| [Kozachinskiy (2015)](https://arxiv.org/abs/1506.00617) | The same task at `H + 2 sqrt(H)` bits plus a constant, in about `sqrt(H)` rounds | Needs a receiver that can search all candidates |
| Shulman (2003), [Blits (2012)](https://arxiv.org/abs/1201.5838) | The sender need not know how much the receiver knows | Theory, simple sources |
| [Spinal codes (2011)](https://www.cs.princeton.edu/courses/archive/spring21/cos563/papers/spinal.pdf) | Hashes of growing prefixes, and a receiver with a beam search | Noisy channels, no prior and no questions |
| [Yassaee (2019), eq. 95](https://arxiv.org/pdf/1902.07956) | The bound behind G, called "well-known" | Nothing. **G is not a new equation** |
| Lindley (1956), [BED-LLM (2025)](https://arxiv.org/abs/2508.21184) | Choosing questions by expected information, the second with a language model | Questions in words, not hashes |

**What we may claim for Experiment 17:** a working listener with a real language model and **private context that the speaker cannot see**, which chooses its questions by expected useful bits, and a measured price line that holds for three model families. This combination was not found in a few searches, which does not prove that nobody has it. What we may not claim: the principle, a hash-only sender, or a better compressor.

**What we may still claim for Experiments 7 to 16, if the data supports it:** a price for a shared code that is predicted from an **untrained sender and the messages**, before any student is trained and with no pilot pairs, and tested by swapping partners that never met. **After Experiment 13 this holds for random bits only.** On language models the prediction was wrong by 8 times. What we may not claim: shared codes before training, swaps between strangers, predicted pair counts in general, or kernel-chosen examples.

## How this relates to the papers

These are the papers in `research_papers/`. The comparisons are mine, not claims made by the authors.

| Paper | Link to this project |
|---|---|
| *Latent Space Communication via K-V Cache Alignment* (Dery et al., 2026) | Gives each language model an adapter into one shared space, so a new model can join without retraining the others. The teacher's code plays that role here. It describes two losses that resemble 9a and 9b: matching the target's internal state, and the target model's own task loss. It mostly uses the second, so 9b's failure may be specific to this toy setup. |
| *Multi-way Representation Alignment* (Achara et al., 2026) | Aligns many models to one shared reference instead of pair by pair, which needs one map per model. Students here also learn one reference and never meet each other. |
| *Beyond Tokens* (Liu, 2026) | A survey that asks for tests on model pairs not seen in training. All swaps here are of that kind. |
| *Semantics and Spatiality of Emergent Communication* (Ben Zion et al., 2024) | Shows that a protocol which loses nothing counts as semantically consistent automatically. So 100% exact match here says nothing about meaning. |
| *Discretization Methods for Communication Learning* (Vanneste et al., 2023) | Compares ways to train discrete channels and finds ST-DRU the most reliable. It was not used here, but is worth trying on the codebook that failed to train in Experiment 3. |

## Limits of the whole project

- **One seed pair per channel in Experiments 3 to 6.** Repeated draws vary which examples are paired, not how the pairs were trained.
- **No meaning is involved in Experiments 1 to 14.** They show how codes align. Experiment 15 is the only one where the message has to act together with other text, and it needs one lookup.
- **Messages are at most 20 bits,** and the largest toy sender has one hidden layer.
- **Anchors are shared before training.** For models that are already trained, only the bridges of Experiments 3 to 5 and the late refits of Experiments 13 to 16 apply. The late refit with the clean-up is the best of them.
- **A language model is never necessary here.** A receiver without one does as well in Experiment 13, and a small trained attention head nearly as well in Experiment 15.
- **Three small language models,** the largest with 135 million weights, one checkpoint for two of them, and one sentence form with 4 facts. In freer text the leftover would be much larger.
- **The clean-up needs labels.** Someone must say what the facts are (Experiment 14).
- **The price rule has one language model condition,** and it failed there. The toy conditions that support it were easy: one constant gets 11 of 14.

- **Experiment 17 is slow and chatty.** Up to 21 minutes of listening and 70 questions for one short text. Only short English texts were tested. The safe version of Experiment 19 has a guarantee against wrong texts, but costs about 33 bits more, and it still loses half of the texts that are pure noise.

## What to test next

The details, predictions and gates are in [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md). In order:

1. **Anchors first on cleaned states.** The two best methods have opposite strengths (Experiment 16). Together they may bring the price near 128 for every family.
2. **Clean-up without labels.** Experiment 14 shows that the leftover sets the price, and removes it with a model's own labelled sentences. Can the facts' directions be found with no labels, for example from how the state changes when one word is swapped?
3. **More than one step of reasoning.** Experiment 15 needs one lookup. Try a rule that needs two facts from the message at once, and questions never seen in training.
4. **Hash Until Heard, compared.** The safe version exists (Experiment 19). Open: an escape that fires only when it must, tested on new texts, and the same texts with the closest system. After that more search per question, and several positions at once.
5. **Hash Until Heard on facts and not on letters.** Two texts with the same meaning have different hashes. Can the speaker hash the facts, so that the listener may keep its own words?
6. **Larger models and longer, freer text.** Here the leftover is small because every sentence has the same form.
