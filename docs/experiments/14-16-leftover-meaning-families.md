# Experiments 14 to 16: the leftover, meaning, and other families

Why did language models cost more than the toys? Is the message used, or only decoded? Does it work between models of different families?

| | |
|---|---|
| **Outcome** | The *leftover*, the part of a state that is not a sum of its facts, sets the price. A stranger's message is used by the frozen model. Different families can share a code, at a higher price |
| **Gates** | 14: both criteria met. 15: **not passed**, three parts of four. 16: passed for distilgpt2, **failed** for SmolLM2 |
| **Evidence** | 6 students for 14 and 15, 3 seeds per family for 16 |
| **Code** | `experiments/language_models/leftover.py`, `experiments/language_models/lm_meaning.py`, `experiments/language_models/lm_family.py`, `experiments/language_models/lm_plots.py` |
| **Rows** | [leftover.jsonl](../../results/rows/leftover.jsonl), [lm_meaning.jsonl](../../results/rows/lm_meaning.jsonl), [lm_family.jsonl](../../results/rows/lm_family.jsonl) |
| **Figures** | [leftover](../figures/leftover.png), [meaning](../figures/meaning.png), [family](../figures/family.png) |
| **Commits** | `938da78`, `abdc379`, `9de0b32` (predictions), `99ae559`, `f399e85`, `9d2136c` (results) |

*File names in the text are the ones of the time. [Where they are now](../record/README.md).*

## Experiment 14: does the leftover set the price?

**Result: yes.** Experiment 13 needed about 1,024 shared sentences where the idea predicted 128. With the leftover taken out of both ends, **96 are enough**. Taken out of the reading end only, 112. A clean-up that each model learns alone, from its own sentences, gets to 192 to 256. Plain PCA makes things worse.

**Question.** A frozen model's state is almost a sum: one vector for the name, one for the colour, and so on. About 2% of its energy is not. That part is the **leftover**. Does it set the price of agreeing?

**Setup.** The agreement stage of Experiment 13 alone: a new sender copies the teacher's code from N shared sentences, with no task training, and the teacher's receiver reads it. The one variable is the state the student reads, or the state behind the code it copies. Six students. The price is the smallest count where all 6 reach 99%, and stay there at every larger count tested.

![Leftover and price](../figures/leftover.png)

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

![Meaning or decoding](../figures/meaning.png)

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

> **A note on names.** "GPT-2" in Experiment 16 is **distilgpt2**, the small version with 6 layers. In Experiments 17 to 19 it is the full GPT-2.

## Experiment 16: does it work between different families?

**Result: yes for GPT-2, only partly for SmolLM2.** The gate is passed with GPT-2 and failed with SmolLM2. After 384 shared sentences, Pythia and GPT-2 pass 16 bits through 8 floats at 99.0% (worst 98.1%), with no bridge. With SmolLM2 it is 91.0% (worst 85.9%). A plain swap gives 0% and a bridge about 1%. **The more leftover a sender has, the more sentences it needs, as Experiment 14 says.**

**Question.** So far both sides were Pythia-70m with different seeds: as alike as two strangers can be. The one variable here is the family of one side.

| Model | Architecture | Layers x width | Leftover | After the clean-up |
|---|---|---|---|---|
| Pythia-70m, 7 seeds | GPT-NeoX | 6 x 512 | 1.8 to 2.9% | 0.11 to 0.19% |
| distilgpt2 | GPT-2 | 6 x 768 | 6.7% | 0.22% |
| SmolLM2-135M | Llama | 30 x 576 | 13.4% | 1.1% |

**Setup.** As in Experiment 13: state after the middle layer, one linear layer to 8 floats, the same shared sentences and the same teacher (Pythia seed 3). The Pythia side is the finished students of Experiment 13, seeds 1, 4 and 6. A linear probe reads all 4 facts from both new families at 100%. Scores use 2,048 held-out sentences.

![All methods on the same axes](../figures/family.png)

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
