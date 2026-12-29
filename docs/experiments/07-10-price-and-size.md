# Experiments 7 to 10: what a shared code costs

How many shared examples does a sender need before strangers can read it? The guess was one equation per weight. The guess was wrong.

| | |
|---|---|
| **Outcome** | The price stays at 96 to 128 examples while the sender grows 16 times. For a linear sender it is the number of dimensions of the messages, plus one |
| **Gate** | Experiment 10: passed. The others had predictions but no gate |
| **Evidence** | 3 seed pairs per point, a second teacher, two engines |
| **Code** | `experiments/shared_codes/anchor_study.py`, `experiments/shared_codes/batched.py`, `experiments/shared_codes/anchor_rank.py`, `experiments/shared_codes/code_complexity.py`, `experiments/shared_codes/anchor_plots.py` |
| **Rows** | [anchor_study.jsonl](../../results/rows/anchor_study.jsonl) |
| **Figures** | [capacity](../figures/capacity.png), [structured](../figures/structured.png) |
| **Commits** | `2654f77` (7 to 9), `87489b3` (prediction for 10), `bd2b097` (result) |

*File names in the text are the ones of the time. [Where they are now](../record/README.md).*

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

![Anchors needed against sender size](../figures/capacity.png)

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

![Structured messages](../figures/structured.png)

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
