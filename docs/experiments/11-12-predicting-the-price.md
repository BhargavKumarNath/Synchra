# Experiments 11 and 12: can the price be predicted?

Longer messages cost more than their share. A rule that needs only an untrained sender and the messages predicts the price on new toy conditions. [Experiment 13](13-two-language-models.md) shows where that rule breaks.

| | |
|---|---|
| **Outcome** | 16, 48, 128 and 160 examples for 8, 12, 16 and 20 bits. The first rule failed its gate (11 of 15). A second one, fixed in advance, got 13 of 14 new conditions, and plain counting got 12 |
| **Gate** | Failed (12a), then passed on unseen conditions (12b) |
| **Evidence** | 30 conditions, 6 students each |
| **Code** | `experiments/shared_codes/price.py`, `experiments/shared_codes/anchor_study.py`, `experiments/shared_codes/price_plots.py` |
| **Rows** | [price.jsonl](../../results/rows/price.jsonl), [anchor_study.jsonl](../../results/rows/anchor_study.jsonl) |
| **Figures** | [length](../figures/length.png), [price_rules](../figures/price_rules.png) |
| **Commits** | `ceb9620`, `58d5446` (rules, before the runs), `7a49580` (result), `64ccb76` (12c) |

*File names in the text are the ones of the time. [Where they are now](../record/README.md).*

## Experiment 11: how does the price grow with message length?

**Result: faster than the message.** From 8 to 20 bits the message grows 2.5 times and the price grows 10 times, from 16 to 160 anchors. Longer messages get relatively more expensive to agree on.

**Question:** if the plateau of Experiment 7 comes from bit pairs, the price should grow with the square of the message length. If it comes from the messages' dimensions alone, it should grow in a straight line. If it comes from weights, it should hardly move.

**Setup.** 128 hidden units, 8 floats, 3 seed pairs, a new teacher per length. The only variable is the number of bits.

![The price grows faster than the message](../figures/length.png)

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

![Predicted against measured price](../figures/price_rules.png)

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
