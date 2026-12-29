# Experiments 1 to 6: private codes, bridges and shared anchors

Two networks that learn a code together understand each other. Networks from different pairs do not. These six experiments measure what it takes to connect strangers: a bridge fitted afterwards, or examples shared before training.

| | |
|---|---|
| **Outcome** | Strangers read nothing of each other's code. A bridge needs 32 to thousands of pairs, depending on the channel. About 20 examples, shared before training, need no bridge |
| **Gate** | None. These runs came before the rule to set one |
| **Evidence** | One seed pair per channel in Experiments 3 to 6. Experiment 8 repeats the main point with more |
| **Code** | `experiments/shared_codes/receiver.py`, `experiments/shared_codes/effective_bits.py`, `experiments/shared_codes/bridges.py`, `experiments/shared_codes/anchor_check.py` |
| **Rows** | [results.json](../../results/rows/results.json), [anchors_first.log](../../results/logs/anchors_first.log), [anchor_check.log](../../results/logs/anchor_check.log) |
| **Figures** | [alignment](../figures/alignment.png), [width_sweep](../figures/width_sweep.png), [anchors](../figures/anchors.png) |
| **Commit** | `2654f77` |

*File names in the text are the ones of the time. [Where they are now](../record/README.md).*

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

![Alignment cost by channel](../figures/alignment.png)

- **Binary:** the linear bridge's error goes to about zero. For ±1 codes, that means B's code is A's with bits reordered or flipped.
- **Analog:** the relation between the codes is strongly nonlinear. The deep bridge starts working at about 4,096 pairs.

**What went wrong on the way:** the codebook first failed to learn its own task, so its first bridge results were thrown out.

> **Recorded by hand.** This table has no stored rows and no logs. It cannot be checked.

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

![Alignment cost by channel width](../figures/width_sweep.png)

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

![Effect of shared anchors](../figures/anchors.png)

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
