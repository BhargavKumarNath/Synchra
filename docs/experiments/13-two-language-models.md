# Experiment 13: two frozen language models

The same question with real language models: two Pythia-70m models that never met, 16 bits through 8 numbers.

| | |
|---|---|
| **Outcome** | 99% in every direction after 384 shared sentences. A bridge gets 1% from the same sentences. The price rule of Experiment 12 is wrong by 8 times |
| **Gate** | Passed |
| **Evidence** | 6 students, 6 directions, 8,192 sentences never used in training |
| **Code** | `experiments/language_models/lm_substrate.py`, `experiments/language_models/lm_handoff.py` |
| **Rows** | [lm_substrate.jsonl](../../results/rows/lm_substrate.jsonl), [lm_handoff.jsonl](../../results/rows/lm_handoff.jsonl) |
| **Commits** | `31acf26` (predictions), `2d575db` (result) |

*File names in the text are the ones of the time. [Where they are now](../record/README.md).*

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
