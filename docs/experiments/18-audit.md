# Experiment 18: the audit

Is Experiment 17 right, is it new, and why does it work? The proofs and the full argument are in the [case study](../case-study.md).

| | |
|---|---|
| **Outcome** | The measurements stand. Two explanations do not: the formula is not what makes it work, and nothing guaranteed "0 wrong" |
| **Gate** | None. Eight registered predictions, four of them wrong |
| **Evidence** | 322 runs with the listener in a process of its own |
| **Code** | `experiments/hash_until_heard/exp18_audit.py`, `experiments/hash_until_heard/exp18_report.py`, `experiments/hash_until_heard/huh_audit_plots.py` |
| **Rows** | [huh_audit.jsonl](../../results/rows/huh_audit.jsonl), [huh_prompts.jsonl](../../results/rows/huh_prompts.jsonl), [huh_papers.jsonl](../../results/rows/huh_papers.jsonl) |
| **Figures** | [huh_audit_rules](../figures/huh_audit_rules.png), [huh_audit_threshold](../figures/huh_audit_threshold.png), [huh_audit_theory](../figures/huh_audit_theory.png) |
| **Commits** | `a17ac89` (predictions), `542d22b` (result) |

*File names in the text are the ones of the time. [Where they are now](../record/README.md).*

## Experiment 18: an audit of Hash Until Heard

**Question.** Is Experiment 17 right, is it new, and why does it work? The full answer, with proofs, is in [`CASE_STUDY.md`](../case-study.md). This is the log.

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

![What the rule for asking and the size of an answer change](../figures/huh_audit_rules.png)

**What Experiment 17 said, and what is right**

- *An answer is expected to teach G.* G is a **lower bound** of that. The proof is in the case study. The bound itself is a textbook result.
- *The listener can meter what it learns.* The number of questions does it as well (R2 0.967 against 0.978, and no difference within one kind of knowledge).
- *No real code can do better with that model.* True on average over texts, not for each text.
- *0 wrong of 300.* The 300 runs are 24 texts. The 95% upper bound for the error rate is 12% per text. The acceptance rule promises nothing once the listener has dropped the true text.
- *The formula was part of the repair.* A rule close to the old one does as well in the new listener. The other two changes probably did the repair.

**The gate, looked at again.** 30 of 60 rough copies, 95% interval 35 to 65% when whole texts are resampled. Asking beats the ideal shared model when reading removes more than about 55% of the surprise. A rough copy removes 64% in the median, so 50% mostly shows where my choice of 15% wrong words falls.

![Asking pays only when reading removes more than half of the surprise](../figures/huh_audit_threshold.png)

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
