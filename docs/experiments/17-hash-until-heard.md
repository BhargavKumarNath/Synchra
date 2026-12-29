# Experiment 17: Hash Until Heard

The turn of the project. Sixteen experiments measured what agreement costs. This one asks whether two sides can talk with none.

| | |
|---|---|
| **Outcome** | 300 of 300 runs right (24 texts, 3 listeners, 5 kinds of knowledge) at 81 + 1.57 bits per bit of the listener's surprise |
| **Gate** | **Failed twice.** 17a lost 31 of 252 texts. 17b beats the ideal shared model on 30 of 60 rough copies, where 54 were needed |
| **Corrected by** | [Experiment 18](18-audit.md). Five statements below carry a note |
| **Code** | `src/huh/listener.py`, `experiments/hash_until_heard/exp17_run.py`, `experiments/hash_until_heard/exp17_table.py`, `experiments/hash_until_heard/exp17_trace.py`, `experiments/hash_until_heard/huh_plots.py` |
| **Rows** | [huh.jsonl](../../results/rows/huh.jsonl), [huh_dev.jsonl](../../results/rows/huh_dev.jsonl), [huh_table.jsonl](../../results/rows/huh_table.jsonl), [huh_trace.jsonl](../../results/rows/huh_trace.jsonl) |
| **Figures** | [huh_conversation](../figures/huh_conversation.png), [huh_positions](../figures/huh_positions.png), [huh_price](../figures/huh_price.png), [huh_cases](../figures/huh_cases.png), [huh_pace](../figures/huh_pace.png) |
| **Commits** | `2ec2211` (17a, frozen), `5b3fc5f` (gate failed), `575a3ab` (17b, frozen), `b544db6` (result) |

*File names in the text are the ones of the time. [Where they are now](../record/README.md).*

## Experiment 17: Hash Until Heard, a speaker without a model

**Result: a speaker with no language model, no training and no idea of what the listener knows can send a text at a price set by what the listener does not know yet.** On 300 new runs the listener found the exact text every time. The price follows one line for three model families: about 81 bits plus 1.57 bits per bit of surprise. The same speaker needs 479 bits for a listener that knows nothing, 350 for one that has read the article, and 67 for one that already has the text. Brotli needs about 1,100 for all of them, and a speaker with a large table trained on such summaries about 526.

**But the gate is failed, twice.** I wrote beforehand that the method must also beat the ideal code of two sides that share one model, on 90% of the rough copies. It does so on 50%. I also wrote that I would then call it a curiosity. So: **a working demonstration of a price law, not a practical compressor.**

**Question.** In all experiments before this one, both sides had to agree on something first. Can two sides talk well with no agreement at all, when only the listener has a model, and the speaker cannot see what the listener has read?

![The price follows the surprise of the listener](../figures/huh_price.png)

### How it works

1. The speaker holds a text. It says how long the text is. After that it only answers questions.
2. A question is a position. The answer is an 8-bit hash of the whole text up to that position. A hash is a short fingerprint: it does not contain the text, but a wrong text rarely has the same one.
3. The listener has a language model and private context. It keeps every story it believes in. Each answer kills about 255 of every 256 wrong stories.
4. The listener picks the next position with one formula. It ends with a 14-bit fingerprint of the whole text, and accepts when its doubt is below 1 in 1,000.

**The formula: expected useful bits.** Take all versions of the text up to position p. Let q be the share of belief in one version. An answer of b bits lifts the share of the true version by `2^b / (1 + q (2^b - 1))`. A story that has not reached p cannot use the answer. So the answer is expected to teach

> **Corrected by the audit ([Experiment 18](18-audit.md)):** G is a *lower bound* of what an answer teaches, and it is a textbook bound. Two simpler rules cost the same.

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

> **Corrected by the audit ([Experiment 18](18-audit.md)):** "no real code can do better" is true on average over texts, not for each text.

### 17a: the first version fails its gate

Version 1 is in commit `2ec2211`. Test messages 0 to 23, 252 runs. No wrong text was accepted and the heard messages follow one line (55 + 1.71 per bit, R2 0.97). **But 31 of 252 runs (12%) were not heard,** and with the fallback R2 falls to 0.39. I stopped the run early for Qwen (15 of 60 runs) because the gate was already decided.

Three flaws, found by following development messages step by step:

- **An unlikely word was forgotten for good.** One word of 21 bits of surprise was enough to lose the text.
- **One text cut into tokens in two ways counted as two rival stories.** The listener asked about differences that did not exist.
- **The first question rule ignored stories that had not reached the position.** It asked about places it could not use.

Version 2 keeps the odds of every next word of every story and looks at all of them again after each answer. It compares texts and not tokens. And it uses the formula above. The speaker did not change.

> **Corrected by the audit ([Experiment 18](18-audit.md)):** the formula was probably not part of the repair. A rule close to the old one does as well in the new listener. The other two changes probably did it.

### 17b: the repaired version, on 24 new messages

![Five kinds of knowledge, three listeners](../figures/huh_cases.png)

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

> **Corrected by the audit ([Experiment 18](18-audit.md)):** the number of questions measures what was learned as well as the sum of G does (R2 0.967 against 0.978).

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

![Asking against a fixed pace](../figures/huh_pace.png)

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

> **Corrected by the audit ([Experiment 18](18-audit.md)):** "0 wrong of 300" is an observation and not a guarantee. The 300 runs are 24 texts, so the 95% bound on the error rate is 12% per text.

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
