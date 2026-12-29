# Experiment 19: the safe version

The audit left two holes: no guarantee against a wrong text, and lost texts with surprising endings. This version closes both, for more bits than allowed.

| | |
|---|---|
| **Outcome** | 160 of 160 runs right on news texts, 40 of 40 surprising endings. Wrong texts at most 4 in a million, proved for an ideal hash. 33 bits dearer on ordinary news |
| **Gate** | Passed on reliability, **failed on price** (33 bits, 25 allowed). The comparison with the closest system was not done |
| **Evidence** | 390 runs, settings frozen before any test text was read |
| **Code** | `src/huh/safe.py`, `experiments/hash_until_heard/exp19_run.py`, `experiments/hash_until_heard/exp19_report.py`, `experiments/hash_until_heard/exp19_fault.py` |
| **Rows** | [huh_safe.jsonl](../../results/rows/huh_safe.jsonl), [huh_safe_dev.jsonl](../../results/rows/huh_safe_dev.jsonl), [huh_safe_fault.jsonl](../../results/rows/huh_safe_fault.jsonl) |
| **Figures** | [huh_safe](../figures/huh_safe.png), [huh_outcomes](../figures/huh_outcomes.png) |
| **Commits** | `75562de` (frozen, predictions), `06f749c` (result) |

*File names in the text are the ones of the time. [Where they are now](../record/README.md).*

## Experiment 19: Hash Until Heard, safe version

**Question.** Experiment 18 left two holes. The old listener has no guarantee against a wrong text, and it lost 8 of 40 texts with a random code at the end. Can both be closed without a model on the speaker's side, and what does that cost?

**Result. The holes are closed, at a higher price than I allowed.** The safe version was right in all 160 runs on 68 news texts, with and without random codes in them, and never accepted a wrong text. On surprising endings it got 40 of 40, where the old listener got 34. But on ordinary news it costs 33 bits more in the median, and the limit was 25. **So the gate is passed on its first part and failed on its second.**

![Safety costs about 30 bits on easy texts and saves over 1,000 on lost ones](../figures/huh_safe.png)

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

![What became of every text in the stress tests](../figures/huh_outcomes.png)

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
