# Hash Until Heard: a research case study

*An audit of Experiments 17 and 18 in this repository, with a follow-up (Experiment 19) in section 14. Written 2026-12-29. All numbers come from the raw rows in `results/` and can be printed again with `uv run huh_audit_report.py`, which runs no model.*

*File names in this document are the ones of the time. [Where they are now](record/README.md). "The README" means the old research log, now the pages in [experiments/](experiments/).*

## 1. Summary

**What it is.** Hash Until Heard (HUH) sends a text between two machines when only the receiver has a language model. The sender ("speaker") has no model and does not know what the receiver ("listener") has read. The listener asks for short hashes of the text at positions that it chooses, until only one text fits.

**What holds up**

- It works on ordinary news text. 300 of 300 runs recovered the exact text (24 texts, 3 models, 5 kinds of private knowledge). In this audit, the same listener did so again in 152 of 152 runs on news and on new texts (60 of them replays).
- There is no leak. With the listener in a separate process that never receives the text, 60 of 60 replayed runs were identical to the logged ones, bit for bit.
- The price follows the listener's surprise `S`: about 81 + 1.57 `S` bits, for three model families. It held on texts written after all three models were trained.
- The core formula G is a valid lower bound of the expected information. A proof is in section 4.

**What does not**

- **G is not a new equation.** It is a textbook bound in a new job.
- **The formula is not what makes HUH work.** Two simpler rules cost the same (1.000 and 0.996 times the price). What matters is that the listener asks where *its own belief* is split. A rule without belief cost 2.1 times as much and lost 13 of 24 texts.
- **"0 wrong of 300" is not a property of the protocol.** It comes with no guarantee: the acceptance rule has a gap that I can prove (section 4.6). A stress test did not manage to exploit it (0 wrong of 40), but it found another weakness: **8 of 40 texts with a surprising end were not found at all.**
- **Both weaknesses were then repaired, at a price.** A safe version with a separate 20-bit tag found 40 of 40 new texts of that kind and accepted no wrong text in 170 runs. It costs 33 bits more on ordinary news, above the limit of 25 that I had set. See section 14.
- **The predefined gate failed.** HUH beats the ideal code of two sides that share a model on 30 of 60 rough copies (50%, 95% interval 35 to 65%). The gate was 90%.
- **Theory is far ahead.** The same task was proved possible in 2015 at `S + 2 sqrt(S)` bits plus a constant. At `S` = 100 that is 120 bits plus the constant. HUH needs about 238.
- **On a real network it costs more than it saves.** The packet headers of a median run come to 1,736 bytes, for a text of about 244 bytes.

**Verdict.** An interesting and honest *systems demonstration* of a known principle, with one narrow combination that I did not find elsewhere. It is ready for an open-source release and a technical blog post. **It is not ready for a main conference paper.** Section 11 lists what would change that.

**How this was made, and why it matters.** The experiments, the code and this audit were carried out by an AI coding agent, directed by the owner of this repository. The audit is therefore *not independent*: the same agent wrote the system and examined it. Nobody outside has reproduced it.

## 2. Motivation

Language models compress text well when **both** sides run the same model on the same context. That is often not the case. A sensor, a log writer or a small device has no model. And two agents have usually read different things, without knowing what the other has read.

Two questions follow. Can the side with the model do all the work? And can the price depend on what that side already knows, although the sender does not know it?

Theory says yes to both (section 8). Experiment 17 asked whether it can be *built* with a real language model and real text, and what it costs.

## 3. Protocol

```
Speaker (text, no model)                 Listener (language model + private context)
------------------------                 -------------------------------------------
length of the text, 9 bits    ------->   starts a tree of possible stories
                                         reads the most likely ones with the model
                              <-------   "hash up to byte p?"          about 3 bits
8-bit hash of bytes 1..p      ------->   drops the stories that do not fit
                                         looks again at every next word of every story
        ...                                      ...
                              <-------   "hash of everything?"
14-bit hash                   ------->   accepts when one text has all but 1/1024
                                         of its belief, else asks on
```

| Part | How it works |
|---|---|
| **Speaker** | `Speaker` in `huh.py`: 9 lines. Computes a rolling hash of a prefix and mixes in the position and the number of the question. No model, no table, no training |
| **Question** | One of 14 steps from the last position (3 to 80 bytes, forward or back) or "the end". Priced by a fixed table that was counted on development messages |
| **Listener** | Belief of a story = log probability from its model, plus `b` for every hash that it passes |
| **When to ask** | At the nearest position where G is at least 5 bits. The demand sinks to 0 while it reads up to 1,500 stories without finding one |
| **When to stop** | The whole text was hashed, and the doubt is below `2^-10` |
| **If it fails** | 8 bits, then the text in brotli. This was never needed in the 300 main runs |

**What the two sides must share:** the hash function, the menu of steps and its price table. Not a model, and not what the other side knows.

**What the listener is told besides the hashes:** the length, and the *kind* of text through its prompt ("News summary:"). With a copy it is also told that it holds a first version. The speaker is never told any of this.

## 4. Mathematical foundation

### 4.1 Setting

The text is `x`. The listener holds a belief `P` over texts: its language model, given its private context. The *surprise* is `S = -log2 P(x)`, in bits. The listener names a position `p` and gets `A = h(first p bytes of x)`, a hash of `b` bits.

Two assumptions are used below. Both are idealizations of the code.

- **A1, ideal hash.** Different prefixes get independent, uniform answers, fresh for every question. The code uses one fixed 64-bit rolling hash and a keyed mixer. That is not a proven random function. Its rate of accidental matches was tested and equals chance.
- **A2, stories that fall short are unrelated.** A story that has not reached `p` yet will not turn into one of the versions that have. This is false in general. See 4.3.

Group the stories by their first `p` bytes into *versions* `c`, with share of belief `q_c`. Let `r` be the share of stories that have not reached `p`, so that `r` plus the sum of `q_c` is 1.

### 4.2 Proposition 1: what G is

```
G = sum over c of  q_c * f(q_c),     f(q) = b - log2( 1 + q (2^b - 1) )
```

Let `I` be the mutual information between the answer and the version, given the hash function, averaged over hash functions. **Under A1 and A2:**

```
Q * f( (sum of q_c^2) / Q )  <=  G  <=  I  <=  min( b, H )        with Q = sum of q_c
```

where `H` is the entropy of the versions, counting the short stories as one more version.

**Proof.** Fix a hash function. The answer `a` has the probability `m(a) = (belief in versions with hash a) + r / 2^b`. If the truth is a short story, the answer is uniform noise of `b` bits, so `I = H(A) - r b`.

*Lower bound.* `H(A)` is the average of `-log2 m(A)`. If the truth is version `c`, then `m(A)` is `q_c`, plus every other share that happens to match. Each of the others matches with probability `2^-b`. So the average of `m(A)` over hash functions is `q_c + (1 - q_c) 2^-b`. The function `-log2` is convex, so by Jensen's inequality the average of `-log2 m(A)` is at least `-log2( q_c + (1 - q_c) 2^-b ) = f(q_c)`. If the truth is a short story, the average of `m(A)` is `2^-b` and the same step gives at least `b`. Together, `H(A) >= G + r b`, so `I >= G`.

*Upper bound.* `H(A) <= b` gives `I <= (1 - r) b <= b`. An answer cannot tell more about the version than its entropy, so `I <= H`.

*Left inequality.* `f` is convex. Jensen's inequality with weights `q_c / Q` gives it. Its left side is, up to the treatment of short stories, the rule that version 1 of the listener used. ∎

**So G is a lower bound of the expected information, not the information itself.** The README says that an answer "is expected to teach" G. The right words are "is expected to teach at least G".

**Checked by computer** (`uv run huh_audit.py maths`): 400 random beliefs with 1 to 2,000 versions and 2 to 8 bits, 200 random hashes each. In about half of them some stories fell short. The chain held in all 400. The mean gap between `I` and G was 0.11 bits, the largest 0.46.

**Special cases.** One version: 0. No version has arrived: 0. With `n` equally likely versions, `G = b - log2(1 + (2^b - 1)/n)`. For `n = 37` and `b = 8` that is 5.02 bits, where the versions hold 5.21.

### 4.3 Where the bound fails

A2 is not innocent. Say half of the belief is in one version that has reached `p`, and the other half is in a story that stops one byte earlier but will become the same version. Then the answer teaches nothing, and G is 0.50 bits. So G can promise something where there is nothing to learn. The listener reads on before it asks, which keeps `r` small, but nothing guarantees it.

### 4.4 Is the equation new?

**No.** Put `r = 0`. Then

```
b - G = sum over c of  q_c * log2( 1 + q_c (2^b - 1) )
```

This is the standard upper bound on the distance between a randomly hashed source and uniform noise. It appears in proofs of privacy amplification, random binning and soft covering. [Yassaee (2019), eq. 95](https://arxiv.org/pdf/1902.07956) writes the same step for random codebooks and calls it "well-known". Choosing the next question by its expected information goes back to Lindley (1956), and [BED-LLM](https://arxiv.org/abs/2508.21184) does it with language models. What HUH adds is the use: picking the position of the next hash. Section 7 tests whether that choice matters.

### 4.5 Proposition 2: why the price follows a line

**For a listener that forgets nothing, the gains of all answers add up to `S + log2(final belief in x)`.** At acceptance the last term is above -0.0015 bits, so the sum is `S`.

**Proof.** The true text passes every answer. By Bayes' rule its belief after all answers is `P(x)` divided by the product of the probabilities that the listener gave to the answers it saw. The gain of one answer is `-log2` of that probability. Take logarithms. ∎

This has three consequences.

1. **The straight line is partly bookkeeping.** Every answer costs `b` bits plus a question, and the gains must add up to `S`. So the price must grow with `S`. What had to be measured is the slope, the constant and the scatter, not the existence of a trend.
2. **There is a floor on average.** By Proposition 1, an answer gains at most `b` bits on average, if the texts really come from the listener's belief. With a question price of `c` bits, the slope then cannot go below `(b + c) / b`. For `b = 8` and the measured 2.75 bits per further question, that is **1.34**. HUH has 1.57. For one real text this is not a strict limit: an answer that refutes a favourite story can gain more than `b`. That was so for 14% of the 8-bit answers, with 10.7 bits at most.
3. **In the books, most of the overhead is the questions.** Each further question goes with 6.85 more bits of surprise. It costs 8 bits for the answer and about 2.75 on top. Section 7 shows that this does not make the question the real bottleneck.

**Measured** on 60 replayed runs: the real listener does forget stories, so the identity holds only in part. Its gains add up to about 0.75 of `S`. The rest is surprise that it takes in when it looks again at words it had dropped. In 25% of the answers the true prefix was not in its pool at that moment. Within the pool its forecasts were good: the exact information `I` summed to 7,473 bits, and the realized gains to 7,419.

### 4.6 Proposition 3: what the acceptance rule promises

The listener accepts a text when its doubt is below `2^-10`, after a 14-bit hash of the whole text. The README reports 0 wrong texts in 300. What does the rule promise?

**(a) If the truth is still in the pool.** A wrong text `w` is accepted only if it passes every answer and `P(w) >= 1023 P(x)`. Let `D` be the number of answer bits that were sent about positions after the point where `w` and `x` part. Let `s` be the surprise of the true rest of the text from that point on. **Then the chance that a wrong text is accepted from that point with `D >= s - 10 + k` is at most `2^-k`** (up to the factor 1024/1023), for every way of choosing the questions.

**Proof.** Take all texts that part from `x` at that point. Give each the weight `P(w | common start) * 2^D(w)` as long as it passes, and 0 afterwards. Under A1 every answer keeps the average weight unchanged, whatever position was chosen. The total starts at 1 or less. So by Ville's inequality it ever reaches `2^k` with probability at most `2^-k`. An accepted `w` alone has the weight `P(w | common start) 2^D >= 1023 * 2^-s * 2^D`. ∎

**(b) If the truth was dropped from the pool, the rule promises nothing useful.** The doubt then compares wrong texts with each other. The 14-bit hash of the whole text is not a separate check either, because it is also used to search: the listener looks for texts that fit it. A search over many thousands of endings will find some that pass by luck.

**(c) A repair with a real promise is cheap.** Send a hash of `t` bits at the very end that is never used to search. Each acceptance is then wrong with probability at most `2^-t`, for any model and any text. That is what [Samoilenko (2026)](https://arxiv.org/abs/2611.09848) does with a 32-bit tag. For HUH, `t = 20` would cost 20 bits and one more round.

Point (b) suggests a failure that Experiment 17 could not see: a text whose end is nearly impossible for the model. Section 6.5 tests it.

## 5. Experimental method

| Part | Value |
|---|---|
| Texts | Summaries of 200 to 400 bytes from the CNN/DailyMail test split, in file order. Messages 24 to 47 for the main result |
| Listeners | SmolLM2-135M and GPT-2 (24 texts each), Qwen2.5-0.5B (12 texts). Frozen |
| The one variable | What the listener has read: nothing, the wrong article, the article, a rough copy (15% of the words replaced), an exact copy |
| Counted | Length, all answers, all questions, the final check, the fallback |
| Compared with | Brotli. A byte model trained on 13,368 summaries. The ideal code of two sides that share the listener's model but not its context |

**The order of events, checked in the git history**

1. `e2c78d4`: version 1, settings frozen, predictions written. No test row existed.
2. `1045de7`: version 1 fails its gate. 31 of 252 runs were not heard.
3. `0b44337`: version 2, new settings and new predictions. The result file held 252 rows, none about messages 24 or later.
4. `fbcf164` and later: the runs on messages 24 to 47. The listener's code changed once more, only to add a time limit for the ablation. The result file was only ever appended to.

So the main result was predicted before it was measured, and the commits show the order. (The repository was private at that time, so an outsider has only the commit dates to go by.) **But it is the second attempt,** made after the first had failed. The repair used development messages only.

### What this audit added (Experiment 18)

All new code is in new files. `huh.py` and the earlier result files are unchanged. The predictions were committed before each part ran.

| Part | Question | Runs |
|---|---|---|
| Replay with a wall | Does the listener use the text in any way other than through answers? | 60 |
| Decoys | Is a copy with one wrong digit ever accepted? | 20 |
| New texts | Does the result depend on texts that the models may have seen in training? | 48 |
| Rival rules | Does the formula matter? | 96 |
| Surprising endings | Can the acceptance rule be fooled? | 40 |
| Better prompt | Was the ideal opponent too weak? | 60 |
| Answer size (development texts) | Where is the bottleneck? | 36 |
| Positions chosen by the speaker (development texts) | Can one bit per round replace the questions? | 18 |

## 6. Results

### 6.1 The main result, computed again

I recomputed everything from the raw rows with separate code. The earlier numbers are correct. The way they were summarized needs care.

| Listener has read | Median bits (SmolLM2, GPT-2, Qwen) | Brotli against HUH |
|---|---|---|
| Nothing | 498, 474, 469 | 2.2 times |
| The wrong article | 496, 491, 525 | 2.2 times |
| The article | 358, 346, 339 | 3.0 times |
| A rough copy | 290, 296, 237 | 3.9 times |
| An exact copy | 72, 59, 68 | 17 times |

**The line.** 80.6 + 1.571 `S`, R² 0.953. When whole texts are resampled, the 95% intervals are 74 to 87 for the constant and 1.53 to 1.62 for the slope. A line fitted on two listeners predicts the third with a median miss of 25 to 31 bits.

**But R² 0.953 flatters the line,** because the five kinds of knowledge are far apart. Within one kind it is 0.90 with nothing known, 0.87 with the article, 0.78 with a rough copy and 0.42 with an exact copy. The misses are also not random: rough copies cost 44 bits more than the line says, exact copies 32 bits less.

**"0 wrong of 300" is weaker than it sounds.** The 300 runs are 24 texts, seen many times. The 95% upper bound for the error rate is 1% if every run counts, 5% for pairs of text and listener, and **12% for texts**.

**The "meter" claim does not hold.** The README says that the listener can meter what it learns, because the sum of G follows the surprise with R² 0.978. The plain *number of questions* does so with R² 0.967. Within one kind of knowledge it does as well as G or better (0.92 against 0.92 with nothing known, 0.92 against 0.89 with the article). So this is no evidence for G.

### 6.2 Leakage: none found

The listener's code never reads the text except for its length, which is paid for. To prove it, the listener ran in its own process and received only its context, the length and the answers. **60 of 60 runs asked the same questions and cost the same bits as the logged runs.** The speaker counted the bits that it sent by itself, and the counts agree.

### 6.3 Texts newer than the models

CNN/DailyMail is old, and all three models may have seen it. So I used 12 abstracts from arXiv, submitted in December 2026. SmolLM2, 48 runs: all heard, none wrong.

| Listener has read | Median surprise | HUH, median (worst) | Brotli |
|---|---|---|---|
| Only that an abstract comes | 335 | 633 (943) | 1,176 |
| The title and the rest of the abstract | 264 | 520 (767) | 1,176 |
| A rough copy | 121 | 322 (491) | 1,176 |
| An exact copy | 9 | 59 (88) | 1,176 |

The line fitted on news predicts these prices with a median miss of 40 bits. A line fitted on them alone is 72 + 1.69 `S`, R² 0.945. So the price law does not come from memorized news. Scientific text is a little dearer. Rough copies beat the shared model in 6 of 12 cases: 50% again.

### 6.4 Does the formula matter?

Texts 48 to 55, never used before. The same listener, four rules for when to ask. Price against G on the same text and context, 24 pairs each:

| Rule | Heard | Median price against G (95% interval) | Total price against G |
|---|---|---|---|
| **G**, as in Experiment 17 | 24 of 24 | 1 | 1 |
| Entropy of the versions, at most `b` | 24 of 24 | 1.000 (1.000 to 1.019) | 1.001 |
| Collision bound, close to the rule of version 1 | 24 of 24 | 0.996 (0.982 to 1.033) | 1.004 |
| No belief: 10 bytes on once 70% of the stories have got there, 10 back when lost | **11 of 24** | 2.14 (1.58 to 2.80) | 2.76 |

Lost texts are charged with the fallback. The last rule had a limit of 15 minutes per text, and 13 texts reached it without an answer. G needed at most 6 minutes. It is one simple rule and was not tuned, so a better one without belief may exist.

**The three rules that use the listener's belief cannot be told apart.** With entropy, 8 of the 24 conversations are even identical. So the idea "ask where your own belief is split" is supported, and the claim "with this formula" is not. It also suggests that the repair after version 1 did not come from the new formula, but from the other two changes: no longer forgetting rare words, and comparing texts instead of tokens.

![What the rule for asking and the size of an answer change](figures/huh_audit_rules.png)

### 6.5 Can the acceptance rule be fooled?

A decoy with one changed digit was never accepted: 20 of 20 right, median 156 bits, worst 217. That is the easy direction, because the model finds the true digit possible.

The other direction is harder. By section 4.6 the rule promises nothing once the true text has been dropped. So I took 40 development texts, replaced the last word by 8 random letters and digits, and gave the listener the original as a "first version". I predicted that 2 to 25% of the runs would accept a wrong text.

| Outcome | Runs |
|---|---|
| Right text | 32 |
| No answer (5 at the limit of 15 minutes, 3 at the limit of 40,000 stories) | 8 |
| **Wrong text accepted** | **0** |

**My prediction was wrong.** The upper end of the 95% interval is 9%, so this is no proof of safety. The gap in the argument remains, and I could not make it fail.

*Found later:* the 3 runs that ended at 40,000 stories were not lost to hard text. A rounding fault made the lost listener wait for ever. See section 14.

**But the test shows a limit that the main result hides.** On ordinary news, 300 of 300 texts were found. With one random code at the end, 20% were not. Passwords, serial numbers and links are common in real messages. HUH then falls back to brotli, which is safe but dear.

### 6.6 All failures so far

| Failure | What happened |
|---|---|
| Version 1, 31 of 252 runs not heard | 17 different texts, all three listeners. Median surprise 293 bits, against 144 for the heard ones. Causes: rare words were forgotten for good, one text cut into tokens in two ways counted as two rivals, and the rule ignored stories that fell short |
| Ablation with a fixed pace, 44 of 108 runs not heard | **All 44 ended at the 15-minute limit.** So they show "not found in time", not "cannot be found". The runs with questions had no limit |
| The gate on rough copies | Failed twice, see 6.7 |
| A speaker that chooses the positions (this audit, development texts) | Tried because it needs one bit per round. 18 runs: 5 not heard, and 160 to 2,082 bits where asking needs 50 to 610. Dropped |
| My predictions for this audit | Eight parts. Right: replay, decoys, new texts. Partly right: rival rules (I did not expect the rule without belief to be that bad, or the collision bound to be free). Wrong: calibration, the better prompt, longer answers, surprising endings |

**From the recorded conversations** (`results/huh_trace.jsonl`): the listener goes wrong often and finds its way back. With nothing known, it once believed in "will visit **Yazidi sites that were destroyed**" for ten questions in a row, about 110 bits, before it stepped back and found "Yarmouk camp Saturday". The wrong story had passed the earlier hashes by chance, while the true one was not in the pool. Such detours are a part of the price that the theory does not have. The rough copy shows the opposite weakness. The listener trusts the copy, jumps to the end, fails there, and then has to search backwards for each wrong word.

### 6.7 The gate: 50% against 90%

**The rule was:** HUH must cost less than the ideal code of two sides that share the model, on 90% of the rough copies. The shared model does not know the listener's context. The idea was that private knowledge should pay for the speaker's missing model.

![Asking pays only when reading removes more than half of the surprise](figures/huh_audit_threshold.png)

*The grey line is what 81 + 1.57 `S` predicts for a text of median surprise.*

| Count | Rough copies won | 95% interval |
|---|---|---|
| As logged | 30 of 60 (SmolLM2 11 of 24, GPT-2 8 of 24, Qwen 11 of 12) | 38 to 62%, or 35 to 65% when whole texts are resampled |
| Questions in whole bits, plus a stop signal | 28 of 60 | 35 to 59% |
| The same, and a better prompt for the opponent | 27 of 60 | 33 to 58% |

**This is a clear failure, not bad luck.** Even the best interval ends far below 90%.

**Why 50%?** HUH pays 81 bits before it learns anything and 1.57 bits for each bit after that. So it wins only if reading removes more than about 55% of the surprise. A rough copy with 15% wrong words removes 64% in the median. It sits right at the edge. **So 50% says little about HUH in general. It is where my choice of 15% happens to fall.** With 5% wrong words it would win more often, and with 30% almost never. The number to remember is the break-even point, not the score.

**The opponent.** It is an ideal number, without the cost of a real coder or an end sign, which helps it by a few bits. The README says that "no real code can do better with that model". That is true on average over texts drawn from the model, but not for each single text. The prompt was not a weakness: three examples in the prompt made the ideal price 0.6% worse in the median (between 13% worse and 6% better). I had predicted 5 to 15% better. A larger shared model would be a harder opponent, and it was not tried.

**What would reach 90%?** With the same scatter, a constant of 40 bits and a slope of 1.1 would. If the questions were free, HUH would win 95%. But they cannot simply be made cheaper: section 7 tried.

## 7. The bottleneck

### 7.1 Where the bits go

Of 1.57 bits per bit of surprise, 1 is needed. The other 0.57 splits like this:

| Part | Bits per bit of surprise | Can it go? |
|---|---|---|
| Questions | 0.40 | Yes, in part. It is a price for choosing positions |
| Hash bits that taught nothing (chance matches, detours) | 0.17 | In part, with a better memory for rare stories |

The constant of 81 bits is the length (9), the final check (14), and the first questions.

### 7.2 Three costs, not one

- **Bits.** 81 + 1.57 `S`.
- **Rounds.** About 5 + 0.15 `S`: 4 to 46 in the median, 70 at most. At 50 ms per round trip, the median text of 28 questions waits 1.4 seconds. In separate UDP packets, the headers alone (28 bytes each way) come to 1,736 bytes in the median. Brotli needs about 140 bytes in one packet. **So on an ordinary network, HUH loses.** It can only make sense where bits are dear and headers are not counted per message.
- **Search.** 69 seconds per text in the median on one CPU core, 21 minutes at worst. The search is why HUH needs hashes of prefixes, and prefixes are why it needs many rounds.

![HUH is far from what theory allows](figures/huh_audit_theory.png)

These three trade against each other. The theoretical protocols need few bits and few rounds because they hash the whole text and search through about `2^S` candidates. Nobody can do that for `S` = 100. HUH cuts the search into short steps. It pays for that with questions.

### 7.3 Test: longer answers

If the question is the expensive part, then longer answers should be cheaper, because fewer are needed. The average floor for the slope, `(b + c) / b`, falls from 1.34 at 8 bits to 1.23 at 12 and 1.17 at 16. The price is more search: the listener must find one story in `2^8` or `2^11`, not in `2^5`. I tried this on 4 development texts, with 3 kinds of knowledge each. It needs no change to the protocol.

| Answer size, G asked for | Heard | Median price against 8 bits | Stories read | Gain per answer | Share of the answer used |
|---|---|---|---|---|---|
| 4 bits, 2 | 11 of 12 | 1.09 | 0.8 times | 2.5 | 61% |
| **8 bits, 5** | 12 of 12 | 1 | 1 | 4.3 | 54% |
| 12 bits, 8 | 11 of 12 | **1.10** | 2.8 times | 5.5 | 45% |

The gain per answer is counted on the texts that all three sizes ran. A 16-bit variant was dropped after one run took more than 16 minutes.

**I was wrong. Longer answers are dearer,** in 9 of 12 pairs. The fifth column shows how: 4 more bits per answer teach about one bit more. To use 12 bits well, the listener has to be unsure between at least 256 versions before it asks. It rarely reads that far, gives up waiting, and asks with less. It still needs 23.5 questions in the median, against 28 on the same texts.

**My reading: the bottleneck is less the price of a question than how much uncertainty the listener can hold in view before it asks.** That is a limit of search. It fits the theory: the protocols near `S` assume a listener that can look at all candidates at once. But this is a small test on 4 texts and one model, and two settings moved together (the size of the answer and what G has to reach). So it is a lead and not a law.

### 7.4 Improvements worth testing, in this order

All keep the principles: a speaker without a model, no knowledge about the listener needed, the listener leads.

*Items 1 and 2 were built after this list was written. Section 14 has the result.*

1. **An escape.** When the listener is lost, it asks for the next few bytes as they are, at 8 bits each. A random code of 8 letters then costs 64 bits instead of the whole text in brotli. This aims at the 20% of section 6.5.
2. **A final check that is never used to search.** 20 bits buy an error rate of about one in a million per acceptance, for any text. It closes the gap of section 4.6 and is needed before any claim of "exact".
3. **More search per question.** Many stories at once on a GPU, or a small model that proposes and a larger one that judges. Section 7.3 says that this is the real limit. Longer answers pay only after it.
4. **Two or three positions in one question.** This cuts rounds. Bits may rise, because the later positions are chosen without the first answer.
5. **Do not lose the truth.** In 25% of the answers the true prefix was missing from the pool.
6. **A better use of copies.** Rough copies cost 44 bits more than the line says. The listener trusts the copy too much and then searches backwards.

Tried and dropped: positions chosen by the speaker in a fixed order (section 6.6), and longer answers alone.

## 8. Related work and novelty

How closely each source was read is stated, because it limits what I can claim.

| Work | What it has | Read |
|---|---|---|
| Slepian and Wolf (1973) | A sender can code for a receiver with private knowledge, without seeing it, if it knows *how much* the receiver knows | Textbook knowledge |
| Orlitsky (1991) | With interaction, about `H(X given Y) + 3 log H(X given Y) + 17` bits and 4 messages, for a special kind of source | As cited by Kozachinskiy and search results |
| Shulman (2003), [Blits (2012)](https://arxiv.org/abs/1201.5838) | **The sender need not know how much the receiver knows.** It sends random hash bits until the receiver is sure | Abstract and introduction |
| Yang and He (2010), [Interactive encoding and decoding](https://eudl.eu/doi/10.1109/chinacom.2008.4684976) | The receiver talks back. This is universal in a way that one-way codes cannot be | Abstracts |
| [Braverman and Rao (2010)](http://www.cs.toronto.edu/~mbraverm/Papers/amortizedcommunication.pdf) | **The principle of HUH, proved:** the price follows the gap between the beliefs of both sides, unknown to them, through hashes and replies | Theorems and remarks |
| [Kozachinskiy (2015)](https://arxiv.org/abs/1506.00617) | `H + 2 sqrt(H) + O(log 1/e)` bits on average and about `sqrt(H)` rounds. Or about `3H` bits in 4 rounds | Introduction |
| [Spinal codes (2011, 2012)](https://www.cs.princeton.edu/courses/archive/spring21/cos563/papers/spinal.pdf) | **Hashes of growing prefixes,** and a receiver that searches a beam of candidates. For noisy channels | Abstract and overview |
| rsync, [Suel and others](https://research.engineering.nyu.edu/~suel/papers/sync.pdf), [Venkataramanan and others (2015)](https://arxiv.org/abs/1310.2026) | Interactive repair of an old copy through hashes. Suel and others state in [a related paper](https://research.engineering.nyu.edu/~suel/papers/recon.pdf) that optimal protocols are not practical, because the receiver would have to invert a hash over a large domain | Introductions |
| Lindley (1956), [BED-LLM (2025)](https://arxiv.org/abs/2508.21184) | Choose the next question by expected information. The second does it with a language model | Introduction |
| [Yassaee (2019)](https://arxiv.org/pdf/1902.07956) | The bound behind G, called "well-known" | The passage |
| [Samoilenko (November 2026)](https://arxiv.org/abs/2611.09848) | **The closest system.** A sender that only hashes, a language model at the receiver, a real error bound, 1,000 texts, a public repository. 192.8 bits per message, 18.4 more than a small trained table | Abstract, method and conclusion |

**The assessment**

| Part of HUH | Known? |
|---|---|
| Sending hashes instead of text to a receiver with a prior | **Known** (1973 to 2010) |
| A price that follows what the receiver does not know, without the sender knowing it | **Known** in theory (2003, 2010, 2015) |
| A sender that only hashes and a language model as the receiver | **Known** (November 2026) |
| Hashes of prefixes with a beam search | **Known** (2011) |
| The formula G | **Known** as a bound. Choosing questions by information: known |
| Picking hash positions by the listener's own belief | Not found, for this problem. **But section 6.4 shows how little the exact rule matters** |
| A working system in which the language model's *private context* is the side information, over several kinds of context | **Not found.** Samoilenko writes that the receiver there has a prior and no correlated observation |
| A measured price line over three model families | **Not found** |

**The defensible claim, in one sentence:** *to my knowledge, HUH is the first working system in which a language model with private context recovers exact text from a sender that has no model, by choosing which hashes to ask for, with every bit in both directions counted.* It is a narrow claim about a combination. A few evenings of search do not prove that nobody has done it. A specialist in interactive source coding should be asked.

## 9. Established, likely, and open

| Claim | Status | Evidence |
|---|---|---|
| The listener recovers exact news summaries from hashes alone | **Established** here | 300 of 300, 60 of 60 replays behind a wall |
| G is a lower bound of the expected information (A1, A2) | **Proved** | Section 4.2, and a check by computer |
| The price is about 81 + 1.57 `S` for this listener on this data | **Established** for English texts of 200 to 400 bytes and three small models | Section 6.1 |
| It does not depend on texts seen in training | **Likely** | 12 new texts, one model |
| Forecasts of the listener are calibrated | **Established in total, not within each case** | Gain over G: 1.21 with nothing known, 0.87 with a rough copy |
| Asking beats every fixed pace | **Likely** | 12 texts, one model. The fixed paces had a time limit |
| The price of a question is the bottleneck | **Doubtful. Fewer, longer answers did not help** | Section 7 |
| G is better than other rules for asking | **Refuted for two of three rivals** | Section 6.4 |
| Wrong texts are never accepted | **Not refuted, not guaranteed** | Section 6.5 |
| It works with large models, long texts, code, other languages | **Unknown** | Not tried |
| It helps two AI agents in practice | **Unverified** | No task was tested, only exact text |
| It is a better compressor than what exists | **False** in general | Section 6.7 and 7.2 |

## 10. Limitations

- **Small.** 24 texts for the main result, one kind of text, one language, three small models.
- **Not independent.** One AI agent built, ran and audited it.
- **Second attempt.** The first version failed its gate.
- **Artificial knowledge.** The rough copy is made by replacing words at random. Real drafts differ in other ways.
- **Exact copies are easy.** One hash would do. That case shows only that the listener need not say that it has a copy.
- **Exact text is a strict goal.** Two agents often need the meaning, not each byte.
- **The brotli comparison is easy to win.** Short texts are its weak spot. The trained table is the fairer opponent, and with nothing known HUH is only 4 to 12% cheaper than it.
- **No comparison with the closest system.** Samoilenko's code was not run on these texts.
- **Not secure.** The hash is not a cryptographic one, and short hashes leak something about the text.

### Statements in the README that this audit corrects

| Statement in Experiment 17 | Correction |
|---|---|
| G is what an answer "is expected to teach" | It is a lower bound of that |
| "The listener can meter what it learns" (R² 0.978) | The number of questions does it as well |
| "No real code can do better with that model" | True on average, not for each text |
| "It uses the formula above" as a reason for the repair | Not shown. A rule close to the old one does as well in the new listener. The other two changes probably did the repair |
| "0 wrong" as a property | An observation about ordinary news text. No guarantee is given, and 20% of the texts with a surprising end are not found |

The text of Experiment 17 stays as it was written. The corrections are in Experiment 18 of the README.

## 11. What should be published

| Format | Ready? | Why |
|---|---|---|
| **Open-source research release** | **Yes**, after making the repository public and adding a licence. The repository has none yet, and without one nobody may reuse it | The code is small (787 lines), resumable and deterministic on one machine. Raw rows, predictions and failures are all there. Models and data are public, but must be downloaded |
| **Technical blog post** | **Yes** | The idea is easy to explain, and the failures are the interesting part. A fair title: *"Asking for hashes: what it costs to talk to a model whose knowledge you cannot see"* |
| **Workshop paper** | **Possible,** after items 1 to 4 below | A measured gap between a 2015 theorem and a real system is a fair workshop topic |
| **Main conference paper** | **No** | The principle is known, the gate failed, the sample is small, the closest system was not compared, and nobody has reproduced it |

**What would make the claim convincing, in order**

1. **A final check with a proved error rate, and an escape,** and then the endings test of section 6.5 with nothing lost. *Done in section 14, but dearer than allowed.*
2. **A direct comparison with the closest system** on the same texts, model and context, and with a rateless scheme with one-bit replies.
3. **At least 300 different texts** from four or more domains, with one frozen version and no repair afterwards. With 0 errors, that bounds the error rate at 1% per text.
4. **Real private knowledge:** true drafts, two versions of a wiki page, or two agents that read different documents.
5. **A slope below 1.35,** or a proof that a listener with limited search cannot reach it. The second would be the stronger result. A law that links bits, rounds and search would be new science. The present line is only a measurement.
6. **Reproduction by someone else.**

## 12. Is this a genuinely interesting research contribution?

**Interesting: yes. A significant research contribution today: no.**

What I find worth showing:

- **The setting is right and under-explored.** One side has the model, the other has the text, and neither knows what the other knows. Agents and devices are often in this position.
- **It is a real, measured version of something that existed as a theorem.** The price adapts to private knowledge that the sender never hears about. It does so for three model families, and on texts that no model has seen.
- **It shows what the theorem hides.** Theory says `S + 2 sqrt(S)`. The machine pays 81 + 1.57 `S`, and longer answers do not help, because the listener cannot search that far. The gap between the two is the interesting open question.
- **The failures are on record.** Two failed gates, a refuted formula, and four refuted predictions in this audit alone, with the predictions committed before the runs.

What I would not say to anyone:

- That this is a new principle, a new equation, or a better compressor.
- That it improves communication between AI agents. That was never tested.
- That the version of Experiment 17 is safe to use. Its error rate is bounded only at 12% per text, and its acceptance rule has no guarantee. The safe version of section 14 has one, for an ideal hash.

**The evidence that would make it convincing** is the list in section 11. If I could do only one thing, it would be item 5: show how bits, rounds and search trade against each other, with a proof or with a curve over many models. That would turn a clever demonstration into a result that others can use.

**For a reader at a research lab:** treat this as a sample of method. A claim was written down before it was tested. It failed, twice. The repair was tested on new data. Then the central formula was put against simpler rivals, and it did not survive as the cause. What is left is smaller than the first headline, and it is true as far as these tests can tell.

## 13. How to check everything

```bash
uv sync
```

```bash
uv run huh_audit_report.py
```

```bash
uv run huh_audit.py maths
```

```bash
uv run huh_audit.py run replay --part 0 --parts 1 --out /tmp/replay.jsonl
```

The second and third command need no model. The last one needs SmolLM2-135M and GPT-2 in `hf_cache/` and about an hour on one core. Identical bits are expected only on the same kind of processor and library versions, because the model's numbers can differ in the last digit.

| File | What it holds |
|---|---|
| `huh.py`, `test_huh.py` | The protocol and its tests |
| `huh_audit.py` | The wall, the rival rules, the stress tests, the check of the bound |
| `huh_audit_report.py`, `huh_audit_plots.py` | Every number and plot of this audit |
| `huh_safe.py`, `huh_safe_report.py`, `test_huh_safe.py` | The safe version of section 14, its numbers and its tests |
| `huh_safe_fault.py`, `results/huh_safe_fault.jsonl` | The rounding fault of the old listener, watched |
| `results/huh_safe.jsonl`, `huh_safe_dev.jsonl` | Experiment 19: raw rows, test and development |
| `results/predictions.md` | All predictions, with dates |
| `results/huh.jsonl`, `huh_dev.jsonl`, `huh_trace.jsonl` | Experiment 17: raw rows and whole conversations |
| `results/huh_audit.jsonl`, `huh_prompts.jsonl`, `huh_papers.jsonl` | Experiment 18: raw rows |

## 14. Follow-up: a safe version

*Added on 2026-12-29, after the audit. The predictions and the settings were committed before any of these texts was read (`75562de`). The full log is Experiment 19 in the README.*

**What is new,** all in `huh_safe.py`. `huh.py` did not change.

1. **A tag.** When the listener is ready to accept a text, it asks for a 20-bit hash of the whole text. This hash uses another function than the search, gets a fresh key for every try, and is never used to find a text. If it does not fit, the text is struck out and the search goes on. After 4 tries the listener gives up.
2. **An escape.** The listener looks at what its last 6 questions cost. If it paid more than 24 bits for each byte that became known, it asks for the next 4 bytes as they are. Right after that it compares with 8 bits, the price of a copied byte, and doubles the number of bytes while hashes do not pay. The speaker still has no model. It only copies.
3. **A repaired fault.** When the old listener was lost, it asked for the best question if that taught at least 0 bits. Rounding can make the value a hair less than 0. Then it never asked again and waited until it gave up. **This fault, and not the hard text, caused 3 of the 8 lost endings in Experiment 18.** I ran all 8 again with the old listener under watch (`huh_safe_fault.py`). In these 3 it refused its best question about 1,350 times in a row, for -1.8e-15 bits. The others refused at most twice and really ran out of time.
4. **Less strict hashes elsewhere,** because the tag now carries the safety: the first hash of the whole text has 8 bits and not 14, and a text is worth a tag at a doubt of 1/64 and not 1/1024. This pays for part of the tag.

**What is proved.** Let the tag be an ideal hash: a random function that does not depend on the text, the model or the search. A wrong text then passes one tag with probability `2^-20`, because nothing before the tag tells the listener anything about its value. There are at most 4 tags. So **the chance to accept a wrong text is at most 4 / 2^20, about 4 in a million, for every text, every model and every context.** The old acceptance rule promised nothing once the true text was dropped (case study, section 4.6). The code uses BLAKE2b with a fixed key for each try, which is not a proven random function. The keys are public, so somebody could build a text on purpose that fails: 20 bits stop accidents, not attacks. And the promise is about wrong texts, not about lost ones.

![Safety costs about 30 bits on easy texts and saves over 1,000 on lost ones](figures/huh_safe.png)

**Surprising endings,** 40 new texts:

| Listener | Right | Not found | Wrong | Median bits (worst) |
|---|---|---|---|---|
| Old, as in Experiment 17 | 34 of 40 | 6 | 0 | 252 (1639) |
| Tag and repaired fault, no escape | 37 of 40 | 3 | 0 | 266 (1638) |
| **Safe: tag, repaired fault and escape** | 40 of 40 | 0 | 0 | 286 (412) |

**Is the tag needed?** A careless listener, which accepts on weak evidence, on 20 of these texts:

| Careless listener | Right | Not found | **Wrong text accepted** | Median bits (worst) |
|---|---|---|---|---|
| Without the tag | 10 of 20 | 0 | 10 | 222 (277) |
| With the tag | 17 of 20 | 3 | 0 | 297 (1774) |

**Other tests**

| Texts | Right | Wrong | Price |
|---|---|---|---|
| Ordinary news, three models, five kinds of knowledge | 100 of 100 | 0 | **33 bits more** than the old listener in the median, 906 at worst |
| A random code in the middle | 20 of 20 | 0 | 382 bits in the median |
| Pure noise, 60 random characters | 5 of 10, the others not found | 0 | 636 to 682 bits when found. A plain copy needs 488 |

**What this changes**

- **The gap of section 4.6 is closed.** Wrong texts are now bounded by a proof about an ideal hash, and not by the quality of the model or of the search. The careless listener shows it: 10 wrong texts of 20 without the tag, none with it.
- **The loss on surprising text is gone in this test.** Safe against old is 6 to 0 (exact test, p = 0.03). One of these 6 was the rounding fault, the other 5 ran out of time. How much of that is the escape is open: without it, tag and repair get 37 of 40, and 3 to 0 is not enough to tell (p = 0.25).
- **The price is too high.** The gate allowed 25 bits, and it is 33. The tag costs about 22. The rest comes from the escape, which fired in 38 of 100 ordinary runs without need.
- **It does not change the verdict of section 12.** The tag is a standard tool, and Samoilenko's system already has one. This makes HUH a sounder demonstration, not a newer idea.
- **Still missing** from section 11: the comparison with the closest system, more texts and domains, real private knowledge, and reproduction by someone else.
