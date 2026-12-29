# Predictions for Experiments 7 to 9, written while the first batch was training and before any MLP or structured result was seen

- Counting argument: each anchor fixes 8 numbers, so a sender with P parameters needs about P/8 anchors.
- Exp 7a, MLP sender: threshold near P/8 = 51, 101, 201, 401 anchors for 16, 32, 64, 128 hidden units.
- Exp 7b, linear teacher: still near P/8 if capacity sets the price, near 17 to 20 if the simplicity of the code does.
- Exp 8, linear sender: 17 is a hard limit, so 16 fails and 20 works for every seed and draw.
- Exp 9a, linear sender: copy needs 13 anchors (messages span 12 dimensions, plus a bias), parity and markov need 17.
- Exp 9b, receiver anchoring: needs more anchors than code anchoring, because a decoded bit only fixes a region of m.

## Added 2026-12-25 19:20, after the 16 to 128 hidden-unit results, before any 256 hidden-unit or linear-teacher result

- The MLP teachers' codes are nearly all single-bit and bit-pair terms: 1 + 16 + 120 = 137 coefficients per float.
- New hypothesis: anchors needed is about min(P/8, 137). It fits the sizes already seen, so those do not test it.
- Exp 7a at 256 hidden units: threshold stays at or below about 137 (128 or 192 on the grid), not 801.
- Exp 7b, linear teacher: an MLP student needs clearly fewer than 128 anchors, but more than 20.

## Added 2026-12-25 20:45, after the structured results with random anchors

- Exp 9a: a linear sender locks as soon as the anchors span every direction of the messages, plus the bias.
- Anchors chosen to span on purpose should therefore work at 17 for random, parity and correlated bits, and at 13 for copied bits.

## Added 2026-12-26, before any run with the second teacher

- Exp 10: with teacher seed 8, 64 and 256 hidden units both reach 99% in all 6 scores by 128 anchors, and neither does at 64. Finding 7 is refuted if 256 hidden units needs more than 400.

## Added 2026-12-26, before the engine check of Experiment 10

- Engine check, 64 hidden units, first teacher, CPU: all 12 scores reach 99% at 96 and at 128 anchors, as on the Mac GPU (lowest there 99.6% and 99.9%). Refuted if any score is more than 2 points lower than the GPU's lowest at the same count.

## Added 2026-12-26, before any run of Experiment 12 (predicted price, gate 2b)

Rules, fixed now:
- Measured price: the smallest count on the grid in `price.py` at which all 6 students, trained on anchors only, are read by the teacher's receiver at 99% or better, and stay there at every larger count.
- Predicted price, main rule: the smallest count at which the kernel's error on the code (RMSE after the tanh, mean of 3 untrained senders) is at or below a threshold, and stays there. The threshold is the kernel's error at the measured price of ONE condition: 64 hidden units, random bits, teacher seed 3. Nothing else is tuned.
- Predicted price, second rule, no tuning at all: the smallest count at which the teacher's receiver reads the kernel's guess at 99%, mean of 3 untrained senders.
- Held-out conditions: the other 15 in `CONDITIONS`. Success: ratio within 1.5 for at least 12 of 15. Also reported: the 11 MLP conditions alone.
- Baselines, scored the same way on the same 15: a constant (the measured price of the first condition), P/8, and 1 + n + n(n-1)/2, the last two also after scaling to fit the first condition.
- Order: the kernel predictions are run and committed before any student is measured on this grid.

My numbers: main rule 12 of 15 held-out and 8 of 11 MLP conditions. The linear-teacher conditions (Exp 7b) are the most likely misses. The best baseline gets 8 of 15 or fewer. The claim is refuted if the main rule gets fewer than 12, or if a baseline does as well.

## Added 2026-12-26, before any student of Experiment 11 (message length, gate 2a), kernel rows already in `results/price.jsonl`

Price here is the full recipe (anchors, then task), 128 hidden units, 99% in all 6 swaps.
- Bit pairs, 1 + n + n(n-1)/2: 37, 79, 137, 211 anchors at 8, 12, 16 and 20 bits. Linear growth from 128 at 16 bits: 68, 98, 128, 158. Counting, P/8: 273, 337, 401, 465.
- Kernel: its error at 128 anchors and 16 bits (the price in Experiment 7) is about 0.085. The same error is reached at 28, 80 and 224 anchors at 8, 12 and 20 bits.
- My bet on the grid: 32 at 8 bits, 80 at 12, 128 at 16, 224 at 20. Growth is faster than linear: the price at 20 bits is at least 5 times the price at 8 bits. Refuted if it is 3 times or less (linear growth predicts 2.3).
- Every pair solves its own task at 99.9% or better, 20 bits included. If not, that length is reported as not trained, not as a price.

## Added 2026-12-26, before any language model was run (Stage 3 substrate)

Fixed now: state after layer 3 of 6 at the final full stop, 8,192 held-out messages. If the linear probe misses 99% on held-out sentences, I move the layer (then the token) using seed 1 only, and log it.
- Linear probe on held-out sentences: all 4 slots right in 99% or more, for seeds 1, 2 and 3.
- The state is close to a sum of one vector per slot value: additive R2 of 0.9 or more. 99% of the variance lies in 40 to 70 directions (61 minus the mean is 60).
- Pythia-70m reads the plain sentence badly: at least one slot below 80% in a forced choice of 16.

## Added 2026-12-26, before any adapter was trained (Stage 3, own task)

- Teacher, Pythia-70m seed 3, batch 128, 3,000 steps: at least 99% of held-out messages with all 4 slots right. If not, the step count is raised on seed 3 only, before any student exists.
- The receiver without a language model does as well as the one with it (within 1 point). The four slots can be read from the 8 floats directly, so this task cannot show that B "understands".

## Added 2026-12-26, before any run on the 14 new conditions (Experiment 12b)

Experiment 12 failed its gate with 11 of 15. These rules were chosen by looking at those 16 conditions, so only the new ones in `FRESH` count. Same measured price, same factor of 1.5.
- Rule A, kernel error: first count where the untrained kernel's error on the code is 0.065 or less. Uses the shared code, but no student.
- Rule B, kernel open: first count where the anchors leave 1% or less of the kernel's variance open. Uses no code at all.
- Rule C, pair rank: 1.3 x the number of independent functions among 1, single bits and bit pairs on the messages. No kernel.
- Baselines: 155 for everything, and P/8.
- Success for a rule: 12 of 14. The kernel claim holds only if A or B reaches 12 and beats rule C and both baselines.
- My numbers: A 12, B 10, C 11, constant 7, P/8 4. The misses of C should be the correlated (markov) messages and the 10-bit ones.

## Added 2026-12-26, before any language model student was trained (Experiment 13, gate 3)

The training-free rules of Experiment 12b, applied to the linear adapter of Pythia-70m seeds 1, 2, 4, 5, 6 and 7 (rows of kind `predict` in `results/lm_handoff.jsonl`), for the anchors stage alone read by the teacher's receiver at 99%:
- Rule A, kernel error at or below 0.065: not before 1,024 anchors. The error gets stuck near 0.09 from 128 to 384 and rises again near 512.
- Rule B, 1% of the variance left open: 128.
- Rule C, 1.3 x independent functions: 1.3 x 61 = 79.
- Published pair formula (2611.20000), d (1 + 1/r) with d = 61 and r near 1: 122.

What decides the key question, fixed now, for the full recipe (anchors, then task), 99% in all 6 swaps on held-out sentences:
- "About 61, the idea carries over": 128 anchors or fewer. "About 513, it does not": more than 384. In between: partly.
- My bet: 256. At 64 the median is between 40% and 90%. At 128 the median is 95% or more, but the worst swap is below 99%.
- Zero-shot swap: below 0.1%. Linear bridge between codes: below 1% at every N. MLP bridge: below 10% at 256.
- Late refit (A's sender refitted from its hidden states onto B's code, after training): 70 to 92% at 256, so below anchors first. If it matches anchors first within 2 points at the same N, then sharing before training has no advantage here, and I will say so.
- Anchors stage alone at 256: 70 to 92%, so the task stage closes the gap.
- Every student solves its own task at 99% or better.

## Added 2026-12-26, after most of Experiment 11, before its extra low counts

At 8 and 12 bits the smallest counts on the grid (24 and 48) already work, so my bets of 32 and 80 are wrong: too high. Extra counts: 8, 12, 16 and 20 at 8 bits, and 24, 32 and 40 at 12 bits.
- My bet for the price: 16 at 8 bits, 40 at 12 bits.

## Added 2026-12-26, before any run with kernel-chosen anchors (Experiment 12c, gate 2c)

64 and 128 hidden units, full recipe, first teacher, CPU, same 3 seed pairs. Random anchors at 64, 80 and 96 are rerun next to them.
- Price with chosen anchors: 64 at both sizes, against 96 and 128 with random ones. At 40 the median is below 90%.
- Refuted if chosen anchors need as many as random ones at both sizes.

## Added 2026-12-26 18:16 UTC, before any language model run at 384 anchors (Experiment 13)

At 256, seed 1 to seed 2 scores 98.25%, below 99%. So the bet of 256 is wrong, whatever seeds 6 and 7 do. The limit fixed earlier between "partly" and "does not carry over" is 384, so 384 decides.
- Seeds 1 and 2 run first. If either direction misses 99%, the price is above 384 and the verdict is "does not carry over". If both pass, the other two pairs run as well.
- My bet: seed 1 to seed 2 passes narrowly, between 99.0% and 99.5%. I give it 60%.

## Added 2026-12-27, before any student was trained in Experiment 14 (the leftover)

Question: does the part of the state that is not a sum over slots set the price of the anchors stage (1,024 in Experiment 13)? One variable per arm: the state a student reads, or the state behind the code it copies. Same 6 students, same 3,000 alignment steps. Price: 99% in all 6 students, and at every larger count.

Seen before writing this: a closed-form estimate (kernel regression, no student) on seeds 1, 4 and 6. It gave about 96 when both ends are exact sums, 96 to 128 when only the reading end is, about 1,024 when only the code is, and it was worse than doing nothing for PCA. It also put the learned projection near 192. One trained student (seed 1, learned projection at both ends, 128 sentences) was tried to time the code: 96.2%.
- Exact sums at both ends: 96. Reading end only: 128. Code end only: 512.
- The leftover shrunk to a half and a quarter in amplitude, code untouched: 512 and 256.
- Learned projection (own labels only, so usable in practice): 192 at both ends, 256 with the code untouched. Between two finished students (late refit), both ends cleaned: 192, against more than 1,024 without.
- PCA to 60 directions: never reaches 99%. Equal energy removed at random: 1,024 or more, no help.
- The leftover explains the miss if exact sums at both ends need 128 or fewer. It does not if they need more than 192.
- The fix is practical if the learned projection needs 256 or fewer.

## Added 2026-12-27, before any training in Experiment 15 (meaning or decoding)

Question: is the message used inside the receiver's language model, or only decoded by the adapter? The senders are the finished ones of Experiment 13 (no anchors, 128 and 384 anchors), frozen. Only the receiver's job changes: its language model reads a private table of 4 lines and must answer with the word next to the value that was sent. Guessing a word of the table gives 25%. All scores are for one question on 2,048 held-out sentences with new tables, 4 questions each.

Seen before writing this: Pythia-70m seed 3 does the lookup from plain text 62% of the time when the key is written out, and not above chance from the whole sentence. An adapter given the true facts, without any channel, reached 67% after 300 steps.
- With its own sender: 90% or more for every model, median 95%.
- Same architecture with random weights: 35% or less. No LM, linear readout of message and table: 35% or less. No LM, trained MLP: 45%, between 30% and 70%.
- A stranger's sender after 384 anchors: within 2 points of the own sender in all 6 directions. After 128: within 5 points. With no anchors: 22 to 28%.
- 2 x 2: changing only the rule, only the message, or both, each cell within 3 points of the unchanged one, with the own sender and with the stranger's at 384.
- Late refit at 128: 15 points or more below anchors first. Cleaned late refit (Experiment 14) at 128: within 5 points of it.

Gate, "meaning": passed if (a) the own score is 90% or more in all 6, (b) random weights and the linear readout stay at 35% or less, (c) the stranger at 384 is within 2 points of the own sender in all 6, and (d) all four cells of the 2 x 2 hold within 3 points. If the MLP without a language model also does the job, that is reported next to it: then a language model is one way to do this and not the only one.

## Added 2026-12-27, after a first run of Experiment 14, before its rerun

The first run found a flaw in the alignment stage: Adam at a constant rate sometimes jumps in its last steps, although the fit was nearly perfect before (error 0.0001, then 0.05). Exact sums at both ends gave 100% at 96 and 128 and 97.8% at 192. All arms run again with a rate that falls to 0 over the second half. The old rows stay in `results/leftover.jsonl`, without a `rate`. The late refit without any cleaning is added, so that both late refits use the same recipe.
- Seen in the first run: exact sums on the reading end only: 128. Learned projection with the code untouched: 256. No intervention: 1,024. PCA: 85% at most.
- Now: exact sums at both ends 96. No intervention 512 or 1,024, the others within one grid step of the first run. Late refit between finished students: 1,024 without cleaning, 192 with.

## Added 2026-12-27, before any student of another family was trained (Experiment 16)

Question: does the recipe need two models that are alike? The one variable is the family of one side: distilgpt2 (GPT-2 architecture) and SmolLM2-135M (Llama architecture, 30 layers), each with its own tokenizer and training text. Same teacher (Pythia-70m seed 3), same sentences, same 8 floats. The Pythia side is the finished students of Experiment 13 (seeds 1, 4 and 6), not trained again. Three seeds, both directions, so 6 scores per family. A new family has one checkpoint, so its seeds change the adapters only.

Seen before writing this: a linear probe reads all 4 facts from distilgpt2's middle layer at 100%.
- Own receiver: 99% or more for both families.
- Zero-shot swap: below 0.1%.
- Anchors first at 384: median 99% or more and worst 98% or more with distilgpt2, median 98% or more with SmolLM2. At 128: median between 93% and 99%.
- MLP bridge at 384: below 3%. Late refit at 128: 60 to 85%, at 384: 97 to 99.5%.
- Gate: at 128 and at 384, anchors first beats the MLP bridge and the late refit in every direction for all 3 seeds, and at 384 every direction reaches 98%. If only the bridge is beaten, I will say that sharing before training has no advantage across families.
- If time runs out, SmolLM2 loses count 128 first and never a seed.

## Added 2026-12-27, one more control for Experiment 15, before it was trained

Seen: the trained MLP without a language model ends at the guess level, 25%, in all runs. I had predicted 45%. That may only mean that this stand-in is weak. So a stronger one is added, after seeing that result: one trained attention head over the 4 lines, no language model, made for looking things up. Same 3,000 steps, 384 anchors, seeds 2, 5 and 7. It is not part of the gate.
- It does the job: 90% or more. Then the language model does the work in this receiver, but is not necessary for the task.
- If it stays below 60%, the task is hard without a language model.

## Added 2026-12-27, one more method for Experiment 16, before any score between two families

Experiments 14 and 15 show that the late refit with the clean-up is the best way for finished models to agree. So it is added next to the others. Seen before writing this: only the training logs of GPT-2 students up to step 1,250. Their own score climbs slower than Pythia's, with one weak slot (the colour).
- Cleaned late refit at 128: within 3 points of the receiver's own score in the median, and at least as good as anchors first at 128.
- The clean-up is one linear map, so it works as well on GPT-2 and SmolLM2 as on Pythia.

Also added before any score between two families: a real test of Experiment 14. Measured first, from the states alone: the leftover is 6.7% of the energy in GPT-2 and 13.4% in SmolLM2, against 1.8 to 2.9% in Pythia. After the clean-up it is 0.21% and 1.1%, against 0.11 to 0.19%.
- If the leftover sets the price, then in the late refit without the clean-up the direction where the new family sends is worse than the one where Pythia sends, at 128 and at 256, for all 3 seeds. SmolLM2 as sender is worse than GPT-2 as sender in the median.
- With the clean-up that gap shrinks to less than half in the median at 128.
- Refuted if the new family's direction is as good as or better than Pythia's in 2 of 3 seeds. The two directions also have different receivers, so scores are read as the loss against the receiver's own score.
- This bears on my registered bet "worst 98% or more at 384" for GPT-2: by this argument it is at risk. The bet stays as written.

## Experiment 17: Hash Until Heard (written 2026-12-28, before any test message was read)

Seen before writing this: development messages 0 to 7 with SmolLM2, all cases but the wrong article, and 3 to 4 messages with Qwen and GPT-2. There the price is close to 40 bits + 1.9 times the surprise of the listener. Surprise means: the ideal number of bits for the message, given the listener's model and what it has read.

1. **One line for all.** Total price against surprise, all listeners and cases without the ablation: slope between 1.6 and 2.3, constant between 20 and 70 bits, R2 at least 0.95. The slopes of the three listeners differ by less than 20%. Refuted if R2 is below 0.9 or two slopes differ by more than 30%.
2. **Median total bits per message (brotli about 1,080):** exact copy below 80, rough copy 190 to 300, article 270 to 370, nothing 500 to 680. The wrong article costs within 10% of nothing.
3. **Mistakes:** no wrong message accepted. At least 90% of the messages heard, with most failures where the listener knows nothing.
4. **Against the ideal shared-model code without the private knowledge:** HUH wins on at least 90% of the messages with the exact and the rough copy, for every listener. With the article it does not win: the median ratio is between 0.95 and 1.25. With nothing it loses by a factor of about 2.
5. **Against brotli:** at least 95% of the messages are cheaper in every case, also with nothing.
6. **Ablation:** no fixed pace is good everywhere. The best fixed pace for the article costs the same as HUH within 15%, but at least 3.5 times as much as HUH for an exact copy. At the pace of 5 bytes most messages fail with nothing known.

## Experiment 17a: how the predictions ended

Not an edit of the text above. 1: R2 0.97 and slope 1.71 for heard messages, but 0.38 with the fallback counted, so **refuted** as written. 2: all medians inside the ranges. 3: no wrong message, but 88% heard instead of 90%, **missed**. 4: right for the exact copy, **wrong** for the rough copy (16 of 24 with SmolLM2). 5: 88% instead of 95%, **missed**, because of the fallback. 6: not run.

## Experiment 17b: the repaired listener (written 2026-12-28, before test messages 24 to 47 were read)

Seen before writing this: 61 development runs, all heard, price close to 77 bits + 1.61 times the surprise with R2 0.96, and the results of 17a on test messages 0 to 23.

1. **Mistakes and failures:** no wrong message accepted. At least 97% of the 300 messages are heard.
2. **One line for all,** with the fallback counted: slope between 1.45 and 1.75, constant between 50 and 95 bits, R2 at least 0.93. The slopes of the three listeners differ by less than 20%.
3. **Median total bits (brotli about 1,050):** exact copy 50 to 85, rough copy 200 to 280, article 270 to 350, nothing 430 to 560. Wrong article within 10% of nothing.
4. **Against the ideal shared-model code without the private knowledge:** wins on all exact copies. On the rough copy it wins on 55 to 85% of the messages, so I expect the 90% gate to **fail again** there. With the article the median ratio is 1.0 to 1.3.
5. **Against brotli:** cheaper on at least 98% of all messages, and at least twice as cheap in the median even with nothing known.
6. **The listener can meter its own surprise.** The sum of G over its questions, computed without the truth, follows the true surprise with R2 of 0.95 or more over all listeners and cases. Refuted below 0.9.
7. **Ablation:** no fixed pace is within 25% of HUH in all three cases. The best fixed pace for the article costs at least 3 times as much as HUH on the exact copy.
8. **Repair check:** on messages 0 to 23, version 2 hears more messages than version 1, and its median price is lower for nothing, article and rough copy by 0 to 12%.

## Experiment 18: audit of Hash Until Heard (written 2026-12-29, before the runs)

Nothing in `huh.py` changes. All runs go through `huh_audit.py`, where the listener lives in a process of its own that never receives the text. Already seen when this was written: three decoy runs (messages 24, 36 and 48: heard, 162, 101 and 133 bits), kept out of the results file and run again; ten development runs of a "ladder" (the speaker chooses the positions), which was far worse and is not taken to the test messages.

1. **Replay with a wall,** messages 24 to 27, three listeners, five cases, 60 runs. Prediction: at least 58 of 60 ask the same questions and cost the same bits as the logged runs, and all 60 are right. Refuted if any run fails or if the median cost moves by more than 2%. A failure would mean that the listener used the text.
2. **Decoys,** 20 messages, SmolLM2: the listener holds the message with one digit changed. Prediction: 20 of 20 right, the decoy never accepted, median 100 to 180 bits. Refuted by one accepted decoy.
3. **New texts,** 12 arXiv abstracts of December 2026, newer than all models, SmolLM2, four cases, 48 runs. Prediction: no wrong text, at least 46 heard, median distance to the old line (81 + 1.57 S) below 40 bits, new slope between 1.4 and 1.8.
4. **Does the formula matter?** Test messages 48 to 55 (never used), SmolLM2, three cases, the same listener with four rules for when to ask. Prediction, median cost against G over the 24 pairs: capped entropy within 4%, collision bound 0 to 10% dearer, no formula (10 bytes on, once 70% of belief has got there) 10 to 35% dearer. If the rule without a formula is within 5% of G, then G is not what makes this work, and I will say so.
5. **Is G calibrated?** From the replay: realised gain per answer over G, summed, between 1.3 and 1.7. A calibrated listener would have about 1.0 to 1.05.
6. **A fairer shared model.** Three development summaries as a prompt lower the ideal shared-model price by 5 to 15%, and the 30 of 60 wins on rough copies fall to 24 or fewer.
7. **Answer size,** development messages only, exploratory: 12-bit answers with G of 8 cost 5 to 20% fewer bits than 8-bit answers with G of 5, for 2 to 8 times the reading. 4-bit answers are at least 15% dearer.

### Experiment 18, part 8 (added 2026-12-29 while parts 1 to 3 were running, before this part ran)

**A surprising ending.** The acceptance rule ("doubt below 2^-10") is a promise only while the true text is among the stories that the listener keeps. So it should fail where the truth is almost impossible for the model and few answers can still catch it: at the very end. Test: 40 development messages, SmolLM2, the listener holds the message, and the real one ends in 8 random letters and digits instead of the last word. Prediction: at least one wrong text is accepted, 2 to 25% of the 40. If none is, the rule is safer than I think. If some are, "0 wrong of 300" is a statement about ordinary news text and not about the protocol.

Note of 2026-12-29, 05:00 UTC, on Experiment 18, parts 4 and 7. Two runs were stopped by hand after 17 minutes. The 4-bit variant could not finish, because the limit of 120 questions gives it at most 480 bits: its limit is now 400 questions. The rule without a formula wandered on a lost text: it now gives up after 15 minutes, as the ablation of Experiment 17 did, and pays the fallback. The larger answers give up after 30 minutes. The predictions stay as they are.

Second note of 2026-12-29, 06:20 UTC, on Experiment 18, part 8. Four endings (0, 4, 8, 12) had been run without a time limit: all right, none wrong. The fifth (16) had no answer after more than 20 minutes and was stopped. All 40 now run with a limit of 15 minutes, the first four again. "Not heard" therefore means "not found in 15 minutes". Part 7: the 16-bit variant was dropped, because its first run did not finish in 16 minutes.

## Experiment 19: Hash Until Heard, safe version (written 2026-12-29, before the runs)

Code: `huh_safe.py`, frozen in the commit that adds this text. `huh.py` does not change. New: (a) a tag, 20 bits that are never used to search, at most 4 tries; (b) an escape, the listener asks for bytes as they are when hashes do not pay; (c) one repaired rounding fault of `huh.py`, which made a lost listener wait for ever (3 of the 8 lost endings of Experiment 18); (d) an 8-bit first hash of the whole text and a doubt of 1/64, because the tag now carries the safety. Settings were chosen on development messages only (`results/huh_safe_dev.jsonl`, and some runs that were only printed). Test messages 56 to 123 were never read. Every run may take 15 minutes. After that it counts as not heard and pays the text in brotli.

**Gate, from the plan:** (1) at least 39 of 40 surprising endings right and none wrong; (2) on ordinary news at most 25 bits dearer in the median than the old listener on the same texts. The third part of the plan, a comparison with the system of Samoilenko (2026), is not done here.

1. **Endings,** messages 56 to 95, SmolLM2. Safe: 39 or 40 of 40 right, none wrong, median 260 to 320 bits. Old: 30 to 36 right. No escape (tag and repair only): 33 to 38 right. If "no escape" does as well as "safe", then the repair and not the escape did it, and I will say so.
2. **Ordinary news,** messages 96 to 103 (SmolLM2 and GPT-2) and 96 to 99 (Qwen), five cases, 100 pairs. Safe: all right, median 12 to 25 bits dearer, none of the three listeners above 25 except perhaps with nothing known. At least one pair more than 80 bits dearer.
3. **A code inside the text,** messages 104 to 123. Safe: at least 19 of 20 right, none wrong. Median 300 to 420 bits.
4. **Gibberish,** 10 texts of 60 random letters and digits. Safe: at least 8 of 10 right, none wrong, 600 to 850 bits. A plain copy would cost 488 bits, so HUH is the worse choice there.
5. **Is the tag needed?** A careless listener (2-bit hash of the whole text, doubt 1/2) on endings 56 to 75. Without the tag 2 to 8 of 20 accepted texts are wrong. With it none.
