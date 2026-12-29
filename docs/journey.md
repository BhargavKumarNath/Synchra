# How we got here

The project began with one question: what does it take for two AI models to understand each other? Nineteen experiments later, the answer that stayed is a method in which they never agree on anything.

![Nineteen experiments, their gates, and the turn](figures/research_map.png)

## The story in five steps

**1. Strangers do not understand each other** ([1 to 6](experiments/01-06-channels-and-bridges.md)). A sender and a receiver that learn together can push 16 bits through 4 floats. A receiver from another pair reads none of it. A bridge fitted afterwards works for wide or binary channels. For narrow ones it takes thousands of examples. But about 20 examples, shared *before* training, make strangers compatible at once.

**2. The price is not what we thought** ([7 to 12](experiments/07-10-price-and-size.md)). If every weight had to be pinned down, larger models would need more shared examples. They do not: 96 to 128, while the sender grows 16 times. What counts is what the messages can vary in. A rule that needs no training predicted the price on 13 of 14 new conditions.

**3. Language models break the rule, and show why** ([13 to 16](experiments/14-16-leftover-meaning-families.md)). Two frozen models that never met needed 384 shared sentences, and the rule was wrong by 8 times. The cause is the *leftover*, the 2% of a model's state that is not a sum of its facts. Without it, 96 sentences do what took more than 1,024. This also works across model families, but less well with SmolLM2, and there the gate failed.

**4. The turn** ([17](experiments/17-hash-until-heard.md)). Sixteen experiments had measured what agreement costs. The next one asked whether it is needed. One side has a model, the other only a text. The listener imagines what the text may be and asks for short hashes where its own belief is split. The first version lost 12% of the texts and failed its gate. The second heard 300 of 300, and its price followed one line for three model families. It failed its gate too, on one part of four.

**5. We tried to break it** ([18](experiments/18-audit.md), [19](experiments/19-safe-version.md)). The audit confirmed the numbers and refuted two explanations: the formula was not what made it work, and "0 wrong" came with no guarantee. A stress test lost 8 of 40 texts. The safe version closed both holes, and cost more than we had allowed.

## Dead ends and wrong turns

| What we believed | What happened |
|---|---|
| Discrete codes align better than continuous ones | Width was the cause (Experiment 4) |
| Anchors pin down weights, one equation each | Refuted (Experiment 7) |
| A simpler shared code is cheaper to learn | Refuted (Experiment 7b) |
| The first price rule | Failed its gate, 11 of 15 (Experiment 12a) |
| The second price rule carries over to language models | Wrong by 8 times (Experiment 13) |
| PCA removes the leftover | It removes facts and keeps the leftover (Experiment 14) |
| Other families behave like another seed | They do not. SmolLM2 failed (Experiment 16) |
| A listener may forget very unlikely words | It lost 31 of 252 texts (Experiment 17a) |
| The formula G makes HUH work | Two simpler rules cost the same (Experiment 18) |
| Longer answers are cheaper | 1.10 times dearer (Experiment 18) |
| The speaker could choose the positions | 13 of 18 heard, up to 2,082 bits. Dropped (Experiment 18) |
| Safety costs at most 25 bits | 33 (Experiment 19) |

## How the work was done

- **Predict first.** From Experiment 7 on, predictions were written down before the runs, and many of them were wrong. From Experiment 10 on, the git history shows the order. Experiments 1 to 9 arrived in one commit, so for 7 to 9 there is only the word of the log, and 1 to 6 had none. All are in [record/predictions.md](record/predictions.md).
- **Raw rows are never rewritten.** Failed and stopped runs stay in the files.
- **At least three seed pairs** for a claim since Experiment 7. The median and the worst score are reported.
- **New data after a repair.** Version 2 was tested on 24 texts that version 1 had never seen, and the safe version on 68 more.
- **By an AI agent.** The experiments, the code and the audit were carried out by an AI coding agent, directed by the owner of the repository. The audit is therefore not independent.

# The original log

What follows was the front page of the repository until it was wrapped up. The text is unchanged. "The plan" is [record/research-plan.md](record/research-plan.md).

## The aim, as written then

**The idea:** make two AI models understand each other. That means removing as much friction as possible between them while transferring a lot of information.

**How it is tested here:** a small, fully measurable version of the problem. A sender compresses a private 16-bit message `x` into a small channel vector `m`, and a receiver rebuilds `x` from `m`. Each sender and receiver pair is trained together and learns its own private code. The experiments then ask what it takes for a receiver from one pair to understand a sender from another. Experiments 13 to 16 repeat the test with small frozen language models, also of different families. Experiment 17 asks the opposite question: can two sides talk with no agreement at all, if only the listener has a model? Friction is measured as the number of shared examples needed, and information as how much of the message gets through a channel of a given width.

**Status, 2026-12-29: wrapped up after Experiment 19.** The short version:

- **Shared codes (Experiments 1 to 16).** Two models that never met can share a narrow code after 96 to 384 shared examples, also across two model families, and also between frozen language models. What sets the price is the part of a model's state that is not a sum of its facts. A price rule that worked on toy data failed on language models.
- **No shared code at all (Experiments 17 to 19).** A listener with a language model can recover an exact text from a sender without one, by asking for short hashes. The price follows what the listener does not know yet. The principle is known since 2010. The working system with private context, and its measured price, were not found elsewhere.
- **What it is not:** a new principle, a better compressor, or a tested gain for AI agents. The honest review is in [`CASE_STUDY.md`](case-study.md).

This file is the running log of every experiment, including the ones that failed. The next experiments, with the rule that decides whether each one is worth running, are in [`RESEARCH_PLAN.md`](record/research-plan.md).

## Research log

Three lines per stage of [`RESEARCH_PLAN.md`](record/research-plan.md): what we learned, what it does to the main claim, what comes next.

**Stage 0, baseline. Gate passed.**
- A second teacher gives the same price, 96 anchors at 64 and at 256 hidden units, and the CPU agrees with the Mac GPU.
- The claim is slightly stronger: "not its size" no longer rests on one teacher.
- Next: check that the idea is new, then test what does set the price.

**Stage 1, novelty.**
- Fixing a shared code before training and swapping strangers is published (2611.31670). So is predicting a number of pairs, from a pilot (2611.20000).
- The claim is **narrower**, not dead: a price predicted from the sender alone, with no pilot and no student trained.
- Next: Stage 2 must beat trivial guesses, and Stage 3 must be compared with the published pair formula.

**Stage 2, what sets the price. Gate 2b failed, then a second attempt on unseen conditions passed.**
- The price grows faster than the message: 16, 48, 128 and 160 anchors for 8, 12, 16 and 20 bits. A rule that needs only an untrained sender and the messages predicts 13 of 14 unseen prices within a factor of 1.5.
- The claim is slightly stronger, but "kernel" is not the important word: counting single bits and bit pairs does nearly as well (12 of 14).
- Next: language models, where the three rules disagree by a factor of 13 and cannot all be right.

**Stage 3, two language models. Gate passed, price claim only partly confirmed.**
- Two frozen language models that never met pass 16 bits through 8 floats at 99% with 384 shared sentences. A bridge gets 1% from the same sentences, and a late refit 98.7%.
- The claim is **weaker**. The rule that won Stage 2 said 128 for the anchors stage, and the truth is 1,024. A price predicted without looking at the shared code does not survive the move to language models.
- Next: find out which part of the state costs the extra sentences, before trying larger models.

**After the plan, 1: the leftover (Experiment 14). Both registered criteria met.**
- The part of the state that is not a sum of its facts sets the price. Without it, 96 shared sentences do what took more than 1,024.
- The claim is **stronger, and sharper**: the price of agreement follows what varies, but the leftover counts as something that varies. A clean-up learned alone brings it to 192 to 256.
- Next: does the receiver's language model use the message, or does the adapter only decode it?

**After the plan, 2: meaning or decoding (Experiment 15). Three of four gate parts met, so the gate is not passed.**
- The frozen language model combines a stranger's message with a private rule, and flips its answer when either one changes. A stranger is as good as the own sender from 384 sentences. The failed part: three of six receivers score 88 to 90%, not 90% or more.
- The claim is **stronger on one side and weaker on another**. The message is used, not only decoded. But a small attention head does the task too, and with the clean-up, agreeing late is as good as sharing before training.
- Next: two models of different families.

**After the plan, 3: different families (Experiment 16). Gate passed with GPT-2, failed with SmolLM2.**
- Pythia and GPT-2 talk at 99% after 384 shared sentences. With SmolLM2 the median is 91%, and a plain swap gives 0% everywhere. The order of difficulty follows the leftover, which was measured first.
- The claim **holds beyond one family, at a higher price**. Anchors first is best into a model that is hard to train. The late refit with the clean-up is best out of a model with much leftover.
- Next: both together, and a clean-up that needs no labels.

**After the plan, 4: no agreement at all (Experiment 17). Gate failed twice, on one of its four parts the second time.**
- A speaker without a model, which only answers with hashes, gets a text across at 81 bits plus 1.57 per bit of the listener's surprise. 300 of 300 new runs were right, with three model families.
- This opens a **second claim**: understanding without a shared code. The price is what the listener does not know. The principle is known since 2010; the working version and the measured line are ours. It is not a better compressor.
- Next: fewer round trips, a faster listener, and a slope closer to 1.

**After the plan, 5: audit of Hash Until Heard (Experiment 18). The result stands, two of its explanations do not.**
- No leak: 60 of 60 runs repeat exactly with the listener walled off. New texts give nearly the same price line. But two simpler rules for asking cost the same as the formula G, G is a textbook bound, and 8 of 40 texts with a random code at the end are not found.
- The second claim is **narrower**: a working demonstration of a known principle. The full case study is in [`CASE_STUDY.md`](case-study.md).
- Next: a separate final check, an escape for unlikely text, and a comparison with the closest system.

**After the plan, 6: the safe version (Experiment 19). Gate passed on reliability, failed on price.**
- A 20-bit tag that is never used to search bounds wrong texts at 4 in a million (proved for an ideal hash). With an escape for unlikely text, all 160 test runs on news texts were right, and 40 of 40 surprising endings against 34 before.
- The second claim is **safer, and dearer**: 33 bits more on ordinary news, where 25 was the limit. The tag is worth it. The escape fires too often.
- Next, if anyone continues: a less eager escape on new texts, and the comparison with the closest system. **The project is wrapped up here.**

## Findings so far

1. One linear layer into 4 floats can carry all 16 bits exactly (Experiment 1).
2. Separately trained pairs cannot read each other at all, on any channel tested (Experiment 3).
3. Binary channels are cheapest to align: a linear bridge needs 32 paired examples (Experiment 3).
4. Continuous channels are also cheap to align if they are wide enough: 64 pairs at 16 floats (Experiment 4).
5. Below 16 floats the linear bridge fails completely, while a deep bridge still works at a cost of thousands of pairs (Experiment 5).
6. About 20 shared anchors, learned before the task, give two 8-float pairs the same code. They then read each other with no bridge (Experiment 6). This holds across seeds and anchor sets, while 16 anchors is a lottery (Experiment 8).
7. **The price does not follow the sender's size.** Growing the sender from 408 to 6,408 weights leaves the anchors needed at 96 to 128, against 801 if every weight had to be pinned down (Experiment 7). A second teacher gives the same answer (Experiment 10).
8. For a linear sender, the price is the number of dimensions the messages span, plus one. Anchors chosen to cover those dimensions reach that minimum exactly: 17, or 13 when four bits are copies (Experiment 9).
9. Sharing the code works better than sharing a receiver, which often leaves the sender stuck in a nearly right code (Experiment 9).
10. The price grows faster than the message: 16 anchors at 8 bits, 160 at 20 bits (Experiment 11).
11. The price before the task stage can be predicted within a factor of 1.5 from an untrained sender and the messages: 13 of 14 unseen conditions. Counting bits and bit pairs gets 12 (Experiment 12). An earlier rule failed its gate.
12. Anchors chosen with an untrained sender make the worst swap much better at 64 anchors, but lower the strict price at only one of two sizes (Experiment 12).
13. Two frozen language models can share a narrow code from 384 sentences and talk with no bridge. Below that, sharing before training beats every repair afterwards that was tested (Experiment 13).
14. **The code-free price rule fails on language models,** by 8 times. Only a rule that also looks at the shared code came out right, on one condition (Experiment 13).
15. **The leftover sets the price.** Take out the 2% of the state that is not a sum of its facts, and 96 shared sentences do the work of more than 1,024. A clean-up learned without any shared data gets to 192 to 256. PCA makes it worse (Experiment 14).
16. **A stranger's message is used inside the frozen language model,** not only decoded. The model combines it with a private rule at 90.6%, the same as with its own sender, and follows a change in either one. With random weights it falls to 21%. The own score missed its 90% bar in three of six models (Experiment 15).
17. **With the clean-up, agreeing late is as good as agreeing before training,** at 128 sentences and above (Experiment 15). The exception is a model that does not learn well alone (Experiment 16).
18. **Different families can share a code, at a higher price.** Pythia and GPT-2 reach 99.0% after 384 sentences, Pythia and SmolLM2 only 91.0% (Experiment 16).
19. **A sender with more leftover needs more sentences,** across three families: 2%, 7% and 13% leftover give 79%, 37% and 12% at 128 sentences. The clean-up lifts these to 99.6%, 98% and 71% (Experiment 16).
20. **Copying a shared code first can make training easier.** SmolLM2 alone reaches 54 to 64% on its own code, and 95 to 97% after copying (Experiment 16).
21. **Two sides can talk with no agreement at all, if the listener asks.** A speaker with no model answers with 8-bit hashes, and the price follows the listener's surprise: 81 + 1.57 bits per bit, R2 0.953, for three model families (Experiment 17).
22. **What the listener knows sets the price,** and the speaker need not know it: 479 bits with nothing, 350 with the article, 274 with a rough copy, 67 with an exact copy (Experiment 17).
23. **It is not a better compressor.** It fails its gate on rough copies, and with nothing known it saves only 4 to 12% against a trained table (Experiment 17).
24. **An unlikely word must never be forgotten.** A listener that dropped rare words lost 12% of the texts. One that can bring them back lost none (Experiment 17).
25. **The formula is not what makes it work.** Asking by entropy or by a collision bound costs the same as asking by G: 1.000 and 0.996 times the price. A rule that ignores the listener's belief costs 2.1 times as much and loses 13 of 24 texts (Experiment 18).
26. **It is not reliable on every text.** With 8 random letters and digits at the end, 8 of 40 texts were not found. None was wrong, but no guarantee exists either (Experiment 18).
27. **Longer answers do not help.** 12 bits instead of 8 cost 1.10 times as much, because the listener cannot see enough rival versions before it asks. Small test (Experiment 18).
28. **A separate tag makes it safe.** 20 bits that are never used to search bound wrong texts at 4 in a million for an ideal hash. In a stress test a careless listener accepted 10 wrong texts of 20 without the tag and none with it (Experiment 19).
29. **Surprising text can be found.** 40 of 40 endings with a random code, against 34 with the old listener. Three of the old losses in Experiment 18 were a rounding fault and not hard text (Experiment 19).
30. **Safety has a price.** 33 bits more on ordinary news in the median: about 22 for the tag, and 82 in the third of the runs where the listener asked for bytes without need (Experiment 19).
