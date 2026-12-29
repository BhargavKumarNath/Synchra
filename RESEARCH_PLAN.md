# Research plan

Written 2026-12-26, before any of these runs. Results go in `README.md`, predictions in `results/predictions.md`. Work through the stages in order. A gate decides whether the next stage is worth doing.

## The claim we are trying to earn or kill

> The number of shared examples two models need to speak the same private code can be predicted **before training**. It depends on which functions the sender learns easily on its messages, not on its parameter count, and it can be lowered by choosing the examples.

If this holds from toy senders to language models, it gives a price list for connecting models. If it fails, we want to know where.

**Why it might be new.** Close prior work, to be read and checked in Stage 1:

| Work | What it already has |
|---|---|
| Relative representations (arXiv 2209.15430), bootstrapped anchors (2303.00721) | Shared anchors to compare latent spaces after training |
| Latent Space Communication via K-V Cache Alignment, in `research_papers/` | A shared space that new language models can join |
| Communicating Activations Between Language Model Agents (2501.14082), Cache-to-Cache (2510.03215) | Passing internal states between language models |
| Kernel learning curves (2002.02561, 2006.13198) | How many examples a network needs, from its kernel's spectrum |

None of these titles is evidence of a gap. The possible gap is the combination: a *predicted* price for a shared code, tested by swapping partners that never met.

## Changes to the plan

Each one is recorded here before the runs it concerns.

1. **2026-12-26, after Stage 1.** Two papers already hold the halves of the claim (see "Prior work" in the README). So:
   - The claim is narrowed to a price predicted from the **sender alone**: no student trained, no pilot pairs.
   - Gate 2b gets baselines, because many 16-bit conditions have nearly the same price and a constant guess could pass. The kernel must also beat a constant, `P/8` and `1 + n + n(n-1)/2`, each scored the same way. The 1.5 and 80% thresholds stay as they are. The score on MLP senders alone is reported too, because the linear senders are easy.
   - The "before the task stage" price is measured again on the CPU on a finer grid (steps of about 1.2), because the old grid had steps of up to 1.5, which is as wide as the gate.
   - Stage 3 also reports the pair count from the published formula `n = d (1 + 1/r)` next to ours.
2. **2026-12-26, after gate 2b failed (11 of 15, 12 needed).** The verdict stands. One second attempt (Experiment 12b) is worth its 30 minutes, because the misses have one cause: the rule asked the kernel's error to *stay* low, and the kernel has a bump near its own rank that trained students do not have. New rules are fixed on the first 16 conditions and tested only on 14 new ones. A simple rival is added: 1.3 times the number of single-bit and bit-pair functions the messages support. If a kernel rule does not beat it, the kernel is not needed.
3. **2026-12-26, before Stage 3 training.** Two additions.
   - **A harder rival for "anchors first".** The language models are frozen, so after training one can simply refit A's linear sender from A's hidden states onto B's code, on the same N sentences. This "late refit" may cost no more than anchors first. The gate stays as written (against the bridge between codes), but the README must report the late refit next to it.
   - **Seed pairs are (1, 2), (4, 5) and (6, 7) with teacher 3,** each seed being its own Pythia-70m, as in the toy experiments. Hidden units are scaled to variance 1, because in seed 3 one direction holds over 95% of the raw variance.
4. **2026-12-26, Stage 3 cost, before any student finished.** The session resumed on a slower processor: one training takes about 48 minutes on one core. So grid points are cut, not seeds. The full recipe runs at 128 anchors first, which is the registered limit for "about 61". Then it runs at 64 if 128 passes, or at 256 if it fails. The anchors stage alone, the bridges and the late refit are cheap and keep the whole range from 16 to 1,024.
   - The machine was restarted at 15:23 UTC and four trainings were lost at step 2,750 of 3,000. They start again from zero with the same seeds, and now keep a restart point every 250 steps.
   - Count 384 is added for the weakest pair first, because 256 missed 99% there by 0.75 points and 384 is the registered limit.
   - "Same compute": the alignment stage takes seconds, less than 1% of a training, so the zero-shot swap gets no extra task steps to make up for it.
5. **2026-12-26, after Stage 3.** Gate 3 is passed, but the price rule of Stage 2 failed there. So one diagnostic goes before Stage 4: Experiment 13 again with A's state replaced by its exact sum over slots (see "What to test next" in the README). Without it, a larger model would only add a second unexplained number. Stage 4 has not been started.
6. **2026-12-27, asked for by the user.** Experiment 13 shows a shared coordinate frame, not meaning. Three tests follow, before any longer sweep.
   - **Experiment 14, leftover.** A crossed intervention: the leftover is removed from the state a student reads, from the state behind the code, or from both. Plain PCA was the proposed tool. A closed-form check says it will hurt, because some slot directions have less variance than the leftover has. So it stays as one arm, next to an exact sum and a projection learned from the sender's own labels.
     The first grid needed over 4 hours. Cut before the results were tallied: 7 counts and not 13 (the rest only next to a price), and 3 counts for the PCA and random arms. No student is cut.
   - **Experiment 15, meaning.** The receiver's language model gets a private rule that the sender and the adapter never see. The answer needs both. The same receiver with its language model bypassed is the control.
   - **Experiment 16, different families.** Zero-shot swap, bridges afterwards, late refit and anchors first between language models of different architectures.
   - **Cuts, 2026-12-27, for time.** Set after one direction of Experiment 15 was scored, and before any training in Experiment 16. The main comparison (384 sentences, frozen language model) keeps all 6 directions. Everything it is compared with in Experiment 15 gets one direction for each of the 3 seed pairs: no anchors, 128 anchors, random weights. SmolLM2 runs without anchors and with 384, as registered. Experiment 14 is confirmed on all 8,192 sentences at the price and one count below it.
   - **Outcome, 2026-12-27.** Experiment 14: both criteria met (96 sentences without the leftover, 192 to 256 with the learned clean-up, more than 1,024 without). Experiment 15: three of four gate parts met, so not passed (three receivers at 88 to 90% instead of 90%). Experiment 16: gate passed with GPT-2 and failed with SmolLM2 (worst direction 85.9% instead of 98%).
   - **Added during the runs, each with a prediction first:** a trained attention head as a stronger stand-in in Experiment 15, the cleaned late refit in Experiment 16, and GPT-2 with SmolLM2 as a third pair (that pair without its own prediction).
   - **Next gate, not started:** anchors first on cleaned states, for all three families.

## Stage 0: make the baseline solid

1. Confirm the machine: tests pass, free memory, and the time for one pair on 4 workers. For reference, a linear teacher plus one linear pair took 216 seconds on a 2-core GitHub machine. MLP senders need more steps.
2. **Second teacher (Experiment 10):** `uv run anchor_study.py teachers --workers 4`. 18 pairs, 64 and 256 hidden units, 64, 96 and 128 anchors, teacher seed 8 instead of 3. Nothing else changes.
3. **Engine check:** the earlier rows came from the Mac GPU. Rerun 64 hidden units, 96 and 128 anchors, teacher seed 3, on the CPU, so a teacher effect cannot be confused with an engine effect. Give these rows their own `exp` name.

**Gate:** all scores reach 99% by 128 anchors at both sizes. If not, add 192 and 256, and rewrite finding 7 as a range before going on. If 256 hidden units needs more than 400, finding 7 is wrong: stop and work out why.

## Stage 1: is the idea new?

At most one hour. Search for work that predicts the number of anchors or paired examples needed to align networks, or that fixes a shared code before training. Write a short "Prior work" section in the README: closest papers, what they did, what is left. Read each paper you cite, at least its abstract and method.

**Gate:** if someone has already shown the claim above, say so plainly and use Stage 3 to extend it, not to repeat it.

## Stage 2: what sets the price?

**2a. Message length.** 8, 12, 16 and 20 bits. Sender fixed at 128 hidden units, channel at 8 floats, 3 seed pairs, a grid fine enough to tell the predictions apart.

| Bits | Single bits and pairs: 1 + n + n(n-1)/2 | Counting, P/8 | Linear growth, scaled to 128 at 16 bits |
|---|---|---|---|
| 8 | 37 | 273 | 68 |
| 12 | 79 | 337 | 98 |
| 16 | 137 | 401 | 128 |
| 20 | 211 | 465 | 158 |

20 bits is about a million messages: score in chunks. Check that a pair solves its own task before trusting its swap score.

**2b. Predict the price without training.** The first stage, anchors only, is close to kernel regression with the sender's tangent kernel. For each finished condition, compute that kernel from a randomly initialised sender, regress the teacher's code (before `tanh`) from N anchors, and record the N at which the error is small enough for the teacher's receiver. Compare with the measured "before the task stage" column of Experiment 7. Fix the error threshold on **one** condition, then predict all the others with no further tuning. Experiment 7b (a linear code still costs about 128) is the hardest case and must be included.

**2c. Choose the anchors.** Greedy selection on the same kernel (pivoted Cholesky, the kernel version of `spanning_anchors`) against random anchors, at 64 and 128 hidden units. Prediction: fewer anchors, but not below 40.

**Gate:** 2b counts as a success if the predicted price is within a factor of 1.5 of the measured one for at least 80% of the held-out conditions. If it fails, report it and go on to Stage 3 with the measured rule only.

## Stage 3: a narrow handoff between two small language models

Only after Stage 0 passes and 2a is done. No free text generation.

**Models: Pythia-70m, seeds 1 and 2, with seed 3 as the teacher** (`EleutherAI/pythia-70m-seed1` and so on, the PolyPythias suite, arXiv 2503.09543). Same architecture, same data and tokenizer, different seeds: the language model version of Pair A and Pair B. The suite also has 14M, 31M, 160M and 410M models with the same seeds, which gives a capacity axis later. All language model weights stay frozen.

**Message.** A fixed sentence with 4 slots of 16 values, so 16 bits and 65,536 messages, as before. Example: "Sarah left the red key in the kitchen." Every slot value must be a single token with a leading space. Enough such names, colours, objects and places exist in the Pythia tokenizer.

**Interface.**

```
sentence -> frozen LM A -> hidden state (middle layer, last token)
         -> sender adapter: Linear(512, 8), tanh, noise 0.01 = the channel m
         -> receiver adapter: MLP(8 -> 4 soft prompt vectors)
         -> frozen LM B, followed by a fixed question per slot
         -> forced choice between the 16 values of that slot
```

Exact match means all 4 slots are right. Chance is 1/65,536. Keep some value combinations out of training and out of the anchors, and score on those only.

**Before any comparison, check the substrate:**

| Check | Why |
|---|---|
| A linear probe reads all 4 slots from A's hidden state | The information has to be there |
| B answers from the full sentence as text | Reference point for B's own ability |
| Shuffled `m` and no `m` give chance | No leak through the question |
| A receiver of the same size with B removed | Shows whether B does anything, or the adapter does all the work |
| Seed 1 to its own receiver reaches 99% | Otherwise there is no code to share |

**Three regimes, same compute.** Every regime gets the same task steps, the same batch size, the same N shared sentences and the same number of alignment steps.

| Regime | How the alignment steps are used |
|---|---|
| Zero-shot swap | More task training, no shared examples |
| Bridge afterwards | A map from A's code to B's, fitted on N pairs of codes (linear and MLP) |
| Anchors first | The sender adapter is fitted to the teacher's code on N sentences, before the task |

N = 16, 64, 256 and 1,024 to start, 3 seed pairs. Also report per-slot accuracy, so a near miss shows.

**Predictions to register, with numbers, before running.** A linear adapter has 513 weights per float. If slots are encoded independently, the sentences span only about 61 directions (1 + 4 x 15). So the price should be near 61 and not near 513. Measure the effective rank of A's hidden states first, then commit the predicted number.

**Failure modes to log for every run:**

| Failure | Sign |
|---|---|
| Near-miss code | Low error on the code, high per-slot accuracy, poor exact match |
| Collapse | A channel float with almost no variance, or many messages sharing one code |
| Seed variance | A gap of more than 5 points between seed pairs |
| Adapter does all the work | The receiver without B scores as well as with it |

**Cost.** Cache the frozen hidden states once (about 130 MB per model in float32). Time 20 training steps before planning the grid, and shrink the grid instead of the number of seeds.

**Gate:** anchors first beats the bridge at the same N in all 3 seed pairs, on held-out sentences.

## Stage 4: only if Stage 3 passes, in this order

1. **Does B understand, or just decode?** Ask a question that was never used in training and needs two slots together.
2. **A late joiner.** A third model that never saw the others learns the code from N sentences alone, then talks to both.
3. **Different sizes.** 14M to 160M, then a different family and tokenizer (SmolLM2-135M).
4. **More information.** Wider channels and longer facts: how do shared examples per transferred bit change?

## When to stop

- A gate fails and the reason is understood: write it up. A clear negative result is a good outcome.
- The same bug or failure survives three real attempts: log it and take the next independent item.
- Everything through Stage 3 is finished, or usage runs out: leave the README correct and everything pushed.

## Added 2026-12-28, before any test message was read (Experiment 17)

**Question:** can a speaker that has no model, no training and no idea of what the listener knows send a message at a price set by what the listener does not know yet?

**Method (HUH, Hash Until Heard).** The listener keeps every story it believes in and asks for a 6-bit hash of the text up to a position where its stories disagree. The speaker only answers. Code: `huh.py`. Settings were chosen on 8 development messages and are now frozen.

**The one variable:** what the listener has read before the talk. Nothing, the wrong article, the right article, a rough copy of the message (15% of the words replaced), an exact copy. The speaker and all settings are the same in every case.

**Data:** the first messages of the CNN/DailyMail test split that fit the size rule (summaries of 200 to 400 bytes). Not read before the predictions are pushed.

**Listeners:** SmolLM2-135M and GPT-2 on 24 messages, Qwen2.5-0.5B on the first 12 (it is 6 times slower). Three families, trained by three groups.

**All bits count:** the length (9 bits), the answers, the questions (a fixed table fitted on development messages), the final check. If the listener gives up, everything spent plus the message in brotli.

**Compared with:** brotli; an ideal code with the same language model on both sides but without the private knowledge, which is the best a speaker can do with that model if it does not know what the listener knows; the ideal code with that knowledge on both sides (lower bound).

**Ablation, the one variable is who sets the pace:** no questions, a 6-bit hash every 3, 5 or 8 bytes. SmolLM2, 24 messages, three cases (nothing, article, exact copy).

**Gate:** (1) no wrong message accepted, (2) for all three listeners the total price beats the ideal shared-model code without private knowledge on at least 90% of the messages for the rough and the exact copy, (3) one line of price against surprise fits all listeners and cases with R2 of 0.9 or more. If (2) fails, I will say that HUH is only a curiosity.

**Cuts if time runs out:** the ablation at 3 bytes, then the wrong article for Qwen. Never messages for one listener only.

## Added 2026-12-28, after Experiment 17a failed its gate and before any message of 17b was read

**What happened:** no wrong message, and one price line for all listeners on the messages that were heard. But 12% were not heard, and the rough copy missed the 90% bar. The gate failed. Qwen was stopped after 15 rows and the ablation was not run, because the gate was already decided.

**What was wrong,** found on development messages only:
1. An unlikely word was forgotten for good. When a word of 21 bits came, the listener dropped it, and later answers could not bring it back.
2. The question rule counted the same text, cut into tokens in two ways, as two rival versions. So it asked where nothing could be learned.
3. The rule ignored stories that had not reached a position yet. So it asked about places it could not use.

**The repair (17b):** the listener keeps the odds of every next word of every story and looks at all of them again after each answer. The question is chosen by one formula, the expected useful bits: `G(p) = sum over versions of q (b - log2(1 + q (2^b - 1)))`, where q is the share of belief in one version of the text up to p. It asks when G reaches 5 of 8 bits, and accepts less the longer it has read. The speaker is unchanged.

**Same question, same variable, same gate, new messages:** test messages 24 to 47, never read. SmolLM2 and GPT-2 on all 24, Qwen on the first 12. Fallback and all bits counted as before.

**Ablation:** no questions, an 8-bit hash every 4, 7 or 11 bytes, SmolLM2, 24 messages, three cases.

**Repair check:** version 2 with SmolLM2 on messages 0 to 23, paired with version 1.

**Cut, 2026-12-28, for time.** The ablation without questions runs on messages 24 to 35 and not on 24 to 47. A lost run costs over 10 minutes there. Decided after 3 of its runs (all heard, 7 bytes) and before any lost one was scored. All three paces and all three cases stay.

**Second cut, 2026-12-28, for time.** Four ablation runs that lost the text went on for 20 to 60 minutes and were stopped with no row written. From now on an ablation run gives up after 15 minutes and counts as not heard. With questions, the same messages needed at most 8 minutes, so the limit does not touch HUH. The point "nothing known, every 11 bytes" is dropped, unless every 7 bytes hears at least one message there. Decided with 26 ablation rows, all heard.

## Added 2026-12-29: audit of Hash Until Heard (Experiment 18)

**Question:** is Experiment 17 right, is it new, and why does it work? The eight parts and their predictions are in `results/predictions.md`. The outcome is in the README and in `CASE_STUDY.md`.

**What it changes:** the formula is not the cause, so no more work on the rule for asking. The limits are search and unlikely text.

**Next gate, if this line is continued.** One frozen version with a 20-bit final check that is never used to search, and an escape for unlikely text. (1) At least 39 of 40 surprising endings right, none wrong. (2) On ordinary news no more than 25 bits dearer than now in the median. (3) A comparison with the code of Samoilenko (2026) on the same texts, model and context. If (1) fails, HUH stays a demonstration.

## Outcome, 2026-12-29 (Experiment 19)

(1) Passed: 40 of 40, none wrong. (2) Failed: 33 bits dearer. (3) Not done. The tag costs what was planned, the escape fires too often. The project is wrapped up here at the owner's request. Whoever continues should start with a less eager escape on test messages from 124 on, and with (3).
