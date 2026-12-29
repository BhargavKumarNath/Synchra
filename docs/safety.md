# Safety: what is proved, what is only observed

**Short version.** The safe version accepts a wrong text with a chance of at most 4 in a million, for every text, every model and every context, **if the tag is an ideal hash**. That says nothing about texts that are not found, and nothing about an attacker.

## Two ways to fail

| Failure | What it means | Version 2 | Safe version |
|---|---|---|---|
| **Not found** | The listener gives up, and the text is sent again in brotli | Can happen: 8 of 40 surprising endings in Experiment 18 | Can happen: 5 of 10 texts of pure noise |
| **Wrong text accepted** | The listener believes a text that was not sent | Never seen, **no guarantee** | Never seen, bounded by a proof about an ideal hash |

## Proved

**The bound.** Model the tag as a random function that does not depend on the text, the model or the search. Nothing before the tag tells the listener anything about its value. A wrong text passes one tag with probability `2^-20`. There are at most 4 tags. So

```
P(wrong text accepted)  <=  4 / 2^20  =  3.8 in a million
```

**The assumption matters.** The code uses BLAKE2b with a fixed, public key for each try. That is not a proven random function. The bound covers accidents. It does not cover somebody who builds a text on purpose: 20 bits can be searched in seconds.

**G is a lower bound** of the expected information of an answer, under two idealisations. The proof is in the [case study](case-study.md#4-mathematical-foundation). The bound is a textbook result, and not ours.

## Observed

![What became of every text in the stress tests](figures/huh_outcomes.png)

| Test (Experiment 19) | Listener | Right | Not found | Wrong |
|---|---|---|---|---|
| Random code at the end | version 2 | 34 of 40 | 6 | 0 |
| | tag, no escape | 37 of 40 | 3 | 0 |
| | **safe** | **40 of 40** | 0 | 0 |
| Random code in the middle | safe | 20 of 20 | 0 | 0 |
| Ordinary news, 3 models | safe | 100 of 100 | 0 | 0 |
| 60 random characters | safe | 5 of 10 | 5 | 0 |
| Accepts on weak evidence | without the tag | 10 of 20 | 0 | **10** |
| | with the tag | 17 of 20 | 3 | **0** |

- **The careless listener is the clearest test of the tag.** It accepts on weak evidence on purpose. The tag turned 10 wrong texts into 0.
- **How much the numbers carry.** The 160 runs on news-based texts are 68 different texts. With no error in 68, the error rate is below 4% (95%). The bound of 4 in a million comes from the proof and not from these runs.
- **300 of 300 in Experiment 17** are 24 different texts. With no error in 24, the bound is 12% per text.
- **The escape is not proved to be needed** for surprising endings. With it 40 of 40, without it 37 of 40 (exact test, p = 0.25).

## What safety costs

![Price of the safe version](figures/huh_safe.png)

On ordinary news the safe version costs **33 bits more in the median, where 25 was allowed.** This part of the gate failed. About 22 bits are the tag. The rest is the escape, which fired in 38 of 100 runs that did not need it. In the worst run it cost 906 bits more.

## A fault that was found on the way

Version 2, when lost, asks its best question if that teaches at least 0 bits. Rounding can make the value `-1.8e-15`. Then it never asks again and waits until it gives up. This caused 3 of the 8 lost endings in Experiment 18. The safe version does not have the fault. Version 2 keeps it, because the stored results were made with it.

## Do not use it

- **Against an attacker.** Hashes and keys are public. Short hashes also tell an eavesdropper something about the text.
- **For noise,** such as keys or encrypted data. A plain copy is cheaper and always works.
- **Where a lost text has no way back.** Something must be able to send the text in full.
