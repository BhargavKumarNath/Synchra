# Claims and evidence

Every finding, how sure it is, and where to check it. Claims that turned out wrong stay in the list.

| Status | Meaning |
|---|---|
| **Proved** | A mathematical proof, with its assumptions named |
| **Established here** | Measured with several seeds, models or texts, usually against a prediction. True for the setup that was tested, and for no more |
| **Likely, observed** | Seen, but in a small test or without a control |
| **Refuted** | Tested, and wrong |
| **Unknown** | Not tested |

"In CI" says whether `tests/test_claims.py` computes the numbers again from the rows on every push. Scripts are in `experiments/` and [reproducibility.md](reproducibility.md) has the commands. All of this was done by one team, an AI agent and its owner. **Nobody outside has reproduced it.**

## Hash Until Heard

| # | Claim | Status | Exp. | Script | Rows | Figure | In CI |
|---|---|---|---|---|---|---|---|
| B1 | A listener with a language model recovers exact news summaries from hashes alone: 300 of 300 runs (24 texts, 3 models, 5 kinds of knowledge). The 95% bound for errors is 12% per text | Established here | [17](experiments/17-hash-until-heard.md) | `exp17_run` | [huh.jsonl](../results/rows/huh.jsonl) | [huh_cases](figures/huh_cases.png) | yes |
| B2 | The price is about 81 + 1.57 bits per bit of surprise, R2 0.953, for three model families | Established here, for English texts of 200 to 400 bytes | [17](experiments/17-hash-until-heard.md) | `huh_plots` | [huh.jsonl](../results/rows/huh.jsonl) | [huh_price](figures/huh_price.png) | yes |
| B3 | What the listener knows sets the price, and the speaker need not know it. Medians over all three models: 479 bits with nothing, 350 with the article, 274 with a rough copy, 67 with an exact copy | Established here | [17](experiments/17-hash-until-heard.md) | `huh_plots` | [huh.jsonl](../results/rows/huh.jsonl) | [huh_cases](figures/huh_cases.png) | yes, per model |
| B4 | The listener does not see the text in any other way: 60 of 60 runs repeat bit for bit behind a wall | Established here | [18](experiments/18-audit.md) | `exp18_audit` | [huh_audit.jsonl](../results/rows/huh_audit.jsonl) |  | yes |
| B5 | The line also holds on texts newer than the models: 48 of 48 right, 72 + 1.69 S | Likely. 12 texts, one model | [18](experiments/18-audit.md) | `exp18_report` | [huh_audit.jsonl](../results/rows/huh_audit.jsonl), [huh_papers.jsonl](../results/rows/huh_papers.jsonl) |  | count only |
| B6 | Asking where the listener's belief is split matters. A rule that ignores belief costs 2.1 times as much and loses 13 of 24 | Established here. One model, 8 texts | [18](experiments/18-audit.md) | `exp18_report` | [huh_audit.jsonl](../results/rows/huh_audit.jsonl) | [huh_audit_rules](figures/huh_audit_rules.png) | yes |
| B7 | The formula G is the reason why it works | **Refuted.** Two simpler rules cost 1.000 and 0.996 times as much | [18](experiments/18-audit.md) | `exp18_report` | [huh_audit.jsonl](../results/rows/huh_audit.jsonl) | [huh_audit_rules](figures/huh_audit_rules.png) | yes |
| B8 | G is a lower bound of what an answer teaches | **Proved,** under two idealisations. A textbook bound | [18](experiments/18-audit.md) | `exp18_audit maths` |  |  |  |
| B9 | HUH beats two sides that share one model, on 90% of rough copies | **Refuted.** 30 of 60, interval 35 to 65%. It does so on 60 of 60 exact copies and 3 of 60 with the article | [17](experiments/17-hash-until-heard.md) | `exp18_report` | [huh.jsonl](../results/rows/huh.jsonl) | [huh_audit_threshold](figures/huh_audit_threshold.png) | yes |
| B10 | It is a better compressor | **Refuted** in general. With nothing known it saves 4 to 12% against a trained table | [17](experiments/17-hash-until-heard.md) | `exp17_table`, `huh_plots` | [huh_table.jsonl](../results/rows/huh_table.jsonl) | [huh_cases](figures/huh_cases.png) |  |
| B11 | Asking beats sending hashes at a fixed pace | Likely. 12 texts, one model, and the fixed paces had a time limit | [17](experiments/17-hash-until-heard.md) | `exp17_run` | [huh.jsonl](../results/rows/huh.jsonl) | [huh_pace](figures/huh_pace.png) |  |
| B12 | An unlikely word must stay possible. The listener that forgot rare words lost 31 of 252 texts, the repaired one none of 300 | Established for the pair of versions. Which of three changes did it was not separated | [17](experiments/17-hash-until-heard.md) | `exp17_run` | [huh.jsonl](../results/rows/huh.jsonl) |  | yes |
| B13 | Longer answers save bits | **Refuted** in a small test: 12 bits cost 1.10 times as much as 8 (4 texts) | [18](experiments/18-audit.md) | `exp18_report` | [huh_audit.jsonl](../results/rows/huh_audit.jsonl) | [huh_audit_rules](figures/huh_audit_rules.png) |  |
| B14 | Version 2 is reliable on every text | **Refuted.** 8 of 40 surprising endings were not found in Experiment 18, and 6 of 40 in Experiment 19 | [18](experiments/18-audit.md) | `exp18_report`, `exp19_report` | [huh_audit.jsonl](../results/rows/huh_audit.jsonl), [huh_safe.jsonl](../results/rows/huh_safe.jsonl) | [huh_outcomes](figures/huh_outcomes.png) | yes |
| B15 | The safe version accepts a wrong text with a chance of at most 4 / 2^20 | **Proved for an ideal hash.** BLAKE2b with public keys is not proved to be one | [19](experiments/19-safe-version.md) | `safe.py` |  |  |  |
| B16 | The tag stops wrong texts: a careless listener accepts 10 of 20 without it and 0 of 20 with it | Established here | [19](experiments/19-safe-version.md) | `exp19_report` | [huh_safe.jsonl](../results/rows/huh_safe.jsonl) | [huh_outcomes](figures/huh_outcomes.png) | yes |
| B17 | The safe version finds surprising endings: 40 of 40, against 34 | Established here. That the escape is needed for it is **not** shown (p = 0.25) | [19](experiments/19-safe-version.md) | `exp19_report` | [huh_safe.jsonl](../results/rows/huh_safe.jsonl) | [huh_outcomes](figures/huh_outcomes.png) | yes |
| B18 | Safety costs at most 25 bits | **Refuted.** 33 bits in the median over 100 pairs, 906 in the worst case | [19](experiments/19-safe-version.md) | `exp19_report` | [huh_safe.jsonl](../results/rows/huh_safe.jsonl) | [huh_safe](figures/huh_safe.png) | yes |
| B19 | The safe version handles pure noise | **Refuted.** 5 of 10 not found, none wrong | [19](experiments/19-safe-version.md) | `exp19_report` | [huh_safe.jsonl](../results/rows/huh_safe.jsonl) | [huh_outcomes](figures/huh_outcomes.png) | yes |
| B20 | It works with large models, long texts, code or other languages | **Unknown.** Not tried |  |  |  |  |  |
| B21 | It helps AI agents in practice | **Unknown.** No task was tested, only exact text |  |  |  |  |  |
| B22 | It is cheaper or better than the closest system (Samoilenko 2026) | **Unknown.** Not compared |  |  |  |  |  |

**What is new.** To our knowledge, this is the first working system in which a language model with private context recovers exact text from a sender that has no model, by choosing which hashes to ask for, with every bit in both directions counted. The principle is known since 2010, a sender that only hashes with a language model as receiver since November 2026, and the formula is a textbook bound. A few evenings of search do not prove that nobody has the combination. See [related work](related-work.md).

## Shared codes

| # | Claim | Status | Exp. | Script | Rows | Figure | In CI |
|---|---|---|---|---|---|---|---|
| A1 | One linear layer into 4 floats carries all 16 bits | Established here | [1](experiments/01-06-channels-and-bridges.md) | `receiver` |  |  | tested on the stored model |
| A2 | Pairs trained apart cannot read each other | Established on every channel tested | [3](experiments/01-06-channels-and-bridges.md) | `bridges` | [results.json](../results/rows/results.json) | [alignment](figures/alignment.png) |  |
| A3 | A binary code needs 32 pairs for a linear bridge, 16 floats need 64. Below 16 floats a linear bridge fails and a deep one needs thousands | Observed. One seed pair per channel | [3](experiments/01-06-channels-and-bridges.md) | `bridges` | [results.json](../results/rows/results.json) | [alignment](figures/alignment.png), [width_sweep](figures/width_sweep.png) |  |
| A4 | About 20 anchors, learned before the task, give two linear senders the same code | Established here, across seeds and draws | [8](experiments/07-10-price-and-size.md) | `anchor_study` | [anchor_study.jsonl](../results/rows/anchor_study.jsonl) | [anchors](figures/anchors.png) |  |
| A5 | The price does not follow the size of the sender: 96 to 128 anchors from 408 to 6,408 weights | Established here, with two teachers | [7](experiments/07-10-price-and-size.md) | `anchor_study` | [anchor_study.jsonl](../results/rows/anchor_study.jsonl) | [capacity](figures/capacity.png) | yes |
| A6 | For a linear sender the price is the number of dimensions of the messages, plus one | Established here | [9](experiments/07-10-price-and-size.md) | `anchor_study` | [anchor_study.jsonl](../results/rows/anchor_study.jsonl) | [structured](figures/structured.png) |  |
| A7 | Sharing a code works better than sharing a receiver | Observed in this setup | [9](experiments/07-10-price-and-size.md) | `anchor_study` | [anchor_study.jsonl](../results/rows/anchor_study.jsonl) |  |  |
| A8 | The price grows faster than the message: 16 anchors for 8 bits, 160 for 20 | Observed. One teacher per length | [11](experiments/11-12-predicting-the-price.md) | `price_plots` | [anchor_study.jsonl](../results/rows/anchor_study.jsonl) | [length](figures/length.png) |  |
| A9 | An untrained sender and the messages predict the price on toy data, 13 of 14 new conditions | Established on toy data. Counting bits and pairs gets 12, one constant 11 | [12](experiments/11-12-predicting-the-price.md) | `price` | [price.jsonl](../results/rows/price.jsonl) | [price_rules](figures/price_rules.png) |  |
| A10 | The same rule holds for language models | **Refuted.** Wrong by 8 times | [13](experiments/13-two-language-models.md) | `lm_handoff` | [lm_handoff.jsonl](../results/rows/lm_handoff.jsonl) |  |  |
| A11 | Two frozen language models share a narrow code from 384 sentences, worst direction 99.16% | Established here, for one model size and one sentence form | [13](experiments/13-two-language-models.md) | `lm_handoff` | [lm_handoff.jsonl](../results/rows/lm_handoff.jsonl) |  | yes |
| A12 | The leftover sets the price. Without it, 96 sentences do what took more than 1,024 | Established here. The exact removal is an oracle | [14](experiments/14-16-leftover-meaning-families.md) | `leftover` | [leftover.jsonl](../results/rows/leftover.jsonl) | [leftover](figures/leftover.png) |  |
| A13 | A clean-up learned alone brings the price to 192 to 256 | Established here. It needs labels | [14](experiments/14-16-leftover-meaning-families.md) | `leftover` | [leftover.jsonl](../results/rows/leftover.jsonl) | [leftover](figures/leftover.png) |  |
| A14 | The frozen model uses a stranger's message, 90.6%, the same as from its own sender | Established for a task with one lookup. **The gate failed on one of four parts:** three receivers were below 90% | [15](experiments/14-16-leftover-meaning-families.md) | `lm_meaning` | [lm_meaning.jsonl](../results/rows/lm_meaning.jsonl) | [meaning](figures/meaning.png) | yes |
| A15 | A language model is needed for that task | **Refuted.** One trained attention head reaches 85 to 88% | [15](experiments/14-16-leftover-meaning-families.md) | `lm_meaning` | [lm_meaning.jsonl](../results/rows/lm_meaning.jsonl) | [meaning](figures/meaning.png) |  |
| A16 | With the clean-up, agreeing late is as good as agreeing before training | Likely, at 128 sentences and above. The exception is a model that learns badly alone | [15](experiments/14-16-leftover-meaning-families.md) | `lm_meaning` | [lm_meaning.jsonl](../results/rows/lm_meaning.jsonl) |  |  |
| A17 | Different families can share a code: Pythia with distilgpt2 99.0% after 384 sentences | Established here. Gate passed | [16](experiments/14-16-leftover-meaning-families.md) | `lm_family` | [lm_family.jsonl](../results/rows/lm_family.jsonl) | [family](figures/family.png) | yes |
| A18 | The same with SmolLM2, 98% in every direction | **Refuted.** Median 91.0%, worst 85.9% | [16](experiments/14-16-leftover-meaning-families.md) | `lm_family` | [lm_family.jsonl](../results/rows/lm_family.jsonl) | [family](figures/family.png) | yes |
| A19 | A sender with more leftover needs more sentences, across three families | Likely. The models also differ in size and training text | [16](experiments/14-16-leftover-meaning-families.md) | `lm_plots` | [leftover.jsonl](../results/rows/leftover.jsonl), [lm_family.jsonl](../results/rows/lm_family.jsonl) | [family](figures/family.png) |  |
| A20 | Copying a shared code first can make training easier: SmolLM2 goes from 54 to 64% to 95 to 97% | Observed. Not predicted | [16](experiments/14-16-leftover-meaning-families.md) | `lm_family` | [lm_family.jsonl](../results/rows/lm_family.jsonl) |  |  |

**What is new.** A price for a shared code that is predicted from an untrained sender and the messages (A9), and the leftover as its cause in language models (A12). A9 holds for random bits only. Shared codes before training, swaps between strangers, and predicted pair counts in general are known.
