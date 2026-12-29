# Documentation

**Short on time?** Read the [main page](../README.md), then [claims](claims.md).

| You want to know | Read |
|---|---|
| How the method works, step by step | [method.md](method.md) |
| When it can be trusted, and what is proved | [safety.md](safety.md) |
| What was found, how sure it is, and where the evidence is | [claims.md](claims.md) |
| How the project got here, with the dead ends | [journey.md](journey.md) |
| One experiment in full | [experiments/](#the-experiments) |
| The critical review, with proofs | [case-study.md](case-study.md) |
| Who did what before | [related-work.md](related-work.md) |
| What limits the results, and what to try next | [limits.md](limits.md) |
| How to run it again | [reproducibility.md](reproducibility.md) |
| What was predicted before each run | [record/](record/README.md) |
| What each row file holds | [../results/README.md](../results/README.md) |

## The experiments

| Page | Question |
|---|---|
| [1 to 6](experiments/01-06-channels-and-bridges.md) | Can strangers read each other's code, and what does a bridge cost? |
| [7 to 10](experiments/07-10-price-and-size.md) | Does the price of a shared code grow with the sender? |
| [11 and 12](experiments/11-12-predicting-the-price.md) | Can that price be predicted? |
| [13](experiments/13-two-language-models.md) | Does it carry over to frozen language models? |
| [14 to 16](experiments/14-16-leftover-meaning-families.md) | Why is it dearer there, is the message used, and does it cross model families? |
| [17](experiments/17-hash-until-heard.md) | Can two sides talk with no agreement at all? |
| [18](experiments/18-audit.md) | Is Experiment 17 right, new, and explained? |
| [19](experiments/19-safe-version.md) | Can it be made safe? |

## Glossary

| Term | Meaning |
|---|---|
| **Speaker** | The side that holds the text and has no model (Experiments 17 to 19). In Experiments 1 to 16 the side that encodes is called the **sender** |
| **Listener** | The side with a language model and private context (17 to 19). In Experiments 1 to 16 the side that decodes is the **receiver** |
| **Surprise, S** | How many bits the listener's model needs for the text, given what it has read. The ideal price if both sides knew the same |
| **Story** | One text, or beginning of a text, that the listener still thinks possible |
| **G, expected useful bits** | A lower bound of what an answer at one position will teach the listener |
| **Tag** | A 20-bit hash of the whole text, asked for last and never used to search |
| **Escape** | The question "give me the next few bytes as they are" |
| **Version 1, 17a** | The first listener. It failed its gate. Git tag `huh-v1` |
| **Version 2, 17b, "old"** | The repaired listener of Experiment 17, `huh.listener.Listener`. Experiment 19 calls it "old" |
| **Safe version** | Version 2 with tag, escape and a repaired rounding fault, `huh.safe.SafeListener` |
| **Shared model** | The rival: both sides run the same model, without the private context. Counted as an ideal number that no real coder reaches |
| **Rough copy** | The text with 15% of its words replaced by others |
| **Anchor** | An example that both sides learn before they are trained apart |
| **Anchors first** | Learn the anchors, then the task |
| **Bridge** | A map from one finished code to another, fitted on paired examples |
| **Late refit** | A new sender for a finished model, trained on somebody else's finished code |
| **Leftover** | The part of a model's state that is not a sum of one vector per fact |
| **Clean-up** | A linear map that removes most of the leftover, learned from a model's own labelled sentences |
| **Price** | Track A: the smallest number of shared examples from which on every run reaches 99%. Track B: bits in both directions |
| **Gate** | A pass mark, written down before the run |
| **GPT-2** | In Experiment 16 this is **distilgpt2** (6 layers). In Experiments 17 to 19 it is the full GPT-2 (12 layers) |

## Licence

The documents, figures and result rows are under [CC BY 4.0](../LICENSE-docs), except for quoted texts of other people. The code is under the [MIT licence](../LICENSE).
