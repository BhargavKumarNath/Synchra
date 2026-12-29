# Hash Until Heard

**A language model recovers an exact text from a sender that has no model, by asking for short hashes.** The price depends on what the listener does not know yet, and the sender never has to know what that is.

![One conversation](docs/figures/huh_conversation.png)

*A real conversation. The listener, SmolLM2-135M, has read a news article and wants its summary. The sender only answers with 8-bit hashes. After 23 questions the listener holds the exact text.*

| | Result | How sure |
|---|---|---|
| **It works** | 300 of 300 conversations gave the exact text: 24 texts, 3 language models, 5 kinds of prior knowledge | 95% bound for errors: 12% per text |
| **One price line** | 81 + 1.57 bits per bit of the listener's surprise, R2 0.953, for all three models | English texts of 200 to 400 bytes |
| **It can be made safe** | A wrong text passes with a chance of at most 4 in a million | Proved for an ideal hash. In tests 160 of 160 runs on news texts right, none wrong |
| **It has a cost** | Slow, up to 70 round trips, and it failed two of its own pass marks | [Limits](#limits) |

To our knowledge this is the first working system in which a language model with **private context** recovers exact text from a sender that has no model, by choosing which hashes to ask for, with every bit in both directions counted. The principle behind it is [not new](#what-is-new-and-what-is-not).

[Method](docs/method.md) · [Safety](docs/safety.md) · [Claims and evidence](docs/claims.md) · [The journey](docs/journey.md) · [Critical review](docs/case-study.md) · [All documentation](docs/README.md)

## The problem

Language models compress text very well when **both** sides run the same model on the same context. Often they cannot. The sender may be a sensor, a log writer or a small device. Or both sides have read different things, and neither knows what the other has read.

So: can the side with the model do all the work? And can the price fall when that side already knows a lot, although the sender has no idea that it does?

## How it works

```mermaid
sequenceDiagram
    participant S as Speaker: the text, no model
    participant L as Listener: language model and private context
    S->>L: length of the text
    loop until one story is left
        L->>S: hash up to byte p?
        S->>L: 8-bit hash of the text up to p
        Note over L: drop the stories that do not fit
    end
    L->>S: the tag?
    S->>L: 20-bit hash, never used to search
    Note over L: fits: accept. Else strike out and go on
```

1. The listener's model imagines many possible texts, given what it has read.
2. It finds the nearest position where **its own belief is split**, and asks for a hash of the text up to there.
3. A wrong story passes an 8-bit hash with a chance of 1 in 256. The stories that fail are dropped, and unlikely words get a second look.
4. If hashes stop paying, it asks for a few bytes as they are.
5. When one text holds nearly all belief, a separate 20-bit tag confirms it.

The speaker is two small classes that need only NumPy. It has no model, no training and no table of the language.

```python
from huh import SafeListener, SafeSpeaker, mind

speaker = SafeSpeaker(" The meeting is on Tuesday at noon.")
context = "The meeting is on Tuesday at noon in the old library.\n\nSummary:"
listener = SafeListener(mind("smol"), context)

result = listener.hear(speaker)
result["text"]  # b" The meeting is on Tuesday at noon."
```

The text goes only into the speaker. The listener gets the length and the answers. [How to run this](#run-it).

## Results

### What the listener knows sets the price

![Price by prior knowledge, for three models](docs/figures/huh_cases.png)

Median bits in both directions, for texts of about 244 bytes:

| The listener has read | SmolLM2-135M | GPT-2 | Qwen2.5-0.5B |
|---|---|---|---|
| Nothing | 498 | 474 | 469 |
| The wrong article | 496 | 491 | 525 |
| The article | 358 | 346 | 339 |
| A rough copy, 15% of the words changed | 290 | 296 | 237 |
| An exact copy | 72 | 59 | 68 |

Brotli needs about 1,100 bits in every row. A fairer rival is a sender with a large table trained on such summaries: about 526 bits. **With nothing known, HUH saves only 4 to 12% against that table.** The gain comes from what the listener knows.

### One line for three model families

![Price against surprise](docs/figures/huh_price.png)

Surprise is the number of bits that the listener's model needs for the text, given what it has read. The line is a measurement and not a law. Theory allows far less: a proof from 2015 gets by with `S + 2 sqrt(S)` bits plus a constant.

### When it pays

![Asking pays only when reading removes more than half of the surprise](docs/figures/huh_audit_threshold.png)

The hard rival is an ideal code between two sides that **share** one model. HUH beats it on 60 of 60 exact copies, on 30 of 60 rough copies, and on 3 of 60 texts when the listener has read the article. The pass mark was 90% of the rough copies. **This gate failed.** Private knowledge makes up for the missing model only when it is very close to the text.

### The safe version

![What became of every text in the stress tests](docs/figures/huh_outcomes.png)

The first working version came with no guarantee, and [the audit](docs/experiments/18-audit.md) found texts that it lost. The safe version adds a tag and an escape.

- **Texts that end in a random code:** 40 of 40 right, against 34 before.
- **A careless listener,** made to accept on weak evidence: 10 of 20 wrong texts without the tag, 0 with it.
- **The price:** 33 bits more on ordinary news in the median. We had allowed 25, so **this gate failed too.**
- **Pure noise:** 5 of 10 texts not found, none wrong. A plain copy is the better tool there.

The bound of 4 in a million is `4 / 2^20`: a 20-bit tag, at most 4 tries, and nothing before the tag that hints at its value. It assumes an ideal hash. It covers accidents and not attacks. [More on safety](docs/safety.md).

## What is new, and what is not

| Known before | Not found elsewhere |
|---|---|
| Hashes and replies can move a text at a price set by the receiver's beliefs ([Braverman and Rao, 2010](http://www.cs.toronto.edu/~mbraverm/Papers/amortizedcommunication.pdf); [Kozachinskiy, 2015](https://arxiv.org/abs/1506.00617)) | A working version in which the language model's **private context** is the side information |
| A sender that only hashes, with a language model as receiver ([Samoilenko, November 2026](https://arxiv.org/abs/2611.09848)) | Hash positions chosen by the listener's own belief, for this problem |
| The formula that scores a question ([a textbook bound](https://arxiv.org/pdf/1902.07956)) | A measured price line for three model families |

We searched for a few evenings, which does not prove that nobody has done it. We have **not** compared HUH with Samoilenko's system on the same texts. HUH is not a better compressor in general, and nobody has tested whether it helps AI agents in practice. [Related work](docs/related-work.md).

## How we got here

![Nineteen experiments, their gates, and the turn](docs/figures/research_map.png)

The project first asked the opposite question: what does it cost two models to **agree** on a code?

- **Experiments 1 to 12, toy channels.** Networks trained apart cannot read each other. A few shared examples before training fix that, and the number does not grow with the size of the sender.
- **Experiments 13 to 16, frozen language models.** Two models that never met share a narrow code after 384 sentences. Our rule for the price was wrong by 8 times. The cause is the *leftover*: the 2% of a model's state that is not a sum of its facts.
- **Experiment 17, the turn.** If agreement is that dear, is it needed at all? The first version lost 31 of 252 texts and failed. The second one is the result above.
- **Experiment 18, the audit.** The numbers held. Two explanations did not: simpler rules for asking work as well as our formula, and "none wrong" came without a guarantee.
- **Experiment 19, the safe version.** It closed both holes, for more bits than allowed.

From Experiment 10 on, every prediction was committed before its run, and the git history shows it. Many were wrong. [The full story, with the dead ends](docs/journey.md).

## Limits

- **Small evidence.** 24 texts for the main result and 68 more for the safe version. Short English news summaries, three small models.
- **Slow.** 69 seconds per text in the median and 21 minutes in the worst case, on one CPU core.
- **Chatty.** Up to 70 questions per text. The packet headers of a median run come to 1,736 bytes, more than the text itself. On a real network HUH costs more than it saves.
- **Exact text only.** Two texts with the same meaning have different hashes.
- **Second attempt.** The main result comes from a repaired listener, tested on new texts after the first one had failed.
- **Artificial knowledge.** The rough copies were made by replacing words at random. Real drafts differ in other ways.
- **Not secure.** Hashes and keys are public.
- **Not reproduced by anyone else.** An AI coding agent, directed by the owner of this repository, built the system, ran the experiments and wrote the audit. The audit is therefore not independent.

[All limits, and what to try next](docs/limits.md).

## Run it

You need [uv](https://docs.astral.sh/uv/). A GPU is not needed.

```bash
git clone https://github.com/BhargavKumarNath/AI-communication.git && cd AI-communication
uv sync
```

**1. Check the evidence.** Every number from the stored rows. No model, less than a minute.

```bash
uv run pytest -q tests/test_claims.py
uv run python -m experiments.hash_until_heard.exp18_report
uv run python -m experiments.hash_until_heard.exp19_report
```

**2. Hear a text.** Downloads SmolLM2-135M and the news texts, about 0.35 GB, then repeats four stored conversations.

```bash
uv run python scripts/fetch_assets.py method
uv run python -m scripts.replay --quick
```

**3. Run an experiment again.** Hours per experiment. [Commands, times and known gaps](docs/reproducibility.md).

## The repository

| Folder | What it holds |
|---|---|
| [`src/huh/`](src/huh) | The method, and nothing else |
| [`experiments/`](experiments) | The code of all 19 experiments: `shared_codes` (1 to 12), `language_models` (13 to 16), `hash_until_heard` (17 to 19) |
| [`results/`](results/README.md) | Raw rows, logs and small checkpoints |
| [`docs/`](docs/README.md) | Method, safety, claims, one page per experiment or group, and the original record |
| [`tests/`](tests) | Tests of the code, and of the numbers in this file |

## Citation and licence

To cite this work, use [CITATION.cff](CITATION.cff). Code is under the [MIT licence](LICENSE). Documents, figures and result rows are under [CC BY 4.0](LICENSE-docs), except for excerpts of other people's texts.
