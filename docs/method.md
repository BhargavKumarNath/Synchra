# The method

Hash Until Heard (HUH) moves an exact text from a **speaker** without a model to a **listener** with a language model and private context. The speaker never learns what the listener knows. This page describes the safe version, `src/huh/`. What is proved about it is in [safety.md](safety.md).

```mermaid
sequenceDiagram
    participant S as Speaker: the text, no model
    participant L as Listener: language model and private context
    S->>L: length of the text (9 bits)
    loop until one story holds nearly all belief
        L->>S: hash up to byte p? (about 3 bits)
        S->>L: 8-bit hash of bytes 1 to p
        Note over L: drop the stories that do not fit, read on
    end
    opt hashes stop paying
        L->>S: next 4 bytes as they are?
        S->>L: 4 bytes, then 8, 16, ...
    end
    L->>S: the tag?
    S->>L: 20-bit hash that was never used to search
    Note over L: fits: accept. Does not fit: strike the text out, go on. At most 4 tries
```

## The speaker

Two small classes in `src/huh/protocol.py`, and NumPy is the only dependency. It can do three things:

| Question | Reply | Price of the reply |
|---|---|---|
| "Hash up to byte p" | Hash of the first p bytes, mixed with p and the number of the question | 8 bits |
| "Spell it out" | The next n bytes | 8 bits per byte |
| "The tag" | BLAKE2b hash of the whole text, with a new key for each try | 20 bits |

It needs no model, no training, no table, and no idea of what the listener has read.

## The listener

1. **It imagines.** The language model, given the private context, grows a tree of possible texts, called stories. Each one has a belief: its probability under the model.
2. **It asks where it is split.** For a position p, take all versions of the text up to p, and let q be the share of belief in one version. An answer of b bits is expected to teach at least

   ```
   G(p) = sum over versions of   q * ( b - log2( 1 + q (2^b - 1) ) )
   ```

   If all stories agree up to p, G is 0. If none has got that far, G is 0 too. The listener asks at the nearest position where G reaches 5 bits, and accepts less while it reads on without finding one.
3. **It drops what does not fit.** A wrong story passes an 8-bit hash with a chance of 1 in 256. Every story that passes gains 8 bits of belief. After each answer the listener looks again at every next word of every story, so that an unlikely word can come back.
4. **It copies when it is lost.** If the last 6 questions cost more than 24 bits per byte learned, it asks for raw bytes: 4 first, then twice as many while hashes do not pay.
5. **It checks.** When one text has all but 1/64 of the belief, it asks for the tag.

**The exact rule for step 2 is not what makes the method work.** Two simpler rules cost the same in [Experiment 18](experiments/18-audit.md). A rule that ignores the listener's belief cost 2.1 times as much and lost 13 of 24 texts.

![Where the listener asks](figures/huh_positions.png)

*One text, five kinds of prior knowledge. Each point is a question. The more the listener knows, the fewer questions it asks and the further it jumps.*

## What both sides must share

The hash functions, the menu of steps, and its price table. Not a model, and not what the other side knows.

A question is one of 14 steps from the last position (3, 6, 10, 16, 26, 42 or 80 bytes, forward or back), or the end. Common steps cost fewer bits. The table was counted on development messages (`COUNTS` in `protocol.py`).

## What is counted

| Counted | Bits |
|---|---|
| Length of the text | 9 |
| Every answer | 8 each, 20 for a tag, 8 per copied byte |
| Every question | By the fixed table, about 3 each |
| If the text is not found | All of the above, plus 8, plus the text in brotli |

**Not counted:** packet headers and waiting. For a median run the headers come to 1,736 bytes, for a text of about 244. On a real network that is more than the method saves.

## Settings

All settings were chosen on development messages and frozen before the test.

| Setting | Version 2 (Experiment 17) | Safe version (Experiment 19) |
|---|---|---|
| Bits per answer | 8 | 8 |
| First hash of the whole text | 14 bits | 8 bits |
| Doubt at which it accepts | below 1/1024 | below 1/64, then the tag |
| Tag | none | 20 bits, at most 4 tries |
| Escape | none | after 6 questions at more than 24 bits per byte |
| When lost | asks if G is at least 0. Rounding could block this | asks if G is at least 0.05, else copies bytes |

In code these are `Manner` (`listener.py`) and `Care` (`safe.py`).

## One conversation

SmolLM2-135M has read the article and asks for its summary (message 28, stored in `results/rows/huh_trace.jsonl`):

![One conversation](figures/huh_conversation.png)

## Limits of the design

- Texts up to 511 bytes, because the length has 9 bits. Tested on 200 to 400 bytes.
- The listener is told the kind of text through its prompt ("News summary:").
- Speaker and listener count the same bytes. Two texts with the same meaning have different hashes.
- It is slow: in Experiment 17 a text took 69 seconds in the median and 21 minutes in the worst case, on one CPU core.
