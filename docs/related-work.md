# Related work

Four literature searches, in the order in which they were made. Each one narrowed the claim. The [case study](case-study.md#8-related-work-and-novelty) states how closely each source was read.

## In one table

| Part of the project | Known before? | Closest work |
|---|---|---|
| A sender that does not know what the receiver knows, at a price that follows the receiver's surprise | **Known,** proved in 2010 | [Braverman and Rao](http://www.cs.toronto.edu/~mbraverm/Papers/amortizedcommunication.pdf), [Kozachinskiy 2015](https://arxiv.org/abs/1506.00617) |
| A sender that only hashes, with a language model as receiver | **Known,** November 2026 | [Samoilenko](https://arxiv.org/abs/2611.09848) |
| Hashes of growing prefixes with a search over candidates | **Known,** 2011 | [Spinal codes](https://www.cs.princeton.edu/courses/archive/spring21/cos563/papers/spinal.pdf) |
| The formula G | **Known,** a textbook bound | [Yassaee 2019, eq. 95](https://arxiv.org/pdf/1902.07956) |
| A separate final hash with an error bound | **Known,** a standard tool | Samoilenko uses 32 bits |
| A language model with **private context** that chooses which hashes to ask for, with all bits counted | **Not found** | Samoilenko: fixed pace, no private context |
| A measured price line for three model families | **Not found** | |
| Fixing a shared code before training, and swapping strangers | **Known** | [Bagheri 2026](https://arxiv.org/abs/2611.31670) |
| The price of a shared code from an untrained sender alone | **Not found.** Holds on toy data only | [Sun et al. 2026](https://arxiv.org/abs/2611.20000) predict pairs from a pilot |
| The leftover as the cause of the price in language models | **Not found,** after two short searches | |

## Prior work: is the idea new?

Checked on 2026-12-26 in about an hour: arXiv and web searches, then the abstract of each paper below, plus the method sections of the two closest ([2611.31670](https://arxiv.org/abs/2611.31670) and [2611.20000](https://arxiv.org/abs/2611.20000)). **Both halves of our claim are already published separately. The combination was not found, which is a narrow gap and not proof that none exists.**

| Paper | What it already shows | What is left |
|---|---|---|
| *Neural Interoperability Protocols* (Bagheri, 2026, arXiv [2611.31670](https://arxiv.org/abs/2611.31670)) | Fix a public interface **before** training, train models separately against it, then swap partners that never met, with no adapter. Without the shared supervision the swap gain disappears | It does not ask how many shared examples are needed |
| *Towards Reusable Network Components* (Gygli et al., 2020, [2004.03898](https://arxiv.org/abs/2004.03898)) | Training components to be compatible, then recombining them with no fine-tuning. The oldest of this kind that was found | Same |
| *What Matters for Cross-Modal Alignment* (Sun et al., 2026, [2611.20000](https://arxiv.org/abs/2611.20000)) | **Predicts how many pairs** are needed to align two frozen encoders: `n = d (1 + 1/r)`, for `d` kept components and squared correlation `r` | The prediction needs a pilot of 200 pairs and both trained models. It concerns a map fitted afterwards, not a shared code |
| *Relative representations* (Moschella et al., 2022, [2209.15430](https://arxiv.org/abs/2209.15430)), *Bootstrapping anchors* (Cannistraci et al., 2023, [2303.00721](https://arxiv.org/abs/2303.00721)), *Learned anchors* (Svendsen et al., 2026, [2605.30596](https://arxiv.org/abs/2605.30596)), *Semantic channel equalization* (Hüttebräucker et al., 2024, [2411.19719](https://arxiv.org/abs/2411.19719)) | Shared anchors let models trained apart talk with no training, and chosen anchors beat random ones | The number of anchors is swept or set, not predicted |
| *Latent Space Communication via K-V Cache Alignment* (Dery et al., 2026, in `research_papers/`), *TransLatent* (Greenhalgh, 2026, [2612.09098](https://arxiv.org/abs/2612.09098)), *Universal Neuralese* (Bandyopadhyay, 2026, [2612.08683](https://arxiv.org/abs/2612.08683)), *StateBridge* ([2608.13317](https://arxiv.org/abs/2608.13317)) | Language models that join one shared space with one map each | The number of examples for joining is not predicted |
| *Communicating Activations* (Ramesh et al., 2025, [2501.14082](https://arxiv.org/abs/2501.14082)), *Cache-to-Cache* (Fu et al., 2025, [2510.03215](https://arxiv.org/abs/2510.03215)) | Passing internal states between language models | No shared code before training |
| *Spectrum dependent learning curves* (Bordelon et al., 2020, [2002.02561](https://arxiv.org/abs/2002.02561); Canatar et al., 2020, [2006.13198](https://arxiv.org/abs/2006.13198)) | How many examples a wide network needs, from its kernel | The tool we borrow. Not applied to a code shared by two models |
| *Deep batch active learning* (Holzmüller et al., 2022, [2203.09410](https://arxiv.org/abs/2203.09410)) | Choosing training examples with a network's tangent kernel | The tool behind our chosen anchors. Greedy selection is not ours |

### Second search, for Experiments 14 to 16

Checked on 2026-12-27, from search results and abstracts. **The tests of Experiments 15 and 16 are not new ideas.** They are needed here as controls. The one part not found elsewhere is the price of agreement as a function of the leftover (Experiment 14). Two short searches do not prove that nobody has it.

| Paper | What it already shows | What is left |
|---|---|---|
| *PreLat* ([2612.02983](https://arxiv.org/abs/2612.02983)) | Pairs of **different families** never trained together pass latent messages, with 0.72 to 0.88 of the gain that text gives, and the gain depends on the message's content | No count of shared examples as the measure |
| *Draft-KV* ([2609.34754](https://arxiv.org/abs/2609.34754)) | A receiver can improve **without using the message**. Tests this by swapping messages and by splitting the evidence between sender and receiver | Same idea as our 2 x 2. Ours is a small, exact version |
| *XKV* ([2608.20617](https://arxiv.org/abs/2608.20617)), *LatComm* ([2610.26840](https://arxiv.org/abs/2610.26840)) | Split evidence across different models, and a packet of fixed size read by another frozen language model | Same |
| *Share the Symbol, Not the Vector* ([2610.19696](https://arxiv.org/abs/2610.19696)) | Facts passed between models with no training | Text-like symbols, not a narrow code |
| *Contrastive PCA with paired observations* ([2511.12278](https://arxiv.org/abs/2511.12278)) | Paired data separate shared directions from nuisance directions | The tool behind any clean-up. Not linked to how many pairs two models need |
| *Towards a Learning Theory of Representation Alignment* (Insulla et al., 2025, [2502.14047](https://arxiv.org/abs/2502.14047)) | Bounds on the error of stitching two models, from their kernels | A bound, with no measured price and no role for a leftover part |

One warning from the first search: *LatentCommBench* (Tao et al., 2026, [2612.03355](https://arxiv.org/abs/2612.03355)) compared seven latent methods and none beat plain text on average, partly because receivers ignored the message. Our controls (shuffled `m`, receiver without B) test for exactly that.

### Third search, for Experiment 17

Checked on 2026-12-28, from papers, abstracts and search results. **The principle of Experiment 17 is not new.** It was proved in 2010. The closest working system appeared in November 2026.

| Work | What it already shows | What is left |
|---|---|---|
| *Information Equals Amortized Communication* ([Braverman and Rao](http://www.cs.toronto.edu/~mbraverm/Papers/amortizedcommunication.pdf), 2010) | **The principle:** a receiver with its own beliefs can get a message through hashes and replies, at about the price of its surprise plus a smaller term | A proof about ideal parties. No language model, no real text, no measured price |
| *How far does a hash-only sender go?* ([Samoilenko, 2026, 2611.09848](https://arxiv.org/abs/2611.09848)) | **The closest system:** a sender that only computes hashes, and Qwen2.5-0.5B as the receiver, with a check and a fallback. 192.8 bits per short utterance, 18.4 more than a small trained table | A fixed pace. The author writes that the receiver has a prior and no correlated observation, so no private context |
| *Compression without a common prior* ([Juba, Kalai, Khanna and Sudan, 2011](https://www.cis.upenn.edu/~sanjeev/papers/ICS11_Ambiguity.pdf)) | Compression when both sides expect different things | Assumes a known bound on how different they are |
| Slepian and Wolf (1973), with feedback from the decoder ([He, Lastras-Montaño and Yang](https://www.ideals.illinois.edu/items/138184/bitstreams/449084/data.pdf)), and video coding with a feedback channel ([Girod et al., 2005](https://shantanudrane.github.io/assets/docs/girod05procieee.pdf)) | A sender need not know what the receiver knows. The receiver can ask for more bits until it succeeds | Simple statistical sources, not text and language models. The receiver asks for more, not for a place |
| rsync and *document exchange* ([Haeupler, 2018, 1804.03604](https://arxiv.org/abs/1804.03604)) | Hashes bring a changed file up to date | Needs a similar file. Our article case has none |
| *PMATIC* ([2601.10678](https://arxiv.org/abs/2601.10678)), *Hu and Tang* ([2601.17684](https://arxiv.org/abs/2601.17684)) | Compression with a language model when both sides differ slightly | Both sides have a model |

### Fourth search, for Experiment 18

Checked on 2026-12-29. How closely each source was read is in the case study.

| Work | What it already shows | What is left |
|---|---|---|
| [Kozachinskiy (2015)](https://arxiv.org/abs/1506.00617) | The same task at `H + 2 sqrt(H)` bits plus a constant, in about `sqrt(H)` rounds | Needs a receiver that can search all candidates |
| Shulman (2003), [Blits (2012)](https://arxiv.org/abs/1201.5838) | The sender need not know how much the receiver knows | Theory, simple sources |
| [Spinal codes (2011)](https://www.cs.princeton.edu/courses/archive/spring21/cos563/papers/spinal.pdf) | Hashes of growing prefixes, and a receiver with a beam search | Noisy channels, no prior and no questions |
| [Yassaee (2019), eq. 95](https://arxiv.org/pdf/1902.07956) | The bound behind G, called "well-known" | Nothing. **G is not a new equation** |
| Lindley (1956), [BED-LLM (2025)](https://arxiv.org/abs/2508.21184) | Choosing questions by expected information, the second with a language model | Questions in words, not hashes |

**What we may claim for Experiment 17:** a working listener with a real language model and **private context that the speaker cannot see**, which chooses its questions by expected useful bits, and a measured price line that holds for three model families. This combination was not found in a few searches, which does not prove that nobody has it. What we may not claim: the principle, a hash-only sender, or a better compressor.

**What we may still claim for Experiments 7 to 16, if the data supports it:** a price for a shared code that is predicted from an **untrained sender and the messages**, before any student is trained and with no pilot pairs, and tested by swapping partners that never met. **After Experiment 13 this holds for random bits only.** On language models the prediction was wrong by 8 times. What we may not claim: shared codes before training, swaps between strangers, predicted pair counts in general, or kernel-chosen examples.

## How this relates to the papers

These are the papers in `research_papers/`. The comparisons are mine, not claims made by the authors.

*The PDFs were once in the folder `research_papers/`. These links replace them.*

| Paper | Link |
|---|---|
| Dery et al. (2026) | [arXiv 2601.06123](https://arxiv.org/abs/2601.06123) |
| Achara et al. (2026) | [arXiv 2602.06205](https://arxiv.org/abs/2602.06205) |
| Liu (2026) | [arXiv 2606.05711](https://arxiv.org/abs/2606.05711) |
| Ben Zion et al. (2024) | [arXiv 2411.10173](https://arxiv.org/abs/2411.10173) |
| Vanneste et al. (2023) | [arXiv 2308.04938](https://arxiv.org/abs/2308.04938) |

| Paper | Link to this project |
|---|---|
| *Latent Space Communication via K-V Cache Alignment* (Dery et al., 2026) | Gives each language model an adapter into one shared space, so a new model can join without retraining the others. The teacher's code plays that role here. It describes two losses that resemble 9a and 9b: matching the target's internal state, and the target model's own task loss. It mostly uses the second, so 9b's failure may be specific to this toy setup. |
| *Multi-way Representation Alignment* (Achara et al., 2026) | Aligns many models to one shared reference instead of pair by pair, which needs one map per model. Students here also learn one reference and never meet each other. |
| *Beyond Tokens* (Liu, 2026) | A survey that asks for tests on model pairs not seen in training. All swaps here are of that kind. |
| *Semantics and Spatiality of Emergent Communication* (Ben Zion et al., 2024) | Shows that a protocol which loses nothing counts as semantically consistent automatically. So 100% exact match here says nothing about meaning. |
| *Discretization Methods for Communication Learning* (Vanneste et al., 2023) | Compares ways to train discrete channels and finds ST-DRU the most reliable. It was not used here, but is worth trying on the codebook that failed to train in Experiment 3. |
