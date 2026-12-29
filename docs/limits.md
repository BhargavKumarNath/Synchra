# Limits and next steps

The limits of single experiments are on their own pages, under "Caveats". This page holds what limits the project as a whole.

## Limits

- **One seed pair per channel in Experiments 3 to 6.** Repeated draws vary which examples are paired, not how the pairs were trained.
- **No meaning is involved in Experiments 1 to 14.** They show how codes align. Experiment 15 is the only one where the message has to act together with other text, and it needs one lookup.
- **Messages are at most 20 bits,** and the largest toy sender has one hidden layer.
- **Anchors are shared before training.** For models that are already trained, only the bridges of Experiments 3 to 5 and the late refits of Experiments 13 to 16 apply. The late refit with the clean-up is the best of them.
- **A language model is never necessary here.** A receiver without one does as well in Experiment 13, and a small trained attention head nearly as well in Experiment 15.
- **Three small language models,** the largest with 135 million weights, one checkpoint for two of them, and one sentence form with 4 facts. In freer text the leftover would be much larger.
- **The clean-up needs labels.** Someone must say what the facts are (Experiment 14).
- **The price rule has one language model condition,** and it failed there. The toy conditions that support it were easy: one constant gets 11 of 14.

- **Experiment 17 is slow and chatty.** Up to 21 minutes of listening and 70 questions for one short text. Only short English texts were tested. The safe version of Experiment 19 has a guarantee against wrong texts, but costs about 33 bits more, and it still loses half of the texts that are pure noise.

## What to test next

The details, predictions and gates are in [`RESEARCH_PLAN.md`](record/research-plan.md). In order:

1. **Anchors first on cleaned states.** The two best methods have opposite strengths (Experiment 16). Together they may bring the price near 128 for every family.
2. **Clean-up without labels.** Experiment 14 shows that the leftover sets the price, and removes it with a model's own labelled sentences. Can the facts' directions be found with no labels, for example from how the state changes when one word is swapped?
3. **More than one step of reasoning.** Experiment 15 needs one lookup. Try a rule that needs two facts from the message at once, and questions never seen in training.
4. **Hash Until Heard, compared.** The safe version exists (Experiment 19). Open: an escape that fires only when it must, tested on new texts, and the same texts with the closest system. After that more search per question, and several positions at once.
5. **Hash Until Heard on facts and not on letters.** Two texts with the same meaning have different hashes. Can the speaker hash the facts, so that the listener may keep its own words?
6. **Larger models and longer, freer text.** Here the leftover is small because every sentence has the same form.
