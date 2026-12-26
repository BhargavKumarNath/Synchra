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
