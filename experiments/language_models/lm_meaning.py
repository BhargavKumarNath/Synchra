"""Experiment 15: does the receiver's language model use the message, or only repeat it?

The sender is a finished one from Experiment 13 and stays frozen. Only the receiver's
job is new. Its language model reads a private table in plain text, then the message:

    " blue apple\\n red soup\\n tan milk\\n pink rice\\n" + 4 soft prompt vectors
    -> frozen LM -> the word next to the value that was sent (here red -> soup)

The table is drawn anew for every example. The sender and the adapter never see it, so
message and table can only meet inside the frozen language model. The table does not
say which slot is asked: the adapter always sends all four.

What stands in for the language model (`--brain`):
  lm      the frozen Pythia-70m of that seed
  random  the same architecture with random weights, also frozen
  sum     no LM: a trained linear layer on the soft prompt and the table's embeddings
  mlp     no LM: a trained MLP on the same input
  pointer no LM: one trained attention head over the lines of the table

uv run python -m experiments.language_models.lm_meaning train --code base --seed 1 [--brain lm]
uv run python -m experiments.language_models.lm_meaning swap --code n384 --seed 1         # own, controls, stranger
uv run python -m experiments.language_models.lm_meaning late --seed 1                     # bridge and late refits
"""

import argparse
import json

import torch
import torch.nn.functional as F
from torch import nn

from experiments import paths
from experiments.language_models import leftover
from experiments.language_models import lm_handoff as hand
from experiments.language_models import lm_substrate as sub

LINES, STEPS = 4, 3000
WORDS = "apple bread milk fish rice soup cake egg corn meat tea wine salt sugar honey"
WORDS = [*WORDS.split(), "butter"]
ROWS = paths.ROWS / "lm_meaning.jsonl"


def draw(truth: torch.Tensor, g: torch.Generator | None = None):
    """A private table per example that contains the true value once.

    truth: slot values (n,). Returns keys (n, 4), words (n, 4) and the true line (n,).
    """
    n = len(truth)
    order = torch.rand(n, 16, generator=g).scatter(1, truth[:, None], 2.0)
    keys = order.topk(LINES).indices  # the true value and 3 others
    keys = keys.gather(1, torch.rand(n, LINES, generator=g).argsort(dim=1))
    words = torch.rand(n, 16, generator=g).argsort(dim=1)[:, :LINES]
    return keys, words, (keys == truth[:, None]).int().argmax(dim=1)


class Pointer(nn.Module):
    """One trained attention head over the lines, and no language model."""

    def __init__(self) -> None:
        super().__init__()
        self.ask, self.key = nn.Linear(hand.SOFT * 512, 64), nn.Linear(512, 64)
        self.answer = nn.Linear(512, 16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lines = x[:, : 3 * LINES * 512].view(-1, LINES, 3, 512)
        ask = self.ask(x[:, 3 * LINES * 512 :])
        match = (self.key(lines[:, :, 0]) @ ask[:, :, None]).softmax(dim=1)
        return self.answer((match * lines[:, :, 1]).sum(dim=1))


class Reasoner(nn.Module):
    def __init__(self, seed: int, brain: str = "lm") -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hand.WIDTH, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, hand.SOFT * 512),
        )
        size = (3 * LINES + hand.SOFT) * 512
        self.stand_in = {
            "sum": lambda: nn.Linear(size, 16),
            "mlp": lambda: nn.Sequential(
                nn.Linear(size, 256), nn.GELU(), nn.Linear(256, 16)
            ),
            "pointer": Pointer,
        }.get(brain, lambda: None)()
        lm, tok = sub.load_lm(seed), sub.tokenizer()
        self.table = lm.gpt_neox.embed_in.weight.clone()
        if brain == "random":
            with torch.random.fork_rng():
                torch.manual_seed(1000 + seed)
                lm = type(lm)(lm.config).eval().requires_grad_(False)
            self.table = lm.gpt_neox.embed_in.weight
        self.frozen, self.quick = [lm], True
        self.scale = self.table.std().item()
        self.keys = sub.value_tokens()
        ids = [tok.encode(" " + w) for w in WORDS]
        assert all(len(i) == 1 for i in ids)
        self.words = torch.tensor(ids)[:, 0]
        self.line_end = tok.encode("\n")[0]
        self.answers = lm.get_output_embeddings().weight[self.words]
        length = 3 * LINES + hand.SOFT
        causal = torch.ones(length, length, dtype=torch.bool).tril()
        mask = torch.zeros(1, 1, length, length).masked_fill(~causal, -1e9)
        self.fast = hand.FastForward(lm.gpt_neox, torch.arange(length)[None], mask)

    def forward(self, m, asked, keys, words, share: int = 1) -> torch.Tensor:
        """Logits over the 16 words, for one asked slot per example.

        share: this many rows in a run have the same table, so it is read only once.
        """
        lines = [self.keys[asked].gather(1, keys), self.words[words]]
        lines.append(torch.full_like(keys, self.line_end))
        text = self.table[torch.stack(lines, dim=2).flatten(1)]
        soft = self.net(m).view(-1, hand.SOFT, 512) * self.scale
        x = torch.cat([text, soft], dim=1)
        if self.stand_in is not None:
            return self.stand_in(x.flatten(1) / self.scale)
        if self.quick:
            with torch.no_grad():
                seen = self.fast(text[::share], keep=True)
                seen = [[t.repeat_interleave(share, 0) for t in kv] for kv in seen]
            return self.fast(soft, seen)[:, -1] @ self.answers.T
        out = self.frozen[0].gpt_neox(inputs_embeds=x, use_cache=False)
        return out.last_hidden_state[:, -1] @ self.answers.T


@torch.no_grad()
def score(
    reasoner: Reasoner, m: torch.Tensor, messages: torch.Tensor, causal: bool = False
) -> dict:
    """Four questions per message. m holds the code of all 65,536 messages.

    causal adds the 2 x 2 intervention. "Rule": the true line and the next one trade
    their words. "Message": the sent sentence is changed in the asked slot only, to
    the key of that next line. Each one alone must move the answer to the other word,
    and both together must bring it back.
    """
    slots, g = sub.slot_ids(messages), torch.Generator().manual_seed(11)
    rows, cells, shown = torch.arange(len(messages)), [], []
    reasoner.quick = False  # full precision for every reported number
    for s in range(4):
        asked = torch.full((len(messages),), s)
        keys, words, line = draw(slots[:, s], g)
        other = (line + 1) % LINES
        flipped = words.clone()
        flipped[rows, line] = words[rows, other]
        flipped[rows, other] = words[rows, line]
        changed = messages + ((keys[rows, other] - slots[:, s]) << (4 * s))
        cases = [(messages, words, line)]
        if causal:
            cases += [(messages, flipped, line), (changed, words, other)]
            cases += [(changed, flipped, other)]
        right = []
        for ids, table, goal in cases:
            parts = zip(
                *(t.split(512) for t in (m[ids], asked, keys, table)), strict=True
            )
            guess = torch.cat([reasoner(*part).argmax(dim=1) for part in parts])
            right.append(guess == table[rows, goal])
            if len(right) == 1:
                shown.append((guess[:, None] == words).any(dim=1))
        cells.append(torch.stack(right))
    reasoner.quick = True
    cells = torch.stack(cells, dim=2).double()  # (case, message, slot)
    out = {
        "exact": cells[0].prod(dim=1).mean().item(),  # all four questions
        "one": cells[0].mean().item(),  # one question
        "shown": torch.stack(shown).double().mean().item(),  # any word of the table
        "slots": cells[0].mean(dim=0).tolist(),
    }
    if causal:
        out["cells"] = cells.mean(dim=(1, 2)).tolist()  # as is, rule, message, both
        out["all_cells"] = cells.prod(dim=0).mean().item()
    return out


def path(code: str, brain: str, seed: int):
    return hand.CHECKPOINTS / f"meaning_{code}_{brain}_s{seed}.pt"


def train(code: str, seed: int, brain: str) -> None:
    torch.manual_seed(seed)
    sender, _ = hand.load_pair(code, seed, receiver=False)
    train_ids, held = sub.split()
    slots = sub.slot_ids(torch.arange(65536))
    reasoner = Reasoner(seed, brain)
    with torch.no_grad():
        m = sender(hand.inputs(seed))

    # Training sentences by slot and value: rows[slot][value].
    rows = [[train_ids[slots[train_ids, s] == v] for v in range(16)] for s in range(4)]
    tables = hand.BATCH // LINES

    def loss_of() -> torch.Tensor:
        """32 tables, each asked about by 4 sentences, one for every line."""
        asked = torch.randint(0, 4, (tables,))
        keys, words, _ = draw(torch.randint(0, 16, (tables,)))
        ids = [
            rows[s][k][torch.randint(0, len(rows[s][k]), (1,))]
            for s, line in zip(asked.tolist(), keys.tolist(), strict=True)
            for k in line
        ]
        noisy = m[torch.cat(ids)]
        noisy = noisy + hand.SIGMA * torch.randn_like(noisy)
        table = (t.repeat_interleave(LINES, 0) for t in (asked, keys, words))
        return F.cross_entropy(reasoner(noisy, *table, share=LINES), words.flatten())

    def report() -> dict:
        return score(reasoner, m, held[:512])

    tag = f"meaning_{code}_{brain}"
    hand.fit(tag, seed, STEPS, [reasoner], loss_of, report)
    torch.save(reasoner.state_dict(), path(code, brain, seed))
    (sub.CACHE / "restart" / f"{tag}_s{seed}.pt").unlink()


def load(code: str, brain: str, seed: int) -> Reasoner:
    reasoner = Reasoner(seed, brain)
    reasoner.load_state_dict(torch.load(path(code, brain, seed)))
    return reasoner.requires_grad_(False)


def save(row: dict) -> None:
    with ROWS.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(row, flush=True)


def finished() -> set[tuple]:
    if not ROWS.exists():
        return set()
    rows = [json.loads(line) for line in ROWS.read_text().splitlines()]
    return {(r["kind"], r["brain"], r["from"], r["to"], r["count"]) for r in rows}


TEST = 2048  # held-out messages, four questions each
COUNTS = (64, 128, 256, 384, 512, 1024)


def codes(code: str, seed: int, arm: str = "full") -> torch.Tensor:
    sender, _ = hand.load_pair(code, seed, receiver=False)
    with torch.no_grad():
        return sender(leftover.state(seed, arm))


def swap(code: str, seed: int, brain: str) -> None:
    """b's reasoner reads its own sender, controls, and a stranger's sender."""
    pair = next(p for p in hand.SEED_PAIRS if seed in p)
    held, done = sub.split()[1][:TEST], finished()
    count = 0 if code == "base" else int(code[1:])
    a, b = pair if seed == pair[1] else pair[::-1]
    if (f"swap {code}", brain, a, b, count) in done:
        return
    reasoner, own = load(code, brain, b), codes(code, b)
    other = own[torch.randperm(65536, generator=torch.Generator().manual_seed(5))]
    for kind, m in (
        ("own", own),
        ("shuffled", other),
        ("no message", own * 0),
        ("swap", codes(code, a)),
    ):
        if kind in ("shuffled", "no message") and code != "n384":
            continue
        causal = kind in ("own", "swap")
        row = {"kind": f"{kind} {code}", "brain": brain, "from": a, "to": b}
        save(row | {"count": count} | score(reasoner, m, held, causal))


def late(seed: int, count: int) -> None:
    """Agreement after training: a's code is repaired, b's reasoner is untouched."""
    pair = next(p for p in hand.SEED_PAIRS if seed in p)
    a, b = pair if seed == pair[1] else pair[::-1]
    held, ids, done = sub.split()[1][:TEST], hand.anchor_ids(count), finished()
    reasoner = load("base", "lm", b)
    for kind in ("bridge mlp", "late refit", "late refit cleaned"):
        if (kind, "lm", a, b, count) in done:
            continue
        if kind == "bridge mlp":
            m_a = codes("base", a)
            m = hand.fit_bridge("mlp", m_a[ids], codes("base", b)[ids])(m_a)
        else:
            arm = "probe" if kind.endswith("cleaned") else "full"
            torch.manual_seed(a)
            sender, h = hand.Sender(), leftover.state(a, arm)
            hand.fit_sender(
                sender, h[ids], codes("base", b, arm)[ids], 3000, decay=True
            )
            with torch.no_grad():
                m = sender(h)
        row = {"kind": kind, "brain": "lm", "from": a, "to": b, "count": count}
        save(row | score(reasoner, m, held))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["train", "swap", "late"])
    parser.add_argument("--code", default="base")
    parser.add_argument("--brain", default="lm")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=0)
    args = parser.parse_args()
    match args.what:
        case "train":
            train(args.code, args.seed, args.brain)
        case "swap":
            swap(args.code, args.seed, args.brain)
        case "late":
            for count in (args.count,) if args.count else COUNTS:
                late(args.seed, count)


if __name__ == "__main__":
    main()
