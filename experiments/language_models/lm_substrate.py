"""Stage 3 checks before any comparison: is a 4-slot fact there to be sent at all?

A fixed sentence with 4 slots of 16 values is 16 bits, so 65,536 messages. Bits 0 to
3 of the message number pick the name, bits 4 to 7 the colour, and so on.

uv run python -m experiments.language_models.lm_substrate cache 1 2 3    # hidden states of these Pythia-70m seeds
uv run python -m experiments.language_models.lm_substrate check 1 2 3    # probe, rank, and reading from plain text
"""

import argparse
import json

import torch
from transformers import AutoTokenizer, GPTNeoXForCausalLM

from experiments import paths

MODELS, CACHE = paths.MODELS, paths.ACTIVATIONS
ROWS = paths.ROWS / "lm_substrate.jsonl"
LAYER = 3  # of 6, the middle
SLOTS = {
    "name": "Sarah John Mary David Anna Peter Emma James "
    "Laura Mark Lucy Paul Kate Tom Alice Robert",
    "colour": "red blue green black white yellow brown pink "
    "purple orange gray silver gold violet olive tan",
    "object": "key book ball box cup bag hat coat "
    "phone knife ring bottle letter map lamp clock",
    "place": "kitchen garden car office bedroom hall school park "
    "library church hotel forest garage basement attic shop",
}
SLOTS = {k: v.split() for k, v in SLOTS.items()}
TEMPLATE = "{} left the {} {} in the {}."
QUESTIONS = {
    "name": " The name of the person is",
    "colour": " The color of the object is",
    "object": " The object that was left is the",
    "place": " The place where it was left is the",
}
HELD_OUT = 8192  # messages that no training step and no anchor ever uses


def slot_ids(messages: torch.Tensor) -> torch.Tensor:
    """Message numbers to slot values, shape (n, 4), values 0 to 15."""
    return (messages[:, None] >> torch.arange(0, 16, 4)) & 15


def split() -> tuple[torch.Tensor, torch.Tensor]:
    """(training messages, held-out messages), the same for every model."""
    order = torch.randperm(65536, generator=torch.Generator().manual_seed(7))
    return order[HELD_OUT:], order[:HELD_OUT]


def tokenizer():
    return AutoTokenizer.from_pretrained(MODELS / "seed1")


def value_tokens() -> torch.Tensor:
    """Token id of every slot value with a leading space, shape (4, 16)."""
    tok = tokenizer()
    ids = [[tok.encode(" " + w) for w in words] for words in SLOTS.values()]
    assert all(len(i) == 1 for row in ids for i in row)
    return torch.tensor(ids).squeeze(-1)


def sentence_tokens(messages: torch.Tensor) -> torch.Tensor:
    """The sentences as tokens. All have the same length."""
    tok, values = tokenizer(), value_tokens()
    first = tok.encode(TEMPLATE.format("Sarah", "red", "key", "kitchen"))
    # The name opens the sentence, so it has no leading space there.
    names = [tok.encode(w) for w in SLOTS["name"]]
    if any(len(n) != 1 for n in names):  # keep one token per slot
        first = tok.encode(" " + TEMPLATE.format("Sarah", "red", "key", "kitchen"))
        names = values[:1].T.tolist()
    ids = torch.tensor(first).repeat(len(messages), 1)
    slots = slot_ids(messages)
    ids[:, 0] = torch.tensor(names)[:, 0][slots[:, 0]]
    for s in (1, 2, 3):
        where = first.index(values[s, 0].item())
        ids[:, where] = values[s][slots[:, s]]
    return ids


def load_lm(seed: int) -> GPTNeoXForCausalLM:
    lm = GPTNeoXForCausalLM.from_pretrained(
        MODELS / f"seed{seed}", dtype=torch.float32, attn_implementation="sdpa"
    )
    return lm.eval().requires_grad_(False)


@torch.no_grad()
def cache(seed: int) -> None:
    """Hidden state after the middle layer at the last token of every sentence."""
    CACHE.mkdir(exist_ok=True)
    lm, ids = load_lm(seed), sentence_tokens(torch.arange(65536))
    lm.gpt_neox.layers = lm.gpt_neox.layers[:LAYER]
    lm.gpt_neox.final_layer_norm = torch.nn.Identity()
    parts = [lm.gpt_neox(part).last_hidden_state[:, -1] for part in ids.split(1024)]
    torch.save(torch.cat(parts), CACHE / f"seed{seed}.pt")
    print(f"seed {seed}: cached {len(ids)} states", flush=True)


def states(seed: int) -> torch.Tensor:
    """Cached states, centred and scaled to unit mean square on training messages."""
    h = torch.load(CACHE / f"seed{seed}.pt")
    train, _ = split()
    h = h - h[train].mean(dim=0)
    return h / h[train].square().mean().sqrt()


@torch.no_grad()
def read_text(seed: int, count: int = 2048) -> list[float]:
    """Forced choice from the sentence itself, per slot, on held-out messages."""
    lm, tok, values = load_lm(seed), tokenizer(), value_tokens()
    messages = split()[1][:count]
    ids, truth = sentence_tokens(messages), slot_ids(messages)
    scores = []
    for s, question in enumerate(QUESTIONS.values()):
        q = torch.tensor(tok.encode(question)).repeat(len(ids), 1)
        logits = torch.cat(
            [
                lm(p, logits_to_keep=1).logits[:, -1]
                for p in torch.cat([ids, q], 1).split(512)
            ]
        )
        guess = logits[:, values[s]].argmax(dim=1)
        scores.append((guess == truth[:, s]).float().mean().item())
    return scores


def check(seed: int) -> dict:
    h = states(seed).double()
    train, held = split()
    slots = slot_ids(torch.arange(65536))
    onehot = torch.nn.functional.one_hot(slots, 16).flatten(1).double()
    # Linear probe: ridge regression onto the 64 slot indicators.
    x = torch.cat([h, torch.ones(len(h), 1, dtype=torch.float64)], dim=1)
    fit = train[:20_000]
    gram = x[fit].T @ x[fit] + 1e-3 * torch.eye(x.shape[1], dtype=torch.float64)
    weights = torch.linalg.solve(gram, x[fit].T @ onehot[fit])
    guess = (x[held] @ weights).view(-1, 4, 16).argmax(dim=2)
    right = guess == slots[held]
    # How much of the state is a sum of one vector per slot value?
    design = torch.cat([onehot, torch.ones(len(h), 1, dtype=torch.float64)], dim=1)
    additive = torch.linalg.lstsq(design[fit], h[fit], driver="gelsd").solution
    left = h[held] - design[held] @ additive
    spectrum = torch.linalg.eigvalsh(torch.cov(h[train].T)).flip(0).clamp_min(0)
    share = spectrum.cumsum(0) / spectrum.sum()
    return {
        "seed": seed,
        "layer": LAYER,
        "probe_exact": right.all(dim=1).double().mean().item(),
        "probe_slots": right.double().mean(dim=0).tolist(),
        "additive_r2": 1 - (left.square().sum() / h[held].square().sum()).item(),
        "rank_participation": (spectrum.sum() ** 2 / spectrum.square().sum()).item(),
        "rank_share": {
            str(q): int((share < q).sum()) + 1 for q in (0.9, 0.95, 0.99, 0.999)
        },
        "text_slots": read_text(seed),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["cache", "check"])
    parser.add_argument("seeds", type=int, nargs="+")
    args = parser.parse_args()
    for seed in args.seeds:
        if args.what == "cache":
            cache(seed)
            continue
        row = check(seed)
        with ROWS.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row, indent=1), flush=True)


if __name__ == "__main__":
    main()
