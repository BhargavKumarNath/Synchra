"""Experiment 14: does the leftover in the state set the price of a shared code?

A state is a sum of one vector per slot value, plus a leftover (2 to 3% of the energy).
Two interventions, crossed: on the state the student reads, and on the state behind
the code it must copy. Only the anchors stage runs, as in "anchors only" and "late
refit" of Experiment 13. Nothing else changes.

  full     the state as it is            slots   the exact sum (needs the true facts)
  half, quarter   the leftover shrunk    probe   a linear map learned from own labels
  pca      the 60 largest directions     random  equal energy removed at random

uv run python -m experiments.language_models.leftover curves --seed 1    # all arms, 2,048 held-out messages, resumable
uv run python -m experiments.language_models.leftover confirm --seed 1   # all 8,192, at the counts that set the price
uv run python -m experiments.language_models.leftover report
"""

import argparse
import functools
import json
import statistics as st

import torch
import torch.nn.functional as F

from experiments import paths
from experiments.language_models import lm_handoff as hand
from experiments.language_models import lm_substrate as sub

ROWS = paths.ROWS / "leftover.jsonl"
COUNTS = (64, 80, 96, 112, 128, 160, 192, 256, 384, 512, 640, 768, 1024)
FIRST = (64, 96, 128, 192, 256, 512, 1024)  # the others only next to the price
OWN = 20_000  # each model's own labelled sentences, used by `probe` only
TO_TEACHER = (
    *(("full", "full"), ("slots", "full"), ("full", "slots"), ("slots", "slots")),
    *(("probe", "full"), ("probe", "probe"), ("half", "full"), ("quarter", "full")),
)
BLUNT = (("pca", "full"), ("random", "full"))  # controls, at three counts
BETWEEN = (("full", "full"), ("probe", "probe"))  # late refit between two students


def design() -> torch.Tensor:
    slots = F.one_hot(sub.slot_ids(torch.arange(65536)), 16).flatten(1)
    return torch.cat([slots, torch.ones(65536, 1)], dim=1).double()


def clean(h: torch.Tensor) -> torch.Tensor:
    """The learned clean-up: h -> guessed slots -> their vectors, one linear map of h.

    It is fitted on a model's own labelled sentences. Nothing is shared.
    """
    own, y = sub.split()[0][:OWN], design()
    x = torch.cat([h, torch.ones(65536, 1)], dim=1).double()
    gram = x[own].T @ x[own]
    gram += 1e-3 * OWN * torch.eye(len(gram), dtype=torch.float64)
    guess = x @ torch.linalg.solve(gram, x[own].T @ y[own])
    vectors = torch.linalg.pinv(y[own].T @ y[own]) @ (y[own].T @ h[own].double())
    return (guess @ vectors).float()


def state(seed: int, arm: str) -> torch.Tensor:
    """What the sender adapter reads, after the intervention, for every message."""
    h, own = hand.inputs(seed), sub.split()[0]
    if arm == "full":
        return h
    if arm == "pca":
        top = torch.linalg.eigh(torch.cov(h[own].T))[1][:, -60:]
        return h @ top @ top.T
    if arm == "probe":
        return clean(h)
    y = design()
    vectors = torch.linalg.pinv(y[own].T @ y[own]) @ (y[own].T @ h[own].double())
    exact = (y @ vectors).float()
    if arm == "random":  # as many random directions as hold the leftover's energy
        q = torch.linalg.qr(
            torch.randn(512, 512, generator=torch.Generator().manual_seed(seed))
        )[0]
        share = (h @ q)[own].square().sum(dim=0)
        out = share.cumsum(0) <= (h - exact)[own].square().sum()
        return h - h @ q[:, out] @ q[:, out].T
    return exact + {"slots": 0.0, "quarter": 0.25, "half": 0.5}[arm] * (h - exact)


@functools.lru_cache(maxsize=32)
def leftover(seed: int, arm: str) -> float:
    return share(state(seed, arm))


def share(h: torch.Tensor) -> float:
    """Share of this state's energy that is not a sum of one vector per slot value."""
    y, h = design(), h.double()
    own, held = sub.split()
    vectors = torch.linalg.pinv(y[own].T @ y[own]) @ (y[own].T @ h[own])
    left = (h - y @ vectors)[held].square().sum()
    return (left / h[held].square().sum()).item()


@functools.lru_cache(maxsize=32)
def needed(seed: int, arm: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The state on the 1,024 shared sentences and on the held-out ones.

    Only these rows are kept: whole tables once filled the memory.
    """
    h = state(seed, arm)
    return h[hand.anchor_ids(1024)], h[sub.split()[1]]


def rows() -> list[dict]:
    if not ROWS.exists():
        return []
    found = [json.loads(line) for line in ROWS.read_text().splitlines()]
    # Rows without a rate are from a first run whose last step was sometimes a jump.
    return [r for r in found if r.get("rate") == "decay" or not r["count"]]


def save(row: dict) -> None:
    with ROWS.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(row, flush=True)


@functools.lru_cache(maxsize=2)
def target(seed: int):
    return hand.load_pair("base", seed)


def one(a: int, b: int, arm: str, code: str, count: int, size: int) -> None:
    """Student a copies b's code from count sentences. b's receiver reads it."""
    sender_b, receiver = target(b)
    held = sub.split()[1][:size]
    with torch.no_grad():
        goal = sender_b(needed(b, code)[0][-count:])
    torch.manual_seed(a)
    student, (shared, unseen) = hand.Sender(), needed(a, arm)
    hand.fit_sender(student, shared[-count:], goal, hand.ALIGN_STEPS, decay=True)
    with torch.no_grad():
        m = student(unseen[:size])
    row = {"from": a, "to": b, "state": arm, "code": code, "count": count, "held": size}
    row["rate"] = "decay"
    row["leftover"] = leftover(a, arm)
    save(row | hand.score(receiver, m, held))


def jobs(seed: int, blunt: bool = False) -> list[tuple]:
    pair = next(p for p in hand.SEED_PAIRS if seed in p)
    other = pair[1 - pair.index(seed)]
    if blunt:
        return [(seed, hand.TEACHER, *arm) for arm in BLUNT]
    return [(seed, hand.TEACHER, *arm) for arm in TO_TEACHER] + [
        (seed, other, *arm) for arm in BETWEEN
    ]


def key(r: dict) -> tuple:
    return r["from"], r["to"], r["state"], r["code"], r["count"], r["held"]


def curves(seed: int) -> None:
    done = {key(r) for r in rows()}
    plan = [(*job, n) for n in FIRST for job in jobs(seed)]
    plan += [(*job, n) for n in (128, 512, 1024) for job in jobs(seed, blunt=True)]
    for job in plan:
        if (*job, 2048) not in done:
            one(*job, 2048)


def groups(size: int) -> dict:
    out: dict = {}
    for r in rows():
        if r["held"] == size and r["count"]:
            where = "teacher" if r["to"] == hand.TEACHER else "each other"
            by = out.setdefault((where, r["state"], r["code"]), {})
            by.setdefault(r["count"], {})[r["from"]] = r["exact"]
    return out


def price(by_count: dict, target: float = 0.99) -> int | None:
    """Smallest count where all 6 scores reach 99%, and do so at all larger ones."""
    needed = None
    for n in sorted(by_count, reverse=True):
        if len(by_count[n]) < 6 or min(by_count[n].values()) < target:
            break
        needed = n
    return needed


def confirm(seed: int) -> None:
    """All held-out messages at the price seen on 2,048, and one count below it."""
    done, found = {key(r) for r in rows()}, groups(2048)
    if seed in hand.students():
        for a, b, arm, code in jobs(seed):
            where = "teacher" if b == hand.TEACHER else "each other"
            first = price(found[where, arm, code])
            at = COUNTS.index(first) if first else len(COUNTS) - 1
            for count in COUNTS[max(at - 1, 0) : at + 1][::-1]:
                if (a, b, arm, code, count, 8192) not in done:
                    one(a, b, arm, code, count, 8192)
    held = sub.split()[1]
    for code in ("full", "slots", "probe"):  # can the owner still read its own code?
        if (seed, seed, code, code, 0, 8192) in done:
            continue
        sender, receiver = target(seed)
        with torch.no_grad():
            m = sender(needed(seed, code)[1])
        row = {"from": seed, "to": seed, "state": code, "code": code}
        row |= {"count": 0, "held": 8192, "leftover": leftover(seed, code)}
        save(row | hand.score(receiver, m, held))


def complete(name: tuple, small: dict, large: dict) -> dict:
    """Scores per count, on all 8,192 messages where every student has them.

    An early version of confirm left some counts with 2 of the 6 students. Those
    say nothing about all 6, so they neither pass nor fail and are left out.
    """
    full = {n: v for n, v in large.get(name, {}).items() if len(v) == 6}
    return {**small.get(name, {}), **full}


def strict_price(where: str, arm: str, code: str) -> int | None:
    return price(complete((where, arm, code), groups(2048), groups(8192)))


def report() -> None:
    small, large = groups(2048), groups(8192)
    for name in small:
        by_count = complete(name, small, large)
        print(f"\n{name} price {price(small[name])}, strict: {price(by_count)}")
        for n, v in sorted(by_count.items()):
            mark = "*" if len(large.get(name, {}).get(n, ())) == 6 else " "
            v = v.values()
            print(f"  {n:5d}{mark} {st.median(v):8.2%} ({min(v):.2%})  n={len(v)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["curves", "confirm", "report"])
    parser.add_argument("--seed", type=int, default=hand.TEACHER)
    args = parser.parse_args()
    if args.what == "report":
        report()
    else:
        {"curves": curves, "confirm": confirm}[args.what](args.seed)


if __name__ == "__main__":
    main()
