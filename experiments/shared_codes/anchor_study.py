"""Experiments 7 to 9: what does a shared code cost, and what sets the price?

Every condition trains two students with the anchors-first recipe of Experiment 6b
and swaps their receivers with no bridge. Each finished pair appends one row to
results/rows/anchor_study.jsonl, so an interrupted run picks up where it stopped.

uv run python -m experiments.shared_codes.anchor_study capacity     # Exp 7a: MLP sender, teacher of the same size
uv run python -m experiments.shared_codes.anchor_study refine       # Exp 7a: finer counts, 256 hidden, no anchors
uv run python -m experiments.shared_codes.anchor_study fixed_code   # Exp 7b: MLP sender, teacher is always linear
uv run python -m experiments.shared_codes.anchor_study seeds        # Exp 8a: linear sender, 3 seed pairs
uv run python -m experiments.shared_codes.anchor_study draws        # Exp 8b: linear sender, 3 anchor draws
uv run python -m experiments.shared_codes.anchor_study draws_mlp    # Exp 8b: the same at 128 hidden units
uv run python -m experiments.shared_codes.anchor_study structured   # Exp 9a: structured messages
uv run python -m experiments.shared_codes.anchor_study spanning     # Exp 9a: anchors chosen to span the messages
uv run python -m experiments.shared_codes.anchor_study receiver     # Exp 9b: anchor to a frozen receiver instead
uv run python -m experiments.shared_codes.anchor_study teachers     # Exp 10: does a second teacher agree?
uv run python -m experiments.shared_codes.anchor_study engine       # Exp 10: Exp 7a points again on the CPU
uv run python -m experiments.shared_codes.anchor_study length       # Exp 11: 8, 12, 16 and 20 bit messages
uv run python -m experiments.shared_codes.anchor_study chosen       # Exp 12c: anchors chosen with the kernel
uv run python -m experiments.shared_codes.anchor_study --show capacity
"""

import argparse
import functools
import json
import multiprocessing as mp
import time

import torch
import torch.nn.functional as F
from torch import nn

from experiments import paths
from experiments.shared_codes.receiver import Receiver, all_messages
from experiments.shared_codes.sender import MESSAGE_BITS, Sender

WIDTH = 8  # channel floats
SIGMA = 0.01
TEACHER_SEED = 3
SECOND_TEACHER = 8  # Exp 10, a seed no student uses
SEED_PAIRS = ((1, 2), (4, 5), (6, 7))
ANCHOR_WEIGHT = 10.0
SPANNING = -1  # anchor "draw" that means chosen on purpose, not at random
KERNEL = -2  # the same, but chosen with the kernel of an untrained sender (Exp 12c)
# Settings that every pair in one GPU batch has in common.
SHARED = ("hidden", "data", "mode", "teacher_hidden", "teacher_seed", "pre_steps")
ROWS = paths.ROWS / "anchor_study.jsonl"
CACHE = paths.CHECKPOINTS / "teachers"


class MLPSender(nn.Module):
    """x -> one hidden layer -> tanh -> m. Same channel as the linear sender."""

    def __init__(
        self, hidden: int, noise_std: float = SIGMA, bits: int = MESSAGE_BITS
    ) -> None:
        super().__init__()
        self.hidden = nn.Linear(bits, hidden)
        self.linear = nn.Linear(hidden, WIDTH)
        self.noise_std = noise_std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = torch.tanh(self.linear(F.gelu(self.hidden(2 * x - 1))))
        return m + self.noise_std * torch.randn_like(m) if self.training else m


def message_bits(data: str) -> int:
    """'bits12' means 12 free bits. Every other message type is 16 bits long."""
    return int(data[4:]) if data.startswith("bits") else MESSAGE_BITS


def build_sender(hidden: int, bits: int = MESSAGE_BITS) -> nn.Module:
    """hidden = 0 is the single linear layer used in Experiments 1 to 6."""
    if hidden:
        return MLPSender(hidden, bits=bits)
    return Sender(SIGMA, WIDTH, bits)


def param_count(hidden: int, bits: int = MESSAGE_BITS) -> int:
    return sum(p.numel() for p in build_sender(hidden, bits).parameters())


@functools.lru_cache
def dataset(name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """All valid messages and their probabilities.

    random  16 free bits, 65,536 messages.
    bitsN   N free bits, 2^N messages (Experiment 11).
    copy    12 free bits, then bits 0 to 3 repeated. 4,096 messages. The
            redundancy is linear: the messages span only 12 dimensions.
    parity  12 free bits, then the parity of each group of three. 4,096 messages.
            Same entropy as copy, but the messages still span all 16 dimensions.
    markov  each bit repeats the previous one with probability 0.9. Every message
            is possible, but the entropy is 8.03 bits.
    """
    x = all_messages(message_bits(name))
    p = torch.ones(len(x), dtype=torch.float64)
    if name in ("copy", "parity"):
        x = x[: 2**12].clone()
        free = x[:, :12]
        x[:, 12:] = (
            free[:, :4] if name == "copy" else free.view(-1, 4, 3).sum(dim=2) % 2
        )
        p = p[: 2**12]
    elif name == "markov":
        flips = (x[:, 1:] != x[:, :-1]).sum(dim=1).double()
        p = 0.1**flips * 0.9 ** (MESSAGE_BITS - 1 - flips)
    return x, p / p.sum()


def spanning_anchors(data: str, count: int) -> torch.Tensor:
    """Pick anchors that differ as much as possible, out of 4,096 typical ones.

    Greedy pivoted Gram-Schmidt: each pick is the message with the largest part
    not yet explained by the earlier picks.
    """
    x, _ = dataset(data)
    pool = pick_anchors(data, 4096, 123)
    rest = torch.cat([2 * x[pool] - 1, torch.ones(len(pool), 1)], dim=1).double()
    picks = []
    for _ in range(count):
        best = rest.norm(dim=1).argmax().item()
        axis = rest[best] / rest[best].norm()
        rest = rest - (rest @ axis)[:, None] * axis
        picks.append(pool[best])
    return torch.stack(picks)


@functools.lru_cache
def kernel_anchors(data: str, count: int, hidden: int) -> torch.Tensor:
    """Greedy pivoted Cholesky on the kernel, out of 4,096 typical messages.

    Each pick is the message whose output the earlier picks say least about.
    """
    from experiments.shared_codes.price import kernel_senders, tangent_kernel

    x, _ = dataset(data)
    pool = pick_anchors(data, 4096, 123)
    kernels = [
        tangent_kernel(s, x[pool], x[pool]) for s in kernel_senders(hidden, data)
    ]
    rest = sum(k / k.diagonal().mean() for k in kernels)
    picks = []
    for _ in range(count):
        best = rest.diagonal().argmax().item()
        column = rest[:, best] / rest[best, best].sqrt()
        rest = rest - column[:, None] * column
        picks.append(pool[best])
    return torch.stack(picks)


def pick_anchors(
    data: str, count: int, draw: int = 123, hidden: int = 0
) -> torch.Tensor:
    """Distinct anchor ids, nested in count. Draw 123 matches Experiment 6."""
    x, p = dataset(data)
    if draw == KERNEL:
        return kernel_anchors(data, count, hidden)
    if draw == SPANNING:
        return spanning_anchors(data, count)
    generator = torch.Generator().manual_seed(draw)
    if data == "markov":  # sample by probability, as the task does
        return torch.multinomial(p, 4096, generator=generator)[:count]
    return torch.randperm(len(x), generator=generator)[:count]


@torch.no_grad()
def exact(receiver, m: torch.Tensor, data: str) -> float:
    """Probability that a message drawn from the data is decoded exactly."""
    x, p = dataset(data)
    right = torch.cat(  # in chunks: 20 bits is a million messages
        [
            ((receiver(part) > 0).float() == bits).all(dim=1)
            for part, bits in zip(m.split(65536), x.split(65536))
        ]
    )
    return 1.0 if right.all() else (right.double() @ p).item()


def solved(own: float, data: str) -> bool:
    # A Markov tail message has probability 1e-15, so 100% of all 65,536 messages
    # cannot be asked for there.
    return own >= (0.9999 if data == "markov" else 1.0)


def train(
    hidden: int,
    seed: int,
    data: str = "random",
    anchors=None,
    ref_receiver=None,
    pre_steps: int = 3000,
    steps: int = 20_000,
):
    """Anchors first, then task plus anchors. Returns (sender, receiver, log).

    anchors is (x, m). With ref_receiver, m is ignored: the sender is instead
    asked to make that frozen receiver output x on the anchor messages.
    """
    torch.manual_seed(seed)
    x_all, p_all = dataset(data)
    bits = message_bits(data)
    sender = build_sender(hidden, bits)
    receiver = Receiver(in_dim=WIDTH, out_dim=bits)
    params = [*sender.parameters(), *receiver.parameters()]
    log = {"seed": seed}
    bce = nn.BCEWithLogitsLoss()

    def anchor_loss() -> torch.Tensor:
        x_a, m_a = anchors
        if ref_receiver is not None and len(x_a) > 1024:
            x_a = x_a[torch.randint(0, len(x_a), (1024,))]
        sender.eval()  # anchors are matched without channel noise
        code = sender(x_a)
        sender.train()
        if ref_receiver is not None:
            return bce(ref_receiver(code), x_a)
        return ANCHOR_WEIGHT * F.mse_loss(code, m_a)

    if anchors is not None:
        pre = torch.optim.Adam(sender.parameters(), lr=1e-2)
        for _ in range(pre_steps):
            loss = anchor_loss()
            pre.zero_grad()
            loss.backward()
            pre.step()
        sender.eval()
        with torch.no_grad():
            log["pre_code"] = sender(x_all)
        sender.train()

    if not steps:  # the anchors stage on its own
        return sender, receiver, log
    lr = 3e-3
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=steps
    )
    cdf = p_all.cumsum(0)
    for step in range(1, steps + 1):
        if data == "random" or data.startswith("bits"):
            # same random stream as Experiments 1 to 6
            x = torch.randint(0, 2, (1024, bits)).float()
        elif data == "markov":
            draw = torch.rand(1024, dtype=torch.float64)
            x = x_all[torch.searchsorted(cdf, draw).clamp_max(len(cdf) - 1)]
        else:
            x = x_all[torch.randint(0, len(x_all), (1024,))]
        loss = bce(receiver(sender(x)), x)
        if anchors is not None:
            loss = loss + anchor_loss()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % 1000 == 0:
            sender.eval()
            with torch.no_grad():
                own = exact(receiver, sender(x_all), data)
            sender.train()
            if solved(own, data):
                break
    log |= {"steps": step, "own": own}
    return (
        sender.eval().requires_grad_(False),
        receiver.eval().requires_grad_(False),
        log,
    )


def teacher(hidden: int, data: str, seed: int = TEACHER_SEED):
    """The pair that defines the shared code. Trained once, then cached."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"h{hidden}_{data}_s{seed}.pt"
    if not path.exists():
        sender, receiver, log = train(hidden, seed, data)
        torch.save(
            {
                "sender": sender.state_dict(),
                "receiver": receiver.state_dict(),
                "log": log,
            },
            path,
        )
    state = torch.load(path)
    bits = message_bits(data)
    sender = build_sender(hidden, bits)
    receiver = Receiver(in_dim=WIDTH, out_dim=bits)
    sender.load_state_dict(state["sender"])
    receiver.load_state_dict(state["receiver"])
    return (
        sender.eval().requires_grad_(False),
        receiver.eval().requires_grad_(False),
        state["log"],
    )


def job(
    exp,
    hidden=0,
    count=0,
    pair=SEED_PAIRS[0],
    teacher_hidden=None,
    data="random",
    draw=123,
    mode="code",
    pre_steps=3000,
    teacher_seed=TEACHER_SEED,
) -> dict:
    return {
        "exp": exp,
        "hidden": hidden,
        "count": count,
        "pair": list(pair),
        "teacher_hidden": hidden if teacher_hidden is None else teacher_hidden,
        "data": data,
        "draw": draw,
        "mode": mode,
        "pre_steps": pre_steps,
        "teacher_seed": teacher_seed,
    }


def run_job(spec: dict) -> dict:
    """Train both students of a pair on the CPU, then score them."""
    start = time.perf_counter()
    data, count = spec["data"], spec["count"]
    x_all, _ = dataset(data)
    teach_send, teach_recv, _ = teacher(
        spec["teacher_hidden"], data, spec["teacher_seed"]
    )
    ids = pick_anchors(data, count, spec["draw"], spec["hidden"])
    anchors = (x_all[ids], teach_send(x_all[ids])) if count else None
    ref = teach_recv if spec["mode"] == "receiver" else None
    students = [
        train(spec["hidden"], seed, data, anchors, ref, spec["pre_steps"])
        for seed in spec["pair"]
    ]
    row = score(spec, students)
    return row | {"engine": "cpu", "seconds": round(time.perf_counter() - start)}


def score(spec: dict, students: list[tuple]) -> dict:
    """Every way the two students and the teacher can be combined."""
    data = spec["data"]
    x_all, _ = dataset(data)
    teach_send, teach_recv, _ = teacher(
        spec["teacher_hidden"], data, spec["teacher_seed"]
    )
    m_t = teach_send(x_all)
    ids = pick_anchors(data, spec["count"], spec["draw"], spec["hidden"])

    def rmse(a: torch.Tensor, b: torch.Tensor) -> float:
        return F.mse_loss(a, b).sqrt().item()

    codes, logs = [], []
    for sender, receiver, log in students:
        m = sender(x_all)
        pre = log.pop("pre_code", None)
        log |= {
            "rmse_teacher": rmse(m, m_t),
            "to_teacher": exact(teach_recv, m, data),
            "from_teacher": exact(receiver, m_t, data),
        }
        if pre is not None:  # the state after the anchors, before the task
            log |= {
                "pre_rmse_anchor": rmse(pre[ids], m_t[ids]),
                "pre_rmse_teacher": rmse(pre, m_t),
                "pre_to_teacher": exact(teach_recv, pre, data),
                "rmse_anchor": rmse(m[ids], m_t[ids]),
            }
        codes.append(m)
        logs.append(log)
    return spec | {
        "a_to_b": exact(students[1][1], codes[0], data),
        "b_to_a": exact(students[0][1], codes[1], data),
        "students": logs,
    }


def run_batched(todo: list[dict]) -> None:
    """GPU engine: one batch per sender size, data set and mode."""
    from experiments.shared_codes.batched import train_batch

    groups: dict[str, list[dict]] = {}
    for spec in todo:
        groups.setdefault(json.dumps([spec[k] for k in SHARED]), []).append(spec)
    # Small stacks cost the same per model and keep memory low (8 GB machine).
    chunks = [g[i : i + 2] for g in groups.values() for i in range(0, len(g), 2)]
    for specs in chunks:
        start = time.perf_counter()
        flat = [s | {"seed": seed} for s in specs for seed in s["pair"]]
        trained = train_batch(flat)
        seconds = round(time.perf_counter() - start)
        for i, spec in enumerate(specs):
            row = score(spec, trained[2 * i : 2 * i + 2])
            save(row | {"engine": "gpu", "seconds": seconds})


def build_jobs(name: str) -> list[dict]:
    if name == "capacity":
        counts = (16, 32, 64, 128, 256, 512, 1024)
        return [
            job(name, hidden=h, count=n, pair=p)
            for p in SEED_PAIRS
            for h in (16, 32, 64, 128)
            for n in counts
        ]
    if name == "refine":  # points between the capacity counts, and one size up
        sizes = {h: (48, 96, 192) for h in (16, 32, 64, 128)}
        sizes[256] = (64, 96, 128, 192, 256, 1024)
        return [
            job(name, hidden=h, count=n, pair=p)
            for p in SEED_PAIRS
            for h, counts in sizes.items()
            for n in counts
        ] + [job(name, hidden=h) for h in (0, 32, 128)]  # no anchors at all
    if name == "fixed_code":
        return [
            job(name, hidden=h, count=n, pair=p, teacher_hidden=0)
            for p in SEED_PAIRS
            for h in (32, 64)
            for n in (16, 20, 32, 64, 128)
        ]
    if name == "seeds":
        return [
            job(name, count=n, pair=p) for p in SEED_PAIRS for n in (16, 20, 32, 64)
        ]
    if name == "draws":
        return [
            job(name, count=n, draw=d) for d in (124, 125) for n in (16, 20, 32, 64)
        ]
    if name == "draws_mlp":
        return [
            job(name, hidden=128, count=n, draw=d)
            for d in (124, 125)
            for n in (64, 96, 128, 192)
        ]
    if name == "structured":
        return [
            job(name, count=n, pair=p, data=d)
            for p in SEED_PAIRS
            for d in ("copy", "parity", "markov")
            for n in (0, 8, 12, 14, 16, 20, 32, 64)
        ]
    if name == "spanning":  # one anchor per dimension the messages span, plus bias
        return [
            job(name, count=n, pair=p, data=d, draw=SPANNING)
            for p in SEED_PAIRS
            for d, n in (("random", 17), ("copy", 13), ("parity", 17), ("markov", 17))
        ]
    if name == "receiver":
        return [
            job(name, count=n, pair=p, data=d, mode="receiver")
            for p in SEED_PAIRS
            for d in ("random", "copy", "parity")
            for n in (20, 64, 256, 1024, 4096)
        ]
    if name == "teachers":  # the plateau of Exp 7a against a second teacher
        return [
            job(name, hidden=h, count=n, pair=p, teacher_seed=SECOND_TEACHER)
            for p in SEED_PAIRS
            for h in (64, 256)
            for n in (64, 96, 128)
        ]
    if name == "engine":  # Exp 7a points again on the CPU, first teacher
        return [
            job(name, hidden=64, count=n, pair=p) for p in SEED_PAIRS for n in (96, 128)
        ]
    if name == "chosen":  # Exp 12c: kernel anchors against random ones
        return [
            job(name, hidden=h, count=n, pair=p, draw=d)
            for p in SEED_PAIRS
            for h in (64, 128)
            for d, counts in ((KERNEL, (40, 48, 64, 80, 96)), (123, (64, 80, 96)))
            for n in counts
        ]
    if name == "length":  # Exp 11: the price against message length
        # 8 to 16 and 24 to 40 were added later: the first grids began too high.
        grids = {
            "bits8": (8, 12, 16, 20, 24, 32, 40, 48, 64, 96),
            "bits12": (24, 32, 40, 48, 64, 80, 96, 128, 192),
            "random": (64, 96, 128, 160, 192),
            "bits20": (128, 160, 192, 224, 256, 384),
        }
        return [
            job(name, hidden=128, count=n, pair=p, data=d)
            for p in SEED_PAIRS
            for d, counts in grids.items()
            for n in counts
        ]
    raise ValueError(name)


KEYS = tuple(job("x"))


def key(row: dict) -> str:
    return json.dumps([row[k] for k in KEYS])


def load_rows() -> list[dict]:
    if not ROWS.exists():
        return []
    # Rows from Experiments 7 to 9 were written before teacher_seed was a setting.
    return [
        {"teacher_seed": TEACHER_SEED} | json.loads(line)
        for line in ROWS.read_text().splitlines()
    ]


def save(row: dict) -> None:
    with ROWS.open("a") as f:  # one short append per row, safe across processes
        f.write(json.dumps(row) + "\n")
    show([row])


def show(rows: list[dict]) -> None:
    for r in sorted(
        rows, key=lambda r: (r["exp"], r["data"], r["hidden"], r["count"], r["pair"])
    ):
        s = r["students"]
        params = param_count(r["hidden"], message_bits(r["data"]))
        print(
            f"{r['exp']:10s} {r['data']:6s} h{r['hidden']:<3d} n={r['count']:<5d}"
            f"n/P {r['count'] / params:5.2f} draw {r['draw']} pair {r['pair']}  "
            f"own {min(t['own'] for t in s):8.3%}  "
            f"swap {r['a_to_b']:8.3%} {r['b_to_a']:8.3%}  "
            f"pre>T {s[0].get('pre_to_teacher', 0):7.2%} {s[1].get('pre_to_teacher', 0):7.2%}  "
            f"rmseT {s[0]['rmse_teacher']:.4f} {s[1]['rmse_teacher']:.4f}  "
            f"steps {[t['steps'] for t in s]} {r['seconds']}s",
            flush=True,
        )


def init_worker() -> None:
    torch.set_num_threads(1)


def warm_teacher(args: tuple[int, str, int]) -> str:
    *_, log = teacher(*args)
    return f"teacher h{args[0]} {args[1]} s{args[2]}: own {log['own']:.3%}, step {log['steps']}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiments", nargs="+")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--gpu", action="store_true", help="batched engine")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if args.show:
        show([r for r in load_rows() if r["exp"] in args.experiments])
        return
    done = {key(r) for r in load_rows()}
    jobs = [j for name in args.experiments for j in build_jobs(name)]
    todo = [j for j in jobs if key(j) not in done]
    print(f"{len(todo)} of {len(jobs)} pairs to train", flush=True)
    if args.gpu:
        run_batched(todo)
        return
    with mp.get_context("spawn").Pool(args.workers, init_worker) as pool:
        teachers = sorted(
            {(j["teacher_hidden"], j["data"], j["teacher_seed"]) for j in todo}
        )
        for line in pool.imap_unordered(warm_teacher, teachers):
            print(line, flush=True)
        for row in pool.imap_unordered(run_job, todo):
            save(row)


if __name__ == "__main__":
    main()
