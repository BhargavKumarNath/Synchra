"""Experiment 12: can the price of a shared code be predicted before training?

The price here is the one after the anchors stage and before the task stage: the
smallest number of anchors at which every student's code can be read by the
teacher's receiver at 99%.

  measured   students are trained on the anchors only (no task stage)
  predicted  no student is trained. The teacher's code, before the tanh, is
             regressed from the anchors with the tangent kernel of a randomly
             initialised sender.

uv run python -m experiments.shared_codes.price measure    # trains anchors only, appends to results/rows/price.jsonl
uv run python -m experiments.shared_codes.price predict    # kernel prediction, appends to results/rows/price.jsonl
uv run python -m experiments.shared_codes.price unexplained   # the same from the kernel alone, with no code
uv run python -m experiments.shared_codes.price fresh      # Exp 12b: fixed rules on conditions they never saw
uv run python -m experiments.shared_codes.price report     # both, and the baselines, against each other
"""

import argparse
import functools
import json
import multiprocessing as mp
import time

import torch
import torch.nn.functional as F

from experiments import paths
from experiments.shared_codes import anchor_study as study

ROWS = paths.ROWS / "price.jsonl"
# About 1.2 between steps, so the grid cannot hide a factor of 1.5.
GRID = (12, 14, 17, 20, 24, 28, 34, 40, 48, 56, 68, 80, 96)
GRID += (112, 136, 160, 192, 224, 272, 320, 384, 448, 544, 640)
STUDENTS = sum(study.SEED_PAIRS, ())
KERNEL_SEEDS = (100, 101, 102)  # senders that no experiment trains
TEST = 20_000  # messages used to score a prediction
JITTER = 1e-6

# (hidden, data, teacher_hidden, teacher_seed). The first one sets the threshold.
CONDITIONS = [(64, "random", 64, 3)]
CONDITIONS += [(h, "random", h, 3) for h in (0, 16, 32, 128, 256)]  # Exp 7a
CONDITIONS += [(h, "random", 0, 3) for h in (32, 64)]  # Exp 7b
CONDITIONS += [(h, "random", h, 8) for h in (64, 256)]  # Exp 10
CONDITIONS += [(0, d, 0, 3) for d in ("copy", "parity", "markov")]  # Exp 9a
CONDITIONS += [(128, f"bits{n}", 128, 3) for n in (8, 12, 20)]  # Exp 11

# Exp 12b: conditions that no rule had seen when the rules were fixed.
FRESH = [(h, "random", h, 9) for h in (24, 48, 96, 512)]
FRESH += [(64, f"bits{n}", 64, 9) for n in (10, 14, 18)]
FRESH += [(64, d, 64, 9) for d in ("copy", "parity", "markov")]
FRESH += [(16, "bits12", 16, 9), (256, "copy", 256, 9)]
FRESH += [(128, "random", 0, 3), (128, "parity", 0, 3)]
CONDITIONS += FRESH


def tangent_kernel(sender, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Tangent kernel of the sender's output before the tanh, mean over floats."""
    ones = torch.ones(1, dtype=torch.float64)

    def with_bias(z: torch.Tensor) -> torch.Tensor:
        return torch.cat([z.double(), ones.expand(len(z), 1)], dim=1)

    x, y = 2 * x - 1, 2 * y - 1
    first = with_bias(x) @ with_bias(y).T
    if not hasattr(sender, "hidden"):  # linear sender: this is the whole kernel
        return first

    def slope(h: torch.Tensor) -> torch.Tensor:
        normal = torch.distributions.Normal(0.0, 1.0)
        return (normal.cdf(h) + h * normal.log_prob(h).exp()).double()

    with torch.no_grad():
        hx, hy = sender.hidden(x), sender.hidden(y)
        weight = (sender.linear.weight.double() ** 2).mean(dim=0)  # mean over floats
    last = with_bias(F.gelu(hx)) @ with_bias(F.gelu(hy)).T
    return last + (slope(hx) * weight @ slope(hy).T) * first


def before_tanh(sender, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        m = sender.eval()(x).double()
    return torch.atanh(m.clamp(-1 + 1e-7, 1 - 1e-7))


@functools.lru_cache
def kernel_senders(hidden: int, data: str) -> list:
    senders = []
    for seed in KERNEL_SEEDS:
        torch.manual_seed(seed)
        senders.append(study.build_sender(hidden, study.message_bits(data)).eval())
    return senders


def predict(condition: tuple) -> list[dict]:
    """Error and readability of the kernel's guess at the code, per anchor count."""
    hidden, data, teacher_hidden, teacher_seed = condition
    x, p = study.dataset(data)
    teach_send, teach_recv, _ = study.teacher(teacher_hidden, data, teacher_seed)
    if len(x) > TEST:
        generator = torch.Generator().manual_seed(0)
        if data == "markov":
            test = torch.multinomial(p, TEST, True, generator=generator)
        else:
            test = torch.randperm(len(x), generator=generator)[:TEST]
    else:
        test = torch.arange(len(x))
    rows = []
    for count in GRID:
        if count > len(x) // 2:
            break
        ids = study.pick_anchors(data, count)
        rmse, readable = [], []
        for sender in kernel_senders(hidden, data):
            k = tangent_kernel(sender, x[ids], x[ids])
            k += JITTER * k.diagonal().mean() * torch.eye(count, dtype=torch.float64)
            gap = before_tanh(teach_send, x[ids]) - before_tanh(sender, x[ids])
            change = tangent_kernel(sender, x[test], x[ids]) @ torch.linalg.solve(
                k, gap
            )
            guess = torch.tanh(before_tanh(sender, x[test]) + change).float()
            rmse.append(F.mse_loss(guess, teach_send(x[test])).sqrt().item())
            right = ((teach_recv(guess) > 0).float() == x[test]).all(dim=1)
            readable.append(right.double().mean().item())
        rows.append(
            {
                "kind": "predict",
                "condition": list(condition),
                "count": count,
                "rmse": rmse,
                "readable": readable,
            }
        )
    return rows


def unexplained(condition: tuple) -> list[dict]:
    """Share of the kernel's variance that the anchors leave open.

    Needs an untrained sender and the messages, but no code and no teacher.
    """
    hidden, data, *_ = condition
    x, p = study.dataset(data)
    generator = torch.Generator().manual_seed(0)
    test = x[torch.multinomial(p, 4000, True, generator=generator)]
    rows = []
    for count in GRID:
        if count > len(x) // 2:
            break
        ids, shares = study.pick_anchors(data, count), []
        for sender in kernel_senders(hidden, data):
            k = tangent_kernel(sender, x[ids], x[ids])
            k += JITTER * k.diagonal().mean() * torch.eye(count, dtype=torch.float64)
            cross = tangent_kernel(sender, test, x[ids])
            whole = tangent_kernel(sender, test, test)
            left = whole.diagonal() - (cross * torch.linalg.solve(k, cross.T).T).sum(1)
            shares.append(
                (left.mean() / (whole.diagonal().mean() - whole.mean())).item()
            )
        rows.append(
            {
                "kind": "unexplained",
                "condition": list(condition),
                "count": count,
                "readable": [],
                "share": shares,
            }
        )
    return rows


def measure(args: tuple) -> dict:
    """Train students on the anchors only and let the teacher's receiver read them."""
    condition, count = args
    hidden, data, teacher_hidden, teacher_seed = condition
    x, _ = study.dataset(data)
    teach_send, teach_recv, _ = study.teacher(teacher_hidden, data, teacher_seed)
    ids = study.pick_anchors(data, count)
    m_t = teach_send(x)
    row = {"kind": "measure", "condition": list(condition), "count": count}
    row |= {"seeds": list(STUDENTS), "readable": [], "rmse": []}
    start = time.perf_counter()
    for seed in STUDENTS:
        code = study.train(hidden, seed, data, (x[ids], m_t[ids]), steps=0)[2][
            "pre_code"
        ]
        row["readable"].append(study.exact(teach_recv, code, data))
        row["rmse"].append(F.mse_loss(code, m_t).sqrt().item())
    return row | {"seconds": round(time.perf_counter() - start, 1)}


def load(kind: str) -> list[dict]:
    if not ROWS.exists():
        return []
    rows = [json.loads(line) for line in ROWS.read_text().splitlines()]
    return [r for r in rows if r["kind"] == kind]


def save(row: dict) -> None:
    with ROWS.open("a") as f:
        f.write(json.dumps(row) + "\n")
    values = " ".join(f"{v:.4f}" for v in row["readable"])
    print(row["kind"], row["condition"], row["count"], values, flush=True)


def first_from(counts: list[int], good: list[bool]) -> float:
    """Smallest count that is good and stays good. Infinity if there is none."""
    price = float("inf")
    for count, ok in reversed(list(zip(counts, good))):
        if not ok:
            break
        price = count
    return price


def curves(kind: str) -> dict[tuple, dict[int, dict]]:
    out: dict[tuple, dict[int, dict]] = {}
    for r in load(kind):
        out.setdefault(tuple(r["condition"]), {})[r["count"]] = r
    return {c: dict(sorted(rows.items())) for c, rows in out.items()}


def report() -> None:
    """Score the rules written in docs/record/predictions.md before the measurement."""
    kernel, real = curves("predict"), curves("measure")
    measured = {
        c: first_from(list(r), [min(v["readable"]) >= 0.99 for v in r.values()])
        for c, r in real.items()
    }

    def mean(values: list[float]) -> float:
        return sum(values) / len(values)

    base = CONDITIONS[0]
    limit = mean(kernel[base][measured[base]]["rmse"])

    def bits(c: tuple) -> int:  # directions that exist in the message
        return study.message_bits(c[1])

    def weights(c: tuple) -> float:
        return study.param_count(c[0], bits(c)) / study.WIDTH

    def pairs(c: tuple) -> float:
        return 1 + bits(c) + bits(c) * (bits(c) - 1) / 2

    rules = {
        "kernel error": lambda c: first_from(
            list(kernel[c]), [mean(v["rmse"]) <= limit for v in kernel[c].values()]
        ),
        "kernel read": lambda c: first_from(
            list(kernel[c]), [mean(v["readable"]) >= 0.99 for v in kernel[c].values()]
        ),
        "constant": lambda c: measured[base],
        "P/8": weights,
        "P/8 scaled": lambda c: weights(c) * measured[base] / weights(base),
        "pairs": pairs,
        "pairs scaled": lambda c: pairs(c) * measured[base] / pairs(base),
    }
    print(f"threshold on the kernel's error: {limit:.4f}")
    print("condition".ljust(30), "measured", *(name.rjust(13) for name in rules))
    hits = {name: [] for name in rules}
    for c in CONDITIONS:
        if c not in measured or c in FRESH:
            continue
        cells = []
        for name, rule in rules.items():
            guess = rule(c)
            ratio = max(guess / measured[c], measured[c] / guess)
            ok = ratio <= 1.5
            cells.append(f"{guess:6.0f} {'ok' if ok else f'x{ratio:.1f}'}".rjust(13))
            if c != base:
                hits[name].append((c[0] > 0, ok))
        print(str(c).ljust(30), f"{measured[c]:8.0f}", *cells)
    for name, scored in hits.items():
        mlp = [ok for is_mlp, ok in scored if is_mlp]
        print(
            f"{name:13s} {sum(ok for _, ok in scored)} of {len(scored)} held out, "
            f"{sum(mlp)} of {len(mlp)} MLP"
        )


def pair_rank(condition: tuple) -> int:
    """Independent functions among 1, single bits and bit pairs on the messages."""
    x, p = study.dataset(condition[1])
    generator = torch.Generator().manual_seed(0)
    x = 2 * x[torch.multinomial(p, 4000, True, generator=generator)] - 1
    i, j = torch.triu_indices(x.shape[1], x.shape[1], 1)
    terms = [torch.ones(len(x), 1), x]
    if condition[0]:  # a linear sender cannot see bit pairs
        terms.append(x[:, i] * x[:, j])
    return torch.linalg.matrix_rank(torch.cat(terms, dim=1)).item()


def report_fresh() -> list[tuple[float, dict[str, float]]]:
    """Exp 12b. All constants were fixed on the first 16 conditions."""
    kernel, open_, real = curves("predict"), curves("unexplained"), curves("measure")

    def reaches(rows: dict[int, dict], field: str, limit: float) -> float:
        for count, row in rows.items():
            if sum(row[field]) / len(row[field]) <= limit:
                return count
        return float("inf")

    rules = {
        "kernel error": lambda c: reaches(kernel[c], "rmse", 0.065),
        "kernel open": lambda c: reaches(open_[c], "share", 0.01),
        "pair rank": lambda c: 1.3 * pair_rank(c),
        "constant": lambda c: 155,
        "P/8": lambda c: study.param_count(c[0], study.message_bits(c[1])) / 8,
    }
    hits, table = dict.fromkeys(rules, 0), []
    print("condition".ljust(30), "measured", *(name.rjust(13) for name in rules))
    for c in FRESH:
        rows = real.get(c, {})
        price = first_from(
            list(rows), [min(v["readable"]) >= 0.99 for v in rows.values()]
        )
        cells = []
        for name, rule in rules.items():
            guess = rule(c)
            ratio = max(guess / price, price / guess)
            hits[name] += ratio <= 1.5
            cells.append(
                f"{guess:6.0f} {'ok' if ratio <= 1.5 else f'x{ratio:.1f}'}".rjust(13)
            )
        print(str(c).ljust(30), f"{price:8.0f}", *cells)
        table.append((price, {name: rule(c) for name, rule in rules.items()}))
    print(hits, "of", len(FRESH))
    return table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "what", choices=["measure", "predict", "unexplained", "report", "fresh"]
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.what == "report":
        report()
        return
    if args.what == "fresh":
        report_fresh()
        return
    done = {(tuple(r["condition"]), r["count"]) for r in load(args.what)}
    with mp.get_context("spawn").Pool(args.workers, study.init_worker) as pool:
        if args.what != "measure":
            run = predict if args.what == "predict" else unexplained
            todo = [c for c in CONDITIONS if not any(c == d for d, _ in done)]
            for rows in pool.imap_unordered(run, todo):
                for row in rows:
                    save(row)
            return
        todo = [
            (c, n)
            for c in CONDITIONS
            for n in GRID
            if (c, n) not in done and n <= len(study.dataset(c[1])[0]) // 2
        ]
        for row in pool.imap_unordered(measure, todo):
            save(row)


if __name__ == "__main__":
    main()
