"""All numbers of the audit (Experiment 18), from the raw rows. Runs no model.

uv run huh_audit_report.py
"""

import heapq
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import huh

RNG = np.random.default_rng(0)


def read(name: str) -> list[dict]:
    path = Path("results") / f"{name}.jsonl"
    return (
        [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    )


def total(r: dict) -> float:
    return r["answer_bits"] + r["question_bits"]


def column(rows: list[dict], key: str) -> np.ndarray:
    return np.array([r[key] for r in rows])


def fit(x, y) -> tuple[float, float, float]:
    slope, start = np.polyfit(x, y, 1)
    return start, slope, np.corrcoef(x, y)[0, 1] ** 2


def clustered(groups: np.ndarray, statistic, times: int = 4000) -> np.ndarray:
    """95% interval when whole messages are drawn, not single runs."""
    places = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    draws = RNG.integers(0, len(places), (times, len(places)))
    got = [statistic(np.concatenate([places[k] for k in d])) for d in draws]
    return np.percentile(got, [2.5, 97.5], axis=0)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, extra = k / n, z * z / n
    middle, half = p + extra / 2, z * np.sqrt(p * (1 - p) / n + extra / (4 * n))
    return (middle - half) / (1 + extra), (middle + half) / (1 + extra)


def upper(n: int) -> float:
    """95% upper bound of a failure rate after 0 failures in n independent tries."""
    return 1 - 0.05 ** (1 / n)


def whole_code(counts: dict) -> dict:
    """Lengths of a Huffman code: what a question costs if it must be sent on its own."""
    heap = [(v, i, [k]) for i, (k, v) in enumerate(counts.items())]
    heapq.heapify(heap)
    lengths, n = dict.fromkeys(counts, 0), len(heap)
    while len(heap) > 1:
        a, b = heapq.heappop(heap), heapq.heappop(heap)
        for k in a[2] + b[2]:
            lengths[k] += 1
        n += 1
        heapq.heappush(heap, (a[0] + b[0], n, a[2] + b[2]))
    return lengths


def main_rows() -> list[dict]:
    rows = [r for r in read("huh") if r.get("version") == 2 and not r["stream"]]
    return [r for r in rows if r["i"] >= 24]


def seventeen(rows: list[dict]) -> None:
    print("\n## Experiment 17b again:", len(rows), "runs")
    x, y, m, case = (
        column(rows, "surprise"),
        np.array([*map(total, rows)]),
        *(column(rows, k) for k in ("i", "case")),
    )
    name = column(rows, "mind")
    print("wrong", sum(r["heard"] and not r["right"] for r in rows), end=", ")
    print("not heard", sum(not r["heard"] for r in rows), end=", ")
    print("texts", len(set(m)), "pairs", len(set(zip(name, m, strict=True))))
    print(
        "0 failures: upper bound per run, pair, text",
        *(f"{upper(n):.3f}" for n in (300, 60, 24)),
    )
    print("line", np.round(fit(x, y), 3))
    print("  interval", clustered(m, lambda k: fit(x[k], y[k])).round(3).tolist())
    for c in huh.CASES:
        print("  only", c, np.round(fit(x[case == c], y[case == c]), 2))
    levels = np.stack([case == c for c in huh.CASES], 1).astype(float)
    both = np.linalg.lstsq(np.c_[levels, x], y, rcond=None)[0]
    print("  one slope, a start for each case", both.round(2))
    errors = []
    for k in np.unique(name):
        out = name == k
        a, b, _ = fit(x[~out], y[~out])
        errors.append(
            (str(k), round(float(np.median(abs(a + b * x[out] - y[out]))), 1))
        )
    print("  median miss on a listener that the line has not seen", errors)
    off = y - np.polyval(np.polyfit(x, y, 1), x)
    print(
        "  miss: median", np.median(abs(off)).round(1), "worst", abs(off).max().round(1)
    )
    print(
        "  mean miss by case",
        {c: round(float(off[case == c].mean()), 1) for c in huh.CASES},
    )

    asked = np.array([len(r["questions"]) for r in rows])
    useful = column(rows, "useful")
    print("R2 with surprise: sum of G", round(fit(x, useful)[2], 3), end=" ")
    print("| number of questions", round(fit(x, asked)[2], 3))
    for c in huh.CASES:
        k = case == c
        a, b = fit(x[k], useful[k])[2], fit(x[k], asked[k])[2]
        print(f"  within {c}: G {a:.2f}, number of questions {b:.2f}")

    counts = dict(huh.COUNTS) | {"stop": 61}  # one stop for each development run
    code = whole_code(counts)
    real = [r["answer_bits"] + sum(code[q] for q in r["questions"]) for r in rows]
    real = np.array(real) + code["stop"]
    print(
        "whole-bit question code and a stop sign: median extra",
        np.median(real - y).round(1),
    )
    print("  line", np.round(fit(x, real), 3))
    blind = {(r["mind"], r["i"]): r["surprise"] for r in rows if r["case"] == "nothing"}
    ideal = np.array([blind[r["mind"], r["i"]] for r in rows])
    shots = {
        (r["mind"], r["i"]): r["bits"]
        for r in read("huh_prompts")
        if r["prompt"] == "three shots"
    }
    better = np.array(
        [min(ideal[k], shots.get((r["mind"], r["i"]), 1e9)) for k, r in enumerate(rows)]
    )
    if shots:
        saved = np.array([1 - shots[k] / blind[k] for k in blind])
        print(
            "three-shot prompt saves the shared model",
            np.percentile(saved, [0, 50, 100]).round(3),
        )
    for title, price, rival in (
        ("as logged", y, ideal),
        ("whole bits", real, ideal),
        ("best prompt", y, better),
        ("whole bits, best prompt", real, better),
    ):
        for c in ("exact copy", "rough copy", "article"):
            k = case == c
            wins = {
                n: int((price < rival)[k & (name == n)].sum())
                for n in ("smol", "gpt2", "qwen")
            }
            low, high = wilson(sum(wins.values()), int(k.sum()))
            print(
                f"  beats the shared model ({title}), {c}: {sum(wins.values())}/{k.sum()}",
                wins,
                f"{low:.2f} {high:.2f}",
            )
    k = np.flatnonzero(case == "rough copy")
    print("  interval by message", clustered(m[k], lambda j: (y < ideal)[k][j].mean()))
    same = k[m[k] < 36]
    print(
        "  on the 12 messages that all three heard",
        {
            n: int((y < ideal)[same][name[same] == n].sum())
            for n in ("smol", "gpt2", "qwen")
        },
    )
    print(
        "  S(rough)/S(nothing): 10, 50, 90%",
        np.percentile((x / ideal)[k], [10, 50, 90]).round(3),
    )
    noise = off[k]
    print("  what if: share of wins on rough copies by start and slope")
    for start in (81, 60, 40, 23):
        line = [
            np.mean(start + s * x[k] + noise < ideal[k])
            for s in (1.57, 1.4, 1.25, 1.1, 1.0)
        ]
        print("   ", start, np.round(line, 2))
    print(
        "  if questions were free",
        np.mean(column(rows, "answer_bits")[k] < ideal[k]).round(2),
    )
    print(
        "  the line meets the shared model at S(context)/S(nothing) =",
        round(
            (np.median(ideal[k]) - fit(x, y)[0]) / fit(x, y)[1] / np.median(ideal[k]), 2
        ),
    )
    bytes_ = np.array([len(r["questions"]) * 2 * 28 for r in rows])
    print("UDP and IP headers of all packets, median bytes", np.median(bytes_))
    print(
        "seconds: median, worst, sum in hours",
        np.median(column(rows, "seconds")),
        column(rows, "seconds").max(),
        (column(rows, "seconds").sum() / 3600).round(1),
    )


def eighteen() -> None:
    rows, jobs = read("huh_audit"), defaultdict(list)
    for r in rows:
        jobs[r["job"]].append(r)
    print("\n## Experiment 18:", {k: len(v) for k, v in jobs.items()})
    for job, some in jobs.items():
        wrong = sum(r["heard"] and not r["right"] for r in some)
        print(
            f"{job}: heard {sum(r['heard'] for r in some)}/{len(some)}, wrong {wrong}"
        )

    old = {(r["mind"], r["case"], r["i"]): r for r in main_rows()}
    again = jobs["replay"] + jobs["replay_qwen"]
    pairs = [(r, old[r["mind"], r["case"], r["i"]]) for r in again]
    if pairs:
        print(
            "\nreplay: same questions",
            sum(a["questions"] == b["questions"] for a, b in pairs),
            "same bits",
            sum(abs(total(a) - total(b)) < 1e-6 for a, b in pairs),
            "of",
            len(pairs),
        )
        logs = [(r, row) for r in again for row in r["log"]]
        calibration("replay", logs)
        x = np.array([b["surprise"] for _, b in pairs])
        learned = np.array([sum(row[4] for row in r["log"]) for r in again])
        hoped = np.array([sum(row[2] for row in r["log"]) for r in again])
        print(
            "  identity: sum of gains against S",
            np.round(fit(x, learned), 3),
            "median miss",
            np.median(abs(learned - x)).round(1),
            "| sum of G against S",
            np.round(fit(x, hoped), 3),
        )
        n = np.array([len(r["log"]) for r in again])
        spent = np.array([*map(total, again)])
        print(
            "  per answer: gain",
            (learned.sum() / n.sum()).round(2),
            "bits paid",
            (spent.sum() / n.sum()).round(2),
            "| chance fits per answer",
            np.mean([row[8] for _, row in logs]).round(1),
        )
        for c in huh.CASES:
            calibration(f"  {c}", [x for x in logs if x[0]["case"] == c])

    if jobs["decoys"]:
        bits = [total(r) for r in jobs["decoys"]]
        print(
            "\ndecoys: median, worst bits",
            np.median(bits).round(),
            max(bits).__round__(),
        )

    if jobs["papers"]:
        S = {
            (r["i"], r["prompt"]): r["bits"]
            for r in read("huh_prompts")
            if r["split"] == "arxiv"
        }
        some = [r for r in jobs["papers"] if (r["i"], r["case"]) in S]
        x, y = (
            np.array([S[r["i"], r["case"]] for r in some]),
            np.array([*map(total, some)]),
        )
        off = y - (80.56 + 1.5715 * x)
        print(
            "\npapers: line",
            np.round(fit(x, y), 3),
            "| distance to the old line: median",
            np.median(abs(off)).round(1),
            "mean",
            off.mean().round(1),
            "worst",
            abs(off).max().round(1),
        )
        for c in ("nothing", "article", "rough copy", "exact copy"):
            k = [j for j, r in enumerate(some) if r["case"] == c]
            print(
                f"  {c}: S {np.median(x[k]):.0f}, HUH {np.median(y[k]):.0f} (worst {y[k].max():.0f}), brotli {np.median([some[j]['brotli_bits'] for j in k]):.0f}"
            )
        blind = np.array([S[r["i"], "nothing"] for r in some])
        for c in ("exact copy", "rough copy", "article"):
            k = np.array([r["case"] == c for r in some])
            print(f"  beats the shared model, {c}: {(y < blind)[k].sum()}/{k.sum()}")

    for job, base in (("rules", "G"), ("sizes", "G")):
        by = {(r["kind"], r["case"], r["i"]): r for r in jobs[job]}
        kinds = list(dict.fromkeys(k for k, _, _ in by))
        print(f"\n{job}")
        for kind in kinds:
            both = [
                (r, by[base, c, i])
                for (k, c, i), r in by.items()
                if k == kind and (base, c, i) in by
            ]
            ratio = np.array([charged(a) / charged(b) for a, b in both])
            group = np.array([a["i"] for a, _ in both])
            read_ = np.median([a["stories"] / b["stories"] for a, b in both])
            low, high = clustered(group, lambda k, v=ratio: np.median(v[k]))
            by_case = {
                c: round(
                    float(np.median([charged(r) for r, _ in both if r["case"] == c]))
                )
                for c in ("article", "rough copy", "nothing")
            }
            print(
                f"  {kind}: n {len(both)}, heard {sum(a['heard'] for a, _ in both)}, cost / G {np.median(ratio):.3f} ({low:.3f} to {high:.3f}), sum {sum(charged(a) for a, _ in both) / sum(charged(b) for _, b in both):.3f}, stories x{read_:.2f}, questions {np.median([len(a['questions']) for a, _ in both]):.0f}",
                by_case,
            )

    shared = {r["i"] for r in jobs["sizes"] if r["kind"] == "12 bits"}
    for kind, most in (("4 bits", 4), ("G", 8), ("12 bits", 12)):
        some = [
            r
            for r in jobs["sizes"]
            if r["kind"] == kind and r["i"] in shared and r["log"]
        ]
        v = np.array([row for r in some for row in r["log"] if row[1] == most], float)
        if len(v):
            print(
                f"  {most}-bit answers: G {v[:, 2].mean():.2f}, gain {v[:, 4].mean():.2f}, share {v[:, 4].mean() / most:.2f}, truth not in the pool {np.mean(v[:, 5] == 0):.2f}, chance fits {v[:, 8].mean():.0f}"
            )

    if some := [r for r in jobs["endings"] if r["kind"] != "G"]:
        wrong = [r for r in some if r["heard"] and not r["right"]]
        print(
            "\nendings: right",
            sum(r["right"] for r in some),
            "not heard",
            sum(not r["heard"] for r in some),
            "wrong accepted",
            len(wrong),
            "of",
            len(some),
            np.round(wilson(len(wrong), len(some)), 3),
        )
        for r in wrong:
            print("  accepted:", r["i"], repr(r["accepted"][-60:]))


def charged(r: dict) -> float:
    """With the fallback of Experiment 17 when the text was not heard."""
    return total(r) + (0 if r["heard"] else 8 + r["brotli_bits"])


def calibration(title: str, logs: list) -> None:
    v = np.array([row for _, row in logs], float)
    if not len(v):
        return
    G, I, gain, reached = v[:, 2], v[:, 3], v[:, 4], v[:, 5]
    print(
        f"{title}: {len(v)} answers, sum G {G.sum():.0f}, sum I {I.sum():.0f}, sum gain {gain.sum():.0f}, gain/G {gain.sum() / G.sum():.2f}, I/G {I.sum() / G.sum():.3f}, truth not reached {np.mean(reached == 0):.2f}, G>I {np.mean(G > I + 0.01):.2f}"
    )


if __name__ == "__main__":
    np.seterr(over="ignore")
    seventeen(main_rows())
    eighteen()
