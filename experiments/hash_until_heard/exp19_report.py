"""Numbers and plot of Experiment 19, from the raw rows. Runs no model.

uv run python -m experiments.hash_until_heard.exp19_report
"""

from __future__ import annotations

import numpy as np

from experiments.hash_until_heard.exp18_report import charged, upper, wilson
from experiments.plotstyle import BLUE, INK, ORANGE, finish, one
from experiments.rows import read
from huh.protocol import TAG_BITS, TAGS


def spelled(r: dict) -> int:
    return sum(q[1] for q in r["questions"] if isinstance(q, list))


def main() -> None:
    rows = read("huh_safe")
    by = {(r["job"], r["mind"], r["case"], r["i"], r["kind"]): r for r in rows}
    jobs = list(dict.fromkeys((r["job"], r["kind"]) for r in rows))
    for job, kind in sorted(jobs):
        some = [r for r in rows if (r["job"], r["kind"]) == (job, kind)]
        right = sum(r["right"] for r in some)
        wrong = sum(r["heard"] and not r["right"] for r in some)
        bits = [charged(r) for r in some]
        print(f"{job}, {kind}: n {len(some)}, right {right}, wrong {wrong}", end=", ")
        print(f"not heard {len(some) - right - wrong}", end=", ")
        print("interval for right", np.round(wilson(right, len(some)), 2), end=", ")
        print(f"bits median {np.median(bits):.0f} worst {max(bits):.0f}", end=", ")
        print(f"seconds {np.median([r['seconds'] for r in some]):.0f}", end=" ")
        print(f"(worst {max(r['seconds'] for r in some):.0f})", end=", ")
        print(f"spelled {np.mean([spelled(r) > 0 for r in some]):.2f}", end=", ")
        print("tags", np.bincount([r.get("tags", 0) for r in some]).tolist())
    for job in ("endings", "news", "news_gpt2", "news_qwen", "all news"):
        for kind in ("safe", "no escape"):
            pairs = [
                (r["case"], charged(r), charged(by[(*key[:4], "old")]), spelled(r))
                for key, r in by.items()
                if (key[0] == job or (job == "all news" and key[0][:4] == "news"))
                and key[4] == kind
                and (*key[:4], "old") in by
            ]
            if not pairs:
                continue
            case, new, old, bytes_ = map(np.array, zip(*pairs, strict=True))
            more = new - old
            print(f"{job}: {kind} against old, {len(more)} pairs", end=", ")
            print(f"median {np.median(more):+.1f} mean {more.mean():+.1f}", end=", ")
            print(f"worst {more.max():+.0f} best {more.min():+.0f}", end=", ")
            print(f"over 80: {(more > 80).sum()}, spelled {(bytes_ > 0).sum()}")
            for c in dict.fromkeys(case):
                d = more[case == c]
                print(f"    {c}: median {np.median(d):+.1f}, {len(d)} pairs")
    safe = [r for r in rows if r["kind"] == "safe"]
    texts = {(r["split"], r["i"]) for r in safe}
    print(f"safe in all: {len(safe)} runs, {len(texts)} texts", end=", ")
    print(f"wrong {sum(r['heard'] and not r['right'] for r in safe)}", end=", ")
    print(f"not heard {sum(not r['heard'] for r in safe)}", end=", ")
    print(f"95% bound for 0 wrong, by text {upper(len(texts)):.3f}", end=", ")
    print(f"proved bound {TAGS / 2**TAG_BITS:.1e}")
    plot(by)


def plot(by: dict) -> None:
    """Every text once with the old and once with the safe listener."""
    fig, ax = one(
        "Old listener, bits. Lost texts pay the fallback",
        "Safe listener, bits",
        "Safety costs about 30 bits on easy texts and saves over 1,000 on lost ones",
    )
    groups = (
        ("Ordinary news", BLUE, "news"),
        ("A random code at the end", ORANGE, "endi"),
    )
    for label, color, start in groups:
        pairs = [
            (charged(by[(*key[:4], "old")]), charged(r))
            for key, r in by.items()
            if key[0][:4] == start and key[4] == "safe" and (*key[:4], "old") in by
        ]
        if pairs:
            x, y = zip(*pairs, strict=True)
            style = {"s": 26, "edgecolor": "white", "linewidth": 0.6, "zorder": 3}
            ax.scatter(x, y, color=color, label=label, **style)
    top = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([0, top], [0, top], color=INK, lw=1.4, zorder=2, label="Same price")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.set_xlim(0, top)
    ax.set_ylim(0, None)
    finish(fig, "huh_safe.png")


if __name__ == "__main__":
    main()
