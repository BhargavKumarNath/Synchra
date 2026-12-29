"""Plots for Experiments 11 and 12: how the price grows, and how well it can be predicted.

uv run python -m experiments.shared_codes.price_plots
"""

from collections import defaultdict

import numpy as np

from experiments.plotstyle import (
    AQUA,
    BLUE,
    INK,
    MARKS,
    MUTED,
    ORANGE,
    axes,
    finish,
    one,
)
from experiments.shared_codes import price
from experiments.shared_codes.anchor_plots import swaps, threshold
from experiments.shared_codes.anchor_study import load_rows, message_bits

COUNTS = [16, 32, 64, 128, 256, 512]


def by_length() -> None:
    """The four lengths of Experiment 11, all at 128 hidden units with 3 seed pairs."""
    groups: dict = defaultdict(lambda: defaultdict(list))
    for r in load_rows():
        if r["exp"] == "length" and r["count"]:
            groups[message_bits(r["data"])][r["count"]].append(r)
    bits = sorted(groups)
    after = [threshold(groups[b], pick=swaps) for b in bits]
    # the anchors stage alone was measured again on a finer grid, in Experiment 12
    alone, first = price.curves("measure"), []
    for name in ("bits8", "bits12", "random", "bits20"):
        rows = alone[128, name, 128, 3]
        good = [min(r["readable"]) >= 0.99 for r in rows.values()]
        first.append(price.first_from(list(rows), good))
    print("bits", bits, "price", after, "before the task", first)
    fig, ax = one(
        "Length of the message, bits",
        "Shared examples needed for 99%",
        "The price of a shared code grows faster than the message",
    )
    for y, label, color, mark in (
        (first, "before the task stage", ORANGE, "s"),
        (after, "after the task stage", BLUE, "o"),
    ):
        ax.plot(bits, y, color=color, marker=mark, ms=7, lw=2, label=label)
        for b, v in zip(bits, y, strict=True):
            up = color == ORANGE
            ax.annotate(
                v,
                (b, v),
                (0, 8 if up else -16),
                textcoords="offset points",
                ha="center",
                color=INK,
                fontsize=9,
            )
    line = [after[2] * b / 16 for b in bits]
    ax.plot(bits, line, ":", color=MUTED, lw=1.5, label="in proportion to the length")
    ax.set_yscale("log", base=2)
    ax.set_yticks(COUNTS, COUNTS)
    ax.set_xticks(bits)
    ax.set_ylim(10, 640)
    ax.minorticks_off()
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    finish(fig, "length.png")


def by_rule() -> None:
    """The 14 conditions that no rule had seen."""
    table = price.report_fresh()
    names = {
        "kernel open": "Untrained kernel: 13 of 14",
        "pair rank": "Counting bits and pairs: 12 of 14",
        "P/8": "Counting weights: 4 of 14",
    }
    fig, axs = axes(3, (11, 4.1))
    ends = np.array([30, 2200])
    looks = zip(axs, names.items(), (BLUE, AQUA, ORANGE), MARKS, strict=False)
    for ax, (rule, title), color, mark in looks:
        ax.fill_between(ends, ends / 1.5, ends * 1.5, color="#eeeeee", lw=0, zorder=0)
        ax.plot(ends, ends, color=MUTED, lw=1, zorder=1)
        x, y = zip(*((real, guess[rule]) for real, guess in table), strict=True)
        ax.scatter(x, y, s=44, color=color, marker=mark, ec="white", lw=0.8, zorder=3)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ticks = [32, 64, 128, 256, 512, 1024, 2048]
        ax.set_xticks(ticks[:4], ticks[:4])
        ax.set_yticks(ticks, ticks if ax is axs[0] else [])
        ax.minorticks_off()
        ax.set(xlim=(56, 330), ylim=(30, 2200))
        ax.set_xlabel("Measured price, shared examples", color=INK)
        ax.set_title(title, color=INK, loc="left", fontsize=11)
    axs[0].set_ylabel("Predicted price", color=INK)
    axs[0].text(
        318, 34, "grey: within a factor of 1.5", color=MUTED, fontsize=8, ha="right"
    )
    finish(fig, "price_rules.png")


if __name__ == "__main__":
    by_length()
    by_rule()
