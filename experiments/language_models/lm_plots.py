"""Plots for Experiments 13 to 16, from the rows in results/.

uv run lm_plots.py            # every plot whose data exists
"""

import json
import statistics as st
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import leftover
from anchor_plots import GRID, HUES, INK, MUTED
from lm_substrate import ROOT

OUT = ROOT / "results"
BLUE, ORANGE, AQUA = HUES
YELLOW, MAGENTA, VIOLET = "#f2a600", "#ee7fac", "#6a4ce2"


def load(name: str) -> list[dict]:
    file = OUT / name
    return (
        [json.loads(x) for x in file.read_text().splitlines()] if file.exists() else []
    )


def axes(count: int, size=(9.6, 4.2), rows: int = 1):
    fig, axs = plt.subplots(rows, count // rows, figsize=size, squeeze=False)
    for ax in axs.flat:
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)
    return fig, axs.flat


def anchors_axis(ax, ticks) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Shared sentences", color=INK)


def curve(
    ax, by_count: dict, label: str, color: str, marker="o", style="-", band=True
) -> None:
    """Median of the directions, with a band from the worst to the best."""
    xs = sorted(by_count)
    ys = [[100 * v for v in by_count[x]] for x in xs]
    ax.plot(xs, [st.median(y) for y in ys], style, color=color, marker=marker, ms=5)
    if band:
        low, high = [min(y) for y in ys], [max(y) for y in ys]
        ax.fill_between(xs, low, high, color=color, alpha=0.14, lw=0)
        if len(xs) == 1:
            ax.vlines(xs, low, high, color=color, lw=1.5)
    ax.plot([], [], style, color=color, marker=marker, ms=5, label=label)


def finish(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160)
    print(name)


def plot_leftover() -> None:
    small, energy = leftover.groups(2048), defaultdict(list)
    for r in leftover.rows():
        energy[r["state"]].append(100 * r["leftover"])
    fig, (left, right) = axes(2)
    arms = [
        (("slots", "slots"), "removed from both ends", AQUA, "^"),
        (("slots", "full"), "removed from the reading end", BLUE, "o"),
        (("probe", "full"), "learned clean-up, reading end", YELLOW, "D"),
        (("full", "slots"), "removed from the code only", MAGENTA, "s"),
        (("full", "full"), "nothing removed", INK, "o"),
        (("pca", "full"), "PCA, 60 directions", MUTED, "v"),
    ]
    for (state, code), label, color, mark in arms:
        by = small.get(("teacher", state, code))
        if by:
            points = {n: list(v.values()) for n, v in by.items()}
            band = state == code
            curve(left, points, label, color, mark, band=band)
    anchors_axis(left, (64, 128, 256, 512, 1024))
    left.axhline(99, color=MUTED, lw=0.8, ls=":")
    left.set_ylabel("All 4 facts right (%)", color=INK)
    left.set_title("Agreement stage alone, read by the teacher", fontsize=10, color=INK)
    left.legend(fontsize=8, frameon=False, loc="lower right")

    def points(states, code):
        for state in states:
            needed = leftover.strict_price("teacher", state, code)
            yield st.median(energy[state]), needed or 1400, needed

    line = list(points(("slots", "quarter", "half", "full"), "full"))
    right.plot(*zip(*[p[:2] for p in line], strict=True), color=BLUE, marker="o")
    right.plot([], [], color=BLUE, marker="o", label="removed from the state")
    for x, y, needed in line:
        text, where = f"{needed:,}" if needed else "more than 1,024", (7, -11)
        if not needed:
            where = (-88, -3)
        right.annotate(
            text, (x, y), where, textcoords="offset points", fontsize=8, color=MUTED
        )
    both = list(points(("slots", "full"), "slots"))
    right.plot([p[0] for p in both], [p[1] for p in both], "^", color=AQUA)
    right.plot([], [], "^", color=AQUA, label="and also from the teacher's code")
    (clean,) = points(("probe",), "full")
    right.plot(*clean[:2], "D", color=YELLOW, label="learned clean-up of the state")
    right.set_yscale("log", base=2)
    right.set_yticks((64, 128, 256, 512, 1024), ("64", "128", "256", "512", "1,024"))
    right.minorticks_off()
    right.set_ylim(64, 1800)
    right.set_xlabel("Leftover in the state (% of its energy)", color=INK)
    right.set_ylabel("Shared sentences for 99% in all 6", color=INK)
    right.set_title("The price against the leftover", fontsize=10, color=INK)
    right.legend(fontsize=8, frameon=False, loc="lower right")
    finish(fig, "leftover.png")


def plot_meaning() -> None:
    # A stopped run can score a pair twice, with the same result: keep one.
    rows = {
        (r["kind"], r["brain"], r["from"], r["to"], r["count"]): r
        for r in load("lm_meaning.jsonl")
    }
    by: dict = defaultdict(lambda: defaultdict(list))
    cells: dict = defaultdict(list)
    for r in rows.values():
        name = r["kind"].split(" ")[0]
        kind = name if name in ("swap", "own") else r["kind"]
        by[kind, r["brain"]][r["count"]].append(r["one"])
        if name in ("swap", "own") and r["brain"] == "lm" and r["count"] == 384:
            cells[name].append(r["cells"])
    fig, (left, middle, right) = axes(3, (14.4, 4.4))

    def draw(ax, arms, ticks) -> None:
        for key, label, color, mark in arms:
            points = {n: v for n, v in by[key].items() if n}
            if points:
                curve(ax, points, label, color, mark)
        anchors_axis(ax, ticks)
        ax.axhline(25, color=MUTED, lw=0.8, ls=":")
        ax.set_ylim(0, 101)
        ax.set_ylabel("Questions answered right (%)", color=INK)

    draw(
        left,
        (
            (("swap", "lm"), "anchors first", BLUE, "o"),
            (("late refit cleaned", "lm"), "late refit, cleaned", AQUA, "^"),
            (("late refit", "lm"), "late refit", ORANGE, "s"),
            (("bridge mlp", "lm"), "MLP bridge", MUTED, "v"),
        ),
        (64, 128, 256, 512, 1024),
    )
    left.text(1024, 26, "guess from the table", fontsize=8, color=MUTED, ha="right")
    left.set_title("Ways to agree, frozen LM reads", fontsize=10, color=INK)
    left.legend(fontsize=8, frameon=False, loc=(0.03, 0.42))
    draw(
        middle,
        (
            (("swap", "lm"), "frozen LM", BLUE, "o"),
            (("swap", "pointer"), "no LM, trained attention head", VIOLET, "D"),
            (("swap", "mlp"), "no LM, trained MLP", YELLOW, "s"),
            (("swap", "sum"), "no LM, linear readout", MAGENTA, "P"),
            (("swap", "random"), "LM with random weights", INK, "X"),
        ),
        (128, 256, 384),
    )
    middle.set_xlim(110, 440)
    middle.set_title("Who reads? Anchors first, a stranger's message", fontsize=10)
    middle.legend(fontsize=8, frameon=False, loc=(0.03, 0.36))
    names = ("nothing\nchanged", "rule\nflipped", "message\nchanged", "both")
    for i, (kind, label, color) in enumerate(
        (("own", "own sender", MUTED), ("swap", "stranger, 384 sentences", BLUE))
    ):
        ys = [[100 * c[k] for c in cells[kind]] for k in range(4)]
        xs = [k + 0.36 * (i - 0.5) for k in range(4)]
        right.bar(xs, [st.median(y) for y in ys], 0.34, color=color, label=label)
        for x, y in zip(xs, ys, strict=True):
            right.plot([x] * len(y), y, "o", color=INK, ms=2.5)
    right.set_xticks(range(4), names)
    right.axhline(25, color=MUTED, lw=0.8, ls=":")
    right.set_ylabel("Follows the cause (%)", color=INK)
    right.set_title("The 2 x 2 intervention", fontsize=10, color=INK)
    right.set_ylim(0, 122)
    right.set_yticks(range(0, 101, 20))
    right.grid(axis="x", visible=False)
    right.legend(fontsize=8, frameon=False, loc="upper right", ncols=2)
    finish(fig, "meaning.png")


FAMILY = {"pythia": "Pythia", "distil": "GPT-2", "smol": "SmolLM2"}


def family(name: str) -> str:
    return FAMILY[name.rstrip("0123456789")]


def plot_family() -> None:
    old, new = load("lm_handoff.jsonl"), load("lm_family.jsonl")
    panels: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    first = panels["Pythia with Pythia"]
    for r in old:
        first[r["kind"]][r["count"]][r["from"], r["to"]] = r["exact"]
    between = [r for r in leftover.rows() if r["count"] and r["to"] != 3]
    for r in between:
        if r["state"] == "probe" and r["held"] == 2048:
            key = first["late refit cleaned"][r["count"]]
            key[r["from"], r["to"]] = r["exact"]
    pairs = [r for r in new if "from" in r]
    for r in pairs:
        both = {family(r["from"]), family(r["to"])}
        title = " with ".join(f for f in FAMILY.values() if f in both)
        panels[title][r["kind"]][r["count"]][r["from"], r["to"]] = r["exact"]
    fig, axs = axes(6, (13.2, 8.4), rows=2)
    for ax, (title, kinds) in zip(axs, panels.items(), strict=False):
        zero = list(kinds["zero-shot swap"][0].values())
        if zero:
            ax.axhline(
                100 * st.median(zero), color=INK, lw=1.2, ls="--", label="zero-shot"
            )
        for kind, label, color, mark in (
            ("anchors first", "anchors first", BLUE, "o"),
            ("late refit cleaned", "late refit, cleaned", YELLOW, "D"),
            ("late refit", "late refit", ORANGE, "s"),
            ("bridge mlp", "MLP bridge", AQUA, "^"),
            ("bridge linear", "linear bridge", MUTED, "v"),
        ):
            points = {n: v for n, v in kinds[kind].items() if 64 <= n <= 1024}
            full = max((len(v) for v in points.values()), default=0)
            points = {n: list(v.values()) for n, v in points.items() if len(v) == full}
            if points:
                curve(ax, points, label, color, mark)
        anchors_axis(ax, (64, 128, 256, 512, 1024))
        ax.set_ylim(-3, 102)
        ax.set_title(f"{title}, both ways", fontsize=10, color=INK)
        ax.set_ylabel("All 4 facts right (%)", color=INK)
    axs[0].legend(fontsize=8, frameon=False, loc=(0.4, 0.2))

    # The price of the sender's leftover: 128 sentences, a Pythia model reads.
    ax, size = axs[4], {r["model"]: r["as is"] for r in new if r["kind"] == "leftover"}
    for kind, arm, color, mark in (
        ("late refit cleaned", "probe", YELLOW, "D"),
        ("late refit", "full", ORANGE, "s"),
    ):
        raw = {r["from"]: r["leftover"] for r in between if r["state"] == "full"}
        points = [
            (raw[r["from"]], r["exact"])
            for r in between
            if r["count"] == 128 and r["held"] == 2048 and r["state"] == arm
        ]
        points += [
            (size[r["from"].rstrip("0123456789")], r["exact"])
            for r in pairs
            if r["kind"] == kind and r["count"] == 128 and family(r["to"]) == "Pythia"
        ]
        label = "with clean-up" if arm == "probe" else "without"
        ax.plot(*zip(*[(100 * x, 100 * y) for x, y in points], strict=True), mark)
        ax.lines[-1].set(color=color, label=label, ms=6, alpha=0.85)
    for x, name in ((2.3, "Pythia"), *((100 * v, FAMILY[k]) for k, v in size.items())):
        ax.text(x, 103, name, fontsize=8, color=MUTED, ha="center")
    ax.set_ylim(-3, 110)
    ax.set_xlim(0, 15)
    ax.set_xlabel("Leftover in the sender's state (% of its energy)", color=INK)
    ax.set_ylabel("All 4 facts right (%)", color=INK)
    ax.set_title("Late refit, 128 sentences, Pythia reads", fontsize=10, color=INK)
    ax.legend(fontsize=8, frameon=False, loc=(0.45, 0.42))

    # The medians hide the direction: who sends to whom, 384 sentences.
    ax, order = axs[5], []
    for a, b in ((a, b) for a in FAMILY.values() for b in FAMILY.values() if a != b):
        title = " with ".join(f for f in FAMILY.values() if f in (a, b))
        order.append(f"{a}\nto {b}")
        for shift, kind, color in (
            (-0.2, "anchors first", BLUE),
            (0.2, "late refit cleaned", YELLOW),
        ):
            found = panels[title][kind][384].items()
            ys = [100 * v for (x, y), v in found if (family(x), family(y)) == (a, b)]
            at = len(order) - 1 + shift
            ax.bar(at, st.median(ys), 0.37, color=color)
            ax.plot([at] * len(ys), ys, "o", color=INK, ms=2.5)
    for color, label in ((BLUE, "anchors first"), (YELLOW, "late refit, cleaned")):
        ax.bar(0, 0, color=color, label=label)
    ax.set_xticks(range(len(order)), order, fontsize=7.5)
    ax.set_ylim(0, 122)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("All 4 facts right (%)", color=INK)
    ax.set_title("Which way? 384 sentences", fontsize=10, color=INK)
    ax.legend(fontsize=8, frameon=False, loc="upper right", ncols=2)
    finish(fig, "family.png")


if __name__ == "__main__":
    plot_leftover()
    if (OUT / "lm_meaning.jsonl").exists():
        plot_meaning()
    plot_family()
