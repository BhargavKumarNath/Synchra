"""Tables and plots for Experiments 7 to 9, from results/anchor_study.jsonl.

uv run anchor_plots.py
"""

import statistics as st
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from anchor_study import RESULTS, WIDTH, load_rows, param_count

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]
HUES = ["#257de0", "#f47230", "#00b894"]
MARKS = ["o", "s", "^", "D", "v"]


def swaps(rows) -> list[float]:
    return [100 * v for r in rows for v in (r["a_to_b"], r["b_to_a"])]


def before(rows) -> list[float]:
    """How well the teacher's receiver reads each student after anchors only."""
    return [100 * t.get("pre_to_teacher", 0) for r in rows for t in r["students"]]


def threshold(by_count: dict, target: float = 99.0, pick=swaps) -> int | None:
    """Smallest count where every score reaches the target, and still does at all
    larger tested counts."""
    needed = None
    for n in sorted(by_count, reverse=True):
        if min(pick(by_count[n])) < target:
            break
        needed = n
    return needed


def group(rows, *names) -> dict:
    out: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        out[tuple(r[n] for n in names)][r["count"]].append(r)
    return dict(sorted(out.items()))


def table(title: str, groups: dict) -> None:
    print(f"\n## {title}")
    for name, by_count in groups.items():
        print(
            f"{name}  threshold {threshold(by_count)}"
            f"  before the task {threshold(by_count, pick=before)}"
        )
        for n, rows in sorted(by_count.items()):
            s = swaps(rows)
            pre = before(rows)
            own = [100 * t["own"] for r in rows for t in r["students"]]
            back = [100 * t["to_teacher"] for r in rows for t in r["students"]]
            anchor = [t.get("rmse_anchor", 0) for r in rows for t in r["students"]]
            print(
                f"  n={n:5d} pairs {len(rows)}  swap median {st.median(s):8.3f} "
                f"range {min(s):8.3f} to {max(s):8.3f}   before task {st.median(pre):8.3f} "
                f"({min(pre):.2f} to {max(pre):.2f})   read by teacher {st.median(back):8.3f}  "
                f"own min {min(own):8.3f}  anchor rmse {max(anchor):.4f}"
            )


def style(ax, title: str, xlabel: str) -> None:
    ax.set_title(title, color=INK, fontsize=11)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylim(-3, 103)
    ax.minorticks_off()
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw(ax, xs, by_count: dict, color: str, mark: str, label: str) -> None:
    counts = sorted(by_count)
    values = [swaps(by_count[n]) for n in counts]
    x = [xs(n) for n in counts]
    ax.fill_between(
        x,
        [min(v) for v in values],
        [max(v) for v in values],
        color=color,
        alpha=0.15,
        linewidth=0,
    )
    ax.plot(
        x,
        [st.median(v) for v in values],
        color=color,
        marker=mark,
        markersize=6,
        linewidth=2,
        label=label,
    )


def plot_capacity(rows) -> None:
    use = [
        r for r in rows if r["exp"] in ("seeds", "capacity", "refine") and r["count"]
    ]
    groups = group(use, "hidden")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    ax = axes[0]
    for i, ((hidden,), by_count) in enumerate(groups.items()):
        counts = sorted(by_count)
        ax.plot(
            counts,
            [st.median(swaps(by_count[n])) for n in counts],
            color=RAMP[i - 1] if i else MUTED,  # darker blue = bigger sender
            marker=MARKS[i - 1] if i else "x",
            linestyle="-" if i else "--",
            linewidth=2,
            label=f"{hidden} hidden units" if hidden else "linear",
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks([16, 32, 64, 128, 256, 512, 1024])
    ax.set_xticklabels(["16", "32", "64", "128", "256", "512", "1k"])
    style(ax, "Two students, no bridge (median)", "shared anchors")
    ax.set_ylabel("exact match (%)", color=MUTED)

    ax = axes[1]
    sizes = [param_count(h) for (h,) in groups]
    lines = (
        ("one equation per weight (P/8)", [p / WIDTH for p in sizes], MUTED, ""),
        ("anchors only", [threshold(g, pick=before) for g in groups.values()], 1, "s"),
        ("anchors, then the task", [threshold(g) for g in groups.values()], 0, "o"),
    )
    for label, y, color, mark in lines:
        ax.plot(
            sizes,
            y,
            color=HUES[color] if mark else color,
            marker=mark or None,
            linestyle="-" if mark else ":",
            linewidth=2,
            label=label,
        )
    style(ax, "Anchors needed for 99% in every run", "sender parameters P")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_ylim(12, 1100)
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{p:,}" for p in sizes])
    ax.set_yticks([16, 32, 64, 128, 256, 512, 1024])
    ax.set_yticklabels(["16", "32", "64", "128", "256", "512", "1k"])
    ax.minorticks_off()
    ax.set_ylabel("shared anchors", color=MUTED)
    for ax in axes:
        ax.legend(
            frameon=False,
            loc="upper center",
            ncol=3,
            fontsize=8.5,
            bbox_to_anchor=(0.5, -0.14),
        )
    fig.tight_layout()
    fig.savefig(RESULTS / "capacity.png", dpi=170)
    plt.close(fig)


def plot_structured(rows) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    names = {
        "copy": "copied bits (12 dimensions)",
        "parity": "parity bits (16 dimensions)",
    }
    names["markov"] = "correlated bits (16 dimensions)"
    code = group([r for r in rows if r["exp"] == "structured" and r["count"]], "data")
    for i, (data, label) in enumerate(names.items()):
        draw(axes[0], lambda n: n, code[(data,)], HUES[i], MARKS[i], label)
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks([8, 12, 16, 20, 32, 64])
    axes[0].set_xticklabels(["8", "12", "16", "20", "32", "64"])
    style(axes[0], "Anchoring the code m", "shared anchors")
    recv = group([r for r in rows if r["exp"] == "receiver"], "data")
    looks = {
        "random": ("random bits", MUTED, "D"),
        "copy": (names["copy"], HUES[0], "o"),
        "parity": (names["parity"], HUES[1], "s"),
    }
    for (data,), by_count in recv.items():
        label, color, mark = looks[data]
        draw(axes[1], lambda n: n, by_count, color, mark, label)
    axes[1].set_xscale("log", base=4)
    axes[1].set_xticks([20, 64, 256, 1024, 4096])
    axes[1].set_xticklabels(["20", "64", "256", "1k", "4k"])
    style(axes[1], "Anchoring to a frozen receiver", "shared messages")
    axes[0].set_ylabel("exact match with no bridge (%)", color=MUTED)
    for ax in axes:
        ax.legend(
            frameon=False,
            loc="upper center",
            ncol=3,
            fontsize=8.5,
            bbox_to_anchor=(0.5, -0.16),
        )
    fig.tight_layout()
    fig.savefig(RESULTS / "structured.png", dpi=170)
    plt.close(fig)


def main() -> None:
    rows = load_rows()
    have = {r["exp"] for r in rows}
    sweep = [r for r in rows if r["exp"] in ("capacity", "refine")]
    table("capacity and refine", group(sweep, "hidden"))
    for name, by in {
        "fixed_code": ("hidden",),
        "seeds": ("draw",),
        "draws": ("draw",),
        "draws_mlp": ("draw",),
        "structured": ("data",),
        "spanning": ("data",),
        "receiver": ("data",),
    }.items():
        if name in have:
            table(name, group([r for r in rows if r["exp"] == name], *by))
    if {"capacity", "seeds"} <= have:
        plot_capacity(rows)
    if {"structured", "receiver"} <= have:
        plot_structured(rows)


if __name__ == "__main__":
    main()
