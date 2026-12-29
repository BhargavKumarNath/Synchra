"""Plots for the audit of Hash Until Heard (Experiment 18).

uv run huh_audit_plots.py
"""

import numpy as np

from anchor_plots import INK, MUTED
from huh_audit_report import charged, fit, main_rows, read, total
from lm_plots import AQUA, BLUE, ORANGE, axes, finish


def one(across: str, up: str, title: str) -> tuple:
    fig, (ax,) = axes(1, (8, 4.8))
    ax.set_xlabel(across, color=INK)
    ax.set_ylabel(up, color=INK)
    ax.set_title(title, color=INK, loc="left", fontsize=12)
    return fig, ax


def threshold(rows: list[dict]) -> None:
    """When does private knowledge pay for the missing model of the speaker?"""
    blind = {(r["mind"], r["i"]): r["surprise"] for r in rows if r["case"] == "nothing"}
    fig, ax = one(
        "Surprise left after reading / surprise with nothing read",
        "HUH / shared model",
        "Asking pays only when reading removes more than half of the surprise",
    )
    for case, color, label in (
        ("exact copy", AQUA, "An exact copy: 60 of 60 below the line"),
        ("rough copy", BLUE, "A rough copy: 30 of 60"),
        ("article", ORANGE, "The article: 3 of 60"),
    ):
        some = [r for r in rows if r["case"] == case]
        base = np.array([blind[r["mind"], r["i"]] for r in some])
        ax.scatter(
            [r["surprise"] / b for r, b in zip(some, base, strict=True)],
            [total(r) / b for r, b in zip(some, base, strict=True)],
            s=34,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            label=label,
            zorder=3,
        )
    start, slope, _ = fit([r["surprise"] for r in rows], [total(r) for r in rows])
    x = np.linspace(0, 1, 50)
    middle = np.median(list(blind.values()))
    ax.plot(x, (start + slope * x * middle) / middle, color=MUTED, lw=1.5, zorder=2)
    ax.axhline(1, color=INK, lw=1.2, zorder=1)
    ax.text(
        0.99, 1.02, "same price as a shared model", ha="right", color=INK, fontsize=9
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 2)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    finish(fig, "huh_audit_threshold.png")


def distance(rows: list[dict]) -> None:
    """HUH against what theory allows for the same task."""
    fig, ax = one(
        "Surprise of the listener, bits",
        "Bits in both directions",
        "HUH is far from what theory allows",
    )
    s = np.array([r["surprise"] for r in rows])
    ax.scatter(
        s,
        [total(r) for r in rows],
        s=22,
        color=BLUE,
        edgecolor="white",
        linewidth=0.6,
        zorder=3,
    )
    x = np.linspace(0, s.max(), 200)
    start, slope, _ = fit(s, [total(r) for r in rows])
    end = x[-1]
    for y, color, label in (
        (start + slope * x, BLUE, f"HUH: {start:.0f} + {slope:.2f} S"),
        (
            x + 2 * np.sqrt(x),
            ORANGE,
            "Proved possible (Kozachinskiy, 2015), plus a constant: S + 2 sqrt(S)",
        ),
        (x, INK, "Floor on average: S"),
    ):
        ax.plot(x, y, color=color, lw=2, zorder=2, label=label)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.set_xlim(0, end * 1.02)
    ax.set_ylim(0, None)
    finish(fig, "huh_audit_theory.png")


def rules() -> None:
    """Every run against the same text with the rule of Experiment 17."""
    names = {
        "entropy": "Capped entropy",
        "collision": "Collision bound",
        "plain": "No formula",
        "4 bits": "4-bit answers",
        "12 bits": "12-bit answers",
        "16 bits": "16-bit answers",
    }
    rows = {(r["job"], r["kind"], r["case"], r["i"]): r for r in read("huh_audit")}
    fig, ax = one(
        "Price against HUH as it is, on the same text",
        "",
        "What the rule for asking and the size of an answer change",
    )
    for at, (kind, label) in enumerate(names.items()):
        job = "sizes" if "bits" in kind else "rules"
        v = np.array(
            [
                charged(r) / charged(rows[job, "G", c, i])
                for (j, k, c, i), r in rows.items()
                if (j, k) == (job, kind) and (job, "G", c, i) in rows
            ]
        )
        if not len(v):
            continue
        color = ORANGE if job == "sizes" else BLUE
        spread = np.linspace(-0.22, 0.22, len(v))
        ax.scatter(
            v,
            at + spread,
            s=20,
            color=color,
            alpha=0.75,
            edgecolor="white",
            linewidth=0.5,
            zorder=2,
        )
        middle = np.median(v)
        ax.plot([middle] * 2, [at - 0.33, at + 0.33], color=INK, lw=2, zorder=3)
        ax.text(
            1.0,
            at - 0.36,
            f"{label}: median {middle:.2f}",
            transform=ax.get_yaxis_transform(),
            ha="right",
            color=INK,
            fontsize=9,
        )
    ax.axvline(1, color=MUTED, lw=1.2, zorder=1)
    ax.set_yticks([])
    ax.invert_yaxis()
    finish(fig, "huh_audit_rules.png")


if __name__ == "__main__":
    runs = main_rows()
    threshold(runs)
    distance(runs)
    rules()
