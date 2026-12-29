"""One look for every plot."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.paths import FIGURES

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]
HUES = ["#257de0", "#f47230", "#00b894"]
BLUE, ORANGE, AQUA = HUES
YELLOW, MAGENTA, VIOLET = "#f2a600", "#ee7fac", "#6a4ce2"
MARKS = ["o", "s", "^", "D", "v"]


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
    return fig, list(axs.flat)


def one(across: str, up: str, title: str) -> tuple:
    fig, (ax,) = axes(1, (8, 4.8))
    ax.set_xlabel(across, color=INK)
    ax.set_ylabel(up, color=INK)
    ax.set_title(title, color=INK, loc="left", fontsize=12)
    return fig, ax


def finish(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=160)
    plt.close(fig)
    print(name)
