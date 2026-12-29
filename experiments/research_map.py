"""The 19 experiments at a glance. The outcomes are written by hand, from docs/record/.

uv run python -m experiments.research_map
"""

from experiments.plotstyle import BLUE, INK, ORANGE, finish, plt

PASSED, FAILED, OPEN = "gate passed", "gate failed, at least in part", "no gate set"
STAGES = (
    ("What does a shared code cost? Toy channels", 1, 12),
    ("And between language models?", 13, 16),
    ("No shared code: Hash Until Heard", 17, 19),
)
EXPERIMENTS = (
    ("16 bits\nin 4 floats", OPEN),
    ("bits inside\nthe floats", OPEN),
    ("a bridge for\nstrangers", OPEN),
    ("width, not\ndiscreteness", OPEN),
    ("how narrow?", OPEN),
    ("20 shared\nanchors", OPEN),
    ("size is not\nthe price", OPEN),
    ("lucky draw?\nNo", OPEN),
    ("structured\nmessages", OPEN),
    ("a second\nteacher", PASSED),
    ("longer\nmessages", OPEN),
    ("price\npredicted", FAILED),
    ("two Pythias\ntalk", PASSED),
    ("the leftover\nsets the price", PASSED),
    ("used, or only\ndecoded?", FAILED),
    ("different\nfamilies", FAILED),
    ("no agreement\nat all", FAILED),
    ("the audit", OPEN),
    ("the safe\nversion", FAILED),
)
LOOKS = {PASSED: (BLUE, "o"), FAILED: (ORANGE, "X"), OPEN: ("#9a9a9a", "o")}


def main() -> None:
    fig = plt.figure(figsize=(11, 4.1))
    grid = fig.add_gridspec(2, 12)
    places = (grid[0, :], grid[1, :5], grid[1, 5:9])
    axs = [fig.add_subplot(place) for place in places]
    for ax, (title, first, last) in zip(axs, STAGES, strict=True):
        for side in ax.spines.values():
            side.set_visible(False)
        ax.plot([first, last], [0, 0], color="#d9d9d9", lw=2, zorder=1)
        for n in range(first, last + 1):
            label, outcome = EXPERIMENTS[n - 1]
            color, mark = LOOKS[outcome]
            hollow = outcome == OPEN
            ax.scatter(
                n,
                0,
                s=130,
                marker=mark,
                zorder=2,
                lw=1.8 if hollow else 0.8,
                fc="white" if hollow else color,
                ec=color if hollow else "white",
            )
            ax.text(n, 0.42, n, ha="center", va="bottom", color=INK, fontsize=10)
            ax.text(n, -0.42, label, ha="center", va="top", color=INK, fontsize=8)
        ax.set(xlim=(first - 0.6, last + 0.6), ylim=(-1.5, 1.1), xticks=[], yticks=[])
        ax.set_title(title, color=INK, loc="left", fontsize=11)
    key = fig.add_subplot(grid[1, 9:])
    key.axis("off")
    for outcome, (color, mark) in LOOKS.items():
        hollow = outcome == OPEN
        key.scatter(
            [],
            [],
            s=80,
            marker=mark,
            label=outcome,
            fc="white" if hollow else color,
            ec=color,
        )
    key.legend(frameon=False, loc="center", fontsize=9, labelcolor=INK)
    finish(fig, "research_map.png")


if __name__ == "__main__":
    main()
