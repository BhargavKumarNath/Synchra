"""Tables and plots for Experiment 17, from results/huh.jsonl.

uv run huh_plots.py
"""

import statistics as st

import numpy as np

from anchor_plots import INK, MUTED
from huh import CASES
from lm_plots import AQUA, BLUE, ORANGE, axes, finish, load

NAMES = {"smol": "SmolLM2-135M", "gpt2": "GPT-2", "qwen": "Qwen2.5-0.5B"}
COLORS = {"smol": BLUE, "gpt2": ORANGE, "qwen": AQUA}
KNOWS = dict(
    zip(
        CASES,
        ("Nothing", "Wrong article", "The article", "A rough copy", "An exact copy"),
        strict=True,
    )
)


def total(r: dict) -> float:
    """Every bit in both directions. A message that was not heard is sent again in brotli."""
    spent = r["answer_bits"] + r["question_bits"]
    return spent if r["heard"] else spent + 8 + r["brotli_bits"]


def line(rows: list[dict]) -> tuple[float, float, float]:
    """Constant, slope and R2 of the total price against the listener's surprise."""
    x, y = np.array([r["surprise"] for r in rows]), np.array([total(r) for r in rows])
    slope, constant = np.polyfit(x, y, 1)
    left = ((y - constant - slope * x) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return constant, slope, 1 - left


def report(rows: list[dict]) -> None:
    main = [r for r in rows if not r["stream"]]
    blind = {(r["mind"], r["i"]): r["surprise"] for r in main if r["case"] == "nothing"}
    print("wrong messages accepted:", sum(r["heard"] and not r["right"] for r in rows))
    print(
        "listener | knows | n | heard | median | worst | ideal | shared model | brotli"
    )
    print(
        "   | beats shared | ratio to shared | answers | questions | rounds | seconds"
    )
    for name in NAMES:
        for case in CASES:
            rs = [r for r in main if (r["mind"], r["case"]) == (name, case)]
            rs = [r for r in rs if (name, r["i"]) in blind]
            if not rs:
                continue
            own, bits = [blind[name, r["i"]] for r in rs], [total(r) for r in rs]
            ratio = [b / o for b, o in zip(bits, own, strict=True)]
            cells = (
                *(len(rs), sum(r["heard"] for r in rs), st.median(bits), max(bits)),
                *(st.median(r["surprise"] for r in rs), st.median(own)),
                st.median(r["brotli_bits"] for r in rs),
                *(sum(x < 1 for x in ratio), round(st.median(ratio), 2)),
                *(st.median(r["answer_bits"] for r in rs),),
                *(st.median(r["question_bits"] for r in rs),),
                *(st.median(len(r["questions"]) for r in rs),),
                st.median(r["seconds"] for r in rs),
            )
            print(name, "|", case, "|", *(f"{c:.6g}" for c in cells))
    print(
        "cheaper than brotli:", sum(total(r) < r["brotli_bits"] for r in main), end=""
    )
    print(" of", len(main))
    for name in (None, *NAMES):
        rs = [r for r in main if name in (None, r["mind"])]
        for label, some in (("all", rs), ("heard", [r for r in rs if r["heard"]])):
            if len(some) > 2:
                constant, slope, r2 = line(some)
                print(
                    name,
                    label,
                    len(some),
                    f"{constant:.1f} + {slope:.3f} S",
                    f"{r2:.3f}",
                )
    print("pace | case | n | heard | median | worst")
    for pace in (0, 3, 5, 8):
        for case in CASES:
            rs = [r for r in rows if (r["mind"], r["stream"]) == ("smol", pace)]
            bits = [total(r) for r in rs if r["case"] == case]
            if bits:
                heard = sum(r["heard"] for r in rs if r["case"] == case)
                print(
                    pace,
                    case,
                    len(bits),
                    heard,
                    round(st.median(bits)),
                    round(max(bits)),
                )


def price_plot(rows: list[dict]) -> None:
    main = [r for r in rows if not r["stream"] and r["heard"]]
    constant, slope, _ = line(main)
    fig, (ax,) = axes(1, (7.6, 5.2))
    top = max(r["surprise"] for r in main) * 1.04
    for name, label in NAMES.items():
        rs = [r for r in main if r["mind"] == name]
        x, y = [r["surprise"] for r in rs], [total(r) for r in rs]
        ax.scatter(x, y, s=34, color=COLORS[name], ec="white", lw=0.8, label=label)
    ax.plot([0, top], [constant, constant + slope * top], color=INK, lw=1.4)
    ax.plot([0, top], [0, top], "--", color=MUTED, lw=1.2)
    brotli = st.median(r["brotli_bits"] for r in main)
    ax.axhline(brotli, color=MUTED, lw=1.2, ls=":")
    ax.text(
        top,
        brotli - 12,
        "brotli, whatever the listener knows",
        ha="right",
        va="top",
        color=MUTED,
        fontsize=9,
    )
    ax.text(
        top,
        constant + slope * top + 12,
        f"{constant:.0f} + {slope:.2f} × surprise",
        ha="right",
        va="bottom",
        color=INK,
        fontsize=9,
    )
    ax.text(
        top,
        top - 22,
        "ideal, both sides know everything",
        ha="right",
        va="top",
        color=MUTED,
        fontsize=9,
    )
    ax.set(xlim=(0, top * 1.01), ylim=(0, brotli * 1.08))
    ax.set_xlabel(
        "Surprise of the listener: ideal bits, given all it has read", color=INK
    )
    ax.set_ylabel("Bits used, both directions", color=INK)
    ax.set_title(
        "The price of a message is what the listener does not know yet",
        color=INK,
        loc="left",
        fontsize=12,
    )
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, 0.9))
    finish(fig, "huh_price.png")


def cases_plot(rows: list[dict]) -> None:
    main = [r for r in rows if not r["stream"]]
    fig, axs = axes(3, (11, 3.9))
    for ax, (name, label) in zip(axs, NAMES.items(), strict=True):
        shared = st.median(
            r["surprise"] for r in main if (r["mind"], r["case"]) == (name, "nothing")
        )
        brotli = st.median(r["brotli_bits"] for r in main if r["mind"] == name)
        for k, case in enumerate(CASES):
            bits = [total(r) for r in main if (r["mind"], r["case"]) == (name, case)]
            ax.scatter(
                bits, [-k] * len(bits), s=16, color=COLORS[name], alpha=0.35, lw=0
            )
            ax.plot(
                [st.median(bits)] * 2, [-k - 0.3, -k + 0.3], color=COLORS[name], lw=3
            )
            ax.text(
                st.median(bits),
                -k + 0.34,
                f"{st.median(bits):.0f}",
                ha="center",
                va="bottom",
                color=INK,
                fontsize=9,
            )
        ax.axvline(shared, color=INK, lw=1.2, ls="--")
        ax.axvline(brotli, color=MUTED, lw=1.2, ls=":")
        ax.text(
            shared,
            0.95,
            " same model\\n on both sides",
            color=INK,
            fontsize=8,
            va="center",
        )
        ax.text(
            brotli, 0.95, "brotli ", color=MUTED, fontsize=8, va="center", ha="right"
        )
        ax.set_yticks(
            [-k for k in range(len(CASES))], KNOWS.values() if name == "smol" else []
        )
        ax.set(xlim=(0, None), ylim=(-4.6, 1.35))
        ax.set_xlabel("Bits used, both directions", color=INK)
        ax.set_title(label, color=INK, loc="left", fontsize=11)
    axs[0].set_ylabel("What the listener has read", color=INK)
    finish(fig, "huh_cases.png")


def pace_plot(rows: list[dict]) -> None:
    some = ("exact copy", "article", "nothing")
    fig, axs = axes(3, (11, 3.6))
    labels = {
        0: "Listener asks",
        8: "Every 8 bytes",
        5: "Every 5 bytes",
        3: "Every 3 bytes",
    }
    for ax, case in zip(axs, some, strict=True):
        for k, pace in enumerate(labels):
            rs = [
                r
                for r in rows
                if (r["mind"], r["stream"], r["case"]) == ("smol", pace, case)
            ]
            if not rs:
                continue
            bits, color = [total(r) for r in rs], MUTED if pace else BLUE
            ax.scatter(bits, [-k] * len(bits), s=16, color=color, alpha=0.4, lw=0)
            ax.plot([st.median(bits)] * 2, [-k - 0.3, -k + 0.3], color=color, lw=3)
            ax.text(
                st.median(bits),
                -k + 0.32,
                f"{st.median(bits):.0f}   ({sum(r['heard'] for r in rs)} of {len(rs)} heard)",
                ha="center",
                va="bottom",
                color=INK,
                fontsize=8,
            )
        ax.set_yticks(
            [-k for k in range(4)], labels.values() if case == some[0] else []
        )
        ax.set(xlim=(0, 1900), ylim=(-3.6, 0.8))
        ax.set_xlabel("Bits used, both directions", color=INK)
        ax.set_title(
            f"The listener has read: {KNOWS[case].lower()}",
            color=INK,
            loc="left",
            fontsize=11,
        )
    finish(fig, "huh_pace.png")


if __name__ == "__main__":
    data = [r for r in load("huh.jsonl") if r["split"] == "test"]
    report(data)
    price_plot(data)
    cases_plot(data)
    if any(r["stream"] for r in data):
        pace_plot(data)
