"""Tables and plots for Experiment 17, from results/rows/huh.jsonl.

uv run python -m experiments.hash_until_heard.huh_plots
"""

import os
import statistics as st

import numpy as np

from experiments.hash_until_heard.data import CASES
from experiments.plotstyle import (
    AQUA,
    BLUE,
    GRID,
    INK,
    MUTED,
    ORANGE,
    axes,
    finish,
    plt,
)
from experiments.rows import read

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


def ratio(r: dict, blind: dict) -> float:
    """Price against the ideal code of a sender with the same model but no private knowledge."""
    return total(r) / blind[r["mind"], r["i"]]


def line(rows: list[dict]) -> tuple[float, float, float]:
    """Constant, slope and R2 of the total price against the listener's surprise."""
    x, y = np.array([r["surprise"] for r in rows]), np.array([total(r) for r in rows])
    slope, constant = np.polyfit(x, y, 1)
    left = ((y - constant - slope * x) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return constant, slope, 1 - left


def report(rows: list[dict]) -> None:
    main = [r for r in rows if not r["stream"]]
    blind = {(r["mind"], r["i"]): r["surprise"] for r in main if r["case"] == "nothing"}
    print("runs", len(main), "heard", sum(r["heard"] for r in main), end=" ")
    print("wrong accepted", sum(r["heard"] and not r["right"] for r in rows))
    print(
        "listener, case: n, heard, median, worst | surprise, shared model, brotli",
        end="",
    )
    print(" | beats shared, ratio | answers, questions, rounds, seconds")
    for name in NAMES:
        for case in CASES:
            rs = [r for r in main if (r["mind"], r["case"]) == (name, case)]
            rs = [r for r in rs if (name, r["i"]) in blind]
            if not rs:
                continue

            def mid(get, rs=rs):
                return f"{st.median(map(get, rs)):.4g}"

            print(
                f"{name}, {case}:",
                len(rs),
                sum(r["heard"] for r in rs),
                mid(total),
                end=" ",
            )
            print(
                round(max(map(total, rs))), "|", mid(lambda r: r["surprise"]), end=" "
            )
            print(
                mid(lambda r: blind[r["mind"], r["i"]]),
                mid(lambda r: r["brotli_bits"]),
                end=" | ",
            )
            print(
                sum(ratio(r, blind) < 1 for r in rs),
                mid(lambda r: ratio(r, blind)),
                end=" | ",
            )
            print(
                mid(lambda r: r["answer_bits"]),
                mid(lambda r: r["question_bits"]),
                end=" ",
            )
            print(mid(lambda r: len(r["questions"])), mid(lambda r: r["seconds"]))
    cheap = [total(r) / r["brotli_bits"] for r in main]
    print("cheaper than brotli:", sum(x < 1 for x in cheap), "of", len(cheap))
    for name in (None, *NAMES):
        rs = [r for r in main if name in (None, r["mind"])]
        for label, some in (("all", rs), ("heard", [r for r in rs if r["heard"]])):
            if len(some) > 2:
                constant, slope, r2 = line(some)
                print(
                    name,
                    label,
                    len(some),
                    f"{constant:.1f} + {slope:.3f} S, R2 {r2:.3f}",
                )
        if rs and all("useful" in r for r in rs):
            print(name, "R2 of sum of G with surprise", round(meter(rs), 3))
    print("pace, case: n, heard, median, worst")
    for pace in sorted({r["stream"] for r in rows}):
        for case in CASES:
            rs = [
                r
                for r in rows
                if (r["mind"], r["stream"], r["case"]) == ("smol", pace, case)
            ]
            if rs and pace:
                bits = [total(r) for r in rs]
                print(pace, case, len(rs), sum(r["heard"] for r in rs), end=" ")
                print(round(st.median(bits)), round(max(bits)))


def meter(rows: list[dict]) -> float:
    """How well the listener's own count of useful bits follows its true surprise."""
    return (
        np.corrcoef([r["surprise"] for r in rows], [r["useful"] for r in rows])[0, 1]
        ** 2
    )


def repair(old: list[dict], new: list[dict]) -> None:
    """Both versions of the listener on the same messages."""
    key = lambda r: (r["mind"], r["case"], r["i"])
    first = {key(r): r for r in old if not r["stream"]}
    print("repair check, case: n, heard before and after, median before and after")
    for case in CASES:
        both = [
            (first[key(r)], r) for r in new if r["case"] == case and key(r) in first
        ]
        if both:
            a, b = zip(*both, strict=True)
            print(case, len(b), *(sum(r["heard"] for r in x) for x in (a, b)), end=" ")
            print(*(round(st.median(map(total, x))) for x in (a, b)))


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
    formula = f"{constant:.0f} + {slope:.2f} × surprise"
    ax.text(
        top * 0.72, constant + slope * top * 0.72 - 75, formula, va="top", fontsize=10
    )
    text = "ideal code, if both sides knew the same"
    ax.text(top, top * 0.55, text, ha="right", va="top", color=MUTED, fontsize=9)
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
                bbox={"fc": "white", "ec": "none", "pad": 0.6},
                ha="center",
                va="bottom",
                color=INK,
                fontsize=9,
            )
        ax.axvline(shared, color=INK, lw=1.2, ls="--")
        messages = {r["i"] for r in main if r["mind"] == name}
        table = st.median(r["bits"] for r in read("huh_table") if r["i"] in messages)
        ax.axvline(table, color=MUTED, lw=1.2, ls="-.")
        ax.text(
            table,
            -4.2,
            " speaker with a\n trained table",
            color=MUTED,
            fontsize=8,
            va="center",
            bbox={"fc": "white", "ec": "none", "pad": 0.6},
        )
        ax.axvline(brotli, color=MUTED, lw=1.2, ls=":")
        ax.text(
            shared,
            0.95,
            "shared \nmodel ",
            color=INK,
            fontsize=8,
            va="center",
            ha="right",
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
    messages = {r["i"] for r in rows if r["stream"]}  # every pace on the same messages
    rows = [r for r in rows if r["i"] in messages]
    fig, axs = axes(3, (11, 3.6))
    labels = {0: "Listener asks"} | {n: f"Every {n} bytes" for n in (11, 7, 4)}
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
            middle = st.median(bits)
            ax.scatter(bits, [-k] * len(bits), s=16, color=color, alpha=0.4, lw=0)
            ax.plot([middle] * 2, [-k - 0.3, -k + 0.3], color=color, lw=3)
            text = f"{middle:.0f}   ({sum(r['heard'] for r in rs)} of {len(rs)} heard)"
            left = middle < 500
            ax.text(
                middle if left else middle + 20,
                -k + 0.32,
                text,
                ha="left" if left else "center",
                va="bottom",
                color=INK,
                fontsize=8,
            )
        ax.set_yticks(
            [-k for k in range(4)], labels.values() if case == some[0] else []
        )
        ax.set(xlim=(0, 1900), ylim=(-3.6, 0.8))
        ax.set_xlabel("Bits used, both directions", color=INK)
        title = f"The listener has read: {KNOWS[case].lower()}"
        ax.set_title(title, color=INK, loc="left", fontsize=11)
    finish(fig, "huh_pace.png")


def conversation_plot(talk: dict, shown: tuple[int, ...]) -> None:
    """The listener's best guess before some of its questions. Right bytes blue, wrong ones orange."""
    truth, wide = " " + talk["message"], 88
    rows = [
        (str(n), f"byte {talk['trace'][n - 1]['position']}", talk["trace"][n - 1])
        for n in shown
    ]
    rows = [(n, place, q["leader"]) for n, place, q in rows] + [("heard", "", truth)]
    fig, ax = plt.subplots(figsize=(11, 0.6 * len(rows) + 1.0))
    ax.axis("off")
    font = {"family": "DejaVu Sans Mono", "fontsize": 9.6, "va": "center"}
    for x, head in (
        (-18, "question"),
        (-9, "asks at"),
        (1, "best guess before it asks"),
    ):
        ax.text(x, 0.55, head, color=MUTED, fontsize=9, va="center")
    y = 0.0
    for number, place, guess in rows:
        right = len(os.path.commonprefix([guess, truth]))
        ax.text(-18, y, number, color=INK, fontsize=9, va="center")
        ax.text(-9, y, place, color=INK, fontsize=9, va="center")
        guess, start = guess.replace("\n", " "), 0
        while start < len(guess):
            end = len(guess)
            if end - start > wide:  # break the line between two words
                end = guess.rindex(" ", start, start + wide)
            for at in range(start, end):
                color = BLUE if at < right else ORANGE
                ax.text(at - start, y, guess[at], color=color, **font)
            start, y = end, y - 0.36
        ax.axhline(y + 0.05, color=GRID, lw=0.8)
        y -= 0.3
    ax.set(xlim=(-18, wide), ylim=(y - 0.25, 0.8))
    bits = talk["answer_bits"] + talk["question_bits"]
    note = (
        f"Blue: already right. Orange: still wrong. {len(talk['trace'])} questions, "
        f"{bits:.0f} bits in both directions, for a text of {8 * len(truth.encode()):,} bits."
    )
    ax.text(-18, y - 0.05, note, color=MUTED, fontsize=9, va="center")
    ax.set_title(
        "One conversation: the listener has read the article and asks for its summary",
        color=INK,
        loc="left",
        fontsize=12,
    )
    finish(fig, "huh_conversation.png")


def positions_plot(talks: list[dict]) -> None:
    """Where the listener asks. The path jumps ahead, goes back when lost, and ends at the end."""
    fig, axs = axes(5, (12, 3.1))
    for ax, talk in zip(axs, talks, strict=True):
        where = [q["position"] for q in talk["trace"]]
        ax.plot(range(1, len(where) + 1), where, color=BLUE, lw=1.4, marker="o", ms=4)
        end = len(talk["message"].encode()) + 1
        ax.axhline(end, color=MUTED, lw=1, ls=":")
        ax.set(xlim=(0, 42), ylim=(0, 232), yticks=range(0, 201, 50))
        ax.set_xlabel("Question", color=INK)
        bits = talk["answer_bits"] + talk["question_bits"]
        title = f"{KNOWS[talk['case']]}\n{len(where)} questions, {bits:.0f} bits"
        ax.set_title(title, color=INK, loc="left", fontsize=10)
        if ax is not axs[0]:
            ax.set_yticklabels([])
    axs[0].set_ylabel("Position asked, bytes", color=INK)
    axs[0].text(41, 212, "end of the text", color=MUTED, fontsize=8, ha="right")
    finish(fig, "huh_positions.png")


if __name__ == "__main__":
    every = [r for r in read("huh") if r["split"] == "test"]
    first = [r for r in every if r.get("version", 1) == 1]
    second = [r for r in every if r.get("version", 1) == 2]
    print("==== 17a, messages 0 to 23, version 1")
    report(first)
    repair(first, second)
    print("==== 17b, messages 24 to 47, version 2")
    data = [r for r in second if r["i"] >= 24]
    report(data)
    price_plot(data)
    cases_plot(data)
    if any(r["stream"] for r in data):
        pace_plot(data)
    talks = read("huh_trace")
    article = next(r for r in talks if r["case"] == "article")
    conversation_plot(article, (1, 3, 6, 13, 16, 18, 21, 23))
    positions_plot(talks)
