"""The headline numbers of README.md and docs/claims.md, computed again from the raw rows.

No model is needed. If a number in the documents changes, it must change here too, and the rows
decide who is right.
"""

from collections import Counter, defaultdict
from statistics import median

import numpy as np
import pytest

from experiments.rows import read

CASES = ("nothing", "wrong article", "article", "rough copy", "exact copy")


def total(row: dict) -> float:
    """Bits in both directions. A lost text also pays 8 bits and the text in brotli."""
    lost = 0 if row["heard"] else 8 + row["brotli_bits"]
    return row["answer_bits"] + row["question_bits"] + lost


def swaps(rows: list[dict]) -> list[float]:
    return [r[way] for r in rows for way in ("a_to_b", "b_to_a")]


def price(rows: list[dict], bar: float = 0.99) -> int:
    """The smallest count from which on every score reaches the bar."""
    worst = defaultdict(lambda: 1.0)
    for row in rows:
        worst[row["count"]] = min(worst[row["count"]], *swaps([row]))
    good = None
    for count in sorted(worst, reverse=True):
        if worst[count] < bar:
            break
        good = count
    return good


def exact(name: str, **want) -> list[float]:
    return [
        r["exact"] for r in read(name) if all(r.get(k) == v for k, v in want.items())
    ]


# Experiments 7, 10 and 11: the price of a shared code


@pytest.mark.parametrize(
    ("hidden", "needed"), [(16, 96), (32, 96), (64, 96), (128, 128), (256, 96)]
)
def test_the_price_does_not_follow_the_size_of_the_sender(hidden, needed):
    rows = [r for r in read("anchor_study") if r["exp"] in ("capacity", "refine")]
    assert price([r for r in rows if r["hidden"] == hidden]) == needed


@pytest.mark.parametrize("hidden", [64, 256])
def test_a_second_teacher_gives_the_same_price(hidden):
    rows = [r for r in read("anchor_study") if r["exp"] == "teachers"]
    assert price([r for r in rows if r["hidden"] == hidden]) == 96


# Experiments 13 to 16: language models


def test_two_language_models_share_a_code_from_384_sentences():
    first = exact("lm_handoff", kind="anchors first", count=384)
    assert len(first) == 6
    assert min(first) == pytest.approx(0.9916, abs=5e-5)
    assert median(first) == pytest.approx(0.9984, abs=5e-5)
    assert min(exact("lm_handoff", kind="anchors first", count=256)) < 0.99
    assert median(exact("lm_handoff", kind="bridge mlp", count=384)) < 0.02
    assert max(exact("lm_handoff", kind="zero-shot swap")) < 0.001


def test_a_strangers_message_is_used():
    own = {
        (r["from"], r["to"]): r["one"]
        for r in read("lm_meaning")
        if r["kind"] == "own n384" and r["brain"] == "lm"
    }
    stranger = [
        r for r in read("lm_meaning") if r["kind"] == "swap n384" and r["brain"] == "lm"
    ]
    assert median(own.values()) == pytest.approx(0.906, abs=5e-4)
    assert median(r["one"] for r in stranger) == pytest.approx(0.906, abs=5e-4)
    assert sum(v < 0.9 for v in own.values()) == 3  # the part of the gate that failed


def test_other_families_share_a_code_at_a_higher_price():
    scores = defaultdict(list)
    for r in read("lm_family"):
        if r["kind"] == "anchors first" and r["count"] == 384:
            names = r["from"] + r["to"]
            if "pythia" in names:
                scores["smol" if "smol" in names else "distil"].append(r["exact"])
    assert len(scores["distil"]) == len(scores["smol"]) == 6
    assert median(scores["distil"]) == pytest.approx(0.990, abs=5e-4)
    assert min(scores["distil"]) == pytest.approx(0.981, abs=5e-4)
    assert median(scores["smol"]) == pytest.approx(0.910, abs=5e-4)
    assert min(scores["smol"]) == pytest.approx(0.859, abs=5e-4)


# Experiment 17: Hash Until Heard


def heard_17b() -> list[dict]:
    rows = [r for r in read("huh") if r.get("version") == 2 and not r["stream"]]
    return [r for r in rows if r["i"] >= 24]


def test_the_first_version_lost_31_of_252():
    rows = [r for r in read("huh") if "version" not in r]
    assert len(rows) == 252
    assert sum(not r["heard"] for r in rows) == 31
    assert all(r["right"] for r in rows if r["heard"])


def test_the_second_version_heard_all_300():
    rows = heard_17b()
    assert len(rows) == 300
    assert all(r["heard"] and r["right"] for r in rows)
    assert len({r["i"] for r in rows}) == 24


def test_the_price_line():
    rows = heard_17b()
    x, y = np.array([(r["surprise"], total(r)) for r in rows]).T
    slope, start = np.polyfit(x, y, 1)
    rest = y - start - slope * x
    assert start == pytest.approx(81, abs=0.5)
    assert slope == pytest.approx(1.57, abs=0.005)
    assert 1 - rest.var() / y.var() == pytest.approx(0.953, abs=5e-4)


@pytest.mark.parametrize(
    ("mind", "bits"),
    [
        ("smol", (498, 496, 358, 290, 72)),
        ("gpt2", (474, 491, 346, 296, 59)),
        ("qwen", (469, 525, 339, 237, 68)),
    ],
)
def test_what_the_listener_has_read_sets_the_price(mind, bits):
    rows = [r for r in heard_17b() if r["mind"] == mind]
    for case, value in zip(CASES, bits, strict=True):
        found = median(total(r) for r in rows if r["case"] == case)
        assert found == pytest.approx(value, abs=0.51)


def test_the_gate_on_rough_copies_failed():
    """The ideal shared model knows nothing of what was read, so it pays the bare surprise."""
    bare = {
        (r["mind"], r["i"]): r["surprise"]
        for r in heard_17b()
        if r["case"] == "nothing"
    }
    wins = Counter(r["case"] for r in heard_17b() if total(r) < bare[r["mind"], r["i"]])
    assert (wins["exact copy"], wins["rough copy"], wins["article"]) == (60, 30, 3)


# Experiment 18: the audit


def test_the_audit():
    rows = read("huh_audit")
    assert len(rows) == 322
    assert all(r["right"] for r in rows if r["heard"])
    heard = Counter((r["job"], r["kind"]) for r in rows if r["heard"])
    assert heard["replay", "G"] + heard["replay_qwen", "G"] == 60
    assert heard["papers", "G"] == 48
    assert heard["rules", "plain"] == 11
    assert heard["endings", "G, 15 minutes"] == 32


def test_simpler_rules_cost_the_same_as_the_formula():
    cost = {
        (r["kind"], r["case"], r["i"]): total(r)
        for r in read("huh_audit")
        if r["job"] == "rules"
    }
    for rival, ratio in (("entropy", 1.000), ("collision", 0.996), ("plain", 2.14)):
        found = median(
            v / cost["G", case, i]
            for (kind, case, i), v in cost.items()
            if kind == rival
        )
        assert found == pytest.approx(ratio, abs=0.005)


# Experiment 19: the safe version


@pytest.mark.parametrize(
    ("job", "kind", "right", "lost", "wrong"),
    [
        ("endings", "old", 34, 6, 0),
        ("endings", "no escape", 37, 3, 0),
        ("endings", "safe", 40, 0, 0),
        ("inside", "safe", 20, 0, 0),
        ("gibberish", "safe", 5, 5, 0),
        ("careless", "careless, no tag", 10, 0, 10),
        ("careless", "careless", 17, 3, 0),
        ("news", "safe", 40, 0, 0),
        ("news_gpt2", "safe", 40, 0, 0),
        ("news_qwen", "safe", 20, 0, 0),
    ],
)
def test_the_stress_tests(job, kind, right, lost, wrong):
    rows = [r for r in read("huh_safe") if (r["job"], r["kind"]) == (job, kind)]
    found = (
        sum(r["heard"] and r["right"] for r in rows),
        sum(not r["heard"] for r in rows),
        sum(r["heard"] and not r["right"] for r in rows),
    )
    assert found == (right, lost, wrong)


def test_safety_costs_more_than_the_gate_allowed():
    cost = {
        (r["mind"], r["case"], r["i"], r["kind"]): total(r)
        for r in read("huh_safe")
        if r["job"].startswith("news")
    }
    extra = [
        v - cost[mind, case, i, "old"]
        for (mind, case, i, kind), v in cost.items()
        if kind == "safe"
    ]
    assert len(extra) == 100
    assert median(extra) == pytest.approx(32.5, abs=0.1)  # the gate was 25
    assert max(extra) == pytest.approx(906, abs=0.5)
