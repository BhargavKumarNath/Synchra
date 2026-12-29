"""Checks on Experiment 19. Those that need model weights are skipped without."""

from pathlib import Path

import numpy as np
import pytest

from huh.protocol import (
    LENGTH_BITS,
    SAFE_COUNTS,
    TAG_BITS,
    SafeSpeaker,
    safe_price,
    tag,
)
from huh.safe import SafeListener


def test_a_wrong_text_passes_the_tag_as_often_as_chance_allows():
    true = [tag(b"the true text", turn) for turn in range(20_000)]
    wrong = [tag(b"the true test", turn) for turn in range(20_000)]
    assert max(true) < 2**TAG_BITS
    low = (
        np.array(true) % 64 == np.array(wrong) % 64
    )  # 6 of the 20 bits, so it can be counted
    assert low.mean() * 64 == pytest.approx(1, abs=0.2)


def test_the_new_question_prices_form_a_code():
    assert sum(2 ** -safe_price(q) for q in SAFE_COUNTS) == pytest.approx(1)


def test_every_bit_is_counted_and_the_text_is_right(smol, context):
    text = " The meeting is on Tuesday at x7kq2vbz."
    speaker, sent = SafeSpeaker(text), [LENGTH_BITS]
    reply, sign, spell = speaker.reply, speaker.tag, speaker.spell
    speaker.reply = lambda *a: (sent.append(a[2]), reply(*a))[1]
    speaker.tag = lambda *a: (sent.append(TAG_BITS), sign(*a))[1]
    speaker.spell = lambda *a: (sent.append(8 * len(spell(*a))), spell(*a))[1]
    got = SafeListener(smol, context).hear(speaker)
    assert got["heard"] and got["text"] == text.encode()
    assert got["answer_bits"] == sum(sent)


def test_nothing_is_accepted_when_the_tag_never_fits(smol, context, text):
    speaker = SafeSpeaker(text)
    speaker.tag = lambda turn: -1
    got = SafeListener(smol, context, minutes=0.7).hear(speaker)
    assert not got["heard"] and got["tags"] >= 1


def test_the_example_in_the_readme(smol):
    readme = (Path(__file__).parents[1] / "README.md").read_text()
    names: dict = {}
    exec(readme.split("```python\n")[1].split("```")[0], names)  # noqa: S102
    assert names["result"]["text"] == b" The meeting is on Tuesday at noon."
