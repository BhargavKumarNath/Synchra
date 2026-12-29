"""Checks on Experiment 19. Those that need model weights are skipped without."""

import numpy as np
import pytest
from test_huh import CONTEXT, TEXT, needs_weights, one_thread  # noqa: F401

import huh
import huh_safe

np.seterr(over="ignore", divide="ignore")


def test_a_wrong_text_passes_the_tag_as_often_as_chance_allows():
    true = [huh_safe.tag(b"the true text", turn) for turn in range(20_000)]
    wrong = [huh_safe.tag(b"the true test", turn) for turn in range(20_000)]
    assert max(true) < 2**huh_safe.TAG_BITS
    low = (
        np.array(true) % 64 == np.array(wrong) % 64
    )  # 6 of the 20 bits, so it can be counted
    assert low.mean() * 64 == pytest.approx(1, abs=0.2)


def test_the_new_question_prices_form_a_code():
    assert sum(2 ** -huh_safe.price(q) for q in huh_safe.COUNTS) == pytest.approx(1)


@needs_weights
def test_every_bit_is_counted_and_the_text_is_right():
    text = " The meeting is on Tuesday at x7kq2vbz."
    speaker, sent = huh_safe.Speaker(text), [huh.LENGTH_BITS]
    reply, tag, spell = speaker.reply, speaker.tag, speaker.spell
    speaker.reply = lambda *a: (sent.append(a[2]), reply(*a))[1]
    speaker.tag = lambda *a: (sent.append(huh_safe.TAG_BITS), tag(*a))[1]
    speaker.spell = lambda *a: (sent.append(8 * len(spell(*a))), spell(*a))[1]
    got = huh_safe.Listener(huh.mind("smol"), CONTEXT).hear(speaker)
    assert got["heard"] and got["text"] == text.encode()
    assert got["answer_bits"] == sum(sent)


@needs_weights
def test_nothing_is_accepted_when_the_tag_never_fits():
    speaker = huh_safe.Speaker(TEXT)
    speaker.tag = lambda turn: -1
    got = huh_safe.Listener(huh.mind("smol"), CONTEXT, minutes=0.7).hear(speaker)
    assert not got["heard"] and got["tags"] >= 1
