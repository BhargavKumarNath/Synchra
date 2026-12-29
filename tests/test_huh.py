"""Checks on Experiment 17. Those that need model weights are skipped without."""

import numpy as np
import pytest
import torch

from experiments.hash_until_heard.data import roughen
from huh.listener import Listener, Manner
from huh.protocol import LENGTH_BITS, STEPS, Speaker, answer, price


def test_the_speaker_needs_no_model():
    speaker = Speaker("some text")
    assert vars(speaker) == {"text": b"some text"}
    assert 0 <= speaker.reply(4, 0, 6) < 64


def test_an_answer_depends_on_all_the_text_before_the_position_and_on_nothing_after():
    replies = [
        [Speaker(t).reply(8, turn, 16) for turn in range(8)]
        for t in ("the cat sat", "the cat ran", "The cat sat")
    ]
    assert replies[0] == replies[1]
    assert replies[0] != replies[2]


def test_wrong_texts_pass_a_check_as_often_as_chance_allows():
    h = np.random.default_rng(0).integers(0, 2**63, 200_000, dtype=np.uint64)
    for gap in (1, 2, 1 << 40):  # texts that differ in the last byte, or earlier
        same = answer(h, 77, 5, 6) == answer(h + np.uint64(gap), 77, 5, 6)
        assert same.mean() * 64 == pytest.approx(1, abs=0.1)


def test_question_prices_form_a_code():
    assert sum(2 ** -price(s) for s in (0, *STEPS)) == pytest.approx(1)


def test_a_rough_copy_changes_about_15_percent_of_the_words():
    message = " ".join(f"w{i}" for i in range(40))
    copy = roughen(message, "x y z", 0).split()
    assert sum(a != b for a, b in zip(copy, message.split(), strict=True)) == 6


def test_the_tree_of_stories_gives_the_same_odds_as_the_plain_model(
    smol, context, text
):
    listener = Listener(smol, context, Manner())
    ids, row, own, odds = smol.ids(text), listener.first[0], [], []
    for k, token in enumerate(ids):
        odds.append(-float(row[token]))
        place = listener.fixed + k
        noise = [
            *own,
            listener.fixed + 2 * k + 1,
        ]  # a rival story, read at the same time
        own = [*own, listener.fixed + 2 * k]
        row = listener._read([token, 5], [place, place], [own, noise])[0]
    assert np.allclose(odds, smol.surprise(context, text), atol=0.4)


def test_the_listener_hears_the_text_and_every_bit_is_counted(smol, context, text):
    torch.manual_seed(0)
    speaker, replies = Speaker(text), []
    plain = speaker.reply
    speaker.reply = lambda *a: (replies.append(a[2]), plain(*a))[1]
    got = Listener(smol, context, Manner()).hear(speaker)
    assert got["heard"] and got["right"]
    assert got["answer_bits"] == LENGTH_BITS + sum(replies)
    assert got["question_bits"] == pytest.approx(sum(map(price, got["questions"])))
    assert len(got["questions"]) == len(replies)


def test_useful_bits_count_texts_and_not_the_way_they_are_cut(smol, context, text):
    listener = Listener(smol, context, Manner())
    listener.hear(Speaker(text))
    known = np.exp2((listener.l_bel - listener.l_bel.max()).astype(float))
    listener._leader(known / known.sum())
    # at the end it knows the text, so an answer about its start teaches nothing
    assert listener._useful(5, 8, known / known.sum()) < 0.1


def test_an_unlikely_word_comes_back_once_the_answers_ask_for_it(smol, context):
    text = " The meeting is on Tuesday at zebra."
    got = Listener(smol, context, Manner()).hear(Speaker(text))
    assert got["heard"] and got["right"]
