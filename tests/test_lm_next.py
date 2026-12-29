"""Checks on Experiments 14 to 16. Those that need model weights are skipped without."""

import pytest
import torch
import torch.nn.functional as F

from experiments.language_models import leftover, lm_family, lm_meaning
from experiments.language_models import lm_substrate as sub

needs_states = pytest.mark.skipif(
    not (sub.CACHE / "seed1.pt").exists(), reason="no cached states"
)
needs_distil = pytest.mark.skipif(
    not (sub.MODELS / "distilgpt2" / "config.json").exists(), reason="no weights"
)


def test_a_table_holds_the_sent_value_once():
    truth = torch.randint(0, 16, (500,))
    keys, words, line = lm_meaning.draw(truth)
    assert ((keys == truth[:, None]).sum(dim=1) == 1).all()
    assert (keys[torch.arange(500), line] == truth).all()
    for t in (keys, words):
        assert all(len(set(row)) == lm_meaning.LINES for row in t.tolist())
    assert line.bincount(minlength=4).min() > 80  # no favourite line


class Reader:
    """Stands in for a receiver: finds the line, with or without the message."""

    quick = True

    def __init__(self, uses_message: bool) -> None:
        self.uses_message = uses_message

    def __call__(self, m, asked, keys, words):
        rows = torch.arange(len(m))
        sent = sub.slot_ids(m[:, 0].long())[rows, asked]
        line = (keys == sent[:, None]).int().argmax(dim=1)
        line = line if self.uses_message else line * 0
        return F.one_hot(words[rows, line], 16).float()


def test_only_a_reader_that_uses_both_follows_the_2x2():
    every, some = torch.arange(65536)[:, None].float(), sub.split()[1][:400]
    ideal = lm_meaning.score(Reader(True), every, some, causal=True)
    assert ideal["cells"] == [1, 1, 1, 1] and ideal["exact"] == 1
    table_only = lm_meaning.score(Reader(False), every, some, causal=True)
    assert table_only["all_cells"] == 0 and max(table_only["cells"]) < 0.35


def test_price_must_hold_at_every_larger_count():
    six = dict.fromkeys(range(6), 1.0)
    assert leftover.price({64: six, 128: six}) == 64
    assert leftover.price({64: six, 128: {**six, 3: 0.98}, 256: six}) == 256
    assert leftover.price({64: six, 128: {0: 1.0}}) is None  # not all students yet


def test_a_half_scored_count_neither_passes_nor_fails():
    six, name = dict.fromkeys(range(6), 1.0), ("teacher", "a", "b")
    low = {**six, 0: 0.5}
    small = {name: {64: low, 128: six, 256: six}}
    assert (
        leftover.price(leftover.complete(name, small, {name: {160: {0: 1.0}}})) == 128
    )
    assert leftover.price(leftover.complete(name, small, {name: {96: six}})) == 96
    assert leftover.price(leftover.complete(name, small, {name: {128: low}})) == 256


@needs_states
def test_interventions_change_what_they_should():
    full, exact = leftover.state(1, "full"), leftover.state(1, "slots")
    assert leftover.leftover(1, "slots") < 1e-9
    assert leftover.leftover(1, "probe") < 0.1 * leftover.leftover(1, "full")
    gone = (full - leftover.state(1, "random")).square().sum()
    assert 0.8 < gone / (full - exact).square().sum() < 1.01  # as much energy
    # The learned clean-up must be one linear map of the state, nothing else.
    clean, rows = leftover.state(1, "probe"), torch.arange(0, 65536, 40)
    x = torch.cat([full[rows], torch.ones(len(rows), 1)], dim=1).double()
    fit = torch.linalg.lstsq(x, clean[rows].double(), driver="gelsd").solution
    assert (x @ fit - clean[rows]).abs().max() < 1e-3


@needs_distil
def test_another_family_answers_as_its_library_does():
    torch.manual_seed(0)
    receiver, m = lm_family.Receiver("distil"), torch.rand(6, 8)
    with torch.no_grad():
        quick = receiver(m)
        receiver.quick = False
        full = receiver(m)
        assert (quick - full).std() < 0.1 * full.std(dim=2).mean()
        lm, tok = lm_family.load_lm("distil"), lm_family.tokenizer("distil")
        soft = receiver.net(m).view(6, -1, receiver.size) * receiver.scale
        ids = torch.tensor(tok.encode(lm_family.hand.PROMPTS[1]))
        question = lm.get_input_embeddings().weight[ids].expand(6, -1, -1)
        alone = lm(inputs_embeds=torch.cat([soft, question], dim=1)).logits[:, -1]
        colours = lm_family.value_tokens("distil")[1]
        assert torch.allclose(alone[:, colours], full[:, 1], atol=1e-2)


def test_loss_in_parts_has_the_same_gradient():
    torch.manual_seed(0)
    sender, reader = torch.nn.Linear(5, 8), torch.nn.Linear(8, 64)
    x, truth = torch.randn(32, 5), torch.randint(0, 16, (32, 4))
    both = [*sender.parameters(), *reader.parameters()]

    def grads(loss_of):
        for p in both:
            p.grad = None
        loss = loss_of(lambda m: reader(m).view(-1, 4, 16), sender(x), truth)
        loss.backward()
        return loss.item(), torch.cat([p.grad.flatten() for p in both])

    whole, g = grads(lambda r, m, y: lm_family.hand.loss_fn(r(m), y))
    parts, h = grads(lm_family.loss_in_parts)
    assert abs(whole - parts) < 1e-5 and torch.allclose(g, h, atol=1e-6)
