"""Checks on the language model handoff. Those that need the weights are skipped
where hf_cache/ is missing, as on GitHub."""

import pytest
import torch

from experiments.language_models import lm_handoff as hand
from experiments.language_models import lm_substrate as sub

needs_models = pytest.mark.skipif(
    not (sub.MODELS / "seed1" / "pytorch_model.bin").exists(), reason="no model weights"
)


def test_messages_and_split():
    slots = sub.slot_ids(torch.arange(65536))
    assert len(slots.unique(dim=0)) == 65536
    train, held = sub.split()
    assert len(set(train.tolist()) & set(held.tolist())) == 0
    assert not set(hand.anchor_ids(1024).tolist()) & set(held.tolist())
    assert set(hand.anchor_ids(16).tolist()) <= set(hand.anchor_ids(64).tolist())


def test_product_is_nearly_exact():
    x, w = torch.randn(40, 512), torch.randn(64, 512)
    x[:, 7] *= 300  # one huge unit, as in these models
    exact = x.double() @ w.T.double()
    error = (hand.product(x, hand.two_parts(w)) - exact).abs() / exact.abs().max()
    assert error.max() < 4e-3


@needs_models
def test_fast_pass_and_separate_questions_agree_with_the_library():
    torch.manual_seed(0)
    receiver, m = hand.Receiver(1), torch.rand(8, hand.WIDTH)
    with torch.no_grad():
        quick = receiver(m)
        receiver.quick = False
        full = receiver(m)
        assert (quick - full).std() < 0.1 * full.std(dim=2).mean()
        lm, tok, values = receiver.frozen[0], sub.tokenizer(), sub.value_tokens()
        soft = receiver.net(m).view(-1, hand.SOFT, 512) * receiver.scale
        for s, prompt in enumerate(hand.PROMPTS):  # each question on its own
            ids = torch.tensor(tok.encode(prompt))
            question = lm.gpt_neox.embed_in.weight[ids].expand(8, -1, -1)
            alone = lm(inputs_embeds=torch.cat([soft, question], dim=1)).logits
            assert torch.allclose(alone[:, -1][:, values[s]], full[:, s], atol=1e-2)


@needs_models
def test_sentences_differ_only_in_the_slots():
    ids = sub.sentence_tokens(torch.tensor([0, 0x1234]))
    text = [sub.tokenizer().decode(i) for i in ids]
    assert text[0] == " Sarah left the red key in the kitchen."
    assert text[1] == " Anna left the black ball in the garden."
