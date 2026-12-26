"""Checks the trained pair. Run `uv run receiver.py` first.

uv run test_communication.py   # sample outputs, accuracy, then the tests
uv run pytest -v               # tests only
"""

import sys

import pytest
import torch

from receiver import CHECKPOINT, Receiver, all_messages
from sender import BOTTLENECK, MESSAGE_BITS, Sender


def load_models() -> tuple[Sender, Receiver]:
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    sender, receiver = Sender(), Receiver()
    sender.load_state_dict(state["sender"])
    receiver.load_state_dict(state["receiver"])
    return sender.eval(), receiver.eval()


@pytest.fixture(scope="module")
def models() -> tuple[Sender, Receiver]:
    if not CHECKPOINT.exists():
        pytest.fail(f"{CHECKPOINT.name} not found. Run `uv run receiver.py` first.")
    return load_models()


@pytest.fixture(scope="module")
def x() -> torch.Tensor:
    return all_messages()


@pytest.fixture(scope="module")
def m(models: tuple[Sender, Receiver], x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return models[0](x)


def decode(receiver: Receiver, m: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return (receiver(m) > 0).float()


def test_test_set_covers_every_message(x: torch.Tensor) -> None:
    assert x.shape == (2**MESSAGE_BITS, MESSAGE_BITS)
    assert torch.unique(x, dim=0).shape[0] == 2**MESSAGE_BITS
    assert ((x == 0) | (x == 1)).all()


def test_bottleneck_is_four_bounded_numbers(m: torch.Tensor) -> None:
    assert m.shape == (2**MESSAGE_BITS, BOTTLENECK)
    assert m.abs().max() <= 1.0


def test_output_matches_every_message(
    models: tuple[Sender, Receiver], x: torch.Tensor, m: torch.Tensor
) -> None:
    wrong = (decode(models[1], m) != x).any(dim=1).sum().item()
    assert wrong == 0, f"{wrong} of {len(x)} messages decoded incorrectly"


def test_receiver_depends_on_m(
    models: tuple[Sender, Receiver], x: torch.Tensor, m: torch.Tensor
) -> None:
    """Negative control: with m from the wrong message, accuracy drops to chance."""
    shuffled = m[torch.randperm(len(m), generator=torch.Generator().manual_seed(0))]
    bit_acc = (decode(models[1], shuffled) == x).float().mean().item()
    assert 0.45 < bit_acc < 0.55


def show_outputs(n: int = 8) -> None:
    """Print x, m and y for n random messages, then accuracy over all of them."""
    sender, receiver = load_models()
    x = all_messages()
    with torch.no_grad():
        m = sender(x)
    y = decode(receiver, m)

    for i in torch.randperm(len(x))[:n].tolist():
        bits_x = "".join(str(int(b)) for b in x[i])
        bits_y = "".join(str(int(b)) for b in y[i])
        values = ", ".join(f"{v:+.4f}" for v in m[i].tolist())
        print(f"x = {bits_x}  m = [{values}]  y = {bits_y}  {bits_x == bits_y}")

    exact = (y == x).all(dim=1)
    print(f"\nbit accuracy: {(y == x).float().mean().item():.4%}")
    print(f"exact match:  {int(exact.sum())} of {len(x)}\n", flush=True)


if __name__ == "__main__":
    if CHECKPOINT.exists():
        show_outputs()
    sys.exit(pytest.main([__file__, "-v"]))
