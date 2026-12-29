"""Receiver: rebuilds x from m. Running this file trains Sender and Receiver together."""

import argparse
import time

import torch
from torch import nn

from experiments.paths import CHECKPOINTS
from experiments.shared_codes.sender import (
    BOTTLENECK,
    MESSAGE_BITS,
    Sender,
    make_messages,
)

CHECKPOINT = CHECKPOINTS / "model.pt"


class Receiver(nn.Module):
    """MLP: m (4 numbers) -> y (16 logits, one per bit).

    It needs to be nonlinear: each number in m has to carry about 4 bits, and
    pulling individual bits back out of one number is a staircase function.
    """

    def __init__(
        self,
        hidden: int = 256,
        in_dim: int = BOTTLENECK,
        out_dim: int = MESSAGE_BITS,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        return self.net(m)


def all_messages(bits: int = MESSAGE_BITS) -> torch.Tensor:
    """Every possible message, shape (65536, 16) by default. About 4 MB."""
    ids = torch.arange(2**bits).unsqueeze(1)
    return ((ids >> torch.arange(bits)) & 1).float()


def load_models() -> tuple[Sender, Receiver]:
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    sender, receiver = Sender(), Receiver()
    sender.load_state_dict(state["sender"])
    receiver.load_state_dict(state["receiver"])
    return sender.eval(), receiver.eval()


@torch.no_grad()
def evaluate(
    sender: Sender, receiver: Receiver, x: torch.Tensor
) -> tuple[float, float]:
    """Noise-free accuracy on x: (fraction of bits right, fraction of y == x)."""
    sender.eval()
    receiver.eval()
    y = (receiver(sender(x)) > 0).float()
    correct = y == x
    sender.train()
    receiver.train()
    return correct.float().mean().item(), correct.all(dim=1).float().mean().item()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--noise", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    # CPU by default: the model is so small that MPS dispatch overhead dominates.
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    sender = Sender(noise_std=args.noise).to(device)
    receiver = Receiver().to(device)
    test_x = all_messages().to(device)

    params = [*sender.parameters(), *receiver.parameters()]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.steps
    )
    loss_fn = nn.BCEWithLogitsLoss()

    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        x = make_messages(args.batch).to(device)
        loss = loss_fn(receiver(sender(x)), x)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if step % 1000 == 0 or step == args.steps:
            bit_acc, exact_acc = evaluate(sender, receiver, test_x)
            print(
                f"step {step:6d}  loss {loss.item():.5f}  "
                f"bit acc {bit_acc:.4%}  exact acc {exact_acc:.4%}  "
                f"({time.perf_counter() - start:.0f}s)",
                flush=True,
            )
            if exact_acc == 1.0:
                break

    # Show a few private messages, what went over the channel, and what came out.
    sender.eval()
    receiver.eval()
    x = make_messages(5).to(device)
    with torch.no_grad():
        m = sender(x)
        y = (receiver(m) > 0).float()

    for xi, mi, yi in zip(x.int().tolist(), m.tolist(), y.int().tolist()):
        print(f"\nx = {''.join(map(str, xi))}")
        print(f"m = [{', '.join(f'{v:+.4f}' for v in mi)}]")
        print(f"y = {''.join(map(str, yi))}  match: {xi == yi}")

    bit_acc, exact_acc = evaluate(sender, receiver, test_x)
    print(f"\nAccuracy over all {len(test_x)} possible messages:")
    print(f"  bit accuracy:         {bit_acc:.4%}")
    print(f"  exact match (y == x): {exact_acc:.4%}")

    torch.save(
        {"sender": sender.state_dict(), "receiver": receiver.state_dict()},
        CHECKPOINT,
    )
    print(f"\nSaved weights to {CHECKPOINT.name}")


if __name__ == "__main__":
    main()
