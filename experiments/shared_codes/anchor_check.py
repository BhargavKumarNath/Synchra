"""How reliably does a pair adopt the shared anchor code, seed by seed?

Trains pairs on N anchors and tests whether each receiver can read the teacher's
messages with no bridge. Usage: uv run python -m experiments.shared_codes.anchor_check 64:4 256:2 (anchors:seed)
or, to fit anchors before the task: uv run python -m experiments.shared_codes.anchor_check --first 16 32
"""

import sys

import torch
import torch.nn.functional as F

from experiments.shared_codes.bridges import (
    TEACHER_SEED,
    anchor_ids,
    code_structure,
    exact_match,
    train_pair,
)
from experiments.shared_codes.receiver import all_messages


def anchors_first(counts: list[int], x_all: torch.Tensor, m_teacher) -> None:
    """Fit anchors before the task, seeds 1 and 2, then swap with no bridge."""
    for count in counts:
        ids = anchor_ids(count)
        anchors = (x_all[ids], m_teacher[ids])
        (send_a, recv_a), (send_b, recv_b) = (
            train_pair("analog8", seed, x_all, anchors, anchors_first=True)
            for seed in (1, 2)
        )
        m_a, m_b = send_a(x_all), send_b(x_all)
        print(
            f"anchors first {count:3d}: "
            f"own A {exact_match(recv_a, m_a, x_all):.3%} "
            f"B {exact_match(recv_b, m_b, x_all):.3%}  "
            f"swap A->B {exact_match(recv_b, m_a, x_all):.3%} "
            f"B->A {exact_match(recv_a, m_b, x_all):.3%}  "
            f"overlap {code_structure(send_a, send_b, x_all)['subspace_overlap']:.3%}",
            flush=True,
        )


def main() -> None:
    x_all = all_messages()
    teacher, _ = train_pair("analog8", TEACHER_SEED, x_all)
    m_teacher = teacher(x_all)
    if sys.argv[1] == "--first":
        anchors_first([int(n) for n in sys.argv[2:]], x_all, m_teacher)
        return
    for job in sys.argv[1:]:
        count, seed = map(int, job.split(":"))
        ids = anchor_ids(count)
        sender, receiver = train_pair(
            "analog8", seed, x_all, (x_all[ids], m_teacher[ids])
        )
        rmse = F.mse_loss(sender(x_all[ids]), m_teacher[ids]).sqrt().item()
        gap = (sender.linear.weight - teacher.linear.weight).norm(dim=0)
        size = teacher.linear.weight.norm(dim=0)
        print(
            f"anchors {count:3d} seed {seed}: own {exact_match(receiver, sender(x_all), x_all):.2%}  "
            f"reads teacher {exact_match(receiver, m_teacher, x_all):.2%}  anchor rmse {rmse:.4f}\n"
            f"    weight gap per input bit / teacher size: "
            f"{[round(v, 2) for v in (gap / size).tolist()]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
