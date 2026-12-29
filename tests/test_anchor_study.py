"""Checks on the data sets, the anchors and the batched engine. No training runs."""

import pytest
import torch
from torch import nn

from experiments.shared_codes import anchor_study as study
from experiments.shared_codes import price
from experiments.shared_codes.batched import one_cycle


@pytest.mark.parametrize(
    ("data", "size", "entropy", "rank"),
    [("random", 65536, 16, 16), ("copy", 4096, 12, 12), ("parity", 4096, 12, 16)],
)
def test_message_sets(data, size, entropy, rank):
    """copy and parity hold the same information but span different spaces."""
    x, p = study.dataset(data)
    assert len(x.unique(dim=0)) == size
    assert -(p * p.log2()).sum().item() == pytest.approx(entropy)
    # Rank of the centred messages: the directions a linear sender can see.
    assert torch.linalg.matrix_rank(x - x.mean(dim=0)).item() == rank


def test_markov_probabilities():
    x, p = study.dataset("markov")
    stay = (x[:, 1:] == x[:, :-1]).double().T @ p
    assert torch.allclose(stay, torch.full((15,), 0.9, dtype=torch.float64))
    entropy = -(p * p.log2()).sum().item()
    assert entropy == pytest.approx(1 + 15 * 0.4690, abs=1e-3)


@pytest.mark.parametrize("data", ["random", "copy", "parity", "markov"])
def test_anchors_are_distinct_and_nested(data):
    big = study.pick_anchors(data, 64)
    assert len(big.unique()) == 64
    assert torch.equal(study.pick_anchors(data, 16), big[:16])


def test_parameter_counts():
    assert [study.param_count(h) for h in (0, 16, 32, 64, 128)] == [
        136,
        408,
        808,
        1608,
        3208,
    ]


def test_batched_schedule_matches_one_cycle():
    p = nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=3e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=100)
    for planned in one_cycle(100, 3e-3):
        assert planned["lr"] == opt.param_groups[0]["lr"]
        assert planned["betas"] == opt.param_groups[0]["betas"]
        opt.step()
        sched.step()


@pytest.mark.parametrize(
    ("data", "count"), [("random", 17), ("copy", 13), ("parity", 17), ("markov", 17)]
)
def test_spanning_anchors_reach_full_rank(data, count):
    """One anchor per direction (plus the bias) is enough when chosen on purpose."""
    x, _ = study.dataset(data)

    def rank(ids):
        rows = torch.cat([2 * x[ids] - 1, torch.ones(len(ids), 1)], dim=1)
        return torch.linalg.matrix_rank(rows.double()).item()

    assert rank(study.pick_anchors(data, count, study.SPANNING)) == count
    assert rank(torch.arange(len(x))) == count


def test_finished_experiments_are_not_retrained():
    """Old rows, written before teacher_seed existed, still count as done."""
    done = {study.key(r) for r in study.load_rows()}
    for name in ("capacity", "refine", "seeds", "structured", "spanning", "receiver"):
        assert all(study.key(j) in done for j in study.build_jobs(name)), name


def test_second_teacher_is_a_new_condition():
    for j in study.build_jobs("teachers"):
        assert j["teacher_seed"] not in {study.TEACHER_SEED, *sum(study.SEED_PAIRS, ())}
        assert study.key(j) != study.key(j | {"teacher_seed": study.TEACHER_SEED})


@pytest.mark.parametrize("hidden", [0, 32])
def test_tangent_kernel_matches_autograd(hidden):
    """The closed form against gradients of every output before the tanh."""
    torch.manual_seed(0)
    sender = study.build_sender(hidden, 12).eval()
    x = study.dataset("bits12")[0][[3, 700, 4000]]
    rows = []
    for xi in x:
        z = 2 * xi - 1
        z = sender.linear(nn.functional.gelu(sender.hidden(z)) if hidden else z)
        rows.append(
            torch.stack(
                [
                    torch.cat(
                        [
                            g.flatten()
                            for g in torch.autograd.grad(
                                out, list(sender.parameters()), retain_graph=True
                            )
                        ]
                    )
                    for out in z
                ]
            )
        )
    j = torch.stack(rows)  # messages, floats, weights
    expected = torch.einsum("aop,bop->ab", j, j) / study.WIDTH
    assert torch.allclose(price.tangent_kernel(sender, x, x).float(), expected)


def test_kernel_anchors_leave_less_open_than_random_ones():
    x = study.dataset("random")[0]
    sender = price.kernel_senders(64, "random")[0]

    def left(ids):
        k = price.tangent_kernel(sender, x[ids], x[ids])
        cross = price.tangent_kernel(sender, x[:2000], x[ids])
        whole = price.tangent_kernel(sender, x[:2000], x[:2000]).diagonal()
        return (whole - (cross * torch.linalg.solve(k, cross.T).T).sum(1)).mean()

    chosen = study.pick_anchors("random", 64, study.KERNEL, 64)
    assert len(chosen.unique()) == 64
    assert left(chosen) < left(study.pick_anchors("random", 64))
