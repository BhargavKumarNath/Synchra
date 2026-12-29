"""How simple are the codes the teachers invent?

Fits each teacher's code, before the tanh, with single-bit terms (17 coefficients
per float) and then with every pair of bits added (137 coefficients per float).

uv run python -m experiments.shared_codes.code_complexity    (a few seconds; needs the cached teachers)
"""

import torch

from experiments.shared_codes import anchor_study as study


def explained(features: torch.Tensor, target: torch.Tensor) -> float:
    a, b = features.double(), target.double()
    w = torch.linalg.solve(a.T @ a, a.T @ b)
    return 1 - ((b - a @ w).square().sum() / (b - b.mean(dim=0)).square().sum()).item()


def main() -> None:
    x, _ = study.dataset("random")
    signs = 2 * x - 1
    i, j = torch.triu_indices(16, 16, 1)
    single = torch.cat([torch.ones(len(x), 1), signs], dim=1)
    pairs = torch.cat([single, signs[:, i] * signs[:, j]], dim=1)
    print(f"coefficients per float: single {single.shape[1]}, pairs {pairs.shape[1]}")
    for hidden in (0, 16, 32, 64, 128, 256):
        if not (study.CACHE / f"h{hidden}_random_s{study.TEACHER_SEED}.pt").exists():
            continue
        m = study.teacher(hidden, "random")[0](x)
        z = torch.atanh(m.clamp(-0.999999, 0.999999))
        print(
            f"hidden {hidden:3d}: variance explained by single bits "
            f"{explained(single, z):.4f}, with bit pairs {explained(pairs, z):.4f}"
        )


if __name__ == "__main__":
    main()
