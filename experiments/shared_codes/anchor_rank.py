"""How many sender weights do N anchors pin down, near the teacher's solution?

Each anchor gives 8 equations, one per channel float. The rank of the Jacobian
d(codes) / d(weights) counts the independent ones. Until it equals the parameter
count P, some weights can change without changing any anchor's code.

uv run python -m experiments.shared_codes.anchor_rank    (a few seconds; needs the cached teachers)
"""

import math

import torch
from torch.func import functional_call, jacrev, vmap

from experiments.shared_codes import anchor_study as study


def jacobian(sender, x: torch.Tensor) -> torch.Tensor:
    weights = dict(sender.named_parameters())

    def code(w, xi):
        return functional_call(sender, w, (xi[None],))[0]

    parts = vmap(jacrev(code), (None, 0))(weights, x).values()
    return torch.cat([p.flatten(2) for p in parts], dim=2).flatten(0, 1)


def main() -> None:
    x, _ = study.dataset("random")
    for hidden in (0, 16, 32, 64):
        sender = study.teacher(hidden, "random")[0].double()
        p = study.param_count(hidden)
        bound = math.ceil(p / study.WIDTH)
        print(f"hidden {hidden:3d}: P = {p}, P/8 rounded up = {bound}")
        for n in (bound // 2, bound - 1, bound, bound + 1, 2 * bound):
            values = torch.linalg.svdvals(
                jacobian(sender, x[study.pick_anchors("random", n)].double())
            )
            rank = (values > values[0] * 1e-9).sum().item()
            print(f"    {n:4d} anchors: rank {rank} of {p}", flush=True)


if __name__ == "__main__":
    main()
