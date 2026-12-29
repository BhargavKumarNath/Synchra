"""How many bits does the trained 4-float m carry? Needs model.pt.

uv run python -m experiments.shared_codes.effective_bits
"""

import math

import torch
import torch.nn.functional as F

from experiments.shared_codes.receiver import all_messages, load_models

torch.manual_seed(0)
s, r = load_models()
x = all_messages()
with torch.no_grad():
    m = s(x)
    print("noise sweep (lower bound on I(X;m) = 16 - cross-entropy in bits)")
    for sd in [0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1]:
        lg = r(m + sd * torch.randn_like(m))
        ce = F.binary_cross_entropy_with_logits(lg, x, reduction="none").sum(
            1
        ).mean().item() / math.log(2)
        ok = (lg > 0).float() == x
        print(
            f"  std {sd:<6} bound {16 - ce:7.2f}  bit {ok.float().mean():.4%}  exact {ok.all(1).float().mean():.4%}"
        )
    print("quantise each float to k bits (uniform over [-1, 1])")
    for k in range(3, 11):
        step = 2 / (2**k - 1)
        q = torch.round((m + 1) / step) * step - 1
        ok = (r(q) > 0).float() == x
        print(f"  k={k:2d} total {4 * k:2d} bits  exact {ok.all(1).float().mean():.4%}")
print(
    "m range per dim:",
    [
        (round(a, 2), round(b, 2))
        for a, b in zip(m.min(0).values.tolist(), m.max(0).values.tolist())
    ],
)
w = s.linear.weight.detach().abs()
print(
    "dim that each input bit loads on most:",
    torch.bincount(w.argmax(0), minlength=4).tolist(),
)
print(
    "share of each bit's weight on that dim:",
    round((w.max(0).values / w.sum(0)).mean().item(), 3),
)
