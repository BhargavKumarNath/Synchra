"""Can two independently trained pairs understand each other?

Pair A (seed 1) and Pair B (seed 2) learn the same 16-bit task. We feed
sender_A's message to receiver_B, then measure how many paired examples
(m_A, m_B) a bridge needs before receiver_B understands sender_A.

Channels: analog (4 floats), analog6 to analog16 (that many floats), binary
(16 x +-1) and codebook (8 slots, 4 symbols each).

uv run python -m experiments.shared_codes.bridges                       # everything
uv run python -m experiments.shared_codes.bridges --channels analog16   # one channel, merged into results.json
uv run python -m experiments.shared_codes.bridges --structure-only      # refresh diagnostics, keep bridge results

analog8_anchorN: 8 floats, where both senders also see the same N (x, m_anchor)
pairs during training. The anchors come from a third trained pair (seed 3).

The codebook uses seeds 1 and 6: plain straight-through training did not solve
the task, and with annealed Gumbel noise seeds 2 to 5 still stalled below 100%.
"""

import argparse
import fcntl
import functools
import json
import math
import time

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn

from experiments.paths import FIGURES, ROWS
from experiments.plotstyle import AQUA, BLUE, GRID, INK, MUTED, ORANGE, RAMP
from experiments.shared_codes.receiver import Receiver, all_messages
from experiments.shared_codes.sender import (
    BOTTLENECK,
    MESSAGE_BITS,
    Sender,
    make_messages,
)

SIGMA = 0.01
SEEDS = {
    "analog": (1, 2),
    "analog6": (1, 2),
    "analog8": (1, 2),
    "analog8_anchor4": (1, 2),
    "analog8_anchor8": (1, 2),
    "analog8_anchor16": (1, 2),
    "analog8_anchor20": (1, 2),
    "analog8_anchor32": (1, 2),
    "analog8_anchor64": (1, 2),
    "analog8_anchor256": (1, 2),
    "analog12": (1, 2),
    "analog16": (1, 2),
    "binary": (1, 2),
    "codebook": (1, 6),
}
PAIR_COUNTS = (4, 8, 16, 32, 64, 128, 256, 1024, 4096, 16384, 61440)
REPEATS = 3
BRIDGES = {"linear": (), "mlp64": (64,), "mlp1024": (1024,), "deep": (256, 256, 256)}
# The deep bridge is a capacity control: fewer pair counts and one draw each.
DEEP_COUNTS = (16, 64, 256, 1024, 4096, 16384, 61440)
SLOTS, SYMBOLS = 8, 4
TEACHER_SEED = 3
ANCHOR_WEIGHT = 10.0


class BinarySender(nn.Module):
    """16 channel bits in {-1, +1}, straight-through gradient, plus noise."""

    dim = MESSAGE_BITS

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(MESSAGE_BITS, self.dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.linear(2 * x - 1)
        soft = torch.tanh(z)
        hard = torch.where(z > 0, 1.0, -1.0)
        m = soft + (hard - soft).detach()  # forward: hard, backward: soft
        return m + SIGMA * torch.randn_like(m) if self.training else m

    @staticmethod
    def snap(m: torch.Tensor) -> torch.Tensor:
        return torch.where(m > 0, 1.0, -1.0)


class CodebookSender(nn.Module):
    """8 slots, each one of 4 symbols (one-hot), straight-through, plus noise."""

    dim = SLOTS * SYMBOLS
    tau = 2.0  # Gumbel-softmax temperature, annealed by train_pair

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(MESSAGE_BITS, self.dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.linear(2 * x - 1).view(-1, SLOTS, SYMBOLS)
        if not self.training:
            return F.one_hot(z.argmax(dim=-1), SYMBOLS).float().flatten(1)
        # Straight-through Gumbel-softmax: forward one-hot, backward soft.
        m = F.gumbel_softmax(z, tau=self.tau, hard=True).flatten(1)
        return m + SIGMA * torch.randn_like(m)

    @staticmethod
    def snap(m: torch.Tensor) -> torch.Tensor:
        ids = m.view(-1, SLOTS, SYMBOLS).argmax(dim=-1)
        return F.one_hot(ids, SYMBOLS).float().flatten(1)


def make_sender(channel: str) -> nn.Module:
    if channel.startswith("analog"):
        return Sender(noise_std=SIGMA, out_dim=channel_dim(channel))
    return BinarySender() if channel == "binary" else CodebookSender()


def channel_dim(channel: str) -> int:
    fixed = {"analog": BOTTLENECK, "binary": 16, "codebook": SLOTS * SYMBOLS}
    return fixed.get(channel) or int(channel.removeprefix("analog").split("_")[0])


def snap(channel: str, m: torch.Tensor) -> torch.Tensor:
    """Force a bridge output back onto the channel's alphabet."""
    if channel.startswith("analog"):
        return m
    return {"binary": BinarySender, "codebook": CodebookSender}[channel].snap(m)


@torch.no_grad()
def exact_match(receiver: nn.Module, m: torch.Tensor, x: torch.Tensor) -> float:
    return ((receiver(m) > 0).float() == x).all(dim=1).float().mean().item()


def anchor_count(channel: str) -> int:
    return int(channel.split("_anchor")[1]) if "_anchor" in channel else 0


@functools.lru_cache
def teacher_code(base: str) -> torch.Tensor:
    """Codes for all messages from a separately trained pair: the shared spec."""
    x_all = all_messages()
    sender, receiver = train_pair(base, TEACHER_SEED, x_all)
    m = sender(x_all)
    print(f"  teacher exact {exact_match(receiver, m, x_all):.3%}", flush=True)
    return m


def anchor_ids(count: int) -> torch.Tensor:
    """Fixed, nested message ids: the 4-anchor set is inside the 8-anchor set."""
    generator = torch.Generator().manual_seed(123)
    return torch.randperm(2**MESSAGE_BITS, generator=generator)[:count]


def train_pair(
    channel: str, seed: int, x_all: torch.Tensor, anchors=None, anchors_first=False
):
    """Same recipe as receiver.py. Returns frozen (sender, receiver).

    anchors is an optional (x, m) pair that the noise-free sender must match.
    With anchors_first, the sender is fitted to the anchors before the task starts.
    """
    torch.manual_seed(seed)
    sender = make_sender(channel)
    receiver = Receiver(in_dim=channel_dim(channel))
    params = [*sender.parameters(), *receiver.parameters()]
    if anchors is not None and anchors_first:
        pre = torch.optim.Adam(sender.parameters(), lr=1e-2)
        for _ in range(3000):
            code = torch.tanh(sender.linear(2 * anchors[0] - 1))
            pre_loss = F.mse_loss(code, anchors[1])
            pre.zero_grad()
            pre_loss.backward()
            pre.step()
    steps, lr = 20_000, 3e-3
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=steps
    )
    loss_fn = nn.BCEWithLogitsLoss()

    for step in range(1, steps + 1):
        if channel == "codebook":
            sender.tau = max(0.3, 2.0 * (0.3 / 2.0) ** (step / 15_000))
        x = make_messages(1024)
        loss = loss_fn(receiver(sender(x)), x)
        if anchors is not None:
            code = torch.tanh(sender.linear(2 * anchors[0] - 1))
            loss = loss + ANCHOR_WEIGHT * F.mse_loss(code, anchors[1])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % 1000 == 0:
            sender.eval()
            with torch.no_grad():
                acc = exact_match(receiver, sender(x_all), x_all)
            sender.train()
            if acc == 1.0:
                break

    print(f"  seed {seed}: stopped at step {step}", flush=True)
    sender.eval().requires_grad_(False)
    receiver.eval().requires_grad_(False)
    return sender, receiver


def fit_ridge(a: torch.Tensor, b: torch.Tensor, lam: float = 1e-4):
    """Closed-form affine map a -> b. The bias column is not penalised."""
    a1 = torch.cat([a, torch.ones(len(a), 1)], dim=1).double()
    penalty = lam * torch.eye(a1.shape[1], dtype=torch.float64)
    penalty[-1, -1] = 1e-9
    w = torch.linalg.solve(a1.T @ a1 + penalty, a1.T @ b.double()).float()
    return lambda m: m @ w[:-1] + w[-1]


def fit_mlp(a: torch.Tensor, b: torch.Tensor, widths: tuple[int, ...]):
    """MLP bridge trained with MSE on the paired messages only."""
    dim = a.shape[1]
    layers, last = [], dim
    for width in widths:
        layers += [nn.Linear(last, width), nn.GELU()]
        last = width
    net = nn.Sequential(*layers, nn.Linear(last, dim))
    steps, batch = (10_000, 512) if len(widths) > 1 else (3000, 256)
    lr = 3e-3 if len(widths) > 1 else 1e-2
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    for _ in range(steps):
        idx = torch.randint(0, len(a), (min(len(a), batch),))
        loss = F.mse_loss(net(a[idx]), b[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    return net.eval().requires_grad_(False)


def noisy(m: torch.Tensor) -> torch.Tensor:
    return m + SIGMA * torch.randn_like(m)


def linear_readout(m: torch.Tensor, x: torch.Tensor) -> float:
    """Exact match when x is read from m by one least-squares affine map."""
    out = fit_ridge(m, 2 * x - 1)(m)
    return ((out > 0).float() == x).all(dim=1).float().mean().item()


def code_structure(send_a, send_b, x: torch.Tensor) -> dict:
    """How binary-like, how linear and how similar the two codes are."""
    with torch.no_grad():
        m_a, m_b = send_a(x), send_b(x)
        dim = m_a.shape[1]
        cross = torch.corrcoef(torch.cat([m_a, m_b], dim=1).T)[:dim, dim:].abs()
        # Orthonormal bases of the input directions each sender keeps. Overlap is
        # 1 if B's directions all lie inside A's, and dim/16 for random subspaces.
        rank = min(dim, MESSAGE_BITS)
        q_a = torch.linalg.svd(send_a.linear.weight, full_matrices=False).Vh[:rank]
        q_b = torch.linalg.svd(send_b.linear.weight, full_matrices=False).Vh[:rank]
        return {
            "median_abs_m": m_a.abs().median().item(),
            "frac_abs_m_over_0.95": (m_a.abs() > 0.95).float().mean().item(),
            "mean_best_match_corr": cross.max(dim=1).values.mean().item(),
            "linear_readout_A": linear_readout(m_a, x),
            "linear_readout_B": linear_readout(m_b, x),
            "subspace_overlap": ((q_a @ q_b.T).square().sum() / rank).item(),
        }


def run_channel(channel: str, x_all: torch.Tensor, bridges: dict) -> dict:
    start = time.perf_counter()
    count = anchor_count(channel)
    ids = anchor_ids(count)
    anchors = (x_all[ids], teacher_code(channel.split("_")[0])[ids]) if count else None
    (send_a, recv_a), (send_b, recv_b) = (
        train_pair(channel, seed, x_all, anchors) for seed in SEEDS[channel]
    )
    with torch.no_grad():
        m_a, m_b = send_a(x_all), send_b(x_all)
    torch.manual_seed(0)
    m_a_noisy, m_b_noisy = noisy(m_a), noisy(m_b)

    result = {
        "own": {
            "A": exact_match(recv_a, m_a, x_all),
            "B": exact_match(recv_b, m_b, x_all),
            "A_noisy": exact_match(recv_a, m_a_noisy, x_all),
            "B_noisy": exact_match(recv_b, m_b_noisy, x_all),
        },
        "swap": {
            "A_to_B": exact_match(recv_b, m_a, x_all),
            "B_to_A": exact_match(recv_a, m_b, x_all),
            "A_to_B_bits": ((recv_b(m_a) > 0).float() == x_all).float().mean().item(),
        },
        "structure": code_structure(send_a, send_b, x_all),
        "bridges": {},
    }
    if anchors is not None:
        result["anchors"] = {
            "count": count,
            "rmse_A": F.mse_loss(m_a[ids], anchors[1]).sqrt().item(),
            "rmse_B": F.mse_loss(m_b[ids], anchors[1]).sqrt().item(),
            "rmse_A_vs_B_all": F.mse_loss(m_a, m_b).sqrt().item(),
        }
        print(f"  anchors {result['anchors']}")
    # Anchors are never reused as bridge pairs or as scored messages.
    unused = torch.ones(len(x_all), dtype=torch.bool)
    unused[ids] = False
    pool = unused.nonzero().squeeze(1)
    print(f"\n[{channel}] pairs trained ({time.perf_counter() - start:.0f}s)")
    print(f"  own   {result['own']}")
    print(f"  swap  {result['swap']}")
    print(f"  code  {result['structure']}", flush=True)

    for name, widths in bridges.items():
        rows = []
        counts = DEEP_COUNTS if name == "deep" else PAIR_COUNTS
        repeats = 1 if name == "deep" else REPEATS
        for n in counts:
            clean, with_noise, mse = [], [], []
            for rep in range(repeats):
                torch.manual_seed(1000 * rep + n)
                order = pool[torch.randperm(len(pool))]
                fit, held = order[:n], order[n:]  # score unseen messages only
                a, b = noisy(m_a[fit]), noisy(m_b[fit])
                bridge = fit_mlp(a, b, widths) if widths else fit_ridge(a, b)
                with torch.no_grad():
                    mse.append(F.mse_loss(bridge(m_a[held]), m_b[held]).item())
                    for store, source in ((clean, m_a), (with_noise, m_a_noisy)):
                        out = snap(channel, bridge(source[held]))
                        store.append(exact_match(recv_b, out, x_all[held]))
            rows.append(
                {
                    "n": n,
                    "mean": sum(clean) / repeats,
                    "min": min(clean),
                    "max": max(clean),
                    "noisy_mean": sum(with_noise) / repeats,
                    "held_mse": sum(mse) / repeats,
                }
            )
            print(
                f"  {name:8s} n={n:6d}  exact {rows[-1]['mean']:8.3%}  "
                f"noisy {rows[-1]['noisy_mean']:8.3%}  mse {rows[-1]['held_mse']:.1e}",
                flush=True,
            )
        result["bridges"][name] = rows
    return result


def plot(results: dict) -> None:
    ink, muted, grid = INK, MUTED, GRID
    colors = {
        "analog": BLUE,
        "analog16": BLUE,
        "binary": ORANGE,
        "codebook": AQUA,
    }
    markers = {"analog": "o", "analog16": "D", "binary": "s", "codebook": "^"}
    labels = {
        "analog": "analog, 4 floats",
        "analog16": "analog, 16 floats",
        "binary": "binary, 16 bits",
        "codebook": "codebook, 8 slots x 4",
    }
    titles = {
        "linear": "Linear (ridge) bridge",
        "mlp64": "MLP bridge, 64 hidden",
        "mlp1024": "MLP bridge, 1,024 hidden",
        "deep": "Control: MLP, 3 x 256",
    }
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), sharey=True)
    for ax, (name, title) in zip(axes, titles.items()):
        for channel in [c for c in labels if c in results]:
            rows = results[channel]["bridges"][name]
            n = [r["n"] for r in rows]
            color = colors[channel]
            ax.fill_between(
                n,
                [100 * r["min"] for r in rows],
                [100 * r["max"] for r in rows],
                color=color,
                alpha=0.15,
                linewidth=0,
            )
            ax.plot(
                n,
                [100 * r["mean"] for r in rows],
                color=color,
                marker=markers[channel],
                markersize=6,
                linewidth=2,
                linestyle="--" if channel == "analog16" else "-",
                markerfacecolor="white" if channel == "analog16" else color,
                label=labels[channel],
            )
        ax.set_xscale("log", base=4)
        ax.set_xticks([4, 16, 64, 256, 1024, 4096, 16384, 61440])
        ax.set_xticklabels(["4", "16", "64", "256", "1k", "4k", "16k", "61k"])
        ax.minorticks_off()
        ax.set_title(title, color=ink, fontsize=11)
        ax.set_xlabel("paired (m_A, m_B) examples", color=muted)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=muted, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("exact match on unseen messages (%)", color=muted)
    axes[0].set_ylim(-3, 103)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(FIGURES / "alignment.png", dpi=170)
    plt.close(fig)


def pairs_needed(rows: list[dict], target: float) -> int | None:
    """Smallest tested count that reaches target and stays there."""
    needed = None
    for row in reversed(rows):
        if row["mean"] < target:
            break
        needed = row["n"]
    return needed


def plot_widths(results: dict) -> None:
    """Pairs needed for 99% exact match, by analog channel width."""
    ink, muted, grid = INK, MUTED, GRID
    channels = [c for c in results if c.startswith("analog") and "_" not in c]
    dims = [channel_dim(c) for c in channels]
    never = 4**9.2  # plotting position only, above the largest tested count
    styles = {
        "linear": ("Linear bridge", BLUE, "o"),
        "mlp1024": ("MLP bridge, 1,024 hidden", ORANGE, "s"),
        "deep": ("Control: MLP, 3 x 256", AQUA, "^"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ramp = RAMP
    shades = dict(zip(channels, ramp)) if len(channels) == len(ramp) else {}
    marks = ["o", "s", "^", "D", "v", "P", "X"]

    ax = axes[0]
    for i, channel in enumerate(channels):
        rows = results[channel]["bridges"]["linear"]
        ax.plot(
            [r["n"] for r in rows],
            [100 * r["mean"] for r in rows],
            color=shades.get(channel, plt.cm.Blues(0.4 + 0.6 * i / len(channels))),
            marker=marks[i],
            linewidth=2,
            label=f"{channel_dim(channel)} floats",
        )
    ax.set_xscale("log", base=4)
    ax.set_xticks([4, 16, 64, 256, 1024, 4096, 16384, 61440])
    ax.set_xticklabels(["4", "16", "64", "256", "1k", "4k", "16k", "61k"])
    ax.set_ylim(-3, 103)
    ax.set_title("Linear bridge, by channel width", color=ink, fontsize=11)
    ax.set_xlabel("paired (m_A, m_B) examples", color=muted)
    ax.set_ylabel("exact match on unseen messages (%)", color=muted)

    ax = axes[1]
    for shift, (name, (label, color, marker)) in zip((-0.12, 0, 0.12), styles.items()):
        needed = [pairs_needed(results[c]["bridges"][name], 0.99) for c in channels]
        ax.plot(
            [d + shift for d in dims],  # small offset so "never" marks stay visible
            [n or never for n in needed],
            color=color,
            marker=marker,
            linewidth=2,
            label=label,
        )
    ax.set_yscale("log", base=4)
    ax.set_yticks([16, 64, 256, 1024, 4096, 16384, 61440, never])
    ax.set_yticklabels(["16", "64", "256", "1k", "4k", "16k", "61k", "never"])
    ax.axhline(4**8.6, color=muted, linewidth=1, linestyle=":")
    ax.set_xticks(dims)
    ax.set_title("Pairs needed for 99% exact match", color=ink, fontsize=11)
    ax.set_xlabel("analog channel width (floats, for a 16-bit message)", color=muted)

    for ax in axes:
        ax.minorticks_off()
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=muted, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.legend(
            frameon=False,
            loc="upper center",
            ncol=5,
            fontsize=8.5,
            bbox_to_anchor=(0.5, -0.16),
            columnspacing=1.2,
        )
    fig.tight_layout()
    fig.savefig(FIGURES / "width_sweep.png", dpi=170)
    plt.close(fig)


def plot_anchors(results: dict) -> None:
    """Effect of shared anchors on the 8-float channel."""
    ink, muted, grid = INK, MUTED, GRID
    channels = ["analog8", *(c for c in results if "_anchor" in c)]
    if len(channels) < 2 or "analog8" not in results:
        return
    ramp = RAMP
    marks = ["o", "s", "^", "D", "v"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)

    ax = axes[0]
    # Five shades stay distinguishable, so 4 and 256 anchors are left to the table.
    shown = [c for c in channels if anchor_count(c) not in (4, 256)]
    for i, channel in enumerate(shown):
        rows = results[channel]["bridges"].get("linear", [])
        ax.plot(
            [r["n"] for r in rows],
            [100 * r["mean"] for r in rows],
            color=ramp[i - 1] if i else muted,
            marker=marks[i - 1] if i else "x",
            linestyle="-" if i else "--",
            linewidth=2,
            label=f"{anchor_count(channel)} anchors" if i else "none (control)",
        )
    ax.set_xscale("log", base=4)
    ax.set_xticks([4, 16, 64, 256, 1024, 4096, 16384, 61440])
    ax.set_xticklabels(["4", "16", "64", "256", "1k", "4k", "16k", "61k"])
    ax.set_title("Linear bridge at 8 floats, by shared anchors", color=ink, fontsize=11)
    ax.set_xlabel("new paired (m_A, m_B) examples", color=muted)
    ax.set_ylabel("percent", color=muted)
    ax.set_ylim(-3, 103)

    ax = axes[1]
    where = range(len(channels))
    overlap = [100 * results[c]["structure"]["subspace_overlap"] for c in channels]
    swap = [100 * results[c]["swap"]["A_to_B"] for c in channels]
    ax.plot(where, overlap, color=BLUE, marker="o", linewidth=2)
    ax.plot(where, swap, color=ORANGE, marker="s", linewidth=2)
    ax.lines[0].set_label("subspace overlap")
    ax.lines[1].set_label("exact match with no bridge")
    ax.set_xticks(list(where))
    ax.set_xticklabels([str(anchor_count(c)) for c in channels])
    ax.set_title("Overlap and zero-shot swap", color=ink, fontsize=11)
    ax.set_xlabel("shared anchors during training", color=muted)

    for ax in axes:
        ax.minorticks_off()
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=muted, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.legend(
            frameon=False,
            loc="upper center",
            ncol=3,
            fontsize=8.5,
            bbox_to_anchor=(0.5, -0.16),
        )
    fig.tight_layout()
    fig.savefig(FIGURES / "anchors.png", dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--channels", nargs="+", choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--structure-only", action="store_true")
    args = parser.parse_args()
    ROWS.mkdir(parents=True, exist_ok=True)
    x_all = all_messages()
    print(f"chance exact match = 1/65536 = {math.pow(2, -16):.4%}")
    path = ROWS / "results.json"
    for channel in args.channels:
        bridges = {} if args.structure_only else BRIDGES
        if bridges and anchor_count(channel):
            bridges = {"linear": BRIDGES["linear"]}
        new = run_channel(channel, x_all, bridges)
        # Lock, re-read, merge: lets several channels run in parallel processes.
        with open(ROWS / ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            results = json.loads(path.read_text()) if path.exists() else {}
            if args.structure_only:
                new["bridges"] = results.get(channel, {}).get("bridges", {})
            results[channel] = new
            results = {c: results[c] for c in SEEDS if c in results}
            path.write_text(json.dumps(results, indent=2))
    plot(results)
    plot_widths(results)
    plot_anchors(results)
    print(f"\nSaved results.json and plots in {FIGURES}")


if __name__ == "__main__":
    main()
