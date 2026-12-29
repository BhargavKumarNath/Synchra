"""Experiment 13: one frozen language model hands a 4-slot fact to another in 8 floats.

    sentence -> frozen LM A -> state at the last token (cached by lm_substrate.py)
             -> Linear(512, 8), tanh, noise 0.01                   the sender adapter
             -> MLP(8 -> 4 soft prompt vectors) -> frozen LM B     the receiver
             -> a fixed question per slot -> choice between 16 values

A student with seed s uses the frozen Pythia-70m of seed s on both sides, and learns
its own two adapters. The swap sends s's code to the receiver of another student.

uv run python -m experiments.language_models.lm_handoff time                        # milliseconds per training step
uv run python -m experiments.language_models.lm_handoff base --seed 3               # a pair without anchors
uv run python -m experiments.language_models.lm_handoff nolm --seed 3               # the receiver without its LM
uv run python -m experiments.language_models.lm_handoff only --seed 1               # anchors stage alone, all counts
uv run python -m experiments.language_models.lm_handoff full --seed 1 --count 64    # anchors first, then the task
uv run python -m experiments.language_models.lm_handoff after --seed 1              # controls, bridges, late refit
uv run python -m experiments.language_models.lm_handoff swap --seed 1 --count 64    # two anchored students swapped
"""

import argparse
import functools
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from experiments import paths
from experiments.language_models import lm_substrate as sub

WIDTH, SIGMA = 8, 0.01
SOFT = 4  # soft prompt vectors
PROMPTS = (" Name:", " Color:", " Object:", " Place:")
BATCH, LR = 128, 1e-3
ANCHOR_WEIGHT = 10.0
ALIGN_STEPS = 3000
STEPS = 3000
TEACHER = 3
SEED_PAIRS = ((1, 2), (4, 5), (6, 7))
COARSE = (16, 32, 64, 96, 128, 192, 256, 512, 1024)  # bridges and late refit
FINE = (16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 256, 384, 512, 1024)
CHECKPOINTS = sub.CACHE / "adapters"
ROWS = paths.ROWS / "lm_handoff.jsonl"


@functools.lru_cache
def inputs(seed: int) -> torch.Tensor:
    """What the sender adapter sees: the state, each unit scaled to variance 1."""
    h, (train, _) = sub.states(seed), sub.split()
    return h / h[train].std(dim=0)


class Sender(nn.Module):
    """The linear adapter: 513 weights per channel float."""

    def __init__(self, size: int = 512) -> None:
        super().__init__()
        self.linear = nn.Linear(size, WIDTH)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        m = torch.tanh(self.linear(h))
        return m + SIGMA * torch.randn_like(m) if self.training else m


def two_parts(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x as a coarse and a fine bf16 number. Their sum is nearly exact."""
    coarse = x.to(torch.bfloat16)
    return coarse, (x - coarse.float()).to(torch.bfloat16)


def product(x: torch.Tensor, weight: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    a, b = two_parts(x)
    out = F.linear(a, weight[0]).float()
    return out.add_(F.linear(a, weight[1])).add_(F.linear(b, weight[0]))


class FrozenLinear(torch.autograd.Function):
    """A linear layer with fixed weights, from three fast bf16 products."""

    @staticmethod
    def forward(ctx, x, weight, transposed, bias):
        ctx.transposed = transposed
        return product(x, weight).add_(bias)

    @staticmethod
    def backward(ctx, grad):
        return product(grad, ctx.transposed), None, None, None


class FastForward:
    """The frozen LM, with quick matrix products. Used for training only.

    Plain bf16 is too coarse for this model: its gradient has a cosine of only 0.27
    with the full precision one. fp16 reaches 0.96, and this version 0.999.
    """

    def __init__(self, lm: nn.Module, place: torch.Tensor, mask: torch.Tensor) -> None:
        def parts(layer: nn.Linear) -> tuple:
            w = layer.weight
            return two_parts(w), two_parts(w.T.contiguous()), layer.bias

        self.layers = [
            (
                x.input_layernorm,
                x.post_attention_layernorm,
                parts(x.attention.query_key_value),
                parts(x.attention.dense),
                parts(x.mlp.dense_h_to_4h),
                parts(x.mlp.dense_4h_to_h),
            )
            for x in lm.layers
        ]
        self.final, self.mask = lm.final_layer_norm, mask[0, 0]
        self.cos, self.sin = (t[0] for t in lm.rotary_emb(torch.zeros(1), place))

    def turn(self, q: torch.Tensor, start: int = 0) -> torch.Tensor:
        """Rotary position embedding on the first part of every head."""
        size, end = self.cos.shape[-1], start + q.shape[-2]
        a, rest = q[..., :size], q[..., size:]
        x, y = a.chunk(2, dim=-1)
        a = a * self.cos[start:end]
        a = a + torch.cat([-y, x], dim=-1) * self.sin[start:end]
        return torch.cat([a, rest], dim=-1)

    def __call__(self, x: torch.Tensor, seen=None, keep: bool = False):
        """seen: keys and values of earlier text, from a call with keep=True.

        Text that comes before the soft prompt gets no gradient, so it is run apart.
        """
        n, length, _ = x.shape
        start = seen[0][0].shape[2] if seen else 0
        mask, kept = self.mask[start : start + length, : start + length], []
        for i, (norm1, norm2, qkv, dense, up, down) in enumerate(self.layers):
            heads = FrozenLinear.apply(norm1(x), *qkv).view(n, length, 8, 192)
            q, k, v = heads.transpose(1, 2).chunk(3, dim=-1)
            q, k = self.turn(q, start), self.turn(k, start)
            if keep:
                kept.append((k, v))
            if seen:
                k, v = (
                    torch.cat(pair, dim=2) for pair in zip(seen[i], (k, v), strict=True)
                )
            weight = q @ k.transpose(-1, -2) / 8 + mask
            read = (weight.softmax(dim=-1) @ v).transpose(1, 2).reshape(n, length, 512)
            wide = F.gelu(FrozenLinear.apply(norm2(x), *up))
            x = x + FrozenLinear.apply(read, *dense)
            x = x + FrozenLinear.apply(wide, *down)
        return kept if keep else self.final(x)


def layout(lengths: list[int]) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """(mask, positions, last token of each question) for all questions in one pass."""
    size = SOFT + sum(lengths)
    allowed = torch.zeros(size, size, dtype=torch.bool)
    allowed[:, :SOFT] = True
    place, last, start = list(range(SOFT)), [], SOFT
    for n in lengths:
        allowed[start : start + n, start : start + n] = True
        place += range(SOFT, SOFT + n)
        start += n
        last.append(start - 1)
    allowed &= torch.ones(size, size, dtype=torch.bool).tril()
    mask = torch.zeros(1, 1, size, size).masked_fill(~allowed, -1e9)
    return mask, torch.tensor(place)[None], last


class Receiver(nn.Module):
    """m -> soft prompt -> frozen LM -> 16 logits for each of the 4 slots.

    All four questions are asked in one pass. Each one sees the soft prompt and
    itself, never the other questions, so this equals four separate passes.
    With seed None there is no language model: a linear layer reads the soft prompt.
    """

    def __init__(self, seed: int | None) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(WIDTH, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, SOFT * 512),
        )
        self.readout = nn.Linear(SOFT * 512, 64) if seed is None else None
        self.frozen = [] if seed is None else [sub.load_lm(seed)]  # not a submodule
        self.quick = True  # quick products for training, off for scoring
        if seed is None:
            return
        tok, lm = sub.tokenizer(), self.frozen[0]
        asked = [tok.encode(p) for p in PROMPTS]
        table = lm.gpt_neox.embed_in.weight
        self.scale = table.std().item()
        self.questions = table[torch.tensor([t for q in asked for t in q])]
        self.answers = lm.get_output_embeddings().weight[
            sub.value_tokens()
        ]  # (4, 16, 512)
        self.mask, self.place, self.last = layout([len(q) for q in asked])
        self.fast = FastForward(lm.gpt_neox, self.place, self.mask)

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        soft = self.net(m).view(-1, SOFT, 512)
        if self.readout is not None:
            return self.readout(soft.flatten(1)).view(-1, 4, 16)
        x = torch.cat(
            [soft * self.scale, self.questions.expand(len(soft), -1, -1)], dim=1
        )
        if self.quick:
            at_end = self.fast(x)[:, self.last]
        else:
            out = self.frozen[0].gpt_neox(
                inputs_embeds=x,
                attention_mask=self.mask.expand(len(x), -1, -1, -1),
                position_ids=self.place.expand(len(x), -1),
                use_cache=False,
            )
            at_end = out.last_hidden_state[:, self.last]
        return torch.einsum("bsd,svd->bsv", at_end, self.answers)


def loss_fn(logits: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.flatten(0, 1), slots.flatten())


@torch.no_grad()
def score(receiver: Receiver, m: torch.Tensor, messages: torch.Tensor) -> dict:
    """Share of messages with all 4 slots right, and with each slot right."""
    receiver.quick = False  # full precision for every reported number
    guess = torch.cat([receiver(part).argmax(dim=2) for part in m.split(1024)])
    receiver.quick = True
    right = guess == sub.slot_ids(messages)
    return {
        "exact": right.all(dim=1).double().mean().item(),
        "slots": right.double().mean(dim=0).tolist(),
    }


def fit_sender(
    sender: Sender, h: torch.Tensor, code: torch.Tensor, steps: int, decay: bool = False
) -> None:
    """The alignment stage: match a given code on N sentences, with Adam.

    decay: the rate falls to 0 over the second half. Without it, a nearly perfect fit
    is sometimes thrown off in its last steps (found in Experiment 14).
    """
    sender.eval()  # no channel noise
    optimizer = torch.optim.Adam(sender.parameters(), lr=1e-3)
    for step in range(steps):
        if decay:
            optimizer.param_groups[0]["lr"] = 1e-3 * min(1, 2 * (1 - step / steps))
        loss = F.mse_loss(sender(h), code)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def path(tag: str, seed: int) -> Path:
    return CHECKPOINTS / f"{tag}_s{seed}.pt"


def save_pair(tag: str, seed: int, sender: Sender, receiver: Receiver) -> None:
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    state = {"sender": sender.state_dict(), "receiver": receiver.state_dict()}
    torch.save(state, path(tag, seed))


def load_pair(
    tag: str, seed: int, with_lm: bool = True, receiver: bool = True
) -> tuple[Sender, Receiver | None]:
    state, sender = torch.load(path(tag, seed)), Sender()
    sender.load_state_dict(state["sender"])
    if not receiver:
        return sender.eval().requires_grad_(False), None
    receiver = Receiver(seed if with_lm else None)
    receiver.load_state_dict(state["receiver"])
    return sender.eval().requires_grad_(False), receiver.requires_grad_(False)


def fit(tag: str, seed: int, steps: int, parts: list, loss_of, report) -> None:
    """Adam on `parts` for some steps, with a restart point every 250 steps."""
    start = time.perf_counter()
    params = [p for part in parts for p in part.parameters()]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, total_steps=steps
    )
    # Gate 3: a stopped machine once cost four trainings, so keep a restart point.
    restart = sub.CACHE / "restart" / f"{tag}_s{seed}.pt"
    restart.parent.mkdir(parents=True, exist_ok=True)
    states, first = (*parts, optimizer, schedule), 1
    if restart.exists():
        saved = torch.load(restart, weights_only=True)
        for part, state in zip(states, saved["parts"], strict=True):
            part.load_state_dict(state)
        torch.set_rng_state(saved["random"])
        first = saved["step"] + 1
        print(f"{tag} s{seed} goes on from step {first}", flush=True)
    for step in range(first, steps + 1):
        optimizer.zero_grad()  # first: loss_of may already add to the gradients
        loss = loss_of()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        schedule.step()
        if step % 250 == 0:
            now = report()
            state = [part.state_dict() for part in states]
            state = {"step": step, "parts": state, "random": torch.get_rng_state()}
            torch.save(state, restart.with_suffix(".new"))
            restart.with_suffix(".new").replace(restart)
            print(
                f"{tag} s{seed} step {step} loss {loss.item():.4f} "
                f"exact {now['exact']:.4f} slots {[round(v, 3) for v in now['slots']]} "
                f"{time.perf_counter() - start:.0f}s",
                flush=True,
            )


def train(
    tag: str, seed: int, steps: int, anchors=None, with_lm: bool = True
) -> tuple[Sender, Receiver]:
    """Task stage. anchors = (messages, teacher code) first fits the sender to them."""
    torch.manual_seed(seed)
    h, slots = inputs(seed), sub.slot_ids(torch.arange(65536))
    train_ids, held = sub.split()
    sender, receiver = Sender(), Receiver(seed if with_lm else None)
    if anchors is not None:
        fit_sender(sender, h[anchors[0]], anchors[1], ALIGN_STEPS)
    sender.train()

    def loss_of() -> torch.Tensor:
        ids = train_ids[torch.randint(0, len(train_ids), (BATCH,))]
        loss = loss_fn(receiver(sender(h[ids])), slots[ids])
        if anchors is not None:
            sender.eval()
            loss = loss + ANCHOR_WEIGHT * F.mse_loss(sender(h[anchors[0]]), anchors[1])
            sender.train()
        return loss

    def report() -> dict:
        sender.eval()
        now = score(receiver, sender(h[held[:1024]]), held[:1024])
        sender.train()
        return now

    fit(tag, seed, steps, [sender, receiver], loss_of, report)
    save_pair(tag, seed, sender, receiver)
    (sub.CACHE / "restart" / f"{tag}_s{seed}.pt").unlink()
    return sender.eval(), receiver


def students() -> tuple[int, ...]:
    return sum(SEED_PAIRS, ())


def anchor_ids(count: int) -> torch.Tensor:
    """Shared sentences, nested in count, never from the held-out set."""
    return sub.split()[0][-count:] if count else sub.split()[0][:0]


def full(seed: int, count: int) -> None:
    """One student with anchors first, then the task."""
    teacher, _ = load_pair("base", TEACHER, receiver=False)
    ids = anchor_ids(count)
    with torch.no_grad():
        code = teacher(inputs(TEACHER)[ids])
    train(f"n{count}", seed, STEPS, (ids, code))


def fit_bridge(kind: str, a: torch.Tensor, b: torch.Tensor):
    """A map from one code to another, fitted on N pairs of codes."""
    if kind == "linear":
        x = torch.cat([a, torch.ones(len(a), 1)], dim=1).double()
        gram = x.T @ x + 1e-6 * len(a) * torch.eye(x.shape[1], dtype=torch.float64)
        w = torch.linalg.solve(gram, x.T @ b.double()).float()
        return lambda m: m @ w[:-1] + w[-1]
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(WIDTH, 256), nn.GELU(), nn.Linear(256, WIDTH))
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(ALIGN_STEPS):
        loss = F.mse_loss(net(a), b)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.requires_grad_(False)


def save(row: dict) -> None:
    with ROWS.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(row, flush=True)


def finished() -> set[tuple]:
    """Rows that exist already, so that a stopped run can go on."""
    if not ROWS.exists():
        return set()
    rows = [json.loads(line) for line in ROWS.read_text().splitlines()]
    return {(r["kind"], r["from"], r["to"], r["count"]) for r in rows}


def after(pair: tuple[int, int], counts: tuple[int, ...]) -> None:
    """Everything that is done after training: controls, swap, bridges, late refit."""
    _, held = sub.split()
    done = finished()
    for a, b in (pair, pair[::-1]):
        (send_a, _), (send_b, recv_b) = load_pair("base", a), load_pair("base", b)
        h_a, h_b = inputs(a), inputs(b)
        with torch.no_grad():
            m_a, m_b = send_a(h_a), send_b(h_b)

        def test(kind, m, count=0, a=a, b=b, recv_b=recv_b) -> None:
            row = {"kind": kind, "from": a, "to": b, "count": count}
            save(row | score(recv_b, m, held))

        if ("zero-shot swap", a, b, 0) not in done:
            test("own", m_b[held])
            test("shuffled", m_b[held].roll(1, dims=0))
            test("no message", torch.zeros(len(held), WIDTH))
            test("zero-shot swap", m_a[held])
        for count in counts:
            ids = anchor_ids(count)
            for kind in ("linear", "mlp"):
                if (f"bridge {kind}", a, b, count) in done:
                    continue
                bridge = fit_bridge(kind, m_a[ids], m_b[ids])
                test(f"bridge {kind}", bridge(m_a[held]), count)
            if ("late refit", a, b, count) in done:
                continue
            torch.manual_seed(a)
            late = Sender()
            fit_sender(late, h_a[ids], m_b[ids], ALIGN_STEPS)
            with torch.no_grad():
                test("late refit", late(h_a[held]), count)


def anchors_only(seed: int, counts: tuple[int, ...]) -> None:
    """The anchors stage without the task, read by the teacher's receiver."""
    teacher, receiver = load_pair("base", TEACHER)
    _, held = sub.split()
    with torch.no_grad():
        code = teacher(inputs(TEACHER))
    done = finished()
    for count in counts:
        if ("anchors only", seed, TEACHER, count) in done:
            continue
        ids = anchor_ids(count)
        torch.manual_seed(seed)
        sender = Sender()
        fit_sender(sender, inputs(seed)[ids], code[ids], ALIGN_STEPS)
        with torch.no_grad():
            m = sender(inputs(seed)[held])
        row = {"kind": "anchors only", "from": seed, "to": TEACHER, "count": count}
        row["rmse"] = F.mse_loss(m, code[held]).sqrt().item()
        save(row | score(receiver, m, held))


def predict(seed: int, counts: tuple[int, ...]) -> None:
    """The rules of Experiment 12b for a linear adapter. Trains no student."""
    teacher, receiver = load_pair("base", TEACHER)
    held = sub.split()[1][:2048]
    x = torch.cat([inputs(seed), torch.ones(65536, 1)], dim=1).double()
    with torch.no_grad():
        code = teacher(inputs(TEACHER)).double()
    target = torch.atanh(code.clamp(-1 + 1e-7, 1 - 1e-7))
    whole = x[held].square().sum(dim=1).mean() - x[held].mean(dim=0).square().sum()
    for count in counts:
        ids = anchor_ids(count)
        k = x[ids] @ x[ids].T
        k += 1e-6 * k.diagonal().mean() * torch.eye(count, dtype=torch.float64)
        solved = torch.linalg.solve(k, torch.cat([target[ids], x[ids]], dim=1))
        cross = x[held] @ x[ids].T
        guess = torch.tanh(cross @ solved[:, :WIDTH])
        left = x[held].square().sum(1) - (cross @ solved[:, WIDTH:] * x[held]).sum(1)
        row = {"kind": "predict", "from": seed, "to": TEACHER, "count": count}
        row["rmse"] = F.mse_loss(guess, code[held]).sqrt().item()
        row["share"] = (left.mean() / whole).item()
        save(row | score(receiver, guess.float(), held))


def swap(pair: tuple[int, int], count: int) -> None:
    """Swap two students that had anchors first."""
    _, held = sub.split()
    for a, b in (pair, pair[::-1]):
        (send_a, _), (send_b, recv_b) = (load_pair(f"n{count}", s) for s in (a, b))
        with torch.no_grad():
            own, m = send_b(inputs(b)[held]), send_a(inputs(a)[held])
        row = {"from": a, "to": b, "count": count}
        save({"kind": "anchors first, own"} | row | score(recv_b, own, held))
        save({"kind": "anchors first"} | row | score(recv_b, m, held))


def time_steps(seed: int = 1, steps: int = 20) -> None:
    receiver, target = Receiver(seed), torch.randint(0, 16, (BATCH, 4))
    for step in range(steps + 3):
        if step == 3:
            start = time.perf_counter()
        loss_fn(receiver(torch.rand(BATCH, WIDTH)), target).backward()
    ms = (time.perf_counter() - start) / steps * 1000
    print(json.dumps({"threads": torch.get_num_threads(), "ms_per_step": round(ms)}))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("what")
    parser.add_argument("--seed", type=int, default=TEACHER)
    parser.add_argument("--count", type=int, default=0)
    args = parser.parse_args()
    pair = next((p for p in SEED_PAIRS if args.seed in p), None)
    match args.what:
        case "time":
            time_steps()
        case "base":  # no anchors: the teacher, and the students of the other regimes
            train("base", args.seed, STEPS)
        case "nolm":  # the same receiver with the language model removed
            train("nolm", args.seed, STEPS, with_lm=False)
        case "full":
            full(args.seed, args.count)
        case "after":
            after(pair, (args.count,) if args.count else COARSE)
        case "only":
            anchors_only(args.seed, (args.count,) if args.count else FINE)
        case "predict":
            predict(args.seed, FINE)
        case "swap":
            swap(pair, args.count)


if __name__ == "__main__":
    main()
