"""Experiment 13: one frozen language model hands a 4-slot fact to another in 8 floats.

    sentence -> frozen LM A -> state at the last token (cached by lm_substrate.py)
             -> Linear(512, 8), tanh, noise 0.01                   the sender adapter
             -> MLP(8 -> 4 soft prompt vectors) -> frozen LM B     the receiver
             -> a fixed question per slot -> choice between 16 values

A student with seed s uses the frozen Pythia-70m of seed s on both sides, and learns
its own two adapters. The swap sends s's code to the receiver of another student.

uv run lm_handoff.py time              # milliseconds per training step
"""

import argparse
import functools
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import lm_substrate as sub

WIDTH, SIGMA = 8, 0.01
SOFT = 4  # soft prompt vectors
PROMPTS = (" Name:", " Color:", " Object:", " Place:")
BATCH, LR = 128, 1e-3
ANCHOR_WEIGHT = 10.0
ALIGN_STEPS = 3000
CHECKPOINTS = sub.CACHE / "adapters"
ROWS = sub.ROOT / "results" / "lm_handoff.jsonl"


@functools.lru_cache
def inputs(seed: int) -> torch.Tensor:
    """What the sender adapter sees: the state, each unit scaled to variance 1."""
    h, (train, _) = sub.states(seed), sub.split()
    return h / h[train].std(dim=0)


class Sender(nn.Module):
    """The linear adapter: 513 weights per channel float."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(512, WIDTH)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        m = torch.tanh(self.linear(h))
        return m + SIGMA * torch.randn_like(m) if self.training else m


class HalfForward:
    """The frozen LM, with its matrix products in fp16. Used for training only.

    bf16 is too coarse for this model: its gradient has a cosine of only 0.27 with
    the full precision one. This version reaches 0.97 at 2.5 times the speed.
    """

    def __init__(self, lm: nn.Module, place: torch.Tensor, mask: torch.Tensor) -> None:
        def half(layer: nn.Linear) -> tuple[torch.Tensor, torch.Tensor]:
            return layer.weight.half(), layer.bias.half()

        self.layers = [
            (
                x.input_layernorm,
                x.post_attention_layernorm,
                half(x.attention.query_key_value),
                half(x.attention.dense),
                half(x.mlp.dense_h_to_4h),
                half(x.mlp.dense_4h_to_h),
            )
            for x in lm.layers
        ]
        self.final, self.mask = lm.final_layer_norm, mask[0, 0]
        self.cos, self.sin = (t[0] for t in lm.rotary_emb(torch.zeros(1), place))

    def turn(self, q: torch.Tensor) -> torch.Tensor:
        """Rotary position embedding on the first part of every head."""
        size = self.cos.shape[-1]
        a, rest = q[..., :size], q[..., size:]
        x, y = a.chunk(2, dim=-1)
        a = a * self.cos + torch.cat([-y, x], dim=-1) * self.sin
        return torch.cat([a, rest], dim=-1)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        n, length, _ = x.shape
        for norm1, norm2, qkv, dense, up, down in self.layers:
            heads = F.linear(norm1(x).half(), *qkv).float().view(n, length, 8, 192)
            q, k, v = heads.transpose(1, 2).chunk(3, dim=-1)
            # In full precision: this product overflows fp16.
            weight = self.turn(q) @ self.turn(k).transpose(-1, -2) / 8 + self.mask
            seen = (weight.softmax(dim=-1) @ v).transpose(1, 2).reshape(n, length, 512)
            wide = F.gelu(F.linear(norm2(x).half(), *up))
            x = x + F.linear(seen.half(), *dense).float()
            x = x + F.linear(wide, *down).float()
        return self.final(x)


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
        self.half = True  # fp16 for training, off for scoring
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
        size = SOFT + len(self.questions)
        allowed = torch.zeros(size, size, dtype=torch.bool)
        allowed[:, :SOFT] = True
        place, last, start = list(range(SOFT)), [], SOFT
        for q in asked:
            allowed[start : start + len(q), start : start + len(q)] = True
            place += range(SOFT, SOFT + len(q))
            start += len(q)
            last.append(start - 1)
        allowed &= torch.ones(size, size, dtype=torch.bool).tril()
        self.mask = torch.zeros(1, 1, size, size).masked_fill(~allowed, -1e9)
        self.place, self.last = torch.tensor(place)[None], last
        self.fast = HalfForward(lm.gpt_neox, self.place, self.mask)

    def forward(self, m: torch.Tensor | None, count: int = 0) -> torch.Tensor:
        """m = None leaves the soft prompt at zero, for the no-message control."""
        if m is None:
            soft = torch.zeros(count, SOFT, 512)
        else:
            soft = self.net(m).view(-1, SOFT, 512)
        if self.readout is not None:
            return self.readout(soft.flatten(1)).view(-1, 4, 16)
        x = torch.cat(
            [soft * self.scale, self.questions.expand(len(soft), -1, -1)], dim=1
        )
        if self.half:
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
    receiver.half = False  # full precision for every reported number
    guess = torch.cat([receiver(part).argmax(dim=2) for part in m.split(1024)])
    receiver.half = True
    right = guess == sub.slot_ids(messages)
    return {
        "exact": right.all(dim=1).double().mean().item(),
        "slots": right.double().mean(dim=0).tolist(),
    }


def fit_sender(sender: Sender, h: torch.Tensor, code: torch.Tensor, steps: int) -> None:
    """The alignment stage: match a given code on N sentences, with Adam."""
    sender.eval()  # no channel noise
    optimizer = torch.optim.Adam(sender.parameters(), lr=1e-3)
    for _ in range(steps):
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


def load_pair(tag: str, seed: int, with_lm: bool = True) -> tuple[Sender, Receiver]:
    state = torch.load(path(tag, seed))
    sender, receiver = Sender(), Receiver(seed if with_lm else None)
    sender.load_state_dict(state["sender"])
    receiver.load_state_dict(state["receiver"])
    return sender.eval().requires_grad_(False), receiver.requires_grad_(False)


def train(
    tag: str, seed: int, steps: int, anchors=None, with_lm: bool = True
) -> tuple[Sender, Receiver]:
    """Task stage. anchors = (messages, teacher code) first fits the sender to them."""
    torch.manual_seed(seed)
    start = time.perf_counter()
    h, slots = inputs(seed), sub.slot_ids(torch.arange(65536))
    train_ids, held = sub.split()
    sender, receiver = Sender(), Receiver(seed if with_lm else None)
    if anchors is not None:
        fit_sender(sender, h[anchors[0]], anchors[1], ALIGN_STEPS)
    params = [*sender.parameters(), *receiver.parameters()]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, total_steps=steps
    )
    sender.train()
    for step in range(1, steps + 1):
        ids = train_ids[torch.randint(0, len(train_ids), (BATCH,))]
        loss = loss_fn(receiver(sender(h[ids])), slots[ids])
        if anchors is not None:
            sender.eval()
            loss = loss + ANCHOR_WEIGHT * F.mse_loss(sender(h[anchors[0]]), anchors[1])
            sender.train()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        schedule.step()
        if step % 250 == 0:
            sender.eval()
            part = held[:1024]
            now = score(receiver, sender(h[part]), part)
            sender.train()
            print(
                f"{tag} s{seed} step {step} loss {loss.item():.4f} "
                f"exact {now['exact']:.4f} slots {[round(v, 3) for v in now['slots']]} "
                f"{time.perf_counter() - start:.0f}s",
                flush=True,
            )
    save_pair(tag, seed, sender, receiver)
    return sender.eval(), receiver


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
    parser.add_argument("what", choices=["time", "base"])
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--steps", type=int, default=3000)
    args = parser.parse_args()
    if args.what == "time":
        time_steps()
    if args.what == "base":
        train("base", args.seed, args.steps)


if __name__ == "__main__":
    main()
