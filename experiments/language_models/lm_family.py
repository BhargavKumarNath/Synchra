"""Experiment 16: the handoff of Experiment 13 between different families of models.

  pythia   Pythia-70m, GPT-NeoX architecture, 6 layers of 512   (from Experiment 13)
  distil   distilgpt2, GPT-2 architecture, 6 layers of 768, other text and tokenizer
  smol     SmolLM2-135M, Llama architecture, 30 layers of 576, a third tokenizer

Every student copies the code of the same teacher as before, Pythia-70m seed 3, on the
same sentences. So a new family joins without the others being trained again. For the
new families the language model is fixed and the seed changes the adapters only.

uv run python -m experiments.language_models.lm_family cache --model distil
uv run python -m experiments.language_models.lm_family train --model distil --seed 1 --count 128   # 0: no anchors
uv run python -m experiments.language_models.lm_family swap --model distil --seed 1                # everything finished
"""

import argparse
import functools
import json

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.pytorch_utils import Conv1D

from experiments import paths
from experiments.language_models import leftover
from experiments.language_models import lm_handoff as hand
from experiments.language_models import lm_substrate as sub

FOLDER = {"distil": "distilgpt2", "smol": "smollm2-135m"}
SEEDS = (1, 4, 6)
COUNTS = (64, 128, 256, 384, 512, 1024)
OWN = 20_000
STEPS = hand.STEPS
ROWS = paths.ROWS / "lm_family.jsonl"


@functools.lru_cache
def load_lm(model: str):
    lm = AutoModelForCausalLM.from_pretrained(
        sub.MODELS / FOLDER[model], dtype=torch.float32, attn_implementation="sdpa"
    )
    return lm.eval().requires_grad_(False)


@functools.lru_cache
def tokenizer(model: str):
    return AutoTokenizer.from_pretrained(sub.MODELS / FOLDER[model])


def value_tokens(model: str) -> torch.Tensor:
    ids = [
        [tokenizer(model).encode(" " + w) for w in words]
        for words in sub.SLOTS.values()
    ]
    assert all(len(i) == 1 for row in ids for i in row)
    return torch.tensor(ids).squeeze(-1)


@torch.no_grad()
def middle_states(model: str, middle: int) -> torch.Tensor:
    lm, tok, values = load_lm(model), tokenizer(model), value_tokens(model)
    first = tok.encode(" " + sub.TEMPLATE.format("Sarah", "red", "key", "kitchen"))
    ids, slots = torch.tensor(first).repeat(65536, 1), sub.slot_ids(torch.arange(65536))
    for s in range(4):
        ids[:, first.index(values[s, 0].item())] = values[s][slots[:, s]]
    base, kept = lm.base_model, []
    layers = base.h if model == "distil" else base.layers
    layers[middle - 1].register_forward_hook(
        lambda *a: kept.append((a[2][0] if isinstance(a[2], tuple) else a[2])[:, -1])
    )
    del layers[middle:]
    for part in ids.split(1024):
        base(part, use_cache=False)
    return torch.cat(kept)


@torch.no_grad()
def cache(model: str) -> None:
    """State after the middle layer at the last token, as in lm_substrate.py."""
    slots = sub.slot_ids(torch.arange(65536))
    middle = (
        AutoConfig.from_pretrained(sub.MODELS / FOLDER[model]).num_hidden_layers // 2
    )
    if not (sub.CACHE / f"{model}.pt").exists():
        torch.save(middle_states(model, middle), sub.CACHE / f"{model}.pt")
    # Can all four slots be read from the state? The same probe as before.
    h, (train, held) = inputs(model), sub.split()
    own = train[:OWN]
    x, new = (torch.cat([h[i], torch.ones(len(i), 1)], 1).double() for i in (own, held))
    y = F.one_hot(slots[own], 16).flatten(1).double()
    gram = x.T @ x + 1e-3 * torch.eye(x.shape[1], dtype=torch.float64)
    guess = new @ torch.linalg.solve(gram, x.T @ y)
    right = guess.view(-1, 4, 16).argmax(dim=2) == slots[held]
    row = {"kind": "probe", "model": model, "layer": middle}
    save(row | {"exact": right.all(dim=1).double().mean().item()})
    row = {"kind": "leftover", "model": model, "layer": middle}
    save(
        row | {"as is": leftover.share(h), "cleaned": leftover.share(leftover.clean(h))}
    )


@functools.lru_cache
def inputs(model: str) -> torch.Tensor:
    if model == "teacher":
        return hand.inputs(hand.TEACHER)
    h, own = torch.load(sub.CACHE / f"{model}.pt"), sub.split()[0]
    h = h - h[own].mean(dim=0)
    return h / h[own].std(dim=0)


class QuickLinear(torch.autograd.Function):
    """One plain bf16 product. Enough for these families, unlike for Pythia-70m:
    the gradient's cosine with the full precision one is above 0.999."""

    @staticmethod
    def forward(ctx, x, weight, transposed, bias):
        ctx.transposed = transposed
        return F.linear(x.to(torch.bfloat16), weight).float().add_(bias)

    @staticmethod
    def backward(ctx, grad):
        back = F.linear(grad.to(torch.bfloat16), ctx.transposed).float()
        return back, None, None, None


def quicken(lm: nn.Module) -> list:
    """Quick matrix products for every layer of any family."""
    changed = []
    for module in lm.base_model.modules():
        if not isinstance(module, nn.Linear | Conv1D):
            continue
        w = module.weight if isinstance(module, nn.Linear) else module.weight.T
        bias = torch.zeros(w.shape[0]) if module.bias is None else module.bias
        half = w.to(torch.bfloat16).contiguous()
        parts = (half, half.T.contiguous(), bias)
        changed.append((module, module.forward, parts))
    return changed


class Receiver(hand.Receiver):
    """As in Experiment 13, for any family. Same questions, same number of vectors."""

    def __init__(self, model: str) -> None:
        nn.Module.__init__(self)
        lm, tok = load_lm(model), tokenizer(model)
        self.size = lm.config.hidden_size
        self.net = nn.Sequential(
            nn.Linear(hand.WIDTH, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, hand.SOFT * self.size),
        )
        asked = [tok.encode(p) for p in hand.PROMPTS]
        table = lm.get_input_embeddings().weight
        self.frozen, self.quick = [lm], True
        self.scale = table.std().item()
        self.questions = table[torch.tensor([t for q in asked for t in q])]
        self.answers = lm.get_output_embeddings().weight[value_tokens(model)]
        self.mask, self.place, self.last = hand.layout([len(q) for q in asked])
        self.quick_parts = quicken(lm)

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        soft = self.net(m).view(-1, hand.SOFT, self.size) * self.scale
        x = torch.cat([soft, self.questions.expand(len(soft), -1, -1)], dim=1)
        for module, plain, parts in self.quick_parts:
            module.forward = (
                functools.partial(quick_product, parts) if self.quick else plain
            )
        out = self.frozen[0].base_model(
            inputs_embeds=x,
            attention_mask=self.mask.expand(len(x), -1, -1, -1),
            position_ids=self.place.expand(len(x), -1),
            use_cache=False,
        )
        at_end = out.last_hidden_state[:, self.last]
        return torch.einsum("bsd,svd->bsv", at_end, self.answers)


def quick_product(parts: tuple, x: torch.Tensor) -> torch.Tensor:
    return QuickLinear.apply(x, *parts)


def save(row: dict) -> None:
    with ROWS.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(row, flush=True)


def finished() -> set[tuple]:
    if not ROWS.exists():
        return set()
    rows = [json.loads(line) for line in ROWS.read_text().splitlines()]
    return {(r["kind"], r.get("from"), r.get("to"), r.get("count")) for r in rows}


def path(model: str, seed: int, count: int):
    return hand.CHECKPOINTS / f"family_{model}_n{count}_s{seed}.pt"


def loss_in_parts(receiver, m: torch.Tensor, truth: torch.Tensor, parts: int = 4):
    """hand.loss_fn(receiver(m), truth) with the same gradient, in a quarter of the
    memory: the large frozen model keeps the activations of one part at a time."""
    here, total = m.detach().requires_grad_(), 0.0
    for x, y in zip(here.chunk(parts), truth.chunk(parts), strict=True):
        loss = hand.loss_fn(receiver(x), y) * len(x) / len(m)
        loss.backward()  # adds to the receiver's gradient and to here.grad
        total += loss.item()
    # Has the value of the loss, and passes here.grad on to the sender.
    onward = (m * here.grad).sum()
    return onward + (total - onward).detach()


def train(model: str, seed: int, count: int) -> None:
    """The recipe of Experiment 13. count 0 is a pair that shares nothing."""
    torch.manual_seed(seed)
    h, slots = inputs(model), sub.slot_ids(torch.arange(65536))
    (train_ids, held), ids = sub.split(), hand.anchor_ids(count)
    sender, receiver = hand.Sender(h.shape[1]), Receiver(model)
    if count:
        teacher, _ = hand.load_pair("base", hand.TEACHER, receiver=False)
        with torch.no_grad():
            goal = teacher(inputs("teacher")[ids])
        hand.fit_sender(sender, h[ids], goal, hand.ALIGN_STEPS, decay=True)
    sender.train()

    def loss_of() -> torch.Tensor:
        batch = train_ids[torch.randint(0, len(train_ids), (hand.BATCH,))]
        if model == "smol":
            loss = loss_in_parts(receiver, sender(h[batch]), slots[batch])
        else:
            loss = hand.loss_fn(receiver(sender(h[batch])), slots[batch])
        if count:
            sender.eval()
            loss = loss + hand.ANCHOR_WEIGHT * F.mse_loss(sender(h[ids]), goal)
            sender.train()
        return loss

    def report() -> dict:
        sender.eval()
        now = hand.score(receiver, sender(h[held[:512]]), held[:512])
        sender.train()
        return now

    tag = f"family_{model}_n{count}"
    hand.fit(tag, seed, STEPS, [sender, receiver], loss_of, report)
    state = {"sender": sender.state_dict(), "receiver": receiver.net.state_dict()}
    torch.save(state, path(model, seed, count))
    (sub.CACHE / "restart" / f"{tag}_s{seed}.pt").unlink()


class Side:
    """One trained model: its states, its code and its receiver."""

    def __init__(self, model: str, seed: int, count: int) -> None:
        self.name = f"{model}{seed}"
        if model == "pythia":
            tag = f"n{count}" if count else "base"
            sender, self.receiver = hand.load_pair(tag, seed)
            self.h = hand.inputs(seed)
        else:
            self.h = inputs(model)
            if not path(model, seed, count).exists():
                return  # can still learn another side's code, but has none of its own
            state = torch.load(path(model, seed, count))
            sender = hand.Sender(self.h.shape[1])
            sender.load_state_dict(state["sender"])
            self.receiver = Receiver(model).requires_grad_(False)
            self.receiver.net.load_state_dict(state["receiver"])
        with torch.no_grad():
            self.code = sender.eval()(self.h)
        self.sender = sender

    @functools.cached_property
    def clean(self) -> torch.Tensor:
        return leftover.clean(self.h)

    @functools.cached_property
    def clean_code(self) -> torch.Tensor:
        with torch.no_grad():
            return self.sender(self.clean)


def swap(models: list[str], seed: int, size: int) -> None:
    """Every way for one pair of families to agree, in both directions."""
    held, done = sub.split()[1][:size], finished()
    for count in (0, *COUNTS):
        ready = [m == "pythia" and count in (0, 128, 256, 384) for m in models]
        ready = [
            r or (m != "pythia" and path(m, seed, count).exists())
            for r, m in zip(ready, models, strict=True)
        ]
        if not all(ready):
            continue
        sides = [Side(m, seed, count) for m in models]
        for a, b in (sides, sides[::-1]):

            def test(kind: str, m, n: int, a=a, b=b) -> None:
                if (kind, a.name, b.name, n) not in done:
                    row = {"kind": kind, "from": a.name, "to": b.name, "count": n}
                    row["held"] = size
                    save(row | hand.score(b.receiver, m()[held], held))

            if count:
                test("anchors first, own", lambda b=b: b.code, count)
                test("anchors first", lambda a=a: a.code, count)
                continue
            test("own", lambda b=b: b.code, 0)
            test("shuffled", lambda b=b: b.code[torch.arange(65536).roll(77)], 0)
            test("zero-shot swap", lambda a=a: a.code, 0)
            for n in COUNTS:
                ids = hand.anchor_ids(n)
                for kind in ("linear", "mlp"):
                    test(
                        f"bridge {kind}",
                        lambda a=a, b=b, kind=kind, ids=ids: hand.fit_bridge(
                            kind, a.code[ids], b.code[ids]
                        )(a.code),
                        n,
                    )
                test("late refit", lambda a=a, b=b, ids=ids: refit(a, b, ids, seed), n)
                test(
                    "late refit cleaned",
                    lambda a=a, b=b, ids=ids: refit(a, b, ids, seed, cleaned=True),
                    n,
                )


def send(model: str, partner: str, seed: int, size: int) -> None:
    """The late refits with this family as sender. It needs no training for that."""
    held, done = sub.split()[1][:size], finished()
    a, b = Side(model, seed, 0), Side(partner, seed, 0)
    for n in COUNTS:
        for kind in ("late refit", "late refit cleaned"):
            if (kind, a.name, b.name, n) not in done:
                m = refit(a, b, hand.anchor_ids(n), seed, cleaned="cleaned" in kind)
                row = {"kind": kind, "from": a.name, "to": b.name, "count": n}
                row["held"] = size
                save(row | hand.score(b.receiver, m[held], held))


def refit(a: Side, b: Side, ids: torch.Tensor, seed: int, cleaned: bool = False):
    """A new sender for a copies b's finished code from the shared sentences.

    cleaned: both sides first apply their own clean-up (Experiment 14).
    """
    torch.manual_seed(seed)
    sender = hand.Sender(a.h.shape[1])
    h, goal = (a.clean, b.clean_code) if cleaned else (a.h, b.code)
    hand.fit_sender(sender, h[ids], goal[ids], hand.ALIGN_STEPS, decay=True)
    with torch.no_grad():
        return sender(h)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["cache", "train", "swap", "send"])
    parser.add_argument("--model", choices=list(FOLDER))
    parser.add_argument("--partner", default="pythia")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--count", type=int, default=0)
    parser.add_argument("--held", type=int, default=2048)
    args = parser.parse_args()
    match args.what:
        case "cache":
            cache(args.model)
        case "train":
            train(args.model, args.seed, args.count)
        case "send":
            send(args.model, args.partner, args.seed, args.held)
        case "swap":
            swap([args.partner, args.model], args.seed, args.held)


if __name__ == "__main__":
    main()
