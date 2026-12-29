"""Train many independent sender and receiver pairs at once on the GPU.

Same recipe as anchor_study.train (init, losses, schedule, stopping rule), with
the models stacked along a first dimension. Losses are summed over models and Adam
works per weight, so no model influences another. Finished models are frozen at
their first solved check and dropped from the stack.

Memory: the MPS allocator reserves 1 GB as soon as one buffer passes 10 MB, so
stacks stay at 8 models or fewer and evaluation runs in chunks.
"""

import gc

import torch
import torch.nn.functional as F
from torch import nn

from experiments.shared_codes import anchor_study as study
from experiments.shared_codes.receiver import Receiver


def linears(module: nn.Module) -> list[nn.Linear]:
    return [m for m in module.modules() if isinstance(m, nn.Linear)]


def forward(layers, h: torch.Tensor, last=None) -> torch.Tensor:
    """layers is a list of (weight, bias), either stacked or shared."""
    for i, (w, b) in enumerate(layers):
        h = torch.matmul(h, w) + b
        if i < len(layers) - 1:
            h = F.gelu(h)
    return h if last is None else last(h)


def release() -> None:
    """Hand cached GPU buffers back. Every new stack size would otherwise add more."""
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def one_cycle(steps: int, lr: float) -> list[dict]:
    """Learning rate and betas that OneCycleLR gives each step."""
    optimizer = torch.optim.AdamW([torch.zeros(1, requires_grad=True)], lr=lr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=steps
    )
    out = []
    for _ in range(steps):
        out.append({k: optimizer.param_groups[0][k] for k in ("lr", "betas")})
        optimizer.step()
        scheduler.step()
    return out


def train_batch(students: list[dict], device: str = "mps") -> list[tuple]:
    """students: job dicts plus a seed. The settings in study.SHARED must agree."""
    first = students[0]
    assert all(s[k] == first[k] for s in students for k in study.SHARED)
    data, k = first["data"], len(students)
    x_cpu, p_cpu = study.dataset(data)
    x_all, n_all = x_cpu.to(device), len(x_cpu)
    cdf = p_cpu.cumsum(0)

    modules = []
    for s in students:
        torch.manual_seed(s["seed"])
        modules.append((study.build_sender(s["hidden"]), Receiver(in_dim=study.WIDTH)))
    torch.manual_seed(sum((i + 1) * s["seed"] for i, s in enumerate(students)))

    def stack(which: int) -> list[tuple]:
        out = []
        for layer in zip(*(linears(pair[which]) for pair in modules)):
            w = torch.stack([m.weight.detach().T for m in layer]).to(device)
            b = torch.stack([m.bias.detach()[None] for m in layer]).to(device)
            out.append((w.requires_grad_(), b.requires_grad_()))
        return out

    send, recv = stack(0), stack(1)

    def encode(x: torch.Tensor) -> torch.Tensor:
        return forward(send, 2 * x - 1, torch.tanh)

    # Anchors, padded to one length with weights that average over the real ones.
    teach_send, teach_recv, _ = study.teacher(
        first["teacher_hidden"], data, first["teacher_seed"]
    )
    m_t = teach_send(x_cpu).to(device)
    ref = [
        (m.weight.T.to(device), m.bias[None].to(device)) for m in linears(teach_recv)
    ]
    counts = [s["count"] for s in students]
    has_anchors = max(counts) > 0
    pad = max(max(counts), 1)
    ids = torch.zeros(k, pad, dtype=torch.long)
    weight = torch.zeros(k, pad)
    for i, s in enumerate(students):
        ids[i, : s["count"]] = study.pick_anchors(data, s["count"], s["draw"])
        weight[i, : s["count"]] = 1 / max(s["count"], 1)
    ids, weight = ids.to(device), weight.to(device)
    sizes = torch.tensor(counts, device=device)[:, None]

    def anchor_loss() -> torch.Tensor:
        if first["mode"] == "code":
            gap = (encode(x_all[ids]) - m_t[ids]).square().mean(dim=2)
            return study.ANCHOR_WEIGHT * (gap * weight).sum()
        use, w = ids, weight
        if pad > 1024:  # minibatch of each student's own anchors
            pos = (torch.rand(len(ids), 1024, device=device) * sizes).long()
            use, w = ids.gather(1, pos), torch.full_like(pos, 1, dtype=torch.float)
            w = w / 1024
        x = x_all[use]
        loss = F.binary_cross_entropy_with_logits(
            forward(ref, encode(x)), x, reduction="none"
        )
        return (loss.mean(dim=2) * w).sum()

    def export(i: int) -> tuple:
        sender = study.build_sender(first["hidden"])
        receiver = Receiver(in_dim=study.WIDTH)
        for module, layers in ((sender, send), (receiver, recv)):
            for m, (w, b) in zip(linears(module), layers):
                m.weight.data = w[i].detach().T.cpu().contiguous()
                m.bias.data = b[i, 0].detach().cpu().clone()
        return (
            sender.eval().requires_grad_(False),
            receiver.eval().requires_grad_(False),
        )

    logs = [{"seed": s["seed"]} for s in students]
    if has_anchors:
        pre = torch.optim.Adam([p for pair in send for p in pair], lr=1e-2)
        for i in range(first["pre_steps"]):
            if i % 25 == 0:
                torch.mps.synchronize()
            loss = anchor_loss()
            pre.zero_grad()
            loss.backward()
            pre.step()
        for i, s in enumerate(students):
            if s["count"]:
                logs[i]["pre_code"] = export(i)[0](x_cpu)

    steps, lr = 20_000, 3e-3
    schedule = one_cycle(steps, lr)
    release()
    params = [p for pair in (*send, *recv) for p in pair]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, fused=True)
    alive = list(range(k))
    done: dict[int, tuple] = {}
    for step in range(1, steps + 1):
        optimizer.param_groups[0].update(schedule[step - 1])
        size = (len(alive), 1024)
        if data == "random":
            x = torch.randint(0, 2, (*size, 16), device=device).float()
        elif data == "markov":
            draw = torch.searchsorted(cdf, torch.rand(size, dtype=torch.float64))
            x = x_all[draw.clamp_max(n_all - 1).to(device)]
        else:
            x = x_all[torch.randint(0, n_all, size, device=device)]
        m = encode(x)
        y = forward(recv, m + study.SIGMA * torch.randn_like(m))
        loss = F.binary_cross_entropy_with_logits(y, x, reduction="none")
        loss = loss.mean(dim=(1, 2)).sum()
        if has_anchors:
            loss = loss + anchor_loss()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 25 == 0:  # do not let Python queue work far ahead of the GPU
            torch.mps.synchronize()
        if step % 1000:
            continue
        keep = []
        for i, who in enumerate(alive):
            with torch.no_grad():
                one = [[(w[i], b[i]) for w, b in part] for part in (send, recv)]
                right = [
                    ((forward(one[1], forward(one[0], 2 * x - 1, torch.tanh)) > 0) == x)
                    .all(dim=1)
                    .cpu()
                    for x in x_all.split(8192)
                ]
            right = torch.cat(right)
            own = 1.0 if right.all() else (right.double() @ p_cpu).item()
            if study.solved(own, data) or step == steps:
                done[who] = (*export(i), logs[who] | {"steps": step, "own": own})
            else:
                keep.append(i)
        if not keep:
            break
        if len(keep) < len(alive):
            index = torch.tensor(keep, device=device)
            old, state = params, optimizer.state
            params = [p.detach()[index].requires_grad_() for p in old]
            pairs = list(zip(params[::2], params[1::2]))
            send[:], recv[:] = pairs[: len(send)], pairs[len(send) :]
            optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, fused=True)
            for p, q in zip(params, old):
                optimizer.state[p] = {
                    name: v[index] if name != "step" else v
                    for name, v in state[q].items()
                }
            ids, weight, sizes = ids[index], weight[index], sizes[index]
            alive = [alive[i] for i in keep]
            del old, state
            release()
    release()
    return [done[i] for i in range(k)]
