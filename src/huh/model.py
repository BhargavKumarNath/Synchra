"""The listener's language model, made fast enough to follow thousands of stories at once."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from huh.protocol import STEP, WORD

# Filled by scripts/fetch_assets.py. HUH_MODELS names another folder.
HF = Path(os.environ.get("HUH_MODELS", Path(__file__).parents[2] / "hf_cache"))
MODELS = {  # name: (folder, id of the token that starts a text)
    "gpt2": ("gpt2", 50256),
    "smol": ("smollm2-135m", 0),
    "smol360": ("smollm2-360m", 0),
    "qwen": ("qwen2.5-0.5b", 151643),
}
LONGEST = 24  # bytes of the longest token that is used
CONTEXT = 900  # tokens of context at most, so that GPT-2 with its 1,024 places has room


def byte_values() -> dict[str, int]:
    """The table that byte level tokenizers use to write bytes as printable characters."""
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    other = [b for b in range(256) if b not in plain]
    return {chr(b): b for b in plain} | {chr(256 + i): b for i, b in enumerate(other)}


FAMILY: dict = {}  # set while stories are read: where the context ends and who the ancestors are


def family_attention(module, query, key, value, mask, scaling=None, **kwargs):
    """Every story looks at the context and at its own ancestors, and at nothing else.

    All stories sit in one long sequence. Plain attention with a mask gives the same result, but
    compares each story with thousands of unrelated ones.
    """
    if not FAMILY:
        return ALL_ATTENTION_FUNCTIONS["sdpa"](
            module, query, key, value, mask, **kwargs
        )
    fixed, rows, empty = FAMILY["fixed"], FAMILY["rows"], FAMILY["empty"]
    groups = query.shape[1] // key.shape[1]
    q, k, v = query[0], key[0], value[0]
    k_far, v_far = (x[:, :fixed].repeat_interleave(groups, 0) for x in (k, v))
    k_own, v_own = (x[:, rows].repeat_interleave(groups, 0) for x in (k, v))
    far = q @ k_far.transpose(1, 2)  # heads, stories, context
    own = (k_own @ q[..., None])[..., 0].masked_fill(empty, -torch.inf)
    scale = scaling if scaling is not None else q.shape[-1] ** -0.5
    weight = (torch.cat([far, own], -1).float() * scale).softmax(-1).to(q.dtype)
    out = weight[..., :fixed] @ v_far + (weight[..., None, fixed:] @ v_own)[..., 0, :]
    return out.transpose(0, 1)[None], None


ALL_ATTENTION_FUNCTIONS.register("family", family_attention)


class Cache:
    """The cache interface that the models call. Room is taken once, so growing does not copy."""

    is_compileable = False

    def __init__(self, layers: int, room: int):
        self.keys, self.values = [None] * layers, [None] * layers
        self.room, self.used = room, 0

    def update(self, keys, values, layer_idx, *args, **kwargs):
        i, end = layer_idx, self.used + keys.shape[-2]
        if self.keys[i] is None:
            shape = (*keys.shape[:2], self.room, keys.shape[-1])
            self.keys[i], self.values[i] = (
                keys.new_zeros(shape),
                values.new_zeros(shape),
            )
        self.keys[i][:, :, self.used : end] = keys
        self.values[i][:, :, self.used : end] = values
        return self.keys[i][:, :, :end], self.values[i][:, :, :end]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.used

    def keep(self, rows: torch.Tensor) -> None:
        for store in (*self.keys, *self.values):
            store[:, :, : len(rows)] = store[:, :, rows]
        self.used = len(rows)


class Mind:
    """A language model with what it needs to test hashes: the bytes of every token."""

    def __init__(self, name: str):
        folder, self.start = MODELS[name]
        self.name = name
        self.lm = AutoModelForCausalLM.from_pretrained(
            HF / folder, dtype=torch.bfloat16, attn_implementation="family"
        ).eval()
        self.places = self.lm.config.max_position_embeddings
        self.tok = Tokenizer.from_file(str(HF / folder / "tokenizer.json"))
        size = self.lm.config.vocab_size
        special = set(self.tok.get_added_tokens_decoder())
        table, self.bytes = byte_values(), [b""] * size
        for i in range(size):
            piece = None if i in special else self.tok.id_to_token(i)
            if piece and all(c in table for c in piece) and len(piece) <= LONGEST:
                self.bytes[i] = bytes(table[c] for c in piece)
        self.length = np.array([len(b) for b in self.bytes], dtype=np.int32)
        self.banned = torch.from_numpy(self.length == 0)
        # part[k][t] is the rolling hash of the first k bytes of token t
        self.part = np.zeros((LONGEST + 1, size), dtype=np.uint64)
        for t, b in enumerate(self.bytes):
            h = 0
            for k, byte in enumerate(b, 1):
                h = (h * STEP + byte + 1) % WORD
                self.part[k, t] = h
        self.power = np.array(
            [pow(STEP, k, WORD) for k in range(LONGEST + 1)], dtype=np.uint64
        )

    def ids(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    @torch.no_grad()
    def before(self, context: str) -> list[int]:
        return [self.start, *self.ids(context)[-CONTEXT:]]

    @torch.no_grad()
    def surprise(self, context: str, text: str) -> np.ndarray:
        """Bits of surprise per token: the ideal code length if both sides had this model."""
        before, after = self.before(context), self.ids(text)
        logits = self.lm(torch.tensor([before + after])).logits[0, len(before) - 1 : -1]
        logits = logits.float().masked_fill(self.banned, -torch.inf)
        return -logits.log_softmax(-1)[range(len(after)), after].numpy() / np.log(2)


@lru_cache(maxsize=1)
def mind(name: str) -> Mind:
    return Mind(name)
