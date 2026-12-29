"""Experiment 17, a harder baseline added after the results: a speaker with a table.

An order-5 byte model (Witten-Bell smoothing) counted on the development summaries. Both sides
would need the same table. The number is its ideal code length, plus 9 bits for the length.

uv run python -m experiments.hash_until_heard.exp17_table
"""

import json
from collections import Counter, defaultdict
from math import log2

import pyarrow.parquet as pq

from experiments.hash_until_heard.data import stories
from experiments.paths import MODELS, ROWS
from experiments.rows import read
from huh.protocol import LENGTH_BITS

ORDER = 5


def count(texts: list[bytes]) -> tuple[dict, dict]:
    seen: dict[bytes, Counter] = defaultdict(Counter)
    for text in texts:
        for i in range(len(text)):
            for n in range(min(ORDER, i) + 1):
                seen[text[i - n : i]][text[i]] += 1
    return seen, {k: sum(c.values()) for k, c in seen.items()}


def cost(text: bytes, seen: dict, size: dict) -> float:
    bits = 0.0
    for i, byte in enumerate(text):
        p = 1 / 256
        for n in range(min(ORDER, i) + 1):
            past = text[i - n : i]
            if past in seen:
                kinds = len(seen[past])
                p = (seen[past][byte] + kinds * p) / (size[past] + kinds)
        bits -= log2(p)
    return bits


if __name__ == "__main__":
    done = {(r["i"], r["order"]) for r in read("huh_table")}
    table = pq.read_table(MODELS / "data" / "cnn_val.parquet")
    summaries = table["highlights"].to_pylist()
    lines = [" ".join(x.replace(" .", ".").split()).encode() for x in summaries]
    seen, size = count(lines)
    with (ROWS / "huh_table.jsonl").open("a") as file:
        for i, (_, message) in enumerate(stories("test", 48)):
            if (i, ORDER) in done:
                continue
            bits = LENGTH_BITS + cost(message.encode(), seen, size)
            row = {
                "i": i,
                "order": ORDER,
                "bytes": len(message.encode()),
                "contexts": len(seen),
            }
            file.write(json.dumps(row | {"bits": round(bits, 1)}) + "\n")
