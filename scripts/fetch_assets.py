"""Download the public language models and texts into hf_cache/, at fixed revisions.

    uv run python scripts/fetch_assets.py method   # SmolLM2-135M and the texts: about 0.35 GB
    uv run python scripts/fetch_assets.py huh      # Experiments 17 to 19: about 2 GB
    uv run python scripts/fetch_assets.py codes    # Experiments 13 to 16: about 1.7 GB

The experiments did not record revisions. These are the ones online on 29 December 2026. None of
the repositories had changed since January 2026, months before the first experiment, so they are
the files that the experiments used.
"""

import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

HERE = Path(__file__).resolve().parents[1] / "hf_cache"
MODELS = {  # folder: (repository, revision)
    "smollm2-135m": (
        "HuggingFaceTB/SmolLM2-135M",
        "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    ),
    "gpt2": ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e"),
    "qwen2.5-0.5b": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"),
    "distilgpt2": (
        "distilbert/distilgpt2",
        "2290a62682d06624634c1f46a6ad5be0f47f38aa",
    ),
    "seed1": (
        "EleutherAI/pythia-70m-seed1",
        "b92214180642ad85f91ccbfffcbf118ebcf2529f",
    ),
    "seed2": (
        "EleutherAI/pythia-70m-seed2",
        "9df96128bfe65ea5e7f1543f0c8ee707932df286",
    ),
    "seed3": (
        "EleutherAI/pythia-70m-seed3",
        "3b039e52757be58fe0f769bec63cf50254853f88",
    ),
    "seed4": (
        "EleutherAI/pythia-70m-seed4",
        "f525bf61a55437bf9166a77571f8e0c054215600",
    ),
    "seed5": (
        "EleutherAI/pythia-70m-seed5",
        "e27a605ee68762a318956435821ef7ac23c21199",
    ),
    "seed6": (
        "EleutherAI/pythia-70m-seed6",
        "b4e7ddaab555b55d9043c210510795ebb0787be1",
    ),
    "seed7": (
        "EleutherAI/pythia-70m-seed7",
        "17e376beb51f5fbf51a47d1e9368fdaa343fe498",
    ),
}
TEXTS = ("abisee/cnn_dailymail", "96df5e686bee6baa90b8bee7c28b81fa3fa6223d")
SPLITS = {
    "test": "3.0.0/test-00000-of-00001.parquet",
    "val": "3.0.0/validation-00000-of-00001.parquet",
}
GROUPS = {
    "method": ("smollm2-135m",),
    "huh": ("smollm2-135m", "gpt2", "qwen2.5-0.5b"),
    "codes": ("smollm2-135m", "distilgpt2", *(f"seed{n}" for n in range(1, 8))),
}


def model(folder: str) -> None:
    repository, revision = MODELS[folder]
    # The Pythia seeds only come as pytorch_model.bin. The others have safetensors too.
    weights = "pytorch_model.bin" if folder.startswith("seed") else "model.safetensors"
    snapshot_download(
        repository,
        revision=revision,
        local_dir=HERE / folder,
        allow_patterns=["*.json", "*.txt", weights],
        ignore_patterns=["onnx/*", "coreml/*"],
    )


def texts() -> None:
    repository, revision = TEXTS
    for split, name in SPLITS.items():
        target = HERE / "data" / f"cnn_{split}.parquet"
        if not target.exists():
            got = hf_hub_download(
                repository,
                name,
                repo_type="dataset",
                revision=revision,
                local_dir=HERE / "data",
            )
            Path(got).rename(target)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in GROUPS:
        sys.exit(__doc__)
    for name in GROUPS[sys.argv[1]]:
        print(name, flush=True)
        model(name)
    if sys.argv[1] != "codes":
        print("texts", flush=True)
        texts()
    print("ready in", HERE)
