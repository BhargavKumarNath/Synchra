"""Where everything lives. Every script gets its folders from here, so it runs from anywhere."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROWS = (
    ROOT / "results" / "rows"
)  # raw results, one JSON object per line. Only ever appended to
CHECKPOINTS = ROOT / "results" / "checkpoints"
FIGURES = ROOT / "docs" / "figures"
MODELS = ROOT / "hf_cache"  # public weights and texts: see scripts/fetch_assets.py
ACTIVATIONS = ROOT / "activations"  # cached states and trained adapters. Not in git
