"""Checks the documents: links resolve, no em dashes, and README numbers have a source.

uv run python scripts/check_docs.py
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "docs" / "record"  # kept as they were, with the paths of the time
NUMBER = re.compile(r"(?<![\w.,^])\d+(?:[.,]\d+)*%?")


def prose(text: str) -> str:
    """The text without code, link targets and addresses."""
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    return re.sub(r"`[^`]*`|https?://\S+", "", text)


def anchors(path: Path) -> set[str]:
    """The names that GitHub gives to the headings of a page."""
    heads = re.findall(r"^#+ (.+)$", path.read_text(), flags=re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in heads}


def broken_links(page: Path) -> list[str]:
    bad = []
    text = re.sub(r"```.*?```", "", page.read_text(), flags=re.DOTALL)
    for link in re.findall(r"\]\(([^)\s]+)\)", text):
        if link.startswith(("http", "mailto:")):
            continue
        name, _, part = link.partition("#")
        target = (page.parent / name).resolve() if name else page
        if not target.exists() or (part and part not in anchors(target)):
            bad.append(f"{page.relative_to(ROOT)}: broken link {link}")
    return bad


def main() -> None:
    skip = {".venv", ".git", "hf_cache", "node_modules", ".pytest_cache"}
    pages = [p for p in ROOT.rglob("*.md") if not skip & set(p.relative_to(ROOT).parts)]
    pages = [p for p in pages if p.parent != FROZEN or p.name == "README.md"]
    bad = [line for page in pages for line in broken_links(page)]
    bad += [
        f"{p.relative_to(ROOT)}: em dash" for p in pages if "\u2014" in p.read_text()
    ]

    docs = [p for p in pages if p.is_relative_to(ROOT / "docs")]
    known = {n for p in docs for n in NUMBER.findall(prose(p.read_text()))}
    found = set(NUMBER.findall(prose((ROOT / "README.md").read_text())))
    bad += [f"README.md: {n} is in no document" for n in sorted(found - known)]

    print(*bad, sep="\n")
    print(f"{len(pages)} pages, {len(found)} numbers in README.md, {len(bad)} problems")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
