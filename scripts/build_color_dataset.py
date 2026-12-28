"""Build the versioned colour-naming dataset.

Provenance of every row (recorded in the ``source`` column):

* ``original_fashion``   - the 8 colours from the original Fabriq AI CSV,
                           kept byte-for-byte in RGB value and name.
* ``css4``               - the 148 standard CSS4 named colours (via
                           Matplotlib's ``CSS4_COLORS``).  Names colliding
                           with an original colour are suffixed with
                           ``(web)``; rows whose RGB equals an original colour
                           are skipped as duplicates.
* ``fashion_extension``  - a small, explicitly curated set of common fashion
                           colour names missing from CSS4.

Run:  python scripts/build_color_dataset.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matplotlib.colors import CSS4_COLORS  # noqa: E402

from src.utils.helpers import hex_to_rgb  # noqa: E402

ORIGINAL_CSV = ROOT / "data" / "legacy" / "color_dataset_original.csv"
OUTPUT_CSV = ROOT / "src" / "color_analysis" / "color_dataset.csv"

# (name, hex) - deliberately small; values are commonly cited fashion colour
# references, reviewed for duplicates against the original + CSS4 rows.
FASHION_EXTENSIONS: list[tuple[str, str]] = [
    ("Charcoal", "#36454F"),
    ("Dusty Blue", "#6D8A96"),
    ("Terracotta", "#E2725B"),
    ("Emerald", "#50C878"),
    ("Wine", "#722F37"),
    ("Blush Pink", "#F4C2C2"),
    ("Mint Green", "#98FF98"),
    ("Camel", "#C19A6B"),
    ("Cream", "#FFFDD0"),
    ("Mustard", "#E1AD01"),
    ("Rust", "#B7410E"),
    ("Olive Green", "#708238"),
    ("Deep Plum", "#8E4585"),
    ("Apricot", "#FBCEB1"),
    ("Mocha", "#6F4E37"),
    ("Sand", "#D8C3A5"),
    ("Greige", "#B5A99A"),
]


def build_rows() -> list[dict]:
    rows: list[dict] = []
    names_seen: set[str] = set()
    rgb_seen: set[tuple[int, int, int]] = set()

    def add(name: str, rgb: tuple[int, int, int], source: str) -> None:
        key = name.strip().lower()
        if key in names_seen or rgb in rgb_seen:
            return
        names_seen.add(key)
        rgb_seen.add(rgb)
        rows.append(
            {
                "color_name": name,
                "r": rgb[0],
                "g": rgb[1],
                "b": rgb[2],
                "hex": f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}",
                "source": source,
            }
        )

    # 1. Original fashion colours (order + values preserved).
    with ORIGINAL_CSV.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            add(row["color_name"].strip(), (int(row["r"]), int(row["g"]), int(row["b"])), "original_fashion")

    original_names = {row["color_name"].strip().lower() for row in rows}

    # 2. CSS4 named colours, alphabetically for deterministic output.
    for css_name in sorted(CSS4_COLORS):
        rgb = hex_to_rgb(CSS4_COLORS[css_name])
        display = css_name.title()
        if display.strip().lower() in original_names:
            display = f"{display} (web)"
        add(display, rgb, "css4")

    # 3. Curated fashion extensions.
    for name, hex_value in FASHION_EXTENSIONS:
        add(name, hex_to_rgb(hex_value), "fashion_extension")

    return rows


def main() -> None:
    rows = build_rows()
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["color_name", "r", "g", "b", "hex", "source"])
        writer.writeheader()
        writer.writerows(rows)

    by_source: dict[str, int] = {}
    for row in rows:
        by_source[row["source"]] = by_source.get(row["source"], 0) + 1
    print(f"Wrote {len(rows)} colours to {OUTPUT_CSV.relative_to(ROOT)}")
    for source, count in sorted(by_source.items()):
        print(f"  {source:18s} {count}")


if __name__ == "__main__":
    main()
