"""Build the deterministic evaluation dataset used by ``scripts/evaluate.py``.

Outputs
-------
* ``data/eval/synthetic/images/*.png`` and ``data/eval/synthetic/manifest.json``
  - ground-truth colour clusters/area shares and pattern labels for synthetic
    fabric-like images (all generated here from fixed seeds; fully reproducible).
* ``data/eval/real/manifest.json`` and ``ATTRIBUTION.md``
  - 10 CC-licensed fabric photographs fetched from Openverse (Flickr sources)
    with author-assigned dominant-colour anchor and pattern annotation.

Run:  env -u PYTHONPATH .venv/bin/python scripts/make_eval_dataset.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "data" / "eval"
SYNTH = EVAL / "synthetic"
SYNTH_IMAGES = SYNTH / "images"
REAL = EVAL / "real"
SEED = 42

# Named colours from the legacy fashion palette (+ a couple of neutral extras).
ROSE = (183, 110, 121)
BURGUNDY = (128, 0, 32)
BEIGE = (210, 180, 140)
SAGE = (156, 175, 136)
LAVENDER = (181, 126, 220)
CHOCOLATE = (101, 67, 33)

WIDTH, HEIGHT = 512, 384


def _save(image: np.ndarray, name: str, fmt: str = "PNG", **kwargs) -> str:
    SYNTH_IMAGES.mkdir(parents=True, exist_ok=True)
    path = SYNTH_IMAGES / name
    Image.fromarray(image).save(path, format=fmt, **kwargs)
    return str(path.relative_to(SYNTH))


def _bands(colors_and_shares: list[tuple[tuple[int, int, int], float]], *, vertical: bool = True) -> np.ndarray:
    """Vertical (left-to-right) or horizontal (top-to-bottom) bands."""
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    shares = np.asarray([share for _rgb, share in colors_and_shares], dtype=np.float64)
    shares = shares / shares.sum()
    if vertical:
        edges = np.concatenate([[0], np.cumsum(np.round(shares * WIDTH).astype(int))])
        edges[-1] = WIDTH
        for ((_name, rgb), _share), start, end in zip(colors_and_shares, edges[:-1], edges[1:]):
            image[:, start:end] = rgb
    else:
        edges = np.concatenate([[0], np.cumsum(np.round(shares * HEIGHT).astype(int))])
        edges[-1] = HEIGHT
        for ((_name, rgb), _share), start, end in zip(colors_and_shares, edges[:-1], edges[1:]):
            image[start:end, :] = rgb
    return image


def _shaded_bands(
    entries: list[tuple[tuple[str, tuple[int, int, int]], float]],
    amplitudes: list[float],
) -> tuple[np.ndarray, list[tuple[tuple[str, tuple[int, int, int]], float]]]:
    """Vertical panels with a realistic linear lighting gradient inside each.

    Returns the image and the *measured* panel mean colours / pixel shares
    (the ground truth for clustering under shading).
    """
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float64)
    shares = np.asarray([share for _entry, share in entries], dtype=np.float64)
    shares = shares / shares.sum()
    edges = np.concatenate([[0], np.cumsum(np.round(shares * WIDTH).astype(int))])
    edges[-1] = WIDTH
    measured: list[tuple[tuple[str, tuple[int, int, int]], float]] = []
    for ((name, rgb), _share), amplitude, start, end in zip(entries, amplitudes, edges[:-1], edges[1:]):
        width = max(1, end - start)
        ramp = 1.0 + amplitude * np.linspace(-1.0, 1.0, width)
        block = np.clip(np.asarray(rgb, dtype=np.float64)[None, None, :] * ramp[None, :, None], 0, 255)
        image[:, start:end] = block
    image_u8 = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    for ((name, _rgb), _share), start, end in zip(entries, edges[:-1], edges[1:]):
        panel = image_u8[:, start:end]
        mean_rgb = tuple(int(round(v)) for v in panel.reshape(-1, 3).mean(axis=0))
        measured.append(((name, mean_rgb), (end - start) / float(WIDTH)))
    return image_u8, measured


def _gradient(c1: tuple[int, int, int], c2: tuple[int, int, int]) -> np.ndarray:
    t = np.linspace(0.0, 1.0, WIDTH)[None, :, None]
    row = (1.0 - t) * np.asarray(c1) + t * np.asarray(c2)
    return np.repeat(row, HEIGHT, axis=0).round().astype(np.uint8)


def _stripes(c1: tuple[int, int, int], c2: tuple[int, int, int], period: int) -> np.ndarray:
    image = np.full((HEIGHT, WIDTH, 3), c1, dtype=np.uint8)
    half = max(1, period // 2)
    for x in range(0, WIDTH, period):
        image[:, x : x + half] = c2
    return image


def _checker(c1: tuple[int, int, int], c2: tuple[int, int, int], cell: int) -> np.ndarray:
    image = np.full((HEIGHT, WIDTH, 3), c1, dtype=np.uint8)
    for y in range(0, HEIGHT, cell):
        for x in range(0, WIDTH, cell):
            if ((x // cell) + (y // cell)) % 2:
                image[y : y + cell, x : x + cell] = c2
    return image


def _quadrants(colors: list[tuple[int, int, int]]) -> np.ndarray:
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    half_h, half_w = HEIGHT // 2, WIDTH // 2
    image[:half_h, :half_w] = colors[0]
    image[:half_h, half_w:] = colors[1]
    image[half_h:, :half_w] = colors[2]
    image[half_h:, half_w:] = colors[3]
    return image


def _noise(base: tuple[int, int, int], sigma: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    data = np.full((HEIGHT, WIDTH, 3), base, dtype=np.float64)
    data += rng.normal(0.0, sigma, size=(HEIGHT, WIDTH, 1))
    return np.clip(np.rint(data), 0, 255).astype(np.uint8)


def build_synthetic() -> dict:
    SYNTH.mkdir(parents=True, exist_ok=True)
    if SYNTH_IMAGES.exists():
        shutil.rmtree(SYNTH_IMAGES)
    SYNTH_IMAGES.mkdir(parents=True, exist_ok=True)

    cluster_specs = [
        (
            "clusters_two_60_40",
            "Two-colour block: 60% dusty rose / 40% burgundy",
            [(("Dusty Rose", ROSE), 0.60), (("Burgundy", BURGUNDY), 0.40)],
            True,
        ),
        (
            "clusters_three_50_30_20",
            "Three-colour block: 50% dusty rose / 30% beige / 20% burgundy",
            [(("Dusty Rose", ROSE), 0.50), (("Beige", BEIGE), 0.30), (("Burgundy", BURGUNDY), 0.20)],
            True,
        ),
        (
            "clusters_four_40_30_20_10",
            "Four-colour block: 40% dusty rose / 30% beige / 20% sage / 10% burgundy",
            [
                (("Dusty Rose", ROSE), 0.40),
                (("Beige", BEIGE), 0.30),
                (("Sage Green", SAGE), 0.20),
                (("Burgundy", BURGUNDY), 0.10),
            ],
            True,
        ),
        (
            "clusters_five_equal",
            "Five-colour horizontal bands, 20% each",
            [
                (("Dusty Rose", ROSE), 0.20),
                (("Burgundy", BURGUNDY), 0.20),
                (("Beige", BEIGE), 0.20),
                (("Sage Green", SAGE), 0.20),
                (("Lavender", LAVENDER), 0.20),
            ],
            False,
        ),
        (
            "clusters_six_weighted",
            "Six-colour horizontal bands: 30/20/15/15/10/10%",
            [
                (("Dusty Rose", ROSE), 0.30),
                (("Beige", BEIGE), 0.20),
                (("Sage Green", SAGE), 0.15),
                (("Lavender", LAVENDER), 0.15),
                (("Chocolate Brown", CHOCOLATE), 0.10),
                (("Burgundy", BURGUNDY), 0.10),
            ],
            False,
        ),
    ]

    clusters_manifest = []
    for case_id, description, entries, vertical in cluster_specs:
        image = _bands(entries, vertical=vertical)
        file = _save(image, f"{case_id}.png")
        # Ground-truth shares from actual pixel counts (exact after band rounding).
        clusters_manifest.append(
            {
                "id": case_id,
                "file": file,
                "description": description,
                "width": WIDTH,
                "height": HEIGHT,
                "expected_cluster_count": len(entries),
                "k": min(8, len(entries) + 2),
                "clusters": [
                    {"name": name, "rgb": list(rgb), "share": share} for (name, rgb), share in entries
                ],
            }
        )

    # Shaded panels: same colour identity, varying lightness (clustering stress test).
    shaded_specs = [
        (
            "clusters_shaded_two_rose_beige",
            "Two shaded panels (dusty rose | beige) with ±12%/±10% lighting ramps",
            [(("Dusty Rose", ROSE), 0.50), (("Beige", BEIGE), 0.50)],
            [0.12, 0.10],
        ),
        (
            "clusters_shaded_three_rose_sage_burgundy",
            "Three shaded panels (rose | sage | burgundy) with ±10%/±12%/±10% lighting ramps",
            [(("Dusty Rose", ROSE), 0.45), (("Sage Green", SAGE), 0.35), (("Burgundy", BURGUNDY), 0.20)],
            [0.10, 0.12, 0.10],
        ),
    ]
    for case_id, description, entries, amplitudes in shaded_specs:
        image, measured = _shaded_bands(entries, amplitudes)
        file = _save(image, f"{case_id}.png")
        clusters_manifest.append(
            {
                "id": case_id,
                "file": file,
                "description": description,
                "width": WIDTH,
                "height": HEIGHT,
                "expected_cluster_count": len(measured),
                "k": 5,
                "clusters": [
                    {"name": name, "rgb": list(rgb), "share": round(share, 4)}
                    for (name, rgb), share in measured
                ],
            }
        )

    # Pattern benchmark (one or more acceptable labels where genuinely ambiguous).
    pattern_specs = [
        ("pattern_solid", "Solid dusty rose", _bands([(("Dusty Rose", ROSE), 1.0)]), ["solid or tonal"]),
        (
            "pattern_gradient",
            "Smooth shaded gradient from light dusty rose to deep burgundy",
            _gradient((214, 168, 172), (120, 66, 74)),
            ["solid or tonal"],
        ),
        ("pattern_stripes_wide", "Wide vertical stripes (period 64 px)", _stripes(ROSE, BURGUNDY, 64), ["periodic / geometric"]),
        ("pattern_stripes_medium", "Medium vertical stripes (period 24 px)", _stripes(ROSE, BURGUNDY, 24), ["periodic / geometric"]),
        ("pattern_stripes_narrow", "Narrow vertical stripes (period 8 px)", _stripes(ROSE, BURGUNDY, 8), ["periodic / geometric"]),
        ("pattern_checker_40", "Large checkerboard (40 px cells)", _checker(ROSE, BEIGE, 40), ["periodic / geometric"]),
        ("pattern_checker_12", "Small checkerboard (12 px cells)", _checker(ROSE, BEIGE, 12), ["periodic / geometric"]),
        ("pattern_two_tone", "Two flat colour blocks: dusty rose + beige", _bands([(("Dusty Rose", ROSE), 0.5), (("Beige", BEIGE), 0.5)]), ["multi-tone"]),
        ("pattern_quadrants", "Four colour blocks: rose, beige, sage, lavender", _quadrants([ROSE, BEIGE, SAGE, LAVENDER]), ["multi-tone"]),
        (
            "pattern_noise",
            "Sensor-like noise around a single dusty-rose colour",
            _noise(ROSE, 30.0, seed=SEED),
            ["solid or tonal", "subtle texture"],
        ),
    ]
    patterns_manifest = []
    for case_id, description, image, accepted in pattern_specs:
        file = _save(image, f"{case_id}.png")
        patterns_manifest.append(
            {
                "id": case_id,
                "file": file,
                "description": description,
                "accepted_patterns": accepted,
                "k": 5,
            }
        )

    manifest = {
        "generated_by": "scripts/make_eval_dataset.py",
        "seed": SEED,
        "size": {"width": WIDTH, "height": HEIGHT},
        "clusters": clusters_manifest,
        "patterns": patterns_manifest,
    }
    (SYNTH / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# Author annotations for the 10 real fabric photographs.  Anchors and pattern
# labels were assigned by visual inspection of each image before running the
# algorithm (anchor = approximate perceived dominant colour; tolerance ΔE00 ≤ 12).
REAL_ANNOTATIONS = [
    {
        "annotation_index": 1,
        "anchor_hex": "#8d96a3",
        "anchor_description": "muted blue-grey woven diamonds",
        "pattern": "periodic / geometric",
    },
    {
        "annotation_index": 2,
        "anchor_hex": "#a3b0b0",
        "anchor_description": "pale grey-teal soft folds",
        "pattern": "solid or tonal",
    },
    {
        "annotation_index": 3,
        "anchor_hex": "#6f8a5c",
        "anchor_description": "moss green plaid",
        "pattern": "periodic / geometric",
    },
    {
        "annotation_index": 4,
        "anchor_hex": "#4a6478",
        "anchor_description": "slate blue plaid with cream",
        "pattern": "periodic / geometric",
    },
    {
        "annotation_index": 5,
        "anchor_hex": "#1e8a78",
        "anchor_description": "teal-green fabric with fine gold stripes",
        "pattern": "periodic / geometric",
    },
    {
        "annotation_index": 6,
        "anchor_hex": "#cf5f86",
        "anchor_description": "floral print dominated by pink blossoms",
        "pattern": "multi-tone",
    },
    {
        "annotation_index": 7,
        "anchor_hex": "#747c88",
        "anchor_description": "blue-grey denim twill",
        "pattern": "subtle texture",
    },
    {
        "annotation_index": 8,
        "anchor_hex": "#d94e3f",
        "anchor_description": "wall of red/orange/pink silk fabrics",
        "pattern": "multi-tone",
    },
    {
        "annotation_index": 9,
        "anchor_hex": "#8b8178",
        "anchor_description": "warm taupe linen",
        "pattern": "subtle texture",
    },
    {
        "annotation_index": 10,
        "anchor_hex": "#d98fa4",
        "anchor_description": "pink and pale-blue striped linen",
        "pattern": "periodic / geometric",
    },
]


def build_real_manifest() -> dict:
    selected_path = REAL / "selected_raw.json"
    if not selected_path.exists():
        return {}
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    annotations = {item["annotation_index"]: item for item in REAL_ANNOTATIONS}
    entries = []
    for item in selected:
        index = item["annotation_index"]
        annotation = annotations[index]
        entries.append(
            {
                "id": Path(item["file"]).stem,
                "file": item["file"],
                "title": item["title"],
                "creator": item["creator"],
                "license": item["license"],
                "license_version": item["license_version"],
                "source": item["source"],
                "foreign_landing_url": item["foreign_landing_url"],
                "thumbnail_url": item["thumbnail"],
                "anchor_hex": annotation["anchor_hex"],
                "anchor_description": annotation["anchor_description"],
                "pattern": annotation["pattern"],
                "annotation_note": (
                    "Dominant-colour anchor and pattern label were assigned by the author "
                    "from visual inspection; anchors are approximate (tolerance ΔE00 ≤ 12)."
                ),
            }
        )
    manifest = {
        "generated_by": "scripts/make_eval_dataset.py",
        "source": "Openverse API (thumbnails served by Flickr); 10 CC-licensed fabric photographs",
        "annotations": "author-assigned dominant-colour anchors and pattern labels (approximate, n=10)",
        "images": entries,
    }
    (REAL / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Real-image evaluation set — attribution",
        "",
        "These ten fabric photographs are used only as a small, openly licensed evaluation set.",
        "Each image was fetched via the Openverse API (thumbnail links hosted by Flickr) and is",
        "redistributed here unmodified apart from the thumbnail size supplied by the source.",
        "Colour anchors and pattern labels in `manifest.json` are the author's visual annotations.",
        "",
        "| File | Title | Creator | License | Source page |",
        "|---|---|---|---|---|",
    ]
    for entry in entries:
        lines.append(
            f"| `{entry['file']}` | {entry['title']} | {entry['creator']} | "
            f"{entry['license']} {entry['license_version']} | {entry['foreign_landing_url']} |"
        )
    lines.append("")
    (REAL / "ATTRIBUTION.md").write_text("\n".join(lines), encoding="utf-8")
    return manifest


def main() -> None:
    synthetic = build_synthetic()
    real = build_real_manifest()
    print(
        f"Synthetic cases: {len(synthetic['clusters'])} cluster cases, "
        f"{len(synthetic['patterns'])} pattern cases -> {SYNTH}"
    )
    print(f"Real images: {len(real.get('images', []))} -> {REAL}")
    print(f"Legacy sample image: {ROOT / 'data' / 'sample_images' / 'fabric.png'}")


if __name__ == "__main__":
    main()
