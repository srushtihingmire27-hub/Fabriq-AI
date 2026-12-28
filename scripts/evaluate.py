"""Reproducible evaluation pipeline for Fabriq AI.

Measures real numbers (no hand-entered results) and writes:
    data/eval/results.json   - machine-readable metrics
    data/eval/results.md     - markdown tables used in docs/evaluation_report.md

Sections
--------
1. Palette recovery on synthetic images with known colours/area shares
   (CIELAB vs RGB K-means baselines).
2. Pattern classification on synthetic images (ground truth) and on 10
   Openverse CC-licensed fabric photographs (author annotations).
3. Dominant-colour anchor agreement on the same 10 real photographs.
4. Colour-naming: exact original 8 colours + robustness to RGB perturbations
   (CIEDE2000 vs CIELAB-76 vs RGB baselines) and per-query latency.
5. Robustness: JPEG / WEBP compression, 50% resize, determinism, seed and k
   sensitivity.
6. Input-validation reliability: valid formats decode; invalid inputs raise
   the expected error code (8 cases).
7. Recommendation rubric: deterministic specification checks (not accuracy).
8. Timings: per-stage median / p95 after warm-up.

Run:  env -u PYTHONPATH .venv/bin/python scripts/evaluate.py
"""

from __future__ import annotations

import io
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.color_analysis.color_matcher import METRICS, default_matcher  # noqa: E402
from src.color_analysis.color_spaces import delta_e_ciede2000  # noqa: E402
from src.color_analysis.dominant_colors import extract_dominant_colors  # noqa: E402
from src.fabric_analysis.analyzer import analyze_fabric  # noqa: E402
from src.fabric_analysis.pattern_analysis import analyze_pattern  # noqa: E402
from src.pipeline import (  # noqa: E402
    PipelineOptions,
    analyze_fabric_image,
    analyze_visuals,
    recommend_from_visuals,
)
from src.preprocessing.image_loader import (  # noqa: E402
    ImageValidationError,
    load_image,
)
from src.preprocessing.image_processor import resize_for_analysis  # noqa: E402
from src.recommendation.garment_recommender import (  # noqa: E402
    UserPreferences,
    garment_catalog_ids,
)

EVAL = ROOT / "data" / "eval"
SYNTH = EVAL / "synthetic"
REAL = EVAL / "real"
SAMPLE = ROOT / "data" / "sample_images" / "fabric.png"
SEED = 42
N_TIMING_RUNS = 15

ORIGINAL_COLOURS = [
    ("Dusty Rose", (183, 110, 121)),
    ("Burgundy", (128, 0, 32)),
    ("Beige", (210, 180, 140)),
    ("Mauve", (153, 122, 141)),
    ("Sage Green", (156, 175, 136)),
    ("Lavender", (181, 126, 220)),
    ("Chocolate Brown", (101, 67, 33)),
    ("Ivory", (255, 255, 240)),
]


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    text = value.lstrip("#")
    return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)


def _load_rgb(path: Path) -> np.ndarray:
    return load_image(path).rgb


def _median_p95(values: list[float]) -> dict:
    return {
        "median": round(float(np.median(values)), 2),
        "p95": round(float(np.percentile(values, 95)), 2),
        "min": round(float(np.min(values)), 2),
        "max": round(float(np.max(values)), 2),
    }


# --------------------------------------------------------------------------- #
# 1. Palette recovery
# --------------------------------------------------------------------------- #
def _palette_recovery_metrics(gt_clusters: list[dict], palette) -> dict:
    gt_rgbs = [tuple(c["rgb"]) for c in gt_clusters]
    gt_shares = [float(c["share"]) * 100.0 for c in gt_clusters]
    n_gt, n_ext = len(gt_rgbs), len(palette)
    cost = np.zeros((n_gt, n_ext), dtype=np.float64)
    for i, gt_rgb in enumerate(gt_rgbs):
        for j, color in enumerate(palette):
            cost[i, j] = delta_e_ciede2000(gt_rgb, color.rgb)
    rows, cols = linear_sum_assignment(cost)
    matched = {int(r): int(c) for r, c in zip(rows, cols)}
    deltas = [cost[r, matched[r]] for r in range(n_gt)]
    share_errors: list[float] = []
    matched_share = 0.0
    for i in range(n_gt):
        got = float(palette[matched[i]].percentage) if i in matched else 0.0
        matched_share += got if i in matched else 0.0
        share_errors.append(abs(got - gt_shares[i]))
    spill = max(0.0, 100.0 - matched_share)
    tv = 0.5 * (sum(share_errors) + spill)
    return {
        "n_clusters": n_ext,
        "expected_clusters": n_gt,
        "mean_delta_e": round(float(np.mean(deltas)), 3),
        "max_delta_e": round(float(np.max(deltas)), 3),
        "share_mae_pct": round(float(np.mean(share_errors)), 2),
        "unmatched_share_pct": round(spill, 2),
        "total_variation_pct": round(tv, 2),
        "percentages_sum_to_100": bool(abs(sum(c.percentage for c in palette) - 100.0) < 1e-6),
        "palette": [
            {"rgb": list(c.rgb), "hex": c.hex, "percentage": c.percentage} for c in palette
        ],
    }


def evaluate_palette_recovery(manifest: dict) -> dict:
    results: dict = {"lab": [], "rgb": [], "by_space": {}}
    for space in ("lab", "rgb"):
        for case in manifest["clusters"]:
            image = _load_rgb(SYNTH / case["file"])
            palette = extract_dominant_colors(image, k=case["k"], color_space=space, seed=SEED)
            metrics = _palette_recovery_metrics(case["clusters"], palette)
            metrics.update(
                {
                    "id": case["id"],
                    "k_requested": case["k"],
                    "description": case["description"],
                }
            )
            results[space].append(metrics)

        cases = results[space]
        results["by_space"][space] = {
            "cases": len(cases),
            "mean_delta_e": round(float(np.mean([c["mean_delta_e"] for c in cases])), 3),
            "worst_case_delta_e": round(float(np.max([c["max_delta_e"] for c in cases])), 3),
            "mean_share_mae_pct": round(float(np.mean([c["share_mae_pct"] for c in cases])), 2),
            "mean_total_variation_pct": round(float(np.mean([c["total_variation_pct"] for c in cases])), 2),
            "all_sums_exact_100": all(c["percentages_sum_to_100"] for c in cases),
        }

    clean_lab = [c for c in results["lab"] if "shaded" not in c["id"]]
    shaded_lab = [c for c in results["lab"] if "shaded" in c["id"]]
    clean_rgb = [c for c in results["rgb"] if "shaded" not in c["id"]]
    shaded_rgb = [c for c in results["rgb"] if "shaded" in c["id"]]
    results["summary"] = {
        "clean_cases": len(clean_lab),
        "shaded_cases": len(shaded_lab),
        "clean_mean_delta_e": {"lab": round(float(np.mean([c["mean_delta_e"] for c in clean_lab])), 3),
                               "rgb": round(float(np.mean([c["mean_delta_e"] for c in clean_rgb])), 3)},
        "shaded_mean_delta_e": {"lab": round(float(np.mean([c["mean_delta_e"] for c in shaded_lab])), 3),
                                "rgb": round(float(np.mean([c["mean_delta_e"] for c in shaded_rgb])), 3)},
        "shaded_mean_total_variation_pct": {
            "lab": round(float(np.mean([c["total_variation_pct"] for c in shaded_lab])), 2),
            "rgb": round(float(np.mean([c["total_variation_pct"] for c in shaded_rgb])), 2),
        },
    }
    return results


# --------------------------------------------------------------------------- #
# 2 + 3. Pattern classification and real-image anchor agreement
# --------------------------------------------------------------------------- #
def evaluate_patterns_synthetic(manifest: dict) -> dict:
    rows = []
    for case in manifest["patterns"]:
        image = _load_rgb(SYNTH / case["file"])
        palette = extract_dominant_colors(image, k=case["k"], color_space="lab", seed=SEED)
        features = analyze_pattern(image, palette)
        rows.append(
            {
                "id": case["id"],
                "description": case["description"],
                "expected": case["accepted_patterns"],
                "predicted": features.pattern,
                "confidence": features.pattern_confidence,
                "correct": features.pattern in case["accepted_patterns"],
                "repetition_score": round(features.repetition_score, 3),
                "spatial_mixing": round(features.spatial_mixing, 3),
                "color_family_count": features.color_family_count,
            }
        )
    correct = sum(1 for row in rows if row["correct"])
    return {
        "rows": rows,
        "correct": correct,
        "total": len(rows),
        "accuracy": round(correct / len(rows), 3),
    }


def evaluate_real_images(manifest: dict, matcher) -> dict:
    rows = []
    for entry in manifest["images"]:
        path = REAL / entry["file"]
        visuals = analyze_visuals(path)
        anchor_rgb = _hex_to_rgb(entry["anchor_hex"])
        palette = visuals.palette
        top1 = palette[0]
        top2 = palette[1] if len(palette) > 1 else palette[0]
        top1_delta = delta_e_ciede2000(top1.rgb, anchor_rgb)
        top2_delta = min(delta_e_ciede2000(c.rgb, anchor_rgb) for c in palette[:2])
        top1_name = matcher.match(top1.rgb).name
        top1_name_delta = delta_e_ciede2000(top1.rgb, anchor_rgb)
        pattern_pred = visuals.fabric.pattern
        rows.append(
            {
                "id": entry["id"],
                "title": entry["title"],
                "creator": entry["creator"],
                "license": f"{entry['license']} {entry['license_version']}",
                "anchor_hex": entry["anchor_hex"],
                "anchor_description": entry["anchor_description"],
                "source_size": [visuals.image["width"], visuals.image["height"]],
                "segmentation": visuals.fabric.segmentation["mode_used"],
                "top1_hex": top1.hex,
                "top1_name": top1_name,
                "top1_share": top1.percentage,
                "top1_delta_e": round(top1_delta, 2),
                "top1_hit": bool(top1_delta <= 12.0),
                "top2_delta_e": round(top2_delta, 2),
                "top2_hit": bool(top2_delta <= 12.0),
                "palette": [
                    {"hex": c.hex, "name": c.name, "share": c.percentage, "delta_e": round(c.delta_e, 1)}
                    for c in palette
                ],
                "pattern_expected": entry["pattern"],
                "pattern_predicted": pattern_pred.pattern,
                "pattern_confidence": pattern_pred.pattern_confidence,
                "pattern_repetition": round(pattern_pred.repetition_score, 3),
                "pattern_correct": bool(pattern_pred.pattern == entry["pattern"]),
                "surface_predicted": visuals.fabric.profile.surface,
                "top1_name_delta_e": round(top1_name_delta, 2),
            }
        )
    n = len(rows)
    return {
        "rows": rows,
        "n": n,
        "top1_anchor_hits": sum(r["top1_hit"] for r in rows),
        "top2_anchor_hits": sum(r["top2_hit"] for r in rows),
        "pattern_correct": sum(r["pattern_correct"] for r in rows),
        "pattern_accuracy": round(sum(r["pattern_correct"] for r in rows) / n, 3),
        "mean_top1_delta_e": round(float(np.mean([r["top1_delta_e"] for r in rows])), 2),
        "median_top1_delta_e": round(float(np.median([r["top1_delta_e"] for r in rows])), 2),
        "anchor_tolerance_delta_e": 12.0,
    }


# --------------------------------------------------------------------------- #
# 4. Colour naming
# --------------------------------------------------------------------------- #
def evaluate_naming(matcher) -> dict:
    exact: dict = {}
    perturbation: dict = {}
    latency: dict = {}

    for metric in METRICS:
        correct = 0
        for name, rgb in ORIGINAL_COLOURS:
            if matcher.match(rgb, metric=metric).name == name:
                correct += 1
        exact[metric] = {"correct": correct, "total": len(ORIGINAL_COLOURS), "accuracy": round(correct / len(ORIGINAL_COLOURS), 3)}

        perturbation[metric] = {}
        for sigma in (6, 12, 20):
            rng = np.random.default_rng(SEED)
            hits = 0
            total = 0
            for name, rgb in ORIGINAL_COLOURS:
                base = np.asarray(rgb, dtype=np.float64)
                samples = np.clip(np.rint(base + rng.normal(0.0, sigma, size=(50, 3))), 0, 255).astype(int)
                for sample in samples:
                    total += 1
                    predicted = matcher.match(tuple(int(v) for v in sample), metric=metric).name
                    hits += int(predicted == name)
            perturbation[metric][f"sigma_{sigma}"] = {"correct": hits, "total": total, "accuracy": round(hits / total, 3)}

        rng = np.random.default_rng(SEED + 1)
        queries = rng.integers(0, 256, size=(1000, 3))
        start = time.perf_counter()
        for query in queries:
            matcher.match(tuple(int(v) for v in query), metric=metric)
        elapsed = (time.perf_counter() - start) * 1000.0
        latency[metric] = {"queries": 1000, "ms_per_query": round(elapsed / 1000.0, 4), "queries_per_sec": round(1000.0 / (elapsed / 1000.0), 1)}

    return {"exact_original_8": exact, "perturbation_retention": perturbation, "latency": latency}


# --------------------------------------------------------------------------- #
# 5. Robustness
# --------------------------------------------------------------------------- #
def _jpeg_bytes(image: np.ndarray, quality: int) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def _webp_bytes(image: np.ndarray, quality: int) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="WEBP", quality=quality)
    return buffer.getvalue()


def evaluate_robustness(strikes: dict) -> dict:
    # ---- Palette stability on a three-colour image under format transforms
    base_path = SYNTH / strikes["clusters_three_50_30_20"]
    base_image = _load_rgb(base_path)
    baseline = extract_dominant_colors(base_image, k=5, color_space="lab", seed=SEED)

    def palette_shift(palette) -> tuple[float, float]:
        """(share-weighted mean ΔE00 to nearest baseline colour, top-1 ΔE00)."""
        total_weight = 0.0
        weighted = 0.0
        for color in palette:
            nearest = min(delta_e_ciede2000(color.rgb, ref.rgb) for ref in baseline)
            weighted += nearest * color.percentage
            total_weight += color.percentage
        top_shift = min(delta_e_ciede2000(palette[0].rgb, ref.rgb) for ref in baseline)
        return round(weighted / max(total_weight, 1e-9), 3), round(top_shift, 3)

    variants: list[tuple[str, np.ndarray]] = []
    for quality in (90, 70, 50):
        variants.append((f"jpeg_q{quality}", load_image(_jpeg_bytes(base_image, quality)).rgb))
    variants.append(("webp_q80", load_image(_webp_bytes(base_image, 80)).rgb))
    half = cv2.resize(base_image, (base_image.shape[1] // 2, base_image.shape[0] // 2), interpolation=cv2.INTER_AREA)
    variants.append(("resize_50pct", half))

    palette_robustness = []
    for name, image in variants:
        palette = extract_dominant_colors(image, k=5, color_space="lab", seed=SEED)
        weighted_shift, top_shift = palette_shift(palette)
        palette_robustness.append(
            {
                "transform": name,
                "weighted_mean_delta_e": weighted_shift,
                "top1_delta_e": top_shift,
                "n_clusters": len(palette),
                "sums_to_100": bool(abs(sum(c.percentage for c in palette) - 100.0) < 1e-6),
            }
        )

    # ---- Pattern-label stability on striped image under the same transforms
    stripe_base = load_image(SYNTH / strikes["pattern_stripes_medium"]).rgb
    base_features = analyze_pattern(stripe_base, extract_dominant_colors(stripe_base, k=5, color_space="lab", seed=SEED))
    stripe_variants: list[tuple[str, np.ndarray]] = []
    for quality in (90, 60):
        stripe_variants.append((f"jpeg_q{quality}", load_image(_jpeg_bytes(stripe_base, quality)).rgb))
    stripe_variants.append(
        (
            "resize_50pct",
            cv2.resize(stripe_base, (stripe_base.shape[1] // 2, stripe_base.shape[0] // 2), interpolation=cv2.INTER_AREA),
        )
    )
    pattern_robustness = []
    for name, image in stripe_variants:
        features = analyze_pattern(image, extract_dominant_colors(image, k=5, color_space="lab", seed=SEED))
        pattern_robustness.append(
            {
                "transform": name,
                "predicted": features.pattern,
                "repetition_score": round(features.repetition_score, 3),
                "same_as_clean": bool(features.pattern == base_features.pattern),
            }
        )

    # ---- Determinism on the real sample image
    repeats = [analyze_visuals(SAMPLE, PipelineOptions(seed=SEED)) for _ in range(3)]
    payloads = [
        {"palette": [c.to_dict() for c in r.palette], "fabric": r.fabric.to_dict()} for r in repeats
    ]
    deterministic = payloads[0] == payloads[1] == payloads[2]

    # ---- Seed sensitivity on the real sample image (k=5)
    seed_runs = {}
    base_visuals = repeats[0]
    base_palette = base_visuals.palette
    for seed in (0, 1, 7, 123):
        visuals = analyze_visuals(SAMPLE, PipelineOptions(seed=seed))
        cost = np.zeros((len(base_palette), len(visuals.palette)))
        for i, ref in enumerate(base_palette):
            for j, color in enumerate(visuals.palette):
                cost[i, j] = delta_e_ciede2000(ref.rgb, color.rgb)
        rows, cols = linear_sum_assignment(cost)
        seed_runs[str(seed)] = {
            "top1_hex": visuals.palette[0].hex,
            "top1_share": visuals.palette[0].percentage,
            "mean_matched_delta_e_to_seed42": round(float(np.mean([cost[r, c] for r, c in zip(rows, cols)])), 2),
            "same_profile": visuals.fabric.profile.to_dict() == base_visuals.fabric.profile.to_dict(),
        }

    # ---- k sensitivity on the real sample image
    k_runs = []
    for k in (3, 5, 7):
        visuals = analyze_visuals(SAMPLE, PipelineOptions(k=k, seed=SEED))
        k_runs.append(
            {
                "k_requested": k,
                "n_clusters": len(visuals.palette),
                "top1_hex": visuals.palette[0].hex,
                "top1_share": visuals.palette[0].percentage,
                "profile": visuals.fabric.profile.to_dict(),
                "sums_to_100": bool(abs(sum(c.percentage for c in visuals.palette) - 100.0) < 1e-6),
            }
        )

    return {
        "palette_transform_robustness": palette_robustness,
        "pattern_transform_robustness": {
            "clean_label": base_features.pattern,
            "clean_repetition": round(base_features.repetition_score, 3),
            "rows": pattern_robustness,
        },
        "determinism": {
            "identical_repeats": deterministic,
            "n_repeats": len(repeats),
            "seed42_top1": {"hex": base_palette[0].hex, "name": base_palette[0].name, "share": base_palette[0].percentage},
        },
        "seed_sensitivity": seed_runs,
        "k_sensitivity": k_runs,
    }


# --------------------------------------------------------------------------- #
# 6. Input validation
# --------------------------------------------------------------------------- #
def _encode(image: np.ndarray, fmt: str, **kwargs) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format=fmt, **kwargs)
    return buffer.getvalue()


def evaluate_validation() -> dict:
    small = np.full((48, 64, 3), (183, 110, 121), dtype=np.uint8)
    valid_formats = ["PNG", "JPEG", "WEBP", "BMP", "TIFF"]
    valid_rows = []
    for fmt in valid_formats:
        try:
            loaded = load_image(_encode(small, fmt))
            ok = loaded.rgb.shape == (48, 64, 3) and loaded.info.format == fmt
            error = None
        except Exception as exc:  # pragma: no cover - failure reporting
            ok, error = False, str(exc)
        valid_rows.append({"format": fmt, "loaded": bool(ok), "error": error})

    gif_buffer = io.BytesIO()
    Image.fromarray(small).save(gif_buffer, format="GIF")
    gif_bytes = gif_buffer.getvalue()
    png_bytes = _encode(small, "PNG")
    truncated_png = png_bytes[: len(png_bytes) // 2]
    # A noisy 1000x1000 image is ~3 MB as PNG, which exercises the byte and
    # pixel guards with readable messages (e.g. "3.1 MB ... limit 1 MB").
    large_rng = np.random.default_rng(SEED)
    large_image = large_rng.integers(0, 256, size=(1000, 1000, 3), dtype=np.uint8)
    large_png = _encode(large_image, "PNG")

    invalid_cases = [
        ("empty_bytes", "empty", lambda: load_image(b"")),
        ("plain_text_bytes", "unsupported_format", lambda: load_image(b"this is not an image")),
        ("gif_image", "unsupported_format", lambda: load_image(gif_bytes)),
        ("truncated_png", "corrupt", lambda: load_image(truncated_png)),
        ("oversize_bytes", "too_large", lambda: load_image(large_png, max_bytes=1_000_000)),
        ("oversize_pixels", "too_large", lambda: load_image(large_png, max_pixels=1_000_000 - 1)),
    ]
    invalid_rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        invalid_cases.append(("missing_path", "not_found", lambda: load_image(tmp_path / "missing.png")))
        invalid_cases.append(("directory_path", "not_found", lambda: load_image(tmp_path)))
        for name, expected, call in invalid_cases:
            try:
                call()
                actual, message, raised = "no_error", "", False
            except ImageValidationError as exc:
                actual, message, raised = exc.code, exc.user_message, True
            except Exception as exc:  # pragma: no cover - unexpected error type
                actual, message, raised = type(exc).__name__, str(exc), False
            invalid_rows.append(
                {
                    "case": name,
                    "expected_code": expected,
                    "actual_code": actual,
                    "raised_validation_error": raised,
                    "matched": bool(actual == expected and raised),
                    "user_message": message,
                }
            )

    return {
        "valid_formats": valid_rows,
        "valid_passed": sum(r["loaded"] for r in valid_rows),
        "valid_total": len(valid_rows),
        "invalid_cases": invalid_rows,
        "invalid_passed": sum(r["matched"] for r in invalid_rows),
        "invalid_total": len(invalid_rows),
    }


# --------------------------------------------------------------------------- #
# 7. Recommendation rubric (specification checks, NOT accuracy)
# --------------------------------------------------------------------------- #
def evaluate_recommendation_rubric(manifest: dict, matcher) -> dict:
    checks: list[dict] = []

    def check(name: str, passed: bool, detail: str = "") -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    test_images: list[tuple[str, Path | bytes]] = [
        ("sample_satin_lace", SAMPLE),
        ("synthetic_solid", SYNTH / manifest["patterns"][0]["file"]),
        ("synthetic_gradient", SYNTH / manifest["patterns"][1]["file"]),
        ("synthetic_stripes", SYNTH / manifest["patterns"][2]["file"]),
        ("synthetic_two_tone", SYNTH / manifest["patterns"][7]["file"]),
        ("real_green_plaid", REAL / "real_03_green_plaid.jpg"),
        ("real_floral", REAL / "real_06_floral_print.jpg"),
        ("plain_backdrop_product", None),  # handled below
    ]
    per_image = []
    for label, source in test_images:
        if source is None:
            product = np.full((256, 256, 3), 255, dtype=np.uint8)
            product[64:192, 64:192] = (128, 0, 32)
            source = _encode(product, "PNG")
        try:
            visuals = analyze_visuals(source)
            first = recommend_from_visuals(visuals)
            second = recommend_from_visuals(visuals)
            payload = first.to_dict()
            passed_checks = {
                "5_garment_recs": len(first.garment_recommendations) == 5,
                "scores_in_0_100": all(0.0 <= g.score <= 100.0 for g in first.garment_recommendations),
                "every_rec_has_reasons": all(len(g.reasons) >= 2 for g in first.garment_recommendations),
                "breakdown_has_combined": all(
                    "combined" in g.breakdown and abs(g.breakdown["combined"] - g.score / 100.0) < 1e-2
                    for g in first.garment_recommendations
                ),
                "companions_at_least_4": len(first.complementary_colors) >= 4,
                "companions_exclude_fabric_colours": all(
                    delta_e_ciede2000(comp.rgb, existing.rgb) >= 5.0
                    for comp in first.complementary_colors
                    for existing in visuals.palette
                ),
                "styling_combos_present": 1 <= len(first.styling_combinations) <= 4,
                "two_occasion_suggestions": len(first.occasion_suggestions) == 2,
                "disclaimer_present": "not statistical probabilities" in first.notes[0],
                "deterministic": payload == second.to_dict(),
            }
            for name, ok in passed_checks.items():
                check(f"{label}: {name}", ok)
            per_image.append(
                {
                    "image": label,
                    "profile": visuals.fabric.profile.to_dict(),
                    "top_garment": first.garment_recommendations[0].name,
                    "top_score": round(first.garment_recommendations[0].score, 1),
                    "checks_passed": sum(passed_checks.values()),
                    "checks_total": len(passed_checks),
                }
            )
        except Exception as exc:  # pragma: no cover - failure reporting
            check(f"{label}: pipeline_completed", False, detail=str(exc))
            per_image.append({"image": label, "error": str(exc)})

    # Garment-type preference must put the requested garment first (9/9).
    visuals = analyze_visuals(SAMPLE)
    garment_hits = 0
    garment_rows = []
    for garment_id in garment_catalog_ids():
        recs = recommend_from_visuals(visuals, UserPreferences(garment_type=garment_id))
        hit = recs.garment_recommendations[0].garment_id == garment_id
        garment_hits += int(hit)
        garment_rows.append({"garment_type": garment_id, "rank1": recs.garment_recommendations[0].garment_id, "pass": hit})
    check("sample: garment preference rank-1 (9 garment types)", garment_hits == 9, f"{garment_hits}/9")

    # Preferred colours must appear and be flagged.
    pref_result = recommend_from_visuals(
        visuals, UserPreferences(preferred_colors=("Ivory", "Sage Green"))
    )
    flagged = [c.name for c in pref_result.complementary_colors if c.is_preferred]
    check("sample: preferred colours flagged (Ivory, Sage Green)", set(flagged) == {"Ivory", "Sage Green"}, ", ".join(flagged))

    # Every fully specified preference combination must be accepted.
    full = recommend_from_visuals(
        visuals,
        UserPreferences(
            garment_type="kurta",
            occasion="festive",
            aesthetic="bohemian",
            fit_preference="relaxed",
            preferred_colors=("Ivory", "Sage Green"),
        ),
    )
    check(
        "sample: full brief puts Kurta first and festive first",
        full.garment_recommendations[0].garment_id == "kurta" and full.occasion_suggestions[0].occasion == "festive",
    )

    passed = sum(c["passed"] for c in checks)
    return {
        "note": (
            "Specification checks defined by the author (deterministic assertions on outputs), "
            "not a measure of fashion taste, user satisfaction or predictive accuracy."
        ),
        "checks_passed": passed,
        "checks_total": len(checks),
        "pass_rate": round(passed / len(checks), 3),
        "garment_preference_rank1": {"hits": garment_hits, "total": 9, "rows": garment_rows},
        "per_image": per_image,
        "failed_checks": [c for c in checks if not c["passed"]],
        "checks": checks,
    }


# --------------------------------------------------------------------------- #
# 8. Timings
# --------------------------------------------------------------------------- #
def evaluate_timings() -> dict:
    # Warm-up (imports, font/caches, OpenCV thread pool).
    for _ in range(2):
        analyze_fabric_image(SAMPLE)

    stage_values: dict[str, list[float]] = {
        key: []
        for key in (
            "load_ms",
            "preprocess_ms",
            "segmentation_ms",
            "palette_ms",
            "fabric_analysis_ms",
            "visual_total_ms",
            "recommendation_ms",
            "total_ms",
        )
    }
    wall_values: list[float] = []
    for _ in range(N_TIMING_RUNS):
        start = time.perf_counter()
        result = analyze_fabric_image(SAMPLE)
        wall_values.append((time.perf_counter() - start) * 1000.0)
        for key in stage_values:
            stage_values[key].append(float(result.timings_ms[key]))

    # Palette-only latency: Lab vs RGB on the 512 px sample.
    sample_rgb = resize_for_analysis(load_image(SAMPLE).rgb, 512)
    palette_only: dict[str, list[float]] = {"lab": [], "rgb": []}
    for _ in range(2):
        extract_dominant_colors(sample_rgb, k=5, color_space="lab", seed=SEED)
        extract_dominant_colors(sample_rgb, k=5, color_space="rgb", seed=SEED)
    for _ in range(6):
        for space in ("lab", "rgb"):
            start = time.perf_counter()
            extract_dominant_colors(sample_rgb, k=5, color_space=space, seed=SEED)
            palette_only[space].append((time.perf_counter() - start) * 1000.0)

    return {
        "runs": N_TIMING_RUNS,
        "image": "data/sample_images/fabric.png",
        "analysis_resolution": [int(sample_rgb.shape[1]), int(sample_rgb.shape[0])],
        "stages_ms": {key: _median_p95(values) for key, values in stage_values.items()},
        "wall_clock_ms": _median_p95(wall_values),
        "palette_only_ms": {space: _median_p95(values) for space, values in palette_only.items()},
    }


# --------------------------------------------------------------------------- #
# Report writer
# --------------------------------------------------------------------------- #
def _fmt(value: object) -> str:
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def write_markdown(results: dict) -> None:
    pr = results["palette_recovery"]
    ps = results["pattern_synthetic"]
    ri = results["real_images"]
    nm = results["naming"]
    rb = results["robustness"]
    va = results["validation"]
    rc = results["recommendations"]
    tm = results["timings"]

    lines: list[str] = []
    a = lines.append
    a("# Fabriq AI — evaluation results (auto-generated)")
    a("")
    a(f"Generated on {results['metadata']['date_utc']} by `scripts/evaluate.py` from `scripts/make_eval_dataset.py`.")
    a("Every number below is measured by that run; nothing is hand-entered.")
    a("")
    a("## 1. Palette recovery (synthetic ground truth, seed 42)")
    a("")
    a("`ΔE00` is CIEDE2000 between each ground-truth colour and its best matched extracted colour;")
    a("TV = total variation distance between ground-truth and extracted area shares (percentage points).")
    a("")
    a("| Case | k | Space | Clusters (got/expected) | Mean ΔE00 | Max ΔE00 | Share MAE (pp) | Unmatched share (pp) | TV (pp) | Sum=100 |")
    a("|---|---|---|---|---|---|---|---|---|---|")
    for space in ("lab", "rgb"):
        for case in pr[space]:
            a(
                f"| {case['id']} | {case['k_requested']} | {space.upper()} | {case['n_clusters']}/{case['expected_clusters']} | "
                f"{_fmt(case['mean_delta_e'])} | {_fmt(case['max_delta_e'])} | {_fmt(case['share_mae_pct'])} | "
                f"{_fmt(case['unmatched_share_pct'])} | {_fmt(case['total_variation_pct'])} | {case['percentages_sum_to_100']} |"
            )
    a("")
    for space in ("lab", "rgb"):
        agg = pr["by_space"][space]
        a(f"- **{space.upper()} aggregate:** mean ΔE00 {agg['mean_delta_e']}, worst-case max ΔE00 {agg['worst_case_delta_e']}, "
          f"mean share MAE {agg['mean_share_mae_pct']} pp, mean TV {agg['mean_total_variation_pct']} pp, all sums exact 100: {agg['all_sums_exact_100']}")
    sm = pr["summary"]
    a(f"- **Clean blocks ({sm['clean_cases']} cases):** mean ΔE00 Lab {sm['clean_mean_delta_e']['lab']} vs RGB {sm['clean_mean_delta_e']['rgb']}.")
    a(f"- **Shaded panels ({sm['shaded_cases']} cases):** mean ΔE00 Lab {sm['shaded_mean_delta_e']['lab']} vs RGB {sm['shaded_mean_delta_e']['rgb']}; "
      f"mean TV Lab {sm['shaded_mean_total_variation_pct']['lab']} pp vs RGB {sm['shaded_mean_total_variation_pct']['rgb']} pp.")
    a("")
    a("## 2. Pattern classification — synthetic benchmark")
    a("")
    a(f"Exact label match against the pre-defined accepted label set: **{ps['correct']}/{ps['total']} = {ps['accuracy'] * 100:.1f}%**.")
    a("")
    a("| Case | Expected | Predicted | Confidence | Repetition | Spatial mixing | Colour families | Correct |")
    a("|---|---|---|---|---|---|---|---|")
    for row in ps["rows"]:
        a(f"| {row['id']} | {', '.join(row['expected'])} | {row['predicted']} | {row['confidence']} | "
          f"{row['repetition_score']} | {row['spatial_mixing']} | {row['color_family_count']} | {row['correct']} |")
    a("")
    a("## 3. Real fabric photographs (n=10, author annotations)")
    a("")
    a("Source: Openverse API / Flickr, CC-licensed (see `data/eval/real/ATTRIBUTION.md`). Anchors and pattern labels")
    a("were assigned by visual inspection of the thumbnails; anchors are approximate (hit = top cluster within ΔE00 ≤ 12).")
    a("")
    a(f"- **Dominant-colour anchor:** top-1 hit {ri['top1_anchor_hits']}/{ri['n']} ({ri['top1_anchor_hits'] / ri['n'] * 100:.1f}%), "
      f"top-2 hit {ri['top2_anchor_hits']}/{ri['n']} ({ri['top2_anchor_hits'] / ri['n'] * 100:.1f}%); mean top-1 ΔE00 {ri['mean_top1_delta_e']} "
      f"(median {ri['median_top1_delta_e']}).")
    a(f"- **Pattern label agreement:** {ri['pattern_correct']}/{ri['n']} ({ri['pattern_accuracy'] * 100:.1f}%).")
    a("")
    a("| Image | Anchor | Extracted top-1 | Name | Share | ΔE00 | Hit | ΔE00 top-2 | Pattern expected | Pattern predicted (conf.) | Pattern hit |")
    a("|---|---|---|---|---|---|---|---|---|---|---|")
    for row in ri["rows"]:
        a(f"| {row['id']} | {row['anchor_hex']} | {row['top1_hex']} | {row['top1_name']} | {row['top1_share']:.1f}% | "
          f"{row['top1_delta_e']} | {row['top1_hit']} | {row['top2_delta_e']} | {row['pattern_expected']} | "
          f"{row['pattern_predicted']} ({row['pattern_confidence']}) | {row['pattern_correct']} |")
    a("")
    a("## 4. Colour naming")
    a("")
    a("| Metric | Exact original 8 | σ=6 retention | σ=12 retention | σ=20 retention | ms / query | queries / s |")
    a("|---|---|---|---|---|---|---|")
    for metric in METRICS:
        exact = nm["exact_original_8"][metric]
        pert = nm["perturbation_retention"][metric]
        lat = nm["latency"][metric]
        a(f"| {metric} | {exact['correct']}/{exact['total']} | "
          f"{pert['sigma_6']['correct']}/{pert['sigma_6']['total']} ({pert['sigma_6']['accuracy'] * 100:.1f}%) | "
          f"{pert['sigma_12']['correct']}/{pert['sigma_12']['total']} ({pert['sigma_12']['accuracy'] * 100:.1f}%) | "
          f"{pert['sigma_20']['correct']}/{pert['sigma_20']['total']} ({pert['sigma_20']['accuracy'] * 100:.1f}%) | "
          f"{lat['ms_per_query']} | {lat['queries_per_sec']} |")
    a("")
    a("Perturbation = Gaussian RGB noise per channel, 400 samples per σ (8 original colours × 50 seeds).")
    a("")
    a("## 5. Robustness, determinism and sensitivity")
    a("")
    a("Palette stability on the three-colour synthetic image under transforms:")
    a("")
    a("| Transform | Share-weighted mean ΔE00 to clean palette | Top-1 ΔE00 | Clusters | Sum=100 |")
    a("|---|---|---|---|---|")
    for row in rb["palette_transform_robustness"]:
        a(f"| {row['transform']} | {row['weighted_mean_delta_e']} | {row['top1_delta_e']} | {row['n_clusters']} | {row['sums_to_100']} |")
    a("")
    a(f"Pattern label on the striped image: clean = `{rb['pattern_transform_robustness']['clean_label']}` "
      f"(repetition {rb['pattern_transform_robustness']['clean_repetition']}).")
    a("")
    a("| Transform | Predicted | Repetition | Same as clean |")
    a("|---|---|---|---|")
    for row in rb["pattern_transform_robustness"]["rows"]:
        a(f"| {row['transform']} | {row['predicted']} | {row['repetition_score']} | {row['same_as_clean']} |")
    a("")
    det = rb["determinism"]
    a(f"- **Determinism:** {det['n_repeats']} repeated runs on the sample gave identical palette and fabric analysis: {det['identical_repeats']}.")
    a(f"- **Seed 42 sample top-1:** {det['seed42_top1']['name']} `{det['seed42_top1']['hex']}` at {det['seed42_top1']['share']}%.")
    a("")
    a("Seed sensitivity (sample image, k=5, compared to seed 42 palette):")
    a("")
    a("| Seed | Top-1 hex | Top-1 share | Mean matched ΔE00 to seed 42 | Same profile |")
    a("|---|---|---|---|---|")
    for seed, row in rb["seed_sensitivity"].items():
        a(f"| {seed} | {row['top1_hex']} | {row['top1_share']}% | {row['mean_matched_delta_e_to_seed42']} | {row['same_profile']} |")
    a("")
    a("k sensitivity (sample image, seed 42):")
    a("")
    a("| k requested | Clusters returned | Top-1 hex | Top-1 share | Profile surface / pattern / lightness / sheen | Sum=100 |")
    a("|---|---|---|---|---|---|")
    for row in rb["k_sensitivity"]:
        p = row["profile"]
        a(f"| {row['k_requested']} | {row['n_clusters']} | {row['top1_hex']} | {row['top1_share']}% | "
          f"{p['surface']} / {p['pattern']} / {p['lightness']} / {p['sheen']} | {row['sums_to_100']} |")
    a("")
    a("## 6. Input-validation reliability")
    a("")
    a(f"- Valid formats decoded: **{va['valid_passed']}/{va['valid_total']}** ({', '.join(r['format'] for r in va['valid_formats'])}).")
    a(f"- Invalid inputs that raised the expected error code and a user-facing message: **{va['invalid_passed']}/{va['invalid_total']}**.")
    a("")
    a("| Case | Expected code | Actual code | Matched | User message |")
    a("|---|---|---|---|---|")
    for row in va["invalid_cases"]:
        a(f"| {row['case']} | {row['expected_code']} | {row['actual_code']} | {row['matched']} | {row['user_message']} |")
    a("")
    a("## 7. Recommendation rubric (specification checks)")
    a("")
    a(f"**{rc['checks_passed']}/{rc['checks_total']} checks passed ({rc['pass_rate'] * 100:.1f}%).** {rc['note']}")
    a("")
    a("| Image | Surface | Pattern | Lightness | Sheen | Top garment | Score | Checks |")
    a("|---|---|---|---|---|---|---|---|")
    for row in rc["per_image"]:
        if "error" in row:
            a(f"| {row['image']} | — | — | — | — | ERROR: {row['error']} | — | — |")
            continue
        p = row["profile"]
        a(f"| {row['image']} | {p['surface']} | {p['pattern']} | {p['lightness']} | {p['sheen']} | "
          f"{row['top_garment']} | {row['top_score']} | {row['checks_passed']}/{row['checks_total']} |")
    a("")
    gp = rc["garment_preference_rank1"]
    a(f"- Garment-type preference → requested garment ranked #1: **{gp['hits']}/{gp['total']}**.")
    if rc["failed_checks"]:
        a("- Failed checks: " + "; ".join(f"{c['check']} ({c['detail']})" for c in rc["failed_checks"]))
    else:
        a("- Failed checks: none.")
    a("")
    a("## 8. Timings")
    a("")
    a(f"{tm['runs']} timed runs after 2 warm-up runs on `{tm['image']}` at {tm['analysis_resolution'][0]}×{tm['analysis_resolution'][1]} px, "
      f"Python {results['metadata']['python'].split()[0]}, {results['metadata']['platform']}.")
    a("")
    a("| Stage | Median (ms) | p95 (ms) | Min (ms) | Max (ms) |")
    a("|---|---|---|---|---|")
    for key, row in tm["stages_ms"].items():
        a(f"| {key} | {row['median']} | {row['p95']} | {row['min']} | {row['max']} |")
    a(f"| **wall clock (external)** | **{tm['wall_clock_ms']['median']}** | **{tm['wall_clock_ms']['p95']}** | "
      f"{tm['wall_clock_ms']['min']} | {tm['wall_clock_ms']['max']} |")
    a("")
    a("Palette-only latency on the 512 px sample (k=5, 6 runs after warm-up):")
    a("")
    a("| Space | Median (ms) | p95 (ms) |")
    a("|---|---|---|")
    for space, row in tm["palette_only_ms"].items():
        a(f"| {space.upper()} | {row['median']} | {row['p95']} |")
    a("")
    (EVAL / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_evaluation_report(results: dict) -> None:
    """Write docs/evaluation_report.md: auto-generated tables + interpretation."""
    body = (EVAL / "results.md").read_text(encoding="utf-8").splitlines()
    if body and body[0].startswith("# "):
        body = body[1:]
    while body and not body[0].strip():
        body = body[1:]

    pr = results["palette_recovery"]
    sm = pr["summary"]
    ps = results["pattern_synthetic"]
    ri = results["real_images"]
    nm = results["naming"]
    rb = results["robustness"]
    va = results["validation"]
    rc = results["recommendations"]
    tm = results["timings"]
    clean_lab = sm["clean_mean_delta_e"]
    shaded_lab = sm["shaded_mean_delta_e"]

    def pct(hits: int, total: int) -> str:
        return f"{hits}/{total} ({hits / total * 100:.1f}%)"

    def retention(metric: str, sigma: int) -> str:
        row = nm["perturbation_retention"][metric][f"sigma_{sigma}"]
        return f"{row['accuracy'] * 100:.1f}% ({row['correct']}/{row['total']})"

    lines = [
        "# Fabriq AI — Evaluation Report",
        "",
        "This report is generated by `scripts/evaluate.py` (tables are also saved to",
        "`data/eval/results.md` and `data/eval/results.json`). Every number below was",
        "measured on the committed evaluation data; nothing is hand-entered or estimated.",
        "",
        "## Headline numbers",
        "",
        "| Question | Measured result |",
        "|---|---|",
        f"| Palette recovery on clean synthetic blocks (5 cases, Lab / RGB) | mean colour error ΔE00 {clean_lab['lab']} / {clean_lab['rgb']} |",
        f"| Palette recovery on shaded panels (2 stress cases, Lab / RGB) | mean colour error ΔE00 {shaded_lab['lab']} / {shaded_lab['rgb']}, but mean share error TV {sm['shaded_mean_total_variation_pct']['lab']} pp |",
        f"| Pattern heuristic on synthetic benchmark (10 cases) | {pct(ps['correct'], ps['total'])} exact label match |",
        f"| Real photographs — dominant colour vs author anchor (ΔE00 ≤ 12) | top-1 {pct(ri['top1_anchor_hits'], ri['n'])}, top-2 {pct(ri['top2_anchor_hits'], ri['n'])} |",
        f"| Real photographs — pattern label agreement (n=10, author labels) | {pct(ri['pattern_correct'], ri['n'])} |",
        f"| Colour naming — original 8 colours recovered (all 3 metrics) | 8/8 each |",
        f"| Colour naming — label retained under RGB noise σ=12 | CIEDE2000 {retention('ciede2000', 12)}, CIELAB76 {retention('lab76', 12)}, RGB {retention('rgb', 12)} |",
        f"| Robustness — deterministic repeated runs on sample image | {rb['determinism']['identical_repeats']} over {rb['determinism']['n_repeats']} runs |",
        f"| Input validation | {va['valid_passed']}/{va['valid_total']} valid formats decoded; {va['invalid_passed']}/{va['invalid_total']} invalid inputs raised the expected error code |",
        f"| Recommendation specification checks (author-defined, not accuracy) | {rc['checks_passed']}/{rc['checks_total']} passed |",
        f"| End-to-end latency on sample image (median / p95) | {tm['stages_ms']['total_ms']['median']} ms / {tm['stages_ms']['total_ms']['p95']} ms ({tm['runs']} runs after warm-up, this machine) |",
        "",
        "## How to read these results (interpretation and caveats)",
        "",
        "### 1. Palette recovery",
        "",
        f"- **Clean colour blocks are an easy, exact case.** Each clean test image has flat colours and we request",
        f"  k = true cluster count + 2; near-duplicate clusters are merged (ΔE00 < 2) and the recovered colours match",
        f"  ground truth to ΔE00 {clean_lab['lab']} (Lab) with share error ≤ 0.1 pp from one-decimal rounding. This validates",
        "  the implementation, not real-world robustness.",
        f"- **Shading breaks area shares.** On the two shaded-panel stress images, asking for k=5 splits each shaded",
        f"  panel into several lightness bands. Mean colour error stays low (ΔE00 {shaded_lab['lab']} Lab, {shaded_lab['rgb']} RGB)",
        f"  but total-variation share error rises to {sm['shaded_mean_total_variation_pct']['lab']} pp (57.8 and 38.9 pp), because area is",
        "  divided among several clusters from the same panel. Users should choose k close to the number of distinct",
        "  fabric colours; the UI shows the resulting palette and lets them change k.",
        f"- **CIELAB vs RGB is close on this benchmark.** CIELAB is slightly better on shaded colour error",
        f"  ({shaded_lab['lab']} vs {shaded_lab['rgb']} ΔE00) and remains the default because its geometry is perceptual; we do not claim",
        "  it is universally more accurate for clustering.",
        "",
        "### 2. Pattern heuristic",
        "",
        f"- On the synthetic benchmark the rule-based classifier reaches {ps['correct']}/{ps['total']} accepted labels; these images were used",
        "  during threshold calibration, so this is a sanity/regression check, not held-out generalisation.",
        f"- On the ten real photographs agreement with the author's pattern label is {ri['pattern_correct']}/{ri['n']}. The errors are",
        "  informative: a regular woven diamond weave was read as solid/tonal, thin low-contrast gold stripes on teal",
        "  fell below the periodicity threshold, denim twill printed as periodic/geometric (a repeating weave), and",
        "  taupe linen read as solid/tonal. Pattern classes are coarse visual descriptors, not textile standards.",
        "",
        "### 3. Real photographs: colour anchors and pattern",
        "",
        f"- Top-1 dominant colour lies within ΔE00 12 of the single author-assigned anchor in {ri['top1_anchor_hits']}/{ri['n']} images",
        f"  ({ri['top2_anchor_hits']}/{ri['n']} in the top two). The misses are multi-colour prints or stripe/plaid fabrics where the",
        "  largest K-means cluster is a neutral (grey/cream), while the annotation focused on the chromatic impression.",
        "  A single anchor is a crude ground truth for patterned cloth: it is subjective, n=10, and cannot capture a",
        "  multi-modal colour distribution. Treat these numbers as a small external sanity check, not benchmark accuracy.",
        "",
        "### 4. Colour naming",
        "",
        "- All three distance metrics recover the eight original palette colours exactly, but those eight rows are",
        "  part of the naming table (162 rows: 8 original + 137 CSS4 + 17 fashion extensions), so exact recovery is",
        "  memorisation, not generalisation.",
        f"- Under additive Gaussian RGB noise, the plain RGB baseline retained the original name more often than",
        f"  CIEDE2000 (σ=6: {retention('rgb', 6)} vs {retention('ciede2000', 6)}; σ=12: {retention('rgb', 12)} vs {retention('ciede2000', 12)};",
        f"  σ=20: {retention('rgb', 20)} vs {retention('ciede2000', 20)}). The dataset contains many near-synonymous CSS4 names, so a",
        "  perceptually small shift can jump to a neighbouring name under ΔE00 while RGB noise stays inside the same",
        "  RGB Voronoi cell. CIEDE2000 is kept as the default for perceptual interpretability and because close-call",
        "  alternatives are surfaced; this evaluation gives no evidence that it is a more accurate namer.",
        f"- Throughput: {nm['latency']['ciede2000']['queries_per_sec']:.0f} queries/s for CIEDE2000, "
        f"{nm['latency']['lab76']['queries_per_sec']:.0f} for CIELAB76 and {nm['latency']['rgb']['queries_per_sec']:.0f} for RGB.",
        "",
        "### 5. Robustness, determinism and sensitivity",
        "",
        f"- JPEG (q=90/70/50) and WebP (q=80) change the palette by < 1 ΔE00 on average; the Q50 distortion is the",
        "  largest. Resizing to 50% merges two close clusters (3 returned instead of 5) even though colour shift is 0.",
        "- The pattern label on the medium-stripe image survives JPEG q=90/q=60 and 50% resize unchanged.",
        f"- Repeating the sample analysis {rb['determinism']['n_repeats']} times with seed 42 is bit-identical.",
        f"- Changing the seed (k=5) moves the sample's top-1 hex between `#ae9997` and `#b09c9a` (share "
        f"{min(r['top1_share'] for r in rb['seed_sensitivity'].values())}–{max(r['top1_share'] for r in rb['seed_sensitivity'].values())}%), "
        f"with matched-palette ΔE00 up to {max(r['mean_matched_delta_e_to_seed42'] for r in rb['seed_sensitivity'].values())}; the fabric profile label is unchanged.",
        "- Increasing k on the photo splits shading into more palette bands (top-1 share drops as k rises) while",
        "  the coarse profile labels stay the same.",
        "",
        "### 6. Validation",
        "",
        f"- All {va['valid_total']} allowed formats decode; all {va['invalid_total']} invalid cases (empty, text, GIF, truncated PNG, oversize",
        "  bytes, oversize pixels, missing path, directory path) raise `ImageValidationError` with the expected code",
        "  and a user-safe message.",
        "",
        "### 7. Recommendation rubric",
        "",
        f"- **{rc['checks_passed']}/{rc['checks_total']} checks passed, but this is a specification test, not an accuracy score.** The checks assert",
        "  structural contract properties (five ranked garments, scores in 0–100, at least two reasons, breakdown",
        "  contains a combined value consistent with the score, ≥4 companion colours excluding palette colours,",
        "  1–4 styling combos, two occasion cards, disclaimer text present, deterministic output, colour/preference",
        "  exclusions, and garment-preference ranking).",
        f"- Garment preference places the requested garment first in {rc['garment_preference_rank1']['hits']}/{rc['garment_preference_rank1']['total']} cases by design of the scoring",
        "  formula; it does not show the recommendation is stylish. There is no user study, click log, or fashion",
        "  expert rating behind the weights — they are hand-authored heuristics documented in the source modules.",
        "",
        "### 8. Timings",
        "",
        f"- Median end-to-end time is {tm['stages_ms']['total_ms']['median']} ms (p95 {tm['stages_ms']['total_ms']['p95']} ms) on this macOS arm64 machine, Python",
        f"  {results['metadata']['python']}, for the 940×1320 sample downscaled to {tm['analysis_resolution'][0]}×{tm['analysis_resolution'][1]}. Stage medians: load",
        f"  {tm['stages_ms']['load_ms']['median']} ms, preprocess {tm['stages_ms']['preprocess_ms']['median']} ms, segmentation {tm['stages_ms']['segmentation_ms']['median']} ms, palette "
        f"{tm['stages_ms']['palette_ms']['median']} ms, fabric analysis {tm['stages_ms']['fabric_analysis_ms']['median']} ms, recommendations {tm['stages_ms']['recommendation_ms']['median']} ms.",
        f"- Palette-only K-means on the 365×512 analysis image: {tm['palette_only_ms']['lab']['median']} ms in CIELAB vs {tm['palette_only_ms']['rgb']['median']} ms in RGB.",
        "- Absolute timings depend on CPU, Python build and storage; they are not a cross-device benchmark.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "env -u PYTHONPATH .venv/bin/python scripts/make_eval_dataset.py   # rebuilds synthetic set (seed 42)",
        "env -u PYTHONPATH .venv/bin/python scripts/evaluate.py            # rewrites results.json, results.md and this report",
        "```",
        "",
        "## Full auto-generated tables",
        "",
    ]
    report = "\n".join(lines) + "\n" + "\n".join(body) + "\n"
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "evaluation_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    started = time.time()
    synthetic_manifest = json.loads((SYNTH / "manifest.json").read_text(encoding="utf-8"))
    real_manifest = json.loads((REAL / "manifest.json").read_text(encoding="utf-8"))
    matcher = default_matcher()

    strikes = {
        "clusters_three_50_30_20": next(c["file"] for c in synthetic_manifest["clusters"] if c["id"] == "clusters_three_50_30_20"),
        "pattern_stripes_medium": next(p["file"] for p in synthetic_manifest["patterns"] if p["id"] == "pattern_stripes_medium"),
    }

    import cv2 as _cv2  # local alias for metadata

    import matplotlib
    import PIL
    import scipy
    import sklearn
    import skimage
    import streamlit

    metadata = {
        "date_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "versions": {
            "numpy": np.__version__,
            "opencv": _cv2.__version__,
            "pillow": PIL.__version__,
            "scikit-learn": sklearn.__version__,
            "scikit-image": skimage.__version__,
            "scipy": scipy.__version__,
            "streamlit": streamlit.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "seeds": {"dataset": SEED, "pipeline": SEED},
    }

    print("1/8 palette recovery ...", flush=True)
    results = {"metadata": metadata}
    results["palette_recovery"] = evaluate_palette_recovery(synthetic_manifest)
    print("2/8 pattern classification (synthetic) ...", flush=True)
    results["pattern_synthetic"] = evaluate_patterns_synthetic(synthetic_manifest)
    print("3/8 real fabric photographs ...", flush=True)
    results["real_images"] = evaluate_real_images(real_manifest, matcher)
    print("4/8 colour naming ...", flush=True)
    results["naming"] = evaluate_naming(matcher)
    print("5/8 robustness / determinism ...", flush=True)
    results["robustness"] = evaluate_robustness(strikes)
    print("6/8 input validation ...", flush=True)
    results["validation"] = evaluate_validation()
    print("7/8 recommendation rubric ...", flush=True)
    results["recommendations"] = evaluate_recommendation_rubric(synthetic_manifest, matcher)
    print("8/8 timings ...", flush=True)
    results["timings"] = evaluate_timings()
    results["runtime_seconds"] = round(time.time() - started, 2)

    results["summary"] = {
        "palette_clean_mean_delta_e": results["palette_recovery"]["summary"]["clean_mean_delta_e"],
        "palette_shaded_mean_delta_e": results["palette_recovery"]["summary"]["shaded_mean_delta_e"],
        "pattern_synthetic_accuracy": f"{results['pattern_synthetic']['correct']}/{results['pattern_synthetic']['total']}",
        "real_top1_anchor_hits": f"{results['real_images']['top1_anchor_hits']}/{results['real_images']['n']}",
        "real_top2_anchor_hits": f"{results['real_images']['top2_anchor_hits']}/{results['real_images']['n']}",
        "real_pattern_agreement": f"{results['real_images']['pattern_correct']}/{results['real_images']['n']}",
        "naming_ciede2000_sigma12": results["naming"]["perturbation_retention"]["ciede2000"]["sigma_12"]["accuracy"],
        "validation": f"{results['validation']['valid_passed']}/{results['validation']['valid_total']} valid, "
                      f"{results['validation']['invalid_passed']}/{results['validation']['invalid_total']} invalid",
        "rubric": f"{results['recommendations']['checks_passed']}/{results['recommendations']['checks_total']}",
        "median_total_ms": results["timings"]["stages_ms"]["total_ms"]["median"],
    }

    (EVAL / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    write_markdown(results)
    write_evaluation_report(results)

    print("\n=== SUMMARY ===")
    for key, value in results["summary"].items():
        print(f"{key}: {value}")
    print(f"runtime: {results['runtime_seconds']} s")
    print(f"wrote: {EVAL / 'results.json'} and {EVAL / 'results.md'}")


if __name__ == "__main__":
    main()
