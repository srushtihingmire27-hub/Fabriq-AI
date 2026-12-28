# Fabriq AI — evaluation results (auto-generated)

Generated on 2026-12-28 10:59:52 UTC by `scripts/evaluate.py` from `scripts/make_eval_dataset.py`.
Every number below is measured by that run; nothing is hand-entered.

## 1. Palette recovery (synthetic ground truth, seed 42)

`ΔE00` is CIEDE2000 between each ground-truth colour and its best matched extracted colour;
TV = total variation distance between ground-truth and extracted area shares (percentage points).

| Case | k | Space | Clusters (got/expected) | Mean ΔE00 | Max ΔE00 | Share MAE (pp) | Unmatched share (pp) | TV (pp) | Sum=100 |
|---|---|---|---|---|---|---|---|---|---|
| clusters_two_60_40 | 4 | LAB | 2/2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | True |
| clusters_three_50_30_20 | 5 | LAB | 3/3 | 0.000 | 0.000 | 0.070 | 0.000 | 0.100 | True |
| clusters_four_40_30_20_10 | 6 | LAB | 4/4 | 0.000 | 0.000 | 0.050 | 0.000 | 0.100 | True |
| clusters_five_equal | 7 | LAB | 5/5 | 0.000 | 0.000 | 0.080 | 0.000 | 0.200 | True |
| clusters_six_weighted | 8 | LAB | 6/6 | 0.000 | 0.000 | 0.100 | 0.000 | 0.300 | True |
| clusters_shaded_two_rose_beige | 5 | LAB | 5/2 | 1.684 | 2.978 | 28.900 | 57.800 | 57.800 | True |
| clusters_shaded_three_rose_sage_burgundy | 5 | LAB | 5/3 | 1.708 | 2.783 | 12.970 | 38.900 | 38.900 | True |
| clusters_two_60_40 | 4 | RGB | 2/2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | True |
| clusters_three_50_30_20 | 5 | RGB | 3/3 | 0.000 | 0.000 | 0.070 | 0.000 | 0.100 | True |
| clusters_four_40_30_20_10 | 6 | RGB | 4/4 | 0.000 | 0.000 | 0.050 | 0.000 | 0.100 | True |
| clusters_five_equal | 7 | RGB | 5/5 | 0.000 | 0.000 | 0.080 | 0.000 | 0.200 | True |
| clusters_six_weighted | 8 | RGB | 6/6 | 0.000 | 0.000 | 0.100 | 0.000 | 0.300 | True |
| clusters_shaded_two_rose_beige | 5 | RGB | 5/2 | 1.786 | 2.978 | 28.900 | 57.800 | 57.800 | True |
| clusters_shaded_three_rose_sage_burgundy | 5 | RGB | 5/3 | 1.744 | 2.783 | 12.970 | 38.900 | 38.900 | True |

- **LAB aggregate:** mean ΔE00 0.485, worst-case max ΔE00 2.978, mean share MAE 6.02 pp, mean TV 13.91 pp, all sums exact 100: True
- **RGB aggregate:** mean ΔE00 0.504, worst-case max ΔE00 2.978, mean share MAE 6.02 pp, mean TV 13.91 pp, all sums exact 100: True
- **Clean blocks (5 cases):** mean ΔE00 Lab 0.0 vs RGB 0.0.
- **Shaded panels (2 cases):** mean ΔE00 Lab 1.696 vs RGB 1.765; mean TV Lab 48.35 pp vs RGB 48.35 pp.

## 2. Pattern classification — synthetic benchmark

Exact label match against the pre-defined accepted label set: **10/10 = 100.0%**.

| Case | Expected | Predicted | Confidence | Repetition | Spatial mixing | Colour families | Correct |
|---|---|---|---|---|---|---|---|
| pattern_solid | solid or tonal | solid or tonal | medium | 0.0 | 0.0 | 1 | True |
| pattern_gradient | solid or tonal | solid or tonal | medium | 0.0 | 0.0 | 1 | True |
| pattern_stripes_wide | periodic / geometric | periodic / geometric | medium | 0.902 | 0.0 | 1 | True |
| pattern_stripes_medium | periodic / geometric | periodic / geometric | medium | 0.986 | 0.0 | 1 | True |
| pattern_stripes_narrow | periodic / geometric | periodic / geometric | medium | 0.998 | 0.4 | 1 | True |
| pattern_checker_40 | periodic / geometric | periodic / geometric | medium | 0.874 | 0.021 | 2 | True |
| pattern_checker_12 | periodic / geometric | periodic / geometric | medium | 0.99 | 0.142 | 2 | True |
| pattern_two_tone | multi-tone | multi-tone | medium | 0.0 | 0.0 | 2 | True |
| pattern_quadrants | multi-tone | multi-tone | medium | 0.436 | 0.001 | 4 | True |
| pattern_noise | solid or tonal, subtle texture | solid or tonal | medium | 0.021 | 0.005 | 1 | True |

## 3. Real fabric photographs (n=10, author annotations)

Source: Openverse API / Flickr, CC-licensed (see `data/eval/real/ATTRIBUTION.md`). Anchors and pattern labels
were assigned by visual inspection of the thumbnails; anchors are approximate (hit = top cluster within ΔE00 ≤ 12).

- **Dominant-colour anchor:** top-1 hit 6/10 (60.0%), top-2 hit 7/10 (70.0%); mean top-1 ΔE00 14.86 (median 10.14).
- **Pattern label agreement:** 6/10 (60.0%).

| Image | Anchor | Extracted top-1 | Name | Share | ΔE00 | Hit | ΔE00 top-2 | Pattern expected | Pattern predicted (conf.) | Pattern hit |
|---|---|---|---|---|---|---|---|---|---|---|
| real_01_grey_weave | #8d96a3 | #82848a | Gray | 29.4% | 7.05 | True | 5.62 | periodic / geometric | solid or tonal (medium) | False |
| real_02_soft_folds | #a3b0b0 | #8e9c9a | Darkgray | 32.9% | 6.25 | True | 6.25 | solid or tonal | solid or tonal (medium) | True |
| real_03_green_plaid | #6f8a5c | #576f49 | Darkolivegreen | 30.6% | 10.45 | True | 10.45 | periodic / geometric | periodic / geometric (low) | True |
| real_04_blue_plaid | #4a6478 | #a5a89b | Darkgray | 27.1% | 31.08 | False | 15.1 | periodic / geometric | periodic / geometric (low) | True |
| real_05_green_gold_stripe | #1e8a78 | #1f6858 | Teal | 38.3% | 12.12 | False | 1.95 | periodic / geometric | solid or tonal (medium) | False |
| real_06_floral_print | #cf5f86 | #b4b4b6 | Darkgray | 30.7% | 28.81 | False | 27.53 | multi-tone | multi-tone (low) | True |
| real_07_denim_twill | #747c88 | #7f8186 | Gray | 24.9% | 4.38 | True | 4.38 | subtle texture | periodic / geometric (low) | False |
| real_08_silk_colours | #d94e3f | #c22b18 | Firebrick | 36.4% | 9.84 | True | 9.84 | multi-tone | multi-tone (medium) | True |
| real_09_taupe_linen | #8b8178 | #796d65 | Dimgray | 27.4% | 7.82 | True | 7.82 | subtle texture | solid or tonal (medium) | False |
| real_10_pink_teal_stripes | #d98fa4 | #c8cfcc | Lightgray | 38.5% | 30.8 | False | 12.05 | periodic / geometric | periodic / geometric (medium) | True |

## 4. Colour naming

| Metric | Exact original 8 | σ=6 retention | σ=12 retention | σ=20 retention | ms / query | queries / s |
|---|---|---|---|---|---|---|
| ciede2000 | 8/8 | 353/400 (88.2%) | 233/400 (58.3%) | 142/400 (35.5%) | 0.0989 | 10106.5 |
| lab76 | 8/8 | 352/400 (88.0%) | 231/400 (57.8%) | 118/400 (29.5%) | 0.0275 | 36417.4 |
| rgb | 8/8 | 366/400 (91.5%) | 269/400 (67.2%) | 161/400 (40.3%) | 0.0128 | 77961.1 |

Perturbation = Gaussian RGB noise per channel, 400 samples per σ (8 original colours × 50 seeds).

## 5. Robustness, determinism and sensitivity

Palette stability on the three-colour synthetic image under transforms:

| Transform | Share-weighted mean ΔE00 to clean palette | Top-1 ΔE00 | Clusters | Sum=100 |
|---|---|---|---|---|
| jpeg_q90 | 0.244 | 0.0 | 5 | True |
| jpeg_q70 | 0.273 | 0.0 | 5 | True |
| jpeg_q50 | 0.762 | 0.698 | 5 | True |
| webp_q80 | 0.154 | 0.227 | 5 | True |
| resize_50pct | 0.0 | 0.0 | 3 | True |

Pattern label on the striped image: clean = `periodic / geometric` (repetition 0.986).

| Transform | Predicted | Repetition | Same as clean |
|---|---|---|---|
| jpeg_q90 | periodic / geometric | 0.986 | True |
| jpeg_q60 | periodic / geometric | 0.986 | True |
| resize_50pct | periodic / geometric | 0.986 | True |

- **Determinism:** 3 repeated runs on the sample gave identical palette and fabric analysis: True.
- **Seed 42 sample top-1:** Rosybrown `#ae9997` at 26.9%.

Seed sensitivity (sample image, k=5, compared to seed 42 palette):

| Seed | Top-1 hex | Top-1 share | Mean matched ΔE00 to seed 42 | Same profile |
|---|---|---|---|---|
| 0 | #b09c9a | 26.1% | 0.71 | True |
| 1 | #ae9997 | 27.2% | 0.47 | True |
| 7 | #b09c9a | 26.1% | 0.94 | True |
| 123 | #ae9997 | 27.6% | 0.69 | True |

k sensitivity (sample image, seed 42):

| k requested | Clusters returned | Top-1 hex | Top-1 share | Profile surface / pattern / lightness / sheen | Sum=100 |
|---|---|---|---|---|---|
| 3 | 3 | #997c79 | 41.6% | fine-detailed / multi-tone / medium / high | True |
| 5 | 5 | #ae9997 | 26.9% | fine-detailed / multi-tone / medium / high | True |
| 7 | 7 | #a78f8d | 20.7% | fine-detailed / multi-tone / medium / high | True |

## 6. Input-validation reliability

- Valid formats decoded: **5/5** (PNG, JPEG, WEBP, BMP, TIFF).
- Invalid inputs that raised the expected error code and a user-facing message: **8/8**.

| Case | Expected code | Actual code | Matched | User message |
|---|---|---|---|---|
| empty_bytes | empty | empty | True | The selected file is empty (0 bytes). |
| plain_text_bytes | unsupported_format | unsupported_format | True | This file is not a readable image. Please upload a JPG, PNG, WEBP, BMP or TIFF image. |
| gif_image | unsupported_format | unsupported_format | True | Unsupported image format (GIF). Please upload JPG, PNG, WEBP, BMP or TIFF. |
| truncated_png | corrupt | corrupt | True | The image file appears to be damaged or truncated. |
| oversize_bytes | too_large | too_large | True | The file is too large (2.9 MB). The limit is 1 MB. |
| oversize_pixels | too_large | too_large | True | The image is too large (1000 x 1000 pixels). The limit is 1 megapixels. |
| missing_path | not_found | not_found | True | The selected image file could not be found. |
| directory_path | not_found | not_found | True | The selected path is a folder, not an image file. |

## 7. Recommendation rubric (specification checks)

**83/83 checks passed (100.0%).** Specification checks defined by the author (deterministic assertions on outputs), not a measure of fashion taste, user satisfaction or predictive accuracy.

| Image | Surface | Pattern | Lightness | Sheen | Top garment | Score | Checks |
|---|---|---|---|---|---|---|---|
| sample_satin_lace | fine-detailed | multi-tone | medium | high | A-Line Skirt | 84.6 | 10/10 |
| synthetic_solid | smooth | solid or tonal | medium | low | A-Line Skirt | 90.4 | 10/10 |
| synthetic_gradient | smooth | solid or tonal | medium | moderate | Wrap Dress | 91.9 | 10/10 |
| synthetic_stripes | moderately textured | periodic / geometric | medium | moderate | Co-ord Set | 85.9 | 10/10 |
| synthetic_two_tone | smooth | multi-tone | medium | moderate | A-Line Skirt | 87.8 | 10/10 |
| real_green_plaid | fine-detailed | periodic / geometric | medium | moderate | Co-ord Set | 85.2 | 10/10 |
| real_floral | fine-detailed | multi-tone | medium | high | A-Line Skirt | 84.6 | 10/10 |
| plain_backdrop_product | smooth | solid or tonal | dark | low | A-Line Skirt | 89.6 | 10/10 |

- Garment-type preference → requested garment ranked #1: **9/9**.
- Failed checks: none.

## 8. Timings

15 timed runs after 2 warm-up runs on `data/sample_images/fabric.png` at 365×512 px, Python 3.11.18, macOS-27.2.1-arm64-arm-64bit.

| Stage | Median (ms) | p95 (ms) | Min (ms) | Max (ms) |
|---|---|---|---|---|
| load_ms | 49.95 | 51.46 | 49.55 | 51.5 |
| preprocess_ms | 4.22 | 4.25 | 4.16 | 4.26 |
| segmentation_ms | 2.2 | 2.34 | 1.91 | 2.35 |
| palette_ms | 73.98 | 86.59 | 65.17 | 92.69 |
| fabric_analysis_ms | 43.45 | 44.02 | 42.24 | 44.04 |
| visual_total_ms | 175.16 | 186.11 | 164.14 | 192.17 |
| recommendation_ms | 103.38 | 104.04 | 102.82 | 104.1 |
| total_ms | 277.98 | 289.8 | 267.76 | 295.55 |
| **wall clock (external)** | **278.03** | **289.86** | 267.97 | 295.6 |

Palette-only latency on the 512 px sample (k=5, 6 runs after warm-up):

| Space | Median (ms) | p95 (ms) |
|---|---|---|
| LAB | 67.42 | 68.82 |
| RGB | 48.01 | 49.05 |

