"""Fabriq AI — Streamlit interface.

Run with:  streamlit run app.py
The UI is intentionally thin: all image processing, colour science and
recommendation logic lives in the ``src`` package and is unit-tested there.
"""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from src.color_analysis.color_matcher import default_matcher
from src.fabric_analysis.segmentation import SEGMENTATION_MODES
from src.pipeline import (
    PipelineOptions,
    VisualAnalysisResult,
    analyze_visuals,
    recommend_from_visuals,
)
from src.preprocessing.image_loader import ImageValidationError
from src.recommendation.garment_recommender import (
    AESTHETICS,
    FIT_PREFERENCES,
    OCCASIONS,
    UserPreferences,
    garment_display_names,
)
from src.utils.visualization import annotate_bounding_box, mask_overlay

ROOT = Path(__file__).resolve().parent
SAMPLE_IMAGE_PATH = ROOT / "data" / "sample_images" / "fabric.png"

PATTERN_DISPLAY = {
    "solid or tonal": "Solid / tonal",
    "subtle texture": "Subtle texture",
    "periodic / geometric": "Periodic / geometric",
    "multi-tone": "Multi-tone",
}
SURFACE_DISPLAY = {
    "smooth": "Smooth",
    "fine-detailed": "Fine-detailed",
    "coarse-textured": "Coarse-textured",
    "moderately textured": "Moderately textured",
}
ROLE_DISPLAY = {"top": "Top", "bottom": "Bottom", "one_piece": "One-piece", "set": "Set"}
USAGE_FILES = ["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"]


# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
def inject_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,500;0,600;0,700;1,500&family=Inter:wght@400;500;600&display=swap');

        :root {
            --fq-bg: #F7F3EC;
            --fq-card: #FFFDF9;
            --fq-ink: #221E1A;
            --fq-muted: #6F665C;
            --fq-line: #E4DBCC;
            --fq-accent: #7A2E3A;
            --fq-accent-soft: #F1E3E5;
            --fq-sage: #6F7D62;
        }
        html, body, [class*="css"] { font-family: 'Inter', 'Helvetica Neue', Arial, sans-serif; }
        .stApp { background: var(--fq-bg); color: var(--fq-ink); }
        .block-container { max-width: 1240px; padding-top: 1.6rem; padding-bottom: 4rem; }
        #MainMenu, footer { visibility: hidden; }
        h1, h2, h3, .fq-serif { font-family: 'Cormorant Garamond', Georgia, 'Times New Roman', serif; letter-spacing: 0.01em; }

        [data-testid="stSidebar"] { background: #F1EAE0; border-right: 1px solid var(--fq-line); }
        [data-testid="stSidebar"] .block-container { padding-top: 1.4rem; }
        [data-testid="stSidebar"] h2 { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.16em; color: var(--fq-muted); margin: 1.2rem 0 0.35rem; }
        [data-testid="stSidebar"] label p { font-size: 0.82rem; font-weight: 500; color: var(--fq-ink); }

        div.stButton > button[kind="primary"], div.stButton > button {
            background: var(--fq-accent); color: #FFF9F2; border: 1px solid var(--fq-accent);
            border-radius: 999px; font-weight: 600; font-size: 0.86rem; padding: 0.5rem 1rem;
        }
        div.stButton > button:hover { background: #63232E; border-color: #63232E; color: #FFF9F2; }
        [data-testid="stFileUploaderDropzone"] { background: #FBF8F2; border: 1px dashed #C9BBA6; border-radius: 14px; }

        .fq-brand { font-family: 'Cormorant Garamond', Georgia, serif; font-size: 2.1rem; font-weight: 700; line-height: 1; color: var(--fq-ink); }
        .fq-brand span { color: var(--fq-accent); font-style: italic; font-weight: 500; }
        .fq-brand-sub { font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.2em; color: var(--fq-muted); margin-top: 0.35rem; }

        .fq-eyebrow { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.22em; color: var(--fq-accent); font-weight: 600; }
        .fq-hero { padding: 2.2rem 0 1rem; }
        .fq-hero-title { font-family: 'Cormorant Garamond', Georgia, serif; font-size: clamp(3.2rem, 7vw, 5.6rem); font-weight: 600; line-height: 0.95; margin: 0.6rem 0 1rem; color: var(--fq-ink); }
        .fq-hero-title em { color: var(--fq-accent); font-weight: 500; }
        .fq-hero-sub { font-size: 1.06rem; line-height: 1.65; color: #4A423A; max-width: 46rem; }
        .fq-hero-steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1rem; margin-top: 2.2rem; }
        .fq-step { background: var(--fq-card); border: 1px solid var(--fq-line); border-radius: 16px; padding: 1.25rem 1.3rem; }
        .fq-step span { font-family: 'Cormorant Garamond', Georgia, serif; font-size: 1.5rem; color: var(--fq-accent); }
        .fq-step h3 { font-size: 1.35rem; margin: 0.35rem 0 0.4rem; }
        .fq-step p { font-size: 0.86rem; line-height: 1.6; color: var(--fq-muted); margin: 0; }
        .fq-hero-hint { margin-top: 1.6rem; font-size: 0.88rem; color: var(--fq-muted); }

        .fq-section { margin-top: 2.4rem; }
        .fq-kicker { font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.2em; color: var(--fq-accent); font-weight: 600; }
        .fq-h2 { font-family: 'Cormorant Garamond', Georgia, serif; font-size: 2.05rem; font-weight: 600; margin: 0.15rem 0 0.25rem; line-height: 1.1; }
        .fq-sub { font-size: 0.9rem; color: var(--fq-muted); margin-bottom: 1rem; line-height: 1.55; }
        .fq-h3 { font-family: 'Cormorant Garamond', Georgia, serif; font-size: 1.45rem; font-weight: 600; margin: 1.4rem 0 0.5rem; }

        .fq-grid { display: grid; gap: 0.9rem; }
        .fq-grid-2 { grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); }
        .fq-grid-palette { grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); }
        .fq-grid-4 { grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); margin-bottom: 1rem; }
        .fq-grid-companion { grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); }

        .fq-card { background: var(--fq-card); border: 1px solid var(--fq-line); border-radius: 16px; padding: 1.15rem 1.2rem; height: 100%; }
        .fq-swatch { background: var(--fq-card); border: 1px solid var(--fq-line); border-radius: 14px; overflow: hidden; }
        .fq-swatch-block { height: 86px; width: 100%; }
        .fq-swatch-body { padding: 0.65rem 0.75rem 0.75rem; }
        .fq-swatch-name { font-family: 'Cormorant Garamond', Georgia, serif; font-size: 1.22rem; font-weight: 600; line-height: 1.15; }
        .fq-swatch-meta, .fq-meta { font-size: 0.75rem; color: var(--fq-muted); margin-top: 0.2rem; }
        .fq-swatch-note { font-size: 0.7rem; color: var(--fq-muted); margin-top: 0.3rem; font-style: italic; }

        .fq-metric { background: var(--fq-card); border: 1px solid var(--fq-line); border-radius: 14px; padding: 0.85rem 0.95rem; }
        .fq-metric-label { font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.14em; color: var(--fq-muted); }
        .fq-metric-value { font-family: 'Cormorant Garamond', Georgia, serif; font-size: 1.45rem; font-weight: 600; margin-top: 0.15rem; line-height: 1.1; }
        .fq-metric-note { font-size: 0.72rem; color: var(--fq-muted); margin-top: 0.2rem; }

        .fq-obs { margin: 0.3rem 0 0; padding-left: 1.1rem; }
        .fq-obs li { font-size: 0.9rem; line-height: 1.6; color: #3D362F; margin-bottom: 0.45rem; }

        .fq-garment-top { display: flex; justify-content: space-between; gap: 0.8rem; align-items: flex-start; }
        .fq-rank { font-size: 0.7rem; letter-spacing: 0.14em; color: var(--fq-accent); font-weight: 600; }
        .fq-card h3 { font-family: 'Cormorant Garamond', Georgia, serif; font-size: 1.62rem; font-weight: 600; margin: 0.1rem 0 0.1rem; line-height: 1.1; }
        .fq-tagline { font-size: 0.8rem; color: var(--fq-muted); font-style: italic; }
        .fq-score { text-align: right; min-width: 64px; }
        .fq-score-num { font-family: 'Cormorant Garamond', Georgia, serif; font-size: 2.1rem; font-weight: 700; color: var(--fq-accent); line-height: 1; display: block; }
        .fq-score-label { font-size: 0.64rem; text-transform: uppercase; letter-spacing: 0.14em; color: var(--fq-muted); }
        .fq-bar { height: 5px; background: #EFE7DA; border-radius: 999px; overflow: hidden; margin: 0.7rem 0 0.75rem; }
        .fq-bar-fill { height: 100%; background: linear-gradient(90deg, #B76E79, #7A2E3A); border-radius: 999px; }
        .fq-desc { font-size: 0.86rem; color: #4A423A; margin: 0 0 0.55rem; line-height: 1.55; }
        .fq-reasons { margin: 0 0 0.6rem; padding-left: 1.05rem; }
        .fq-reasons li { font-size: 0.82rem; line-height: 1.55; color: #3D362F; margin-bottom: 0.3rem; }
        .fq-details { border-top: 1px solid var(--fq-line); padding-top: 0.55rem; }
        .fq-details summary { cursor: pointer; font-size: 0.76rem; color: var(--fq-accent); font-weight: 600; letter-spacing: 0.02em; }
        .fq-breakdown { width: 100%; border-collapse: collapse; margin-top: 0.5rem; }
        .fq-breakdown td { font-size: 0.76rem; padding: 0.22rem 0; color: #4A423A; border-bottom: 1px dashed #EEE5D8; }
        .fq-breakdown td:last-child { text-align: right; font-variant-numeric: tabular-nums; color: var(--fq-ink); }
        .fq-breakdown tr.fq-subtotal td { font-weight: 600; color: var(--fq-ink); }

        .fq-chip { display: inline-block; font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.12em; font-weight: 600; color: var(--fq-accent); background: var(--fq-accent-soft); padding: 0.22rem 0.6rem; border-radius: 999px; margin: 0 0.3rem 0.3rem 0; }
        .fq-chip.plain { color: #4A423A; background: #EFE7DA; }
        .fq-chip.preferred { color: #35502F; background: #E5EDDF; }

        .fq-companion-head { display: flex; align-items: center; gap: 0.65rem; }
        .fq-dot { width: 34px; height: 34px; border-radius: 50%; border: 1px solid rgba(0,0,0,0.12); flex: 0 0 auto; }
        .fq-name { font-family: 'Cormorant Garamond', Georgia, serif; font-size: 1.3rem; font-weight: 600; line-height: 1.1; }
        .fq-reason { font-size: 0.82rem; line-height: 1.58; color: #4A423A; margin: 0.65rem 0 0; }

        .fq-pieces { display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.7rem 0 0.2rem; }
        .fq-piece { display: inline-flex; align-items: center; gap: 0.4rem; background: #F5EFE5; border: 1px solid var(--fq-line); border-radius: 999px; padding: 0.28rem 0.7rem 0.28rem 0.4rem; font-size: 0.78rem; color: #3D362F; }
        .fq-piece-dot { width: 16px; height: 16px; border-radius: 50%; border: 1px solid rgba(0,0,0,0.12); display: inline-block; }

        .fq-footer { margin-top: 3rem; padding-top: 1.2rem; border-top: 1px solid var(--fq-line); font-size: 0.78rem; color: var(--fq-muted); }
        .fq-file-tag { display: inline-block; font-size: 0.74rem; color: var(--fq-muted); background: #EFE7DA; border-radius: 999px; padding: 0.2rem 0.65rem; margin-bottom: 0.6rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# HTML building blocks
# --------------------------------------------------------------------------- #
def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def section_header(kicker: str, title: str, subtitle: str | None = None) -> None:
    subtitle_html = f'<div class="fq-sub">{_esc(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="fq-section"><div class="fq-kicker">{_esc(kicker)}</div>'
        f'<div class="fq-h2">{_esc(title)}</div>{subtitle_html}</div>',
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    st.markdown(
        """
        <section class="fq-hero">
          <div class="fq-eyebrow">Fabric intelligence studio</div>
          <h1 class="fq-hero-title">Fabriq <em>AI</em></h1>
          <p class="fq-hero-sub">
            Upload a photo of a fabric or garment. Fabriq reads its colour palette, surface
            and pattern, then suggests garments, companion colours and styling combinations —
            each with a reason you can inspect.
          </p>
          <div class="fq-hero-steps">
            <div class="fq-step"><span>01</span><h3>Read the cloth</h3>
              <p>K-means palette extraction in CIELAB, perceptual colour naming with CIEDE2000,
              and texture, repetition and foreground heuristics from classical computer vision.</p></div>
            <div class="fq-step"><span>02</span><h3>Style with reasons</h3>
              <p>A transparent scoring model over a garment knowledge base, colour-harmony
              rules and your optional styling brief — never a black-box score.</p></div>
            <div class="fq-step"><span>03</span><h3>Stay honest</h3>
              <p>Visual observations are labelled as heuristics. No invented material claims
              (silk, cotton, linen) and no fabricated accuracy figures.</p></div>
          </div>
          <p class="fq-hero-hint">Use the uploader in the sidebar to begin — or press “Try the sample fabric”.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def palette_cards_html(palette) -> str:
    cards = []
    for color in palette:
        alt_html = ""
        if color.alternative_name:
            alt_html = (
                f'<div class="fq-swatch-note">close to {_esc(color.alternative_name)} '
                f'(ΔE {color.alternative_delta_e:.1f})</div>'
            )
        cards.append(
            f'<div class="fq-swatch">'
            f'<div class="fq-swatch-block" style="background:{_esc(color.hex)}"></div>'
            f'<div class="fq-swatch-body">'
            f'<div class="fq-swatch-name" title="ΔE00 {color.delta_e:.1f} · {_esc(color.confidence)} confidence">'
            f"{_esc(color.name)}</div>"
            f'<div class="fq-swatch-meta">{_esc(color.hex)} · {color.percentage:.1f}%</div>'
            f"{alt_html}</div></div>"
        )
    return f'<div class="fq-grid fq-grid-palette">{"".join(cards)}</div>'


def metric_card_html(label: str, value: str, note: str = "") -> str:
    note_html = f'<div class="fq-metric-note">{_esc(note)}</div>' if note else ""
    return (
        f'<div class="fq-metric"><div class="fq-metric-label">{_esc(label)}</div>'
        f'<div class="fq-metric-value">{_esc(value)}</div>{note_html}</div>'
    )


def breakdown_rows(breakdown: dict, preferences: dict) -> str:
    rows = [
        ("Surface fit (weight 35%)", f"{breakdown['surface_fit']:.2f}"),
        ("Pattern fit (weight 25%)", f"{breakdown['pattern_fit']:.2f}"),
        ("Lightness fit (weight 20%)", f"{breakdown['lightness_fit']:.2f}"),
        ("Sheen fit (weight 20%)", f"{breakdown['sheen_fit']:.2f}"),
    ]
    html_rows = [f"<tr><td>{_esc(a)}</td><td>{_esc(b)}</td></tr>" for a, b in rows]
    html_rows.append(
        f'<tr class="fq-subtotal"><td>Fabric fit subtotal</td><td>{breakdown["fabric_fit"]:.2f}</td></tr>'
    )

    pref_rows: list[tuple[str, str]] = []
    if breakdown.get("garment_match") is not None:
        pref_rows.append(("Garment type match (40%)", "yes" if breakdown["garment_match"] else "no"))
    if breakdown.get("occasion_fit") is not None:
        pref_rows.append(("Occasion fit (25%)", f"{breakdown['occasion_fit']:.2f}"))
    if breakdown.get("aesthetic_fit") is not None:
        pref_rows.append(("Aesthetic fit (20%)", f"{breakdown['aesthetic_fit']:.2f}"))
    if breakdown.get("fit_match") is not None:
        pref_rows.append(("Fit preference (15%)", "yes" if breakdown["fit_match"] else "no"))
    if pref_rows:
        html_rows.extend(
            f"<tr><td>{_esc(a)}</td><td>{_esc(b)}</td></tr>" for a, b in pref_rows
        )
        html_rows.append(
            f'<tr class="fq-subtotal"><td>Preference fit subtotal</td>'
            f'<td>{breakdown["preference_fit"]:.2f}</td></tr>'
        )
        html_rows.append(
            f'<tr><td>Combined (55% fabric · 45% preferences)</td>'
            f'<td>{breakdown.get("combined", None) if breakdown.get("combined") is not None else "—"}</td></tr>'
        )
    else:
        html_rows.append(
            "<tr><td>Preferences</td><td>none provided — fabric only</td></tr>"
        )
    return "".join(html_rows)


def garment_cards_html(recommendations, preferences: dict) -> str:
    cards = []
    for index, rec in enumerate(recommendations, start=1):
        width_pct = max(0.0, min(100.0, rec.score))
        reasons = "".join(f"<li>{_esc(reason)}</li>" for reason in rec.reasons)
        rows = breakdown_rows(rec.breakdown, preferences)
        cards.append(
            f'<article class="fq-card">'
            f'<div class="fq-garment-top"><div>'
            f'<div class="fq-rank">0{index} · {_esc(ROLE_DISPLAY.get(rec.role, rec.role))}</div>'
            f"<h3>{_esc(rec.name)}</h3>"
            f'<div class="fq-tagline">{_esc(rec.silhouette)}</div></div>'
            f'<div class="fq-score"><span class="fq-score-num">{rec.score:.0f}</span>'
            f'<span class="fq-score-label">match / 100</span></div></div>'
            f'<div class="fq-bar"><div class="fq-bar-fill" style="width:{width_pct:.1f}%"></div></div>'
            f'<p class="fq-desc">{_esc(rec.description)}</p>'
            f'<ul class="fq-reasons">{reasons}</ul>'
            f'<details class="fq-details"><summary>Score breakdown</summary>'
            f'<table class="fq-breakdown">{rows}</table></details>'
            f"</article>"
        )
    return f'<div class="fq-grid fq-grid-2">{"".join(cards)}</div>'


def companion_cards_html(complements) -> str:
    cards = []
    for item in complements:
        preferred = (
            '<span class="fq-chip preferred">Your pick</span>' if item.is_preferred else ""
        )
        cards.append(
            f'<div class="fq-card">'
            f'<div class="fq-companion-head">'
            f'<span class="fq-dot" style="background:{_esc(item.hex)}"></span>'
            f'<div><div class="fq-name">{_esc(item.name)}</div>'
            f'<div class="fq-meta">{_esc(item.hex)} · {_esc(item.relationship)}</div></div>'
            f'<div style="margin-left:auto">{preferred}</div></div>'
            f'<p class="fq-reason">{_esc(item.reason)}</p>'
            f"</div>"
        )
    return f'<div class="fq-grid fq-grid-companion">{"".join(cards)}</div>'


def combination_cards_html(combinations) -> str:
    cards = []
    for combo in combinations:
        pieces = "".join(
            f'<span class="fq-piece"><span class="fq-piece-dot" style="background:{_esc(piece["color_hex"])}"></span>'
            f'{_esc(piece["color_name"])} {_esc(piece["garment"])}</span>'
            for piece in combo.pieces
        )
        occasion = (
            f'<span class="fq-chip">{_esc(combo.occasion.title())}</span>' if combo.occasion else ""
        )
        cards.append(
            f'<div class="fq-card">{occasion}'
            f"<h3>{_esc(combo.title)}</h3>"
            f'<div class="fq-pieces">{pieces}</div>'
            f'<p class="fq-reason">{_esc(combo.reason)}</p>'
            f"</div>"
        )
    return f'<div class="fq-grid fq-grid-2">{"".join(cards)}</div>'


def occasion_cards_html(occasions) -> str:
    cards = []
    for item in occasions:
        accent = ""
        if item.accent_name and item.accent_hex:
            accent = (
                f'<span class="fq-piece"><span class="fq-piece-dot" style="background:{_esc(item.accent_hex)}"></span>'
                f"{_esc(item.accent_name)} accents</span>"
            )
        cards.append(
            f'<div class="fq-card">'
            f'<span class="fq-chip">{_esc(item.occasion.title())}</span>'
            f"<h3>{_esc(item.title)}</h3>"
            f'<div class="fq-pieces"><span class="fq-piece">'
            f'<span class="fq-piece-dot" style="background:{_esc(item.color_hex)}"></span>'
            f'{_esc(item.color_name)} {_esc(item.garment_name)}</span>{accent}</div>'
            f'<p class="fq-reason">{_esc(item.reason)}</p>'
            f"</div>"
        )
    return f'<div class="fq-grid fq-grid-2">{"".join(cards)}</div>'


def measurements_markdown(visuals: VisualAnalysisResult) -> str:
    texture = visuals.fabric.texture.to_dict()
    pattern = visuals.fabric.pattern.to_dict()
    shape = visuals.fabric.shape.to_dict()
    rows = [
        ("Texture · Laplacian variance", f"{texture['laplacian_variance']:.2f}"),
        ("Texture · Canny edge density", f"{texture['edge_density']:.4f}"),
        ("Texture · GLCM contrast", f"{texture['glcm_contrast']:.2f}"),
        ("Texture · GLCM homogeneity", f"{texture['glcm_homogeneity']:.4f}"),
        ("Texture · GLCM energy", f"{texture['glcm_energy']:.5f}"),
        ("Texture · GLCM correlation", f"{texture['glcm_correlation']:.4f}"),
        ("Texture · LBP entropy (bits)", f"{texture['lbp_entropy']:.3f}"),
        ("Texture · Lightness std / range", f"{texture['lightness_std']:.1f} / {texture['lightness_range']:.1f}"),
        ("Pattern · Repetition score", f"{pattern['repetition_score']:.3f}"),
        ("Pattern · Spatial mixing", f"{pattern['spatial_mixing']:.4f}"),
        ("Pattern · Colour families", f"{pattern['color_family_count']} (top {pattern['top_family_share']:.1f}%, next {pattern['second_family_share']:.1f}%)"),
        ("Pattern · Strong-edge ratio", f"{pattern['strong_edge_ratio']:.4f}"),
        ("Shape · Contours detected", f"{shape['contour_count']}"),
        ("Shape · Largest contour area fraction", f"{shape['largest_contour_area_fraction']:.4f}"),
        ("Shape · Aspect ratio / label", f"{shape['aspect_ratio'] if shape['aspect_ratio'] is not None else '—'} / {shape['aspect_label'] or '—'}"),
        ("Shape · Bounding box (x, y, w, h)", f"{shape['bounding_box'] or '—'}"),
        ("Segmentation · Mode / coverage", f"{visuals.fabric.segmentation['mode_used']} / {visuals.fabric.segmentation['coverage'] * 100:.0f}%"),
        ("Timings (ms)", ", ".join(f"{key.replace('_ms', '')}: {value:.1f}" for key, value in visuals.timings_ms.items())),
    ]
    lines = ["| Measurement | Value |", "|---|---|"]
    lines += [f"| {name} | {value} |" for name, value in rows]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Cached pipeline call
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False, max_entries=18)
def cached_visuals(
    image_bytes: bytes,
    k: int,
    color_space: str,
    segmentation_mode: str,
    seed: int,
    matcher_metric: str,
) -> VisualAnalysisResult:
    options = PipelineOptions(
        k=k,
        color_space=color_space,
        seed=seed,
        segmentation_mode=segmentation_mode,
        matcher_metric=matcher_metric,
    )
    return analyze_visuals(image_bytes, options)


def reset_preferences() -> None:
    st.session_state["pref_garment"] = None
    st.session_state["pref_occasion"] = None
    st.session_state["pref_aesthetic"] = None
    st.session_state["pref_fit"] = None
    st.session_state["pref_colors"] = []


# --------------------------------------------------------------------------- #
# Main app
# --------------------------------------------------------------------------- #
def main() -> None:
    st.set_page_config(
        page_title="Fabriq AI — fabric analysis & styling",
        page_icon="🧵",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()

    matcher = default_matcher()
    garment_names = garment_display_names()

    # ---------------------------- Sidebar ----------------------------------
    with st.sidebar:
        st.markdown(
            '<div class="fq-brand">Fabriq <span>AI</span></div>'
            '<div class="fq-brand-sub">Fabric → palette → styling</div>',
            unsafe_allow_html=True,
        )

        st.markdown("## Upload")
        uploaded = st.file_uploader(
            "Upload a fabric or garment image",
            type=USAGE_FILES,
            key="uploader",
            help="JPG, PNG, WEBP, BMP or TIFF up to 15 MB. Photos of fabric close-ups or a garment on a plain background work best.",
        )
        sample_clicked = st.button("Try the sample fabric", key="sample_btn", width="stretch")
        if sample_clicked:
            st.session_state["sample_active"] = True
        if st.session_state.get("sample_active") and uploaded is None:
            st.caption("Sample fabric loaded: dusty-rose satin with ivory lace.")

        st.markdown("## Styling brief")
        st.caption("Optional. Leave anything as “No preference” and Fabriq ranks on fabric alone.")
        st.selectbox(
            "Preferred garment",
            options=[None] + list(garment_names.keys()),
            format_func=lambda value: "No preference" if value is None else garment_names[value],
            key="pref_garment",
        )
        st.selectbox(
            "Occasion",
            options=[None] + list(OCCASIONS),
            format_func=lambda value: "No preference" if value is None else value.title(),
            key="pref_occasion",
        )
        st.selectbox(
            "Aesthetic",
            options=[None] + list(AESTHETICS),
            format_func=lambda value: "No preference" if value is None else value.title(),
            key="pref_aesthetic",
        )
        st.selectbox(
            "Fit preference",
            options=[None] + list(FIT_PREFERENCES),
            format_func=lambda value: "No preference" if value is None else value.title(),
            key="pref_fit",
        )
        st.multiselect(
            "Preferred colours",
            options=sorted(matcher.names),
            key="pref_colors",
            placeholder="Any colour",
            help="Companion colours you already love are boosted and explained in the results.",
        )
        st.button("Clear styling brief", on_click=reset_preferences, width="stretch")

        with st.expander("Analysis settings"):
            k = st.slider("Palette clusters (k)", min_value=3, max_value=8, value=5, step=1, key="adv_k")
            color_space = st.selectbox(
                "Clustering colour space",
                options=["lab", "rgb"],
                index=0,
                key="adv_space",
                help="CIELAB is perceptually uniform (recommended). RGB is kept as a baseline for comparison.",
            )
            segmentation_mode = st.selectbox(
                "Region mode",
                options=list(SEGMENTATION_MODES),
                index=0,
                key="adv_seg",
                help="auto: use the full frame for close-ups and GrabCut for plain-backdrop product shots. whole: always full frame. grabcut: force background removal.",
            )
            matcher_metric = st.selectbox(
                "Colour-naming metric",
                options=["ciede2000", "lab76", "rgb"],
                index=0,
                key="adv_metric",
                help="CIEDE2000 is the perceptual default; Lab76 and RGB are baselines.",
            )
            seed = st.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1, key="adv_seed")
            st.caption("Same image + same settings → identical palette.")

    # ---------------------------- Source selection -------------------------
    image_bytes: bytes | None = None
    source_label = ""
    if uploaded is not None:
        image_bytes = uploaded.getvalue()
        source_label = uploaded.name
    elif st.session_state.get("sample_active"):
        image_bytes = SAMPLE_IMAGE_PATH.read_bytes()
        source_label = "sample fabric (dusty-rose satin + ivory lace)"

    if image_bytes is None:
        render_hero()
        return

    # ---------------------------- Run pipeline -----------------------------
    try:
        with st.spinner("Reading the fabric…"):
            visuals = cached_visuals(
                image_bytes, int(k), str(color_space), str(segmentation_mode), int(seed), str(matcher_metric)
            )
    except ImageValidationError as exc:
        st.error(f"**We couldn't use that image.** {exc.user_message}")
        st.caption(f"Error code: `{exc.code}` · {exc.detail}")
        return
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.error("**Something went wrong while analysing this image.** Please try another image or reset the analysis settings.")
        with st.expander("Technical details"):
            st.exception(exc)
        return

    preferences = UserPreferences(
        garment_type=st.session_state.get("pref_garment"),
        occasion=st.session_state.get("pref_occasion"),
        aesthetic=st.session_state.get("pref_aesthetic"),
        fit_preference=st.session_state.get("pref_fit"),
        preferred_colors=tuple(st.session_state.get("pref_colors") or ()),
    )
    recommendations = recommend_from_visuals(visuals, preferences, matcher=matcher)
    fabric = visuals.fabric
    profile = fabric.profile

    st.markdown(
        f'<div class="fq-file-tag">Source · {_esc(source_label)} · {visuals.image["width"]}×{visuals.image["height"]} px '
        f'· {_esc(visuals.image["format"])}</div>'
        '<div class="fq-eyebrow">Analysis studio</div>'
        '<div class="fq-h2">Your fabric, read and styled</div>',
        unsafe_allow_html=True,
    )

    # ---------------------------- Preview + palette ------------------------
    left, right = st.columns([0.92, 1.08], gap="large")
    with left:
        preview = visuals.analysis_image
        caption = (
            f"Analysed preview · {visuals.image['analysis_width']}×{visuals.image['analysis_height']} px"
            + (" (resized for speed)" if visuals.image["resized_for_analysis"] else "")
        )
        st.image(preview, caption=caption, width="stretch")
        if visuals.mask is not None:
            with st.expander("Detected fabric / garment region (GrabCut)"):
                overlay = mask_overlay(preview, visuals.mask)
                st.image(overlay, caption="Coloured area = analysed foreground; dimmed area = excluded backdrop", width="stretch")
    with right:
        st.markdown(
            '<div class="fq-kicker">01 · Colour story</div><div class="fq-h2">Dominant palette</div>'
            f'<div class="fq-sub">K-means in {"CIELAB" if visuals.options["color_space"] == "lab" else "RGB"} '
            f'(k={visuals.options["k"]}, seed {visuals.options["seed"]}) · names matched with '
            f'{_esc(visuals.options["matcher_metric"])} · percentages sum to 100%.</div>',
            unsafe_allow_html=True,
        )
        st.markdown(palette_cards_html(visuals.palette), unsafe_allow_html=True)
        st.caption(
            "Names come from a 162-colour palette (your 8 original fashion colours, CSS4 named colours and curated fashion additions). "
            "Where two names are almost equally close, the runner-up is shown rather than hiding the ambiguity."
        )

    # ---------------------------- Fabric read ------------------------------
    section_header("02 · Fabric read", "Surface, pattern and tone", "Heuristic visual observations — not material identification.")
    metrics = [
        metric_card_html("Surface detail", SURFACE_DISPLAY.get(profile.surface, profile.surface), f"{profile.surface_confidence} confidence · heuristic"),
        metric_card_html("Colour structure", PATTERN_DISPLAY.get(profile.pattern, profile.pattern), f"{profile.pattern_confidence} confidence · heuristic"),
        metric_card_html("Overall tone", profile.lightness.title(), f"weighted CIELAB L* ≈ {fabric.mean_lightness:.0f} / 100"),
        metric_card_html("Lightness variation", f"{profile.sheen.title()}", f"5–95 lightness range ≈ {fabric.texture.lightness_range:.0f}"),
    ]
    st.markdown(f'<div class="fq-grid fq-grid-4">{"".join(metrics)}</div>', unsafe_allow_html=True)

    obs_col, detail_col = st.columns([1.15, 0.85], gap="large")
    with obs_col:
        st.markdown('<div class="fq-h3" style="margin-top:0">What the analysis sees</div>', unsafe_allow_html=True)
        observations = "".join(f"<li>{_esc(text)}</li>" for text in fabric.observations)
        st.markdown(f'<ul class="fq-obs">{observations}</ul>', unsafe_allow_html=True)
    with detail_col:
        with st.expander("Measurements & algorithm outputs"):
            st.markdown(measurements_markdown(visuals))
        if visuals.mask is not None and fabric.shape.bounding_box is not None:
            boxed = annotate_bounding_box(preview, fabric.shape.bounding_box)
            st.image(boxed, caption="Largest foreground region bounding box", width="stretch")

    # ---------------------------- Garment recommendations ------------------
    section_header(
        "03 · Garment recommendations",
        "What this fabric could become",
        "Ranked by fabric fit (surface, pattern, tone, lightness variation) plus your styling brief when provided.",
    )
    if not preferences.is_empty:
        chips = []
        if preferences.garment_type:
            chips.append(f'<span class="fq-chip">Garment: {_esc(garment_names[preferences.garment_type])}</span>')
        if preferences.occasion:
            chips.append(f'<span class="fq-chip plain">Occasion: {_esc(preferences.occasion.title())}</span>')
        if preferences.aesthetic:
            chips.append(f'<span class="fq-chip plain">Aesthetic: {_esc(preferences.aesthetic.title())}</span>')
        if preferences.fit_preference:
            chips.append(f'<span class="fq-chip plain">Fit: {_esc(preferences.fit_preference.title())}</span>')
        for color_name in preferences.preferred_colors:
            chips.append(f'<span class="fq-chip preferred">Colour: {_esc(color_name)}</span>')
        st.markdown(f'<div style="margin-bottom:0.7rem">{"".join(chips)}</div>', unsafe_allow_html=True)
    st.markdown(garment_cards_html(recommendations.garment_recommendations, recommendations.preferences), unsafe_allow_html=True)
    st.caption(recommendations.notes[0])

    # ---------------------------- Companion colours ------------------------
    section_header(
        "04 · Companion colours",
        "Colours that flatter the palette",
        "Scored against the dominant chromatic tone with colour-harmony rules and a muted-fabric balance check.",
    )
    st.markdown(companion_cards_html(recommendations.complementary_colors), unsafe_allow_html=True)

    # ---------------------------- Styling combinations ---------------------
    section_header(
        "05 · Styling combinations",
        "Outfit formulas from this cloth",
        "One-piece looks, separates and colour-blocking built from the extracted palette and recommended garments.",
    )
    st.markdown(combination_cards_html(recommendations.styling_combinations), unsafe_allow_html=True)

    # ---------------------------- Occasion edit ----------------------------
    section_header("06 · Occasion edit", "Dressed for the moment", "Occasion-tuned picks using the curated occasion-fit table and your preferences.")
    st.markdown(occasion_cards_html(recommendations.occasion_suggestions), unsafe_allow_html=True)

    # ---------------------------- Notes / footer ---------------------------
    extra_notes = recommendations.notes[1:]
    if extra_notes:
        st.markdown(
            "".join(f'<div class="fq-sub" style="margin-top:0.5rem">• {_esc(note)}</div>' for note in extra_notes),
            unsafe_allow_html=True,
        )

    with st.expander("How Fabriq AI reaches these results"):
        st.markdown(
            """
            1. **Validate & preprocess** — the upload is decoded with Pillow (format + size + pixel limits, EXIF rotation, transparency composited on white) and downscaled to ≤512 px with area interpolation.
            2. **Region** — `auto` mode checks whether the frame border looks like a plain backdrop; if so it runs OpenCV GrabCut, otherwise the whole frame is treated as fabric.
            3. **Palette** — pixels are sampled deterministically, clustered with K-means++ in CIELAB (K-means objective minimises within-cluster squared distance), every pixel is assigned to the nearest centroid, near-duplicate clusters (ΔE00 < 2) are merged and percentages are rounded with the largest-remainder method.
            4. **Naming** — each palette colour is matched to the nearest dataset colour using CIEDE2000 (perceptual colour difference). A runner-up is shown when it is within ΔE 2.
            5. **Fabric read** — texture descriptors (Laplacian variance, Canny edge density, GLCM contrast/homogeneity/energy/correlation, LBP entropy, CIELAB lightness spread), repetition (autocorrelation of high-pass luminance), colour-family grouping and contour shape checks produce heuristic observations.
            6. **Recommendations** — nine garments are scored from curated fabric-fit tables (surface 35%, pattern 25%, lightness 20%, sheen 20%). With preferences, the score blends 55% fabric fit with 45% preference fit (garment type 40%, occasion 25%, aesthetic 20%, fit 15%). Companion colours use colour-wheel relationships plus lightness/chroma balance. Every number is shown in the score breakdown.
            """
        )
    st.markdown(
        f'<div class="fq-footer">Fabriq AI · deterministic, explainable fabric analysis · '
        f'visual analysis took {visuals.timings_ms["visual_total_ms"]:.0f} ms on this machine · '
        "scores are heuristic match values, not statistical probabilities.</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
