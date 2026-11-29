"""Generate dark and light GitHub profile hero banners (1180x610) as SVG.

Source of truth for:
  - assets/github-banner-dark.svg
  - assets/github-banner-light.svg
"""

from __future__ import annotations

import argparse
import base64
import html
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

WIDTH = 1180
HEIGHT = 610

BAYER_4X4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    / 16.0
    - 0.5
)

THEMES = {
    "dark": {
        "bg": "#090C12",
        "bg_card": "#0D111A",
        "bg_panel": "#0B0F17",
        "bg_panel_header": "#111726",
        "grid": "#171E2E",
        "border": "#1F293D",
        "border_strong": "#2C3954",
        "text_primary": "#F3F6FC",
        "text_secondary": "#94A3B8",
        "text_muted": "#64748B",
        "accent_primary": "#8B5CF6",
        "accent_primary_soft": "#A78BFA",
        "accent_secondary": "#22D3EE",
        "status_ok": "#10B981",
        "leader": "#334155",
        "portrait_shadow": (11, 15, 23),
        "portrait_mid": (78, 72, 128),
        "portrait_high": (224, 228, 248),
        "portrait_bg": (13, 17, 26),
        "dither_strength": 0.11,
        "bg_attenuation": 0.91,
    },
    "light": {
        "bg": "#F4F6FA",
        "bg_card": "#FFFFFF",
        "bg_panel": "#FAFBFD",
        "bg_panel_header": "#F0F3F9",
        "grid": "#E4E9F2",
        "border": "#D8E0EE",
        "border_strong": "#C1CCE0",
        "text_primary": "#0F172A",
        "text_secondary": "#475569",
        "text_muted": "#64748B",
        "accent_primary": "#6D28D9",
        "accent_primary_soft": "#7C3AED",
        "accent_secondary": "#0891B2",
        "status_ok": "#059669",
        "leader": "#CBD5E1",
        "portrait_shadow": (22, 26, 46),
        "portrait_mid": (102, 106, 148),
        "portrait_high": (244, 246, 252),
        "portrait_bg": (245, 247, 252),
        "dither_strength": 0.09,
        "bg_attenuation": 0.94,
    },
}

SYSTEM_SPEC_ROWS = [
    ("SYSTEM.STATUS", "BUILDING", True),
    ("FOCUS", "AI / ML / NLP", False),
    ("SPECIALIZATION", "GENERATIVE AI", False),
    ("CURRENT_MODE", "LEARNING + BUILDING", False),
    ("PRIMARY_LANGUAGE", "PYTHON", False),
    ("DATA_LAYER", "SQL / POWER BI", False),
    ("AUTOMATION", "AI AGENTS / N8N", False),
    ("LOCATION", "PARIS, FRANCE", False),
]


def _compute_subject_matte(rgb: np.ndarray) -> np.ndarray:
    """Compute a soft foreground matte separating head/shoulders from background."""
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    # Outer corners are very likely background
    mask[: int(h * 0.14), : int(w * 0.22)] = cv2.GC_BGD
    mask[: int(h * 0.12), int(w * 0.82) :] = cv2.GC_BGD
    mask[int(h * 0.14) : int(h * 0.65), : int(w * 0.12)] = cv2.GC_BGD

    # Central head + collar ellipse is probable/definite foreground
    yy, xx = np.ogrid[:h, :w]
    head_ellipse = ((xx - w * 0.54) / (w * 0.28)) ** 2 + (
        (yy - h * 0.44) / (h * 0.34)
    ) ** 2 <= 1.0
    collar_region = (yy >= int(h * 0.72)) & (xx >= int(w * 0.10)) & (xx <= int(w * 0.90))
    mask[head_ellipse] = cv2.GC_PR_FGD
    mask[collar_region] = cv2.GC_PR_FGD

    inner_face = ((xx - w * 0.56) / (w * 0.16)) ** 2 + (
        (yy - h * 0.43) / (h * 0.20)
    ) ** 2 <= 1.0
    mask[inner_face] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(bgr, mask, None, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)

    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(
        np.float32
    )
    # Feather and combine with a soft portrait oval so transitions stay natural
    fg_smooth = cv2.GaussianBlur(fg, (0, 0), sigmaX=max(w, h) * 0.032)

    radial_x = (xx - w * 0.52) / (w * 0.46)
    radial_y = (yy - h * 0.50) / (h * 0.48)
    oval = np.clip(1.0 - np.maximum(0.0, (radial_x**2 + radial_y**2 - 0.55) / 0.55), 0.0, 1.0).astype(
        np.float32
    )
    oval = cv2.GaussianBlur(oval, (0, 0), sigmaX=max(w, h) * 0.03)

    # Edge vignette to fade cleanly at outer frame borders
    edge_x = np.clip(np.minimum(xx, w - 1 - xx) / (w * 0.09), 0.0, 1.0)
    edge_y_top = np.clip(yy / (h * 0.08), 0.0, 1.0)
    edge_y_bot = np.clip((h - 1 - yy) / (h * 0.08), 0.0, 1.0)
    border_fade = (edge_x * edge_y_top * edge_y_bot).astype(np.float32)

    matte = np.clip(0.75 * fg_smooth + 0.25 * oval, 0.0, 1.0) * border_fade
    return np.clip(matte, 0.0, 1.0)


def process_portrait_png_b64(
    portrait_path: Path, theme: dict, target_w: int = 336, target_h: int = 396
) -> str:
    """Create a refined single-hue halftone portrait PNG encoded as base64."""
    img = ImageOps.exif_transpose(Image.open(portrait_path)).convert("RGB")
    src_w, src_h = img.size

    # Expand canvas slightly for balanced head-and-shoulders breathing room
    pad_left = int(src_w * 0.06)
    pad_right = int(src_w * 0.06)
    pad_top = int(src_h * 0.12)
    pad_bottom = int(src_h * 0.04)

    padded = Image.new(
        "RGB", (src_w + pad_left + pad_right, src_h + pad_top + pad_bottom), (24, 26, 36)
    )
    padded.paste(img, (pad_left, pad_top))

    # Resize to working resolution (2x halftone grid -> crisp micro-dots)
    work_w, work_h = target_w, target_h
    aspect_src = padded.width / padded.height
    aspect_dst = work_w / work_h
    if aspect_src > aspect_dst:
        new_h = work_h
        new_w = int(round(work_h * aspect_src))
    else:
        new_w = work_w
        new_h = int(round(work_w / aspect_src))
    resized = padded.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = max(0, (new_w - work_w) // 2)
    top = max(0, (new_h - work_h) // 2)
    cropped = resized.crop((left, top, left + work_w, top + work_h))

    rgb = np.asarray(cropped, dtype=np.uint8)
    matte = _compute_subject_matte(rgb)

    # Perceptual luminance with gentle highlight compression & controlled contrast
    lum = (
        0.299 * rgb[:, :, 0].astype(np.float32)
        + 0.587 * rgb[:, :, 1].astype(np.float32)
        + 0.114 * rgb[:, :, 2].astype(np.float32)
    ) / 255.0

    # Local contrast balance (subtle CLAHE on luminance)
    lum_u8 = np.clip(lum * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    lum_bal = 0.60 * lum + 0.40 * (clahe.apply(lum_u8).astype(np.float32) / 255.0)

    # Soft S-curve contrast without clipping highlights/shadows
    lum_scurve = np.clip(0.5 + (lum_bal - 0.5) * 1.18, 0.04, 0.94)
    # Tame strong warm sun flare on cheek
    lum_scurve = np.where(
        lum_scurve > 0.72, 0.72 + (lum_scurve - 0.72) * 0.62, lum_scurve
    )

    # Attenuate background luminance toward card tone while preserving subtle depth
    bg_fade = 1.0 - theme["bg_attenuation"] * (1.0 - matte)
    if theme is THEMES["dark"]:
        tone = lum_scurve * bg_fade
    else:
        # In light theme, fade background toward high key (0.94)
        tone = lum_scurve * matte + (0.93 * (1.0 - matte) + lum_scurve * 0.08 * matte)
        tone = np.clip(tone, 0.05, 0.96)

    # Apply subtle ordered Bayer 4x4 halftone texture (2x2 pixel cells for clean visibility)
    tiled_bayer = np.tile(
        np.repeat(np.repeat(BAYER_4X4, 2, axis=0), 2, axis=1),
        (work_h // 8 + 2, work_w // 8 + 2),
    )[:work_h, :work_w]

    # Less dither in bright facial highlights, slightly more in midtones/edges
    dither_weight = theme["dither_strength"] * (0.55 + 0.45 * (1.0 - np.abs(tone - 0.45)))
    toned = np.clip(tone + tiled_bayer * dither_weight, 0.0, 1.0)

    # Map scalar tone [0..1] to 3-stop single-hue palette
    c0 = np.array(theme["portrait_shadow"], dtype=np.float32)
    c1 = np.array(theme["portrait_mid"], dtype=np.float32)
    c2 = np.array(theme["portrait_high"], dtype=np.float32)

    out_rgb = np.zeros((work_h, work_w, 3), dtype=np.float32)
    low_mask = toned <= 0.5
    t_low = np.clip(toned / 0.5, 0.0, 1.0)[..., None]
    t_high = np.clip((toned - 0.5) / 0.5, 0.0, 1.0)[..., None]

    out_rgb = np.where(
        low_mask[..., None],
        c0 * (1.0 - t_low) + c1 * t_low,
        c1 * (1.0 - t_high) + c2 * t_high,
    )

    # Blend clean outer edge into portrait card background
    bg_col = np.array(theme["portrait_bg"], dtype=np.float32)
    edge_blend = np.clip(matte * 1.15 + 0.08, 0.0, 1.0)[..., None]
    # Ensure very outer 12px fades cleanly
    yy, xx = np.ogrid[:work_h, :work_w]
    min_x = np.minimum(xx, work_w - 1 - xx)
    min_y = np.minimum(yy, work_h - 1 - yy)
    outer = np.clip(np.minimum(min_x, min_y) / 14.0, 0.0, 1.0)[..., None]
    alpha_mix = edge_blend * outer
    final_rgb = out_rgb * alpha_mix + bg_col * (1.0 - alpha_mix)

    out_img = Image.fromarray(np.clip(final_rgb, 0, 255).astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    out_img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_svg(theme_name: str, portrait_b64: str) -> str:
    """Render the complete 1180x610 command-center SVG banner."""
    t = THEMES[theme_name]
    sans = "Inter, Segoe UI, -apple-system, BlinkMacSystemFont, Helvetica Neue, Arial, sans-serif"
    mono = "JetBrains Mono, Cascadia Mono, SFMono-Regular, Consolas, Liberation Mono, monospace"

    # Layout constants
    card_x, card_y, card_w, card_h = 20, 20, 1140, 570
    left_x, left_y, left_w, left_h = 46, 46, 366, 518
    right_x = 446
    right_w = 688

    # Portrait placement inside left module
    img_w, img_h = 336, 396
    img_x = left_x + (left_w - img_w) // 2
    img_y = left_y + 48

    # System spec table coordinates
    panel_x = right_x
    panel_y = 228
    panel_w = right_w
    panel_h = 336

    key_x = panel_x + 24
    val_x = panel_x + 304
    row_start_y = panel_y + 72
    row_step = 34
    mono_char_w = 8.65  # ~13.5px monospace advance + 0.8px tracking

    rows_svg: list[str] = []
    for idx, (key, val, is_status) in enumerate(SYSTEM_SPEC_ROWS):
        y = row_start_y + idx * row_step
        key_end = key_x + len(key) * mono_char_w + 14
        leader_end = val_x - 16

        val_fill = t["status_ok"] if is_status else t["text_primary"]
        status_dot = ""
        text_val_x = val_x
        if is_status:
            status_dot = (
                f'<circle cx="{val_x + 5}" cy="{y - 4.5}" r="4" fill="{t["status_ok"]}">'
                f'<animate attributeName="opacity" values="0.55;1;0.55" dur="3.2s" repeatCount="indefinite"/>'
                f"</circle>"
            )
            text_val_x = val_x + 17

        rows_svg.append(
            f'<text x="{key_x}" y="{y}" font-family="{mono}" font-size="13.5" '
            f'font-weight="500" letter-spacing="0.8" fill="{t["text_secondary"]}">{html.escape(key)}</text>'
            f'<line x1="{key_end:.1f}" y1="{y - 4}" x2="{leader_end:.1f}" y2="{y - 4}" '
            f'stroke="{t["leader"]}" stroke-width="1.4" stroke-dasharray="1.5 6" stroke-linecap="round"/>'
            f"{status_dot}"
            f'<text x="{text_val_x}" y="{y}" font-family="{mono}" font-size="13.5" '
            f'font-weight="600" letter-spacing="0.8" fill="{val_fill}">{html.escape(val)}</text>'
        )

    # Subtle architectural background grid lines (vertical + horizontal)
    grid_lines = []
    for gx in range(80, WIDTH, 60):
        grid_lines.append(
            f'<line x1="{gx}" y1="{card_y}" x2="{gx}" y2="{card_y + card_h}" stroke="{t["grid"]}" stroke-width="1"/>'
        )
    for gy in range(80, HEIGHT, 60):
        grid_lines.append(
            f'<line x1="{card_x}" y1="{gy}" x2="{card_x + card_w}" y2="{gy}" stroke="{t["grid"]}" stroke-width="1"/>'
        )

    # Subtle corner reticle ticks for left portrait frame
    b_len = 12
    px1, py1 = img_x, img_y
    px2, py2 = img_x + img_w, img_y + img_h

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="Jaydutt Dave — AI and Data Science Banner">
  <defs>
    <linearGradient id="accentBar-{theme_name}" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="{t['accent_primary']}"/>
      <stop offset="100%" stop-color="{t['accent_secondary']}"/>
    </linearGradient>
    <clipPath id="cardClip-{theme_name}">
      <rect x="{card_x}" y="{card_y}" width="{card_w}" height="{card_h}" rx="14"/>
    </clipPath>
    <clipPath id="portraitClip-{theme_name}">
      <rect x="{img_x}" y="{img_y}" width="{img_w}" height="{img_h}" rx="8"/>
    </clipPath>
  </defs>

  <!-- Outer canvas -->
  <rect width="{WIDTH}" height="{HEIGHT}" fill="{t['bg']}"/>

  <!-- Main command center frame -->
  <g clip-path="url(#cardClip-{theme_name})">
    <rect x="{card_x}" y="{card_y}" width="{card_w}" height="{card_h}" fill="{t['bg_card']}"/>
    <g opacity="0.55">
      {''.join(grid_lines)}
    </g>
    <!-- Top 2px restrained accent rule -->
    <rect x="{card_x}" y="{card_y}" width="{card_w}" height="2.5" fill="url(#accentBar-{theme_name})"/>
  </g>
  <rect x="{card_x}" y="{card_y}" width="{card_w}" height="{card_h}" rx="14" fill="none" stroke="{t['border']}" stroke-width="1.2"/>

  <!-- LEFT MODULE: Portrait Card -->
  <rect x="{left_x}" y="{left_y}" width="{left_w}" height="{left_h}" rx="10" fill="{t['bg_panel']}" stroke="{t['border_strong']}" stroke-width="1"/>

  <!-- Portrait header bar -->
  <text x="{left_x + 16}" y="{left_y + 28}" font-family="{mono}" font-size="11" font-weight="600" letter-spacing="1.4" fill="{t['text_muted']}">UNIT // JD-01</text>
  <text x="{left_x + left_w - 16}" y="{left_y + 28}" text-anchor="end" font-family="{mono}" font-size="11" font-weight="500" letter-spacing="1.1" fill="{t['accent_secondary']}">48.8566 N  2.3522 E</text>

  <!-- Portrait raster (single-hue + subtle halftone) -->
  <g clip-path="url(#portraitClip-{theme_name})">
    <image x="{img_x}" y="{img_y}" width="{img_w}" height="{img_h}" preserveAspectRatio="xMidYMid slice" href="data:image/png;base64,{portrait_b64}"/>
  </g>
  <rect x="{img_x}" y="{img_y}" width="{img_w}" height="{img_h}" rx="8" fill="none" stroke="{t['border']}" stroke-width="1"/>

  <!-- Minimal corner brackets around portrait -->
  <path d="M {px1} {py1 + b_len} L {px1} {py1} L {px1 + b_len} {py1}" fill="none" stroke="{t['accent_primary_soft']}" stroke-width="1.5"/>
  <path d="M {px2 - b_len} {py1} L {px2} {py1} L {px2} {py1 + b_len}" fill="none" stroke="{t['accent_primary_soft']}" stroke-width="1.5"/>
  <path d="M {px1} {py2 - b_len} L {px1} {py2} L {px1 + b_len} {py2}" fill="none" stroke="{t['accent_secondary']}" stroke-width="1.5"/>
  <path d="M {px2 - b_len} {py2} L {px2} {py2} L {px2} {py2 - b_len}" fill="none" stroke="{t['accent_secondary']}" stroke-width="1.5"/>

  <!-- Portrait footer bar -->
  <line x1="{left_x + 16}" y1="{left_y + left_h - 48}" x2="{left_x + left_w - 16}" y2="{left_y + left_h - 48}" stroke="{t['border']}" stroke-width="1"/>
  <circle cx="{left_x + 22}" cy="{left_y + left_h - 24}" r="3.5" fill="{t['status_ok']}"/>
  <text x="{left_x + 34}" y="{left_y + left_h - 20}" font-family="{mono}" font-size="11.5" font-weight="600" letter-spacing="1.1" fill="{t['text_secondary']}">AI ENGINEER</text>
  <text x="{left_x + left_w - 16}" y="{left_y + left_h - 20}" text-anchor="end" font-family="{mono}" font-size="11.5" font-weight="500" letter-spacing="1.0" fill="{t['text_muted']}">APPLIED AI</text>

  <!-- RIGHT MODULE: Identity + System Spec -->
  <text x="{right_x}" y="{left_y + 22}" font-family="{mono}" font-size="11.5" font-weight="600" letter-spacing="1.8" fill="{t['text_muted']}">PROFILE // AI SYSTEMS &amp; APPLIED ML</text>
  <text x="{right_x + right_w}" y="{left_y + 22}" text-anchor="end" font-family="{mono}" font-size="11.5" font-weight="500" letter-spacing="1.2" fill="{t['accent_primary_soft']}">NOVEXA.BUILD</text>

  <text x="{right_x}" y="{left_y + 76}" font-family="{sans}" font-size="46" font-weight="800" letter-spacing="1.5" fill="{t['text_primary']}">JAYDUTT DAVE</text>
  <text x="{right_x}" y="{left_y + 112}" font-family="{sans}" font-size="20" font-weight="700" letter-spacing="3.2" fill="{t['accent_primary_soft']}">AI &amp; DATA SCIENCE</text>

  <!-- Discipline strip -->
  <rect x="{right_x}" y="{left_y + 132}" width="6" height="22" rx="2" fill="url(#accentBar-{theme_name})"/>
  <text x="{right_x + 16}" y="{left_y + 148}" font-family="{mono}" font-size="13.5" font-weight="600" letter-spacing="1.6" fill="{t['accent_secondary']}">ML  •  NLP  •  GENERATIVE AI  •  AUTOMATION</text>

  <!-- Terminal / System Info Panel -->
  <rect x="{panel_x}" y="{panel_y}" width="{panel_w}" height="{panel_h}" rx="10" fill="{t['bg_panel']}" stroke="{t['border_strong']}" stroke-width="1"/>
  <path d="M {panel_x} {panel_y + 10} Q {panel_x} {panel_y} {panel_x + 10} {panel_y} L {panel_x + panel_w - 10} {panel_y} Q {panel_x + panel_w} {panel_y} {panel_x + panel_w} {panel_y + 10} L {panel_x + panel_w} {panel_y + 34} L {panel_x} {panel_y + 34} Z" fill="{t['bg_panel_header']}"/>
  <line x1="{panel_x}" y1="{panel_y + 34}" x2="{panel_x + panel_w}" y2="{panel_y + 34}" stroke="{t['border']}" stroke-width="1"/>

  <circle cx="{panel_x + 18}" cy="{panel_y + 17}" r="3.5" fill="{t['accent_primary']}"/>
  <circle cx="{panel_x + 31}" cy="{panel_y + 17}" r="3.5" fill="{t['accent_secondary']}"/>
  <circle cx="{panel_x + 44}" cy="{panel_y + 17}" r="3.5" fill="{t['border_strong']}"/>
  <text x="{panel_x + 62}" y="{panel_y + 21}" font-family="{mono}" font-size="11" font-weight="600" letter-spacing="1.4" fill="{t['text_muted']}">SYSTEM.TELEMETRY  //  CORE_STACK</text>
  <text x="{panel_x + panel_w - 20}" y="{panel_y + 21}" text-anchor="end" font-family="{mono}" font-size="11" font-weight="500" letter-spacing="1.0" fill="{t['text_muted']}">v2.0</text>

  <!-- Aligned spec rows with dotted leaders -->
  {''.join(rows_svg)}
</svg>
"""
    return svg


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Generate GitHub hero banners.")
    parser.add_argument(
        "--portrait",
        type=Path,
        default=repo_root / "assets" / "portrait_source.jpg",
        help="Path to source portrait image.",
    )
    args = parser.parse_args()

    out_dir = repo_root / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    for theme_name, theme in THEMES.items():
        portrait_b64 = process_portrait_png_b64(args.portrait, theme)
        svg_text = build_svg(theme_name, portrait_b64)
        out_path = out_dir / f"github-banner-{theme_name}.svg"
        out_path.write_text(svg_text, encoding="utf-8")
        print(f"Generated {out_path} ({len(svg_text) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
