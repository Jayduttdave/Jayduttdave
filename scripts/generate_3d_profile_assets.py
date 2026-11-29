"""Generate 3D / holographic AI command-center SVG assets for GitHub profile README.

Source of truth for:
  - assets/profile-3d-hero-dark.svg
  - assets/profile-3d-hero-light.svg
  - assets/ai-pipeline-dark.svg
  - assets/ai-pipeline-light.svg
  - assets/hud-capabilities-dark.svg / -light.svg
  - assets/hud-projects-dark.svg / -light.svg
  - assets/hud-activity-dark.svg / -light.svg
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

SANS = "Inter, Segoe UI, -apple-system, BlinkMacSystemFont, Helvetica Neue, Arial, sans-serif"
MONO = "JetBrains Mono, Cascadia Mono, SFMono-Regular, Consolas, Liberation Mono, monospace"

THEMES = {
    "dark": {
        "bg": "#06080E",
        "bg_deep": "#090D16",
        "bg_panel": "#0B101B",
        "bg_panel_back": "#070A12",
        "bg_panel_header": "#111829",
        "grid": "#141C2E",
        "grid_persp": "#1D2842",
        "border": "#1F2B42",
        "border_glow": "#4C3585",
        "border_cyan": "#165E73",
        "text_primary": "#F3F6FC",
        "text_secondary": "#94A3B8",
        "text_muted": "#64748B",
        "accent_primary": "#8B5CF6",
        "accent_primary_soft": "#A78BFA",
        "accent_secondary": "#22D3EE",
        "accent_secondary_soft": "#67E8F9",
        "status_ok": "#10B981",
        "shadow": "#020408",
        "is_dark": True,
    },
    "light": {
        "bg": "#F2F5FA",
        "bg_deep": "#FFFFFF",
        "bg_panel": "#FAFBFD",
        "bg_panel_back": "#E6ECF5",
        "bg_panel_header": "#EEF2F9",
        "grid": "#E2E8F2",
        "grid_persp": "#CBD5E6",
        "border": "#CBD5E1",
        "border_glow": "#8B5CF6",
        "border_cyan": "#0891B2",
        "text_primary": "#0F172A",
        "text_secondary": "#475569",
        "text_muted": "#64748B",
        "accent_primary": "#6D28D9",
        "accent_primary_soft": "#7C3AED",
        "accent_secondary": "#0891B2",
        "accent_secondary_soft": "#0E7490",
        "status_ok": "#059669",
        "shadow": "#CBD5E1",
        "is_dark": False,
    },
}

TERMINAL_LINES = [
    ("$ initialize jaydutt.ai", "cmd"),
    ("> loading machine_learning........ OK", "ok"),
    ("> loading nlp_transformers....... OK", "ok"),
    ("> loading llm_rag................ OK", "ok"),
    ("> loading ai_agents.............. OK", "ok"),
    ("> loading computer_vision........ OK", "ok"),
    ("> loading analytics_bi........... OK", "ok"),
    ("SYSTEM READY", "ready"),
]

SYSTEM_PILLS = [
    ("CORE", "MACHINE LEARNING", "primary"),
    ("NLP", "TRANSFORMERS", "secondary"),
    ("LLM/RAG", "ACTIVE", "ok"),
    ("AGENTS", "ACTIVE", "ok"),
    ("VISION", "ACTIVE", "ok"),
    ("DATA/BI", "ACTIVE", "secondary"),
]


def _compute_subject_matte(rgb: np.ndarray) -> np.ndarray:
    """Compute a soft foreground matte separating head/shoulders from background."""
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    mask[: int(h * 0.14), : int(w * 0.22)] = cv2.GC_BGD
    mask[: int(h * 0.12), int(w * 0.82) :] = cv2.GC_BGD
    mask[int(h * 0.14) : int(h * 0.65), : int(w * 0.12)] = cv2.GC_BGD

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
    fg_smooth = cv2.GaussianBlur(fg, (0, 0), sigmaX=max(w, h) * 0.03)

    radial_x = (xx - w * 0.52) / (w * 0.46)
    radial_y = (yy - h * 0.50) / (h * 0.48)
    oval = np.clip(
        1.0 - np.maximum(0.0, (radial_x**2 + radial_y**2 - 0.55) / 0.55), 0.0, 1.0
    ).astype(np.float32)
    oval = cv2.GaussianBlur(oval, (0, 0), sigmaX=max(w, h) * 0.025)

    edge_x = np.clip(np.minimum(xx, w - 1 - xx) / (w * 0.09), 0.0, 1.0)
    edge_y_top = np.clip(yy / (h * 0.08), 0.0, 1.0)
    edge_y_bot = np.clip((h - 1 - yy) / (h * 0.08), 0.0, 1.0)
    border_fade = (edge_x * edge_y_top * edge_y_bot).astype(np.float32)

    return np.clip((0.78 * fg_smooth + 0.22 * oval) * border_fade, 0.0, 1.0)


def generate_pointcloud_portrait_b64(
    portrait_path: Path, theme: dict, out_w: int = 430, out_h: int = 470
) -> str:
    """Render a 3D particle / point-cloud holographic portrait with edge contours."""
    img = ImageOps.exif_transpose(Image.open(portrait_path)).convert("RGB")
    src_w, src_h = img.size

    pad_l, pad_r = int(src_w * 0.09), int(src_w * 0.09)
    pad_t, pad_b = int(src_h * 0.14), int(src_h * 0.05)
    padded = Image.new(
        "RGB", (src_w + pad_l + pad_r, src_h + pad_t + pad_b), (16, 18, 28)
    )
    padded.paste(img, (pad_l, pad_t))

    # Work at 2x resolution for crisp supersampled particles
    w, h = out_w * 2, out_h * 2
    aspect_src = padded.width / padded.height
    aspect_dst = w / h
    if aspect_src > aspect_dst:
        nh = h
        nw = int(round(h * aspect_src))
    else:
        nw = w
        nh = int(round(w / aspect_src))
    resized = padded.resize((nw, nh), Image.Resampling.LANCZOS)
    left, top = max(0, (nw - w) // 2), max(0, (nh - h) // 2)
    cropped = resized.crop((left, top, left + w, top + h))

    rgb = np.asarray(cropped, dtype=np.uint8)
    matte = _compute_subject_matte(rgb)

    lum = (
        0.299 * rgb[:, :, 0].astype(np.float32)
        + 0.587 * rgb[:, :, 1].astype(np.float32)
        + 0.114 * rgb[:, :, 2].astype(np.float32)
    ) / 255.0

    lum_u8 = np.clip(lum * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    lum_bal = 0.55 * lum + 0.45 * (clahe.apply(lum_u8).astype(np.float32) / 255.0)
    lum_bal = np.where(lum_bal > 0.75, 0.75 + (lum_bal - 0.75) * 0.55, lum_bal)

    # Edge magnitude for glowing contour particles
    blur_gray = cv2.GaussianBlur(lum_bal, (0, 0), sigmaX=1.6)
    gx = cv2.Sobel(blur_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur_gray, cv2.CV_32F, 0, 1, ksize=3)
    edges = np.sqrt(gx**2 + gy**2)
    edges = np.clip(edges / (np.percentile(edges, 98.5) + 1e-5), 0.0, 1.0)

    # Pseudo-depth map Z in [0, 1]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * 0.53, h * 0.44
    radial_z = np.clip(
        1.0 - (((xx - cx) / (w * 0.34)) ** 2 + ((yy - cy) / (h * 0.38)) ** 2), 0.0, 1.0
    )
    depth = np.clip(0.55 * radial_z + 0.30 * lum_bal + 0.15 * matte, 0.0, 1.0)

    is_dark = theme["is_dark"]
    canvas = np.zeros((h, w, 4), dtype=np.float32)

    # Layer 1: Soft continuous volumetric hologram underglow so facial features stay clear
    if is_dark:
        base_col = np.zeros((h, w, 3), dtype=np.float32)
        base_col[:, :, 0] = 38 + 90 * lum_bal + 24 * edges
        base_col[:, :, 1] = 30 + 70 * lum_bal + 95 * edges
        base_col[:, :, 2] = 75 + 150 * lum_bal + 120 * edges
        base_alpha = np.clip((0.18 + 0.34 * lum_bal) * matte, 0.0, 0.52)
    else:
        base_col = np.zeros((h, w, 3), dtype=np.float32)
        inv_l = 1.0 - lum_bal
        base_col[:, :, 0] = 35 + 75 * (1.0 - inv_l)
        base_col[:, :, 1] = 42 + 85 * (1.0 - inv_l)
        base_col[:, :, 2] = 95 + 100 * (1.0 - inv_l)
        base_alpha = np.clip((0.15 + 0.28 * inv_l) * matte, 0.0, 0.44)

    canvas[:, :, :3] = np.clip(base_col, 0, 255)
    canvas[:, :, 3] = base_alpha * 255.0

    # Layer 2: Soft edge bloom layer
    bloom = np.zeros((h, w, 4), dtype=np.float32)
    edge_mask = np.clip(edges * matte, 0.0, 1.0)
    if is_dark:
        bloom[:, :, 0] = 56.0  # R
        bloom[:, :, 1] = 189.0  # G (cyan-violet glow)
        bloom[:, :, 2] = 248.0  # B
        bloom[:, :, 3] = np.clip(edge_mask * 190.0, 0, 255)
    else:
        bloom[:, :, 0] = 109.0
        bloom[:, :, 1] = 40.0
        bloom[:, :, 2] = 217.0
        bloom[:, :, 3] = np.clip(edge_mask * 115.0, 0, 255)
    bloom = cv2.GaussianBlur(bloom, (0, 0), sigmaX=7.0)

    # Alpha-composite bloom onto canvas
    ba = bloom[:, :, 3:4] / 255.0
    ca = canvas[:, :, 3:4] / 255.0
    out_a = ba + ca * (1.0 - ba)
    safe_a = np.maximum(out_a, 1e-5)
    canvas[:, :, :3] = (
        bloom[:, :, :3] * ba + canvas[:, :, :3] * ca * (1.0 - ba)
    ) / safe_a
    canvas[:, :, 3:4] = out_a * 255.0

    # Layer 3: Thousands of crisp 3D depth-projected particles
    particle_layer = np.zeros((h, w, 4), dtype=np.uint8)
    rng = np.random.default_rng(42)

    step = 6  # ~120x130 grid -> ~4,500+ particles inside matte
    for gy_i in range(14, h - 14, step):
        row_offset = (step // 2) if ((gy_i // step) % 2 == 1) else 0
        for gx_i in range(14 + row_offset, w - 14, step):
            m = float(matte[gy_i, gx_i])
            e = float(edges[gy_i, gx_i])
            l_val = float(lum_bal[gy_i, gx_i])
            z = float(depth[gy_i, gx_i])

            # Threshold: dense inside subject, sparse dissolving particles near boundary
            if m < 0.08:
                continue
            if m < 0.45 and rng.random() > m * 1.45:
                continue
            # Preserve clean dark shadows while keeping edge particles
            density_score = 0.55 * l_val + 0.45 * e if is_dark else 0.55 * (1.0 - l_val) + 0.45 * e
            if m > 0.45 and density_score < 0.14 and rng.random() > 0.35:
                continue

            # Subtle 3D relief projection
            jx = rng.uniform(-1.1, 1.1)
            jy = rng.uniform(-1.1, 1.1)
            px = int(round(gx_i + (gx_i - cx) * 0.032 * (z - 0.35) + jx))
            py = int(round(gy_i - 6.0 * z + jy))
            if not (4 <= px < w - 4 and 4 <= py < h - 4):
                continue

            if is_dark:
                # Color ramp: violet shadow -> lavender mid -> cyan/ice highlight
                t_c = np.clip(0.62 * l_val + 0.45 * e + 0.18 * z, 0.0, 1.0)
                if t_c < 0.55:
                    u = t_c / 0.55
                    r_c = int(109 + u * (167 - 109))
                    g_c = int(40 + u * (139 - 40))
                    b_c = int(217 + u * (250 - 217))
                else:
                    u = (t_c - 0.55) / 0.45
                    r_c = int(167 + u * (190 - 167))
                    g_c = int(139 + u * (242 - 139))
                    b_c = int(250 + u * (255 - 250))
                if e > 0.38:
                    r_c = int(0.45 * r_c + 0.55 * 34)
                    g_c = int(0.45 * g_c + 0.55 * 211)
                    b_c = int(0.45 * b_c + 0.55 * 238)
                alpha_p = int(np.clip((115 + 140 * density_score) * min(1.0, m * 1.4), 35, 255))
            else:
                t_c = np.clip(0.65 * (1.0 - l_val) + 0.40 * e, 0.0, 1.0)
                r_c = int(124 - t_c * 102)
                g_c = int(58 - t_c * 32)
                b_c = int(237 - t_c * 155)
                if e > 0.40:
                    r_c, g_c, b_c = 8, 145, 178
                alpha_p = int(np.clip((110 + 145 * density_score) * min(1.0, m * 1.4), 40, 255))

            rad = 1 if (density_score < 0.38 and e < 0.35) else 2
            # BGR(A) for OpenCV
            cv2.circle(particle_layer, (px, py), rad, (b_c, g_c, r_c, alpha_p), -1, lineType=cv2.LINE_AA)

    # Layer 4: Outer floating dissolve particles around silhouette
    for _ in range(240):
        ang = rng.uniform(0, 2 * math.pi)
        dist = rng.uniform(0.32, 0.48)
        px = int(round(cx + math.cos(ang) * w * dist))
        py = int(round(cy + math.sin(ang) * h * dist * 1.05))
        if 8 <= px < w - 8 and 8 <= py < h - 8 and matte[py, px] < 0.35:
            if is_dark:
                col = (238, 211, 34, int(rng.integers(55, 145))) if rng.random() < 0.45 else (250, 139, 167, int(rng.integers(50, 135)))
            else:
                col = (178, 145, 8, int(rng.integers(50, 120))) if rng.random() < 0.45 else (217, 40, 109, int(rng.integers(50, 120)))
            cv2.circle(particle_layer, (px, py), int(rng.choice([1, 2])), col, -1, lineType=cv2.LINE_AA)

    # Composite particle layer over canvas
    pf = particle_layer.astype(np.float32)
    # Convert BGR -> RGB
    pf_rgb = pf[:, :, [2, 1, 0]]
    pa = pf[:, :, 3:4] / 255.0
    ca = canvas[:, :, 3:4] / 255.0
    out_a = pa + ca * (1.0 - pa)
    safe_a = np.maximum(out_a, 1e-5)
    canvas[:, :, :3] = (pf_rgb * pa + canvas[:, :, :3] * ca * (1.0 - pa)) / safe_a
    canvas[:, :, 3:4] = out_a * 255.0

    # Subtle holographic horizontal micro-scanlines (6% modulation)
    scan_mod = np.ones((h, 1, 1), dtype=np.float32)
    scan_mod[::6, 0, 0] = 0.90
    canvas[:, :, 3:4] *= scan_mod

    # Smooth circular hologram boundary fade so collar never clips at a hard box edge
    circ_r = np.sqrt(((xx - w * 0.5) / (w * 0.48)) ** 2 + ((yy - h * 0.49) / (h * 0.46)) ** 2)
    circ_fade = np.clip(1.0 - np.maximum(0.0, (circ_r - 0.78) / 0.22), 0.0, 1.0).astype(np.float32)
    canvas[:, :, 3:4] *= circ_fade[:, :, None]

    pil_out = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGBA")
    pil_out = pil_out.resize((out_w, out_h), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    pil_out.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _perspective_grid_svg(width: int, height: int, horizon_y: int, t: dict) -> str:
    """Create a 3D perspective floor grid converging toward a center vanishing point."""
    vp_x = width * 0.42
    lines: list[str] = []
    # Vertical converging rays
    for i in range(-12, 15):
        bx = vp_x + i * 115
        lines.append(
            f'<line x1="{vp_x:.1f}" y1="{horizon_y}" x2="{bx:.1f}" y2="{height}" '
            f'stroke="{t["grid_persp"]}" stroke-width="1"/>'
        )
    # Horizontal perspective rungs (exponential spacing)
    steps = [0.06, 0.13, 0.22, 0.34, 0.49, 0.67, 0.87]
    for s in steps:
        ry = horizon_y + (height - horizon_y) * s
        lines.append(
            f'<line x1="0" y1="{ry:.1f}" x2="{width}" y2="{ry:.1f}" '
            f'stroke="{t["grid_persp"]}" stroke-width="1" opacity="{0.35 + 0.55 * s:.2f}"/>'
        )
    return "".join(lines)


def build_3d_hero_svg(theme_name: str, portrait_b64: str) -> str:
    """Build the 1200x640 3D / holographic AI System Initialization hero SVG."""
    t = THEMES[theme_name]
    w, h = 1200, 640
    cx, cy = 314, 318  # Portrait core center

    persp_grid = _perspective_grid_svg(w, h, 435, t)

    # Background ortho grid (subtle upper HUD grid)
    ortho = []
    for gx in range(40, w, 48):
        ortho.append(f'<line x1="{gx}" y1="0" x2="{gx}" y2="435" stroke="{t["grid"]}" stroke-width="0.8"/>')
    for gy in range(40, 435, 48):
        ortho.append(f'<line x1="0" y1="{gy}" x2="{w}" y2="{gy}" stroke="{t["grid"]}" stroke-width="0.8"/>')

    # Floating data nodes around the 3D portrait sphere
    nodes = [
        (114, 150, "NODE_01 // ML", t["accent_primary_soft"], 3.5),
        (112, 344, "LATENT_SPACE", t["accent_secondary"], 3.0),
        (126, 488, "PARIS · 48.85N", t["text_muted"], 2.8),
        (506, 134, "TRANSFORMERS", t["accent_secondary"], 3.5),
        (518, 294, "RAG_INDEX", t["accent_primary_soft"], 3.2),
        (492, 478, "XAI // SHAP", t["status_ok"], 3.2),
    ]
    nodes_svg = []
    for idx, (nx, ny, label, col, rad) in enumerate(nodes):
        # Connect to portrait perimeter
        ang = math.atan2(ny - cy, nx - cx)
        tx = cx + math.cos(ang) * 188
        ty = cy + math.sin(ang) * 188
        anchor = "end" if nx < cx else "start"
        lx = nx - 10 if nx < cx else nx + 10
        nodes_svg.append(
            f'<line x1="{tx:.1f}" y1="{ty:.1f}" x2="{nx}" y2="{ny}" stroke="{t["border"]}" stroke-width="1" stroke-dasharray="3 4"/>'
            f'<circle cx="{nx}" cy="{ny}" r="{rad}" fill="{col}">'
            f'<animate attributeName="opacity" values="0.45;1;0.45" dur="{2.8 + idx * 0.45:.1f}s" repeatCount="indefinite"/>'
            f'</circle>'
            f'<text x="{lx}" y="{ny + 3.5}" text-anchor="{anchor}" font-family="{MONO}" font-size="9.5" font-weight="600" letter-spacing="1.0" fill="{t["text_muted"]}">{label}</text>'
        )

    # Terminal lines inside right-hand 3D panel
    term_x, term_y, term_w, term_h = 584, 214, 572, 248
    term_rows = []
    ty_start = term_y + 62
    for i, (txt, kind) in enumerate(TERMINAL_LINES):
        ry = ty_start + i * 22
        if kind == "cmd":
            fill = t["accent_secondary"]
            weight = "600"
        elif kind == "ready":
            fill = t["text_primary"]
            weight = "700"
        else:
            fill = t["text_secondary"]
            weight = "500"
        if kind == "ok":
            prefix, status = txt.rsplit("OK", 1)
            term_rows.append(
                f'<text x="{term_x + 22}" y="{ry}" font-family="{MONO}" font-size="12.5" font-weight="500" fill="{fill}">{html.escape(prefix)}'
                f'<tspan fill="{t["status_ok"]}" font-weight="700">OK</tspan></text>'
            )
        else:
            cursor = (
                f'<rect x="{term_x + 126}" y="{ry - 10}" width="8" height="12" fill="{t["accent_secondary"]}">'
                f'<animate attributeName="opacity" values="1;1;0;0" dur="1.1s" repeatCount="indefinite"/>'
                f"</rect>"
                if kind == "ready"
                else ""
            )
            term_rows.append(
                f'<text x="{term_x + 22}" y="{ry}" font-family="{MONO}" font-size="12.5" font-weight="{weight}" fill="{fill}">{html.escape(txt)}</text>'
                f"{cursor}"
            )

    # Compact status modules row below terminal
    pill_y = 482
    pills_svg = []
    pill_w, pill_h, gap = 184, 48, 10
    for idx, (k, v, tone) in enumerate(SYSTEM_PILLS):
        col_i = idx % 3
        row_i = idx // 3
        px = term_x + col_i * (pill_w + gap)
        py = pill_y + row_i * (pill_h + 10)
        dot_col = (
            t["status_ok"]
            if tone == "ok"
            else (t["accent_secondary"] if tone == "secondary" else t["accent_primary_soft"])
        )
        pills_svg.append(
            f'<rect x="{px + 3}" y="{py + 3}" width="{pill_w}" height="{pill_h}" rx="5" fill="{t["bg_panel_back"]}" opacity="0.85"/>'
            f'<rect x="{px}" y="{py}" width="{pill_w}" height="{pill_h}" rx="5" fill="{t["bg_panel"]}" stroke="{t["border"]}" stroke-width="1"/>'
            f'<circle cx="{px + 14}" cy="{py + 16}" r="3" fill="{dot_col}"/>'
            f'<text x="{px + 24}" y="{py + 19.5}" font-family="{MONO}" font-size="9.5" font-weight="600" letter-spacing="1.0" fill="{t["text_muted"]}">{k}</text>'
            f'<text x="{px + 14}" y="{py + 36}" font-family="{MONO}" font-size="11" font-weight="700" letter-spacing="0.6" fill="{t["text_primary"]}">{v}</text>'
        )

    # Decorative waveform trace (top-right telemetry accent, purely architectural)
    wave_pts = " ".join(
        f"{960 + k * 8},{84 + math.sin(k * 0.55) * 9 * math.cos(k * 0.18):.1f}"
        for k in range(25)
    )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="Jaydutt Dave — AI Engineer Command Center">
  <defs>
    <radialGradient id="coreGlow-{theme_name}" cx="26%" cy="50%" r="42%">
      <stop offset="0%" stop-color="{t['accent_primary']}" stop-opacity="{'0.22' if t['is_dark'] else '0.11'}"/>
      <stop offset="55%" stop-color="{t['accent_secondary']}" stop-opacity="{'0.08' if t['is_dark'] else '0.05'}"/>
      <stop offset="100%" stop-color="{t['bg']}" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="accentLine-{theme_name}" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="{t['accent_primary']}"/>
      <stop offset="55%" stop-color="{t['accent_secondary']}"/>
      <stop offset="100%" stop-color="{t['accent_primary']}" stop-opacity="0.2"/>
    </linearGradient>
    <linearGradient id="horizonFade-{theme_name}" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="{t['bg']}" stop-opacity="0.92"/>
      <stop offset="35%" stop-color="{t['bg']}" stop-opacity="0.1"/>
      <stop offset="100%" stop-color="{t['bg']}" stop-opacity="0.85"/>
    </linearGradient>
    <linearGradient id="scanBeam-{theme_name}" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="{t['accent_secondary']}" stop-opacity="0"/>
      <stop offset="50%" stop-color="{t['accent_secondary']}" stop-opacity="0.16"/>
      <stop offset="100%" stop-color="{t['accent_secondary']}" stop-opacity="0"/>
    </linearGradient>
    <clipPath id="frameClip-{theme_name}">
      <rect x="14" y="14" width="{w - 28}" height="{h - 28}" rx="12"/>
    </clipPath>
    <clipPath id="holoClip-{theme_name}">
      <circle cx="{cx}" cy="{cy}" r="184"/>
    </clipPath>
  </defs>

  <rect width="{w}" height="{h}" fill="{t['bg']}"/>

  <g clip-path="url(#frameClip-{theme_name})">
    <rect x="14" y="14" width="{w - 28}" height="{h - 28}" fill="{t['bg_deep']}"/>
    <g opacity="0.55">{''.join(ortho)}</g>

    <!-- 3D Perspective floor grid -->
    <g opacity="0.72">{persp_grid}</g>
    <rect x="0" y="425" width="{w}" height="{h - 425}" fill="url(#horizonFade-{theme_name})"/>
    <line x1="14" y1="435" x2="{w - 14}" y2="435" stroke="url(#accentLine-{theme_name})" stroke-width="1" opacity="0.5"/>

    <!-- Volumetric core halo -->
    <rect x="14" y="14" width="{w - 28}" height="{h - 28}" fill="url(#coreGlow-{theme_name})"/>

    <!-- Top command-center header strip -->
    <rect x="14" y="14" width="{w - 28}" height="38" fill="{t['bg_panel_header']}" opacity="0.92"/>
    <line x1="14" y1="52" x2="{w - 14}" y2="52" stroke="{t['border']}" stroke-width="1"/>
    <rect x="14" y="14" width="{w - 28}" height="2.5" fill="url(#accentLine-{theme_name})"/>

    <circle cx="38" cy="33" r="4" fill="{t['status_ok']}">
      <animate attributeName="opacity" values="0.5;1;0.5" dur="2.8s" repeatCount="indefinite"/>
    </circle>
    <text x="52" y="37" font-family="{MONO}" font-size="11" font-weight="700" letter-spacing="1.4" fill="{t['text_primary']}">SYSTEM: JAYDUTT_AI</text>
    <text x="234" y="37" font-family="{MONO}" font-size="11" font-weight="600" letter-spacing="1.2" fill="{t['status_ok']}">STATUS: ONLINE</text>
    <text x="{w - 36}" y="37" text-anchor="end" font-family="{MONO}" font-size="10.5" font-weight="600" letter-spacing="1.2" fill="{t['text_muted']}">MODE: AI &amp; DATA SCIENCE  //  PARIS</text>

    <!-- LEFT / CENTER: 3D Holographic Orbital Rings & Particle Portrait -->
    <ellipse cx="{cx}" cy="{cy + 165}" rx="178" ry="28" fill="none" stroke="{t['accent_secondary']}" stroke-width="1" opacity="0.35" stroke-dasharray="4 6"/>
    <ellipse cx="{cx}" cy="{cy + 165}" rx="126" ry="18" fill="none" stroke="{t['accent_primary']}" stroke-width="1.2" opacity="0.45"/>

    <g>
      <circle cx="{cx}" cy="{cy}" r="218" fill="none" stroke="{t['border']}" stroke-width="1" stroke-dasharray="2 8"/>
      <circle cx="{cx}" cy="{cy}" r="202" fill="none" stroke="{t['accent_primary']}" stroke-width="1.2" stroke-dasharray="48 18 14 26" opacity="0.55">
        <animateTransform attributeName="transform" type="rotate" from="0 {cx} {cy}" to="360 {cx} {cy}" dur="52s" repeatCount="indefinite"/>
      </circle>
      <circle cx="{cx}" cy="{cy}" r="188" fill="none" stroke="{t['accent_secondary']}" stroke-width="1" stroke-dasharray="24 16 6 20" opacity="0.55">
        <animateTransform attributeName="transform" type="rotate" from="360 {cx} {cy}" to="0 {cx} {cy}" dur="40s" repeatCount="indefinite"/>
      </circle>
    </g>

    <!-- Floating telemetry nodes around portrait -->
    {''.join(nodes_svg)}

    <!-- 3D Point-cloud portrait + subtle holographic scan beam -->
    <g clip-path="url(#holoClip-{theme_name})">
      <image x="{cx - 215}" y="{cy - 235}" width="430" height="470" preserveAspectRatio="xMidYMid slice" href="data:image/png;base64,{portrait_b64}"/>
      <rect x="{cx - 190}" y="{cy - 175}" width="380" height="14" fill="url(#scanBeam-{theme_name})">
        <animate attributeName="y" values="{cy - 175};{cy + 165};{cy - 175}" dur="7s" repeatCount="indefinite"/>
      </rect>
    </g>

    <!-- Portrait reticle crosshairs -->
    <line x1="{cx - 208}" y1="{cy}" x2="{cx - 190}" y2="{cy}" stroke="{t['accent_secondary']}" stroke-width="1.3" opacity="0.7"/>
    <line x1="{cx + 190}" y1="{cy}" x2="{cx + 208}" y2="{cy}" stroke="{t['accent_secondary']}" stroke-width="1.3" opacity="0.7"/>
    <text x="{cx}" y="{cy + 236}" text-anchor="middle" font-family="{MONO}" font-size="10" font-weight="600" letter-spacing="1.6" fill="{t['accent_secondary_soft']}">POINT_CLOUD // IDENTITY_RECONSTRUCTED</text>

    <!-- RIGHT: Hero Identity + Layered 3D Terminal Panel -->
    <text x="{term_x}" y="90" font-family="{MONO}" font-size="11" font-weight="600" letter-spacing="1.6" fill="{t['accent_secondary']}">AI ENGINEER COMMAND CENTER</text>
    <polyline points="{wave_pts}" fill="none" stroke="{t['accent_primary_soft']}" stroke-width="1.4" opacity="0.7"/>

    <text x="{term_x}" y="138" font-family="{SANS}" font-size="44" font-weight="800" letter-spacing="1.4" fill="{t['text_primary']}">JAYDUTT DAVE</text>
    <text x="{term_x}" y="170" font-family="{SANS}" font-size="17" font-weight="700" letter-spacing="2.8" fill="{t['accent_primary_soft']}">AI &amp; DATA SCIENCE</text>
    <text x="{term_x}" y="194" font-family="{MONO}" font-size="11.5" font-weight="500" letter-spacing="1.0" fill="{t['text_secondary']}">ML · NLP · GENERATIVE AI · AI AGENTS · COMPUTER VISION · BI</text>

    <!-- 3D depth backplate for terminal -->
    <rect x="{term_x + 7}" y="{term_y + 7}" width="{term_w}" height="{term_h}" rx="8" fill="{t['shadow']}" opacity="0.65"/>
    <rect x="{term_x + 3}" y="{term_y + 3}" width="{term_w}" height="{term_h}" rx="8" fill="{t['bg_panel_back']}" stroke="{t['border_cyan']}" stroke-width="0.8" opacity="0.7"/>

    <!-- Foreground Holographic Terminal -->
    <rect x="{term_x}" y="{term_y}" width="{term_w}" height="{term_h}" rx="8" fill="{t['bg_panel']}" stroke="{t['border_glow']}" stroke-width="1.2"/>
    <path d="M {term_x} {term_y + 8} Q {term_x} {term_y} {term_x + 8} {term_y} L {term_x + term_w - 8} {term_y} Q {term_x + term_w} {term_y} {term_x + term_w} {term_y + 8} L {term_x + term_w} {term_y + 32} L {term_x} {term_y + 32} Z" fill="{t['bg_panel_header']}"/>
    <line x1="{term_x}" y1="{term_y + 32}" x2="{term_x + term_w}" y2="{term_y + 32}" stroke="{t['border']}" stroke-width="1"/>
    <circle cx="{term_x + 18}" cy="{term_y + 16}" r="3.5" fill="{t['accent_primary']}"/>
    <circle cx="{term_x + 31}" cy="{term_y + 16}" r="3.5" fill="{t['accent_secondary']}"/>
    <circle cx="{term_x + 44}" cy="{term_y + 16}" r="3.5" fill="{t['status_ok']}"/>
    <text x="{term_x + 62}" y="{term_y + 20}" font-family="{MONO}" font-size="10.5" font-weight="600" letter-spacing="1.3" fill="{t['text_muted']}">TERMINAL // AI_SYSTEM_INIT</text>

    {''.join(term_rows)}

    <!-- Status modules matrix -->
    {''.join(pills_svg)}
  </g>

  <rect x="14" y="14" width="{w - 28}" height="{h - 28}" rx="12" fill="none" stroke="{t['border']}" stroke-width="1.2"/>
</svg>
"""


def build_pipeline_svg(theme_name: str) -> str:
    """Build a 1200x200 holographic AI architecture pipeline diagram."""
    t = THEMES[theme_name]
    w, h = 1200, 200
    stages = [
        ("01", "DATA LAYER", "SQL · Pandas · Cleaning", t["accent_secondary"]),
        ("02", "ML & NLP", "Scikit-learn · BERT · XAI", t["accent_primary_soft"]),
        ("03", "GENAI / RAG", "LangChain · FAISS · LLMs", t["accent_secondary"]),
        ("04", "AI AGENTS", "n8n · Async Orchestration", t["accent_primary_soft"]),
        ("05", "DELIVERY / BI", "Streamlit · Docker · Power BI", t["status_ok"]),
    ]
    box_w, box_h = 200, 102
    start_x, gap = 36, 32
    y_box = 66

    nodes_svg = []
    for i, (num, title, sub, col) in enumerate(stages):
        bx = start_x + i * (box_w + gap)
        # Depth shadow
        nodes_svg.append(
            f'<rect x="{bx + 4}" y="{y_box + 4}" width="{box_w}" height="{box_h}" rx="7" fill="{t["bg_panel_back"]}" stroke="{t["border"]}" stroke-width="0.7"/>'
            f'<rect x="{bx}" y="{y_box}" width="{box_w}" height="{box_h}" rx="7" fill="{t["bg_panel"]}" stroke="{t["border_glow"] if i % 2 else t["border_cyan"]}" stroke-width="1.1"/>'
            f'<rect x="{bx}" y="{y_box}" width="{box_w}" height="3" rx="1.5" fill="{col}" opacity="0.85"/>'
            f'<text x="{bx + 14}" y="{y_box + 26}" font-family="{MONO}" font-size="10" font-weight="700" letter-spacing="1.2" fill="{col}">STAGE_{num}</text>'
            f'<circle cx="{bx + box_w - 16}" cy="{y_box + 22}" r="3.2" fill="{col}"/>'
            f'<text x="{bx + 14}" y="{y_box + 54}" font-family="{SANS}" font-size="15.5" font-weight="700" fill="{t["text_primary"]}">{html.escape(title)}</text>'
            f'<text x="{bx + 14}" y="{y_box + 80}" font-family="{MONO}" font-size="10" font-weight="500" fill="{t["text_secondary"]}">{html.escape(sub)}</text>'
        )
        if i < len(stages) - 1:
            x1 = bx + box_w
            x2 = x1 + gap
            my = y_box + box_h / 2
            nodes_svg.append(
                f'<line x1="{x1}" y1="{my}" x2="{x2}" y2="{my}" stroke="{t["border_cyan"]}" stroke-width="1.4"/>'
                f'<circle cx="{x1 + 6}" cy="{my}" r="2.5" fill="{t["accent_secondary"]}">'
                f'<animate attributeName="cx" values="{x1 + 2};{x2 - 2}" dur="2.2s" begin="{i * 0.4}s" repeatCount="indefinite"/>'
                f'</circle>'
            )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="AI Systems Pipeline">
  <rect x="10" y="10" width="{w - 20}" height="{h - 20}" rx="10" fill="{t['bg_deep']}" stroke="{t['border']}" stroke-width="1"/>
  <text x="36" y="40" font-family="{MONO}" font-size="11" font-weight="700" letter-spacing="1.6" fill="{t['text_muted']}">ARCHITECTURE // END-TO-END INTELLIGENCE PIPELINE</text>
  <text x="{w - 36}" y="40" text-anchor="end" font-family="{MONO}" font-size="10.5" font-weight="600" letter-spacing="1.2" fill="{t['accent_secondary']}">SIGNAL_FLOW: ACTIVE</text>
  {''.join(nodes_svg)}
</svg>
"""


def build_hud_header_svg(theme_name: str, code: str, title: str, tag: str) -> str:
    """Build a crisp 1200x54 holographic section HUD divider."""
    t = THEMES[theme_name]
    w, h = 1200, 54
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(title)}">
  <defs>
    <linearGradient id="hudBar-{theme_name}-{code}" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="{t['accent_primary']}"/>
      <stop offset="50%" stop-color="{t['accent_secondary']}"/>
      <stop offset="100%" stop-color="{t['accent_primary']}" stop-opacity="0.1"/>
    </linearGradient>
  </defs>
  <rect x="6" y="6" width="{w - 12}" height="{h - 12}" rx="6" fill="{t['bg_panel']}" stroke="{t['border']}" stroke-width="1"/>
  <rect x="6" y="6" width="4" height="{h - 12}" rx="2" fill="{t['accent_secondary']}"/>
  <circle cx="26" cy="27" r="3.5" fill="{t['status_ok']}"/>
  <text x="40" y="31" font-family="{MONO}" font-size="12.5" font-weight="700" letter-spacing="1.6" fill="{t['text_primary']}">{html.escape(title)}</text>
  <line x1="500" y1="27" x2="940" y2="27" stroke="url(#hudBar-{theme_name}-{code})" stroke-width="1" opacity="0.5"/>
  <text x="{w - 24}" y="31" text-anchor="end" font-family="{MONO}" font-size="10.5" font-weight="600" letter-spacing="1.3" fill="{t['accent_primary_soft']}">{html.escape(tag)}</text>
</svg>
"""


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Generate 3D holographic GitHub profile SVG assets.")
    parser.add_argument(
        "--portrait",
        type=Path,
        default=repo_root / "assets" / "portrait_source.jpg",
        help="Path to source portrait image.",
    )
    args = parser.parse_args()

    out_dir = repo_root / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    hud_specs = [
        ("capabilities", "SYSTEM MODULES // WHAT I BUILD", "06 MODULES ONLINE"),
        ("projects", "PROJECT SYSTEMS // DEPLOYED REPOSITORIES", "06 VERIFIED SYSTEMS"),
        ("activity", "CONTRIBUTION // ACTIVITY MATRIX", "LIVE SYNC: OUTPUT BRANCH"),
        ("live", "LIVE SYSTEMS & TELEMETRY // NOVEXA", "BUILD QUEUE: ACTIVE"),
    ]

    for theme_name, theme in THEMES.items():
        portrait_b64 = generate_pointcloud_portrait_b64(args.portrait, theme)

        hero_svg = build_3d_hero_svg(theme_name, portrait_b64)
        hero_path = out_dir / f"profile-3d-hero-{theme_name}.svg"
        hero_path.write_text(hero_svg, encoding="utf-8")
        print(f"Generated {hero_path.name} ({len(hero_svg) / 1024:.1f} KB)")

        pipe_svg = build_pipeline_svg(theme_name)
        pipe_path = out_dir / f"ai-pipeline-{theme_name}.svg"
        pipe_path.write_text(pipe_svg, encoding="utf-8")
        print(f"Generated {pipe_path.name} ({len(pipe_svg) / 1024:.1f} KB)")

        for code, title, tag in hud_specs:
            hud_svg = build_hud_header_svg(theme_name, code, title, tag)
            hud_path = out_dir / f"hud-{code}-{theme_name}.svg"
            hud_path.write_text(hud_svg, encoding="utf-8")
            print(f"Generated {hud_path.name} ({len(hud_svg) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
