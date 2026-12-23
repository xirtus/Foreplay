#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Draw the figures for docs/people/reference-face-measurements.html.

    python3 scripts/people/make_face_report_figures.py

Reads reference-face-measurements.json and writes plain SVG files under
docs/people/figures/. No third-party modules are needed. The master numbers
are the output of `cargo run --release -p foreplay-people --example
face_measure` and its 40-seed survey (37/40 measured), recorded in the report.
"""
import json
import os
from html import escape

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DOC = os.path.join(ROOT, "docs", "people")
OUT = os.path.join(DOC, "figures")
os.makedirs(OUT, exist_ok=True)
DATA = json.load(open(os.path.join(DOC, "reference-face-measurements.json")))
REF = DATA["references"]
AGG = DATA["aggregate"]["female"]

BG = "#111a26"
BOX = "#172334"
FM = "#e8f0fa"
MUTED = "#93a7bc"
TEAL = "#64d7c4"
ORANGE = "#ffb86c"
RED = "#ff6b7a"
GRID = "#2a3b50"

# The mean scanned woman (face_variety 0) measured by FaceMeasure; output of
# `cargo run --release -p foreplay-people --example face_measure`.
MASTER_WOMAN_LANDMARKS = [
    ("glabella", 14.8, 2.2, "most anterior brow point"),
    ("nasion", 0.0, 0.0, "deepest point of the nasal root"),
    ("pronasale", -37.8, 22.8, "nose tip"),
    ("subnasale", -54.2, 8.7, "columella meets the upper lip"),
    ("labrale superius", -66.7, 12.5, "upper lip, most anterior"),
    ("stomion", -72.7, 8.4, "lip contact"),
    ("labrale inferius", -79.5, 11.0, "lower lip, most anterior"),
    ("sublabiale", -89.7, 4.3, "mentolabial groove"),
    ("pogonion", -100.7, 5.8, "most anterior chin point"),
    ("menton", -125.2, -33.6, "lowest chin turn (steepest slope)"),
]
MASTER_WOMAN = {
    "facial height": 125.3, "lower face": 71.0, "upper/lower": 0.76,
    "face width": 137.24, "jaw width": 122.42, "chin projection": 5.80,
    "nose width": 38.0, "nasal length": 54.94, "tip projection": 14.15,
    "brow ridge": 2.15, "nasolabial angle": 122.28,
}
# 40 random_scanned seeds, 37 with all ten landmarks (docs report, survey table)
SURVEY = {
    "facial height": (111.8, 148.8), "lower face": (59.5, 93.8),
    "upper/lower": (0.60, 1.00), "face width": (122.6, 150.7),
    "jaw width": (105.7, 135.9), "chin projection": (1.2, 10.8),
    "nose width": (35.0, 47.0), "nasal length": (49.3, 67.3),
    "tip projection": (10.3, 19.1), "brow ridge": (0.4, 4.6),
    "nasolabial angle": (110.4, 126.8),
}
# gap rows: (label, unit, female aggregate key, master key, survey key)
GAP_ROWS = [
    ("facial height", "mm", "facial_height_mm", "facial height"),
    ("lower face", "mm", "lower_face_height_mm", "lower face"),
    ("upper / lower", "", "upper_face_to_lower_ratio", "upper/lower"),
    ("face width", "mm", "face_width_bizygomatic_mm", "face width"),
    ("jaw width", "mm", "jaw_width_bigonial_mm", "jaw width"),
    ("chin projection", "mm", "chin_projection_mm", "chin projection"),
    ("nose width", "mm", "nose_width_mm", "nose width"),
    ("nasal length", "mm", "nasal_length_mm", "nasal length"),
    ("tip projection", "mm", "nose_tip_projection_mm", "tip projection"),
    ("brow ridge", "mm", "brow_ridge_mm", "brow ridge"),
    ("nasolabial", "°", "nasolabial_angle_deg", "nasolabial angle"),
]


def svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,'
            f'Helvetica,Arial,sans-serif">\n'
            f'<rect width="{w}" height="{h}" fill="{BG}"/>\n{body}\n</svg>\n')


def txt(x, y, s, size=13, fill=FM, anchor="start", weight="normal", opacity=1.0):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" opacity="{opacity}">{escape(str(s))}</text>')


def title_block(w, heading, sub):
    return (txt(26, 34, heading, 21, FM, weight="700") +
            txt(26, 55, sub, 12.5, MUTED))


# ---------------------------------------------------------------- landmarks
def landmarks():
    W, H = 1160, 790
    b = title_block(W, "The ten midsagittal landmarks",
                    "mean scanned woman, neutral rest skin (face_variety 0) · mm relative to nasion")
    xmin, xmax, ymin, ymax = -48.0, 42.0, -140.0, 32.0
    px0, px1, py0, py1 = 40, 660, 86, 716
    sx = (px1 - px0) / (xmax - xmin)
    sy = (py1 - py0) / (ymax - ymin)

    def X(fwd):
        return px0 + (fwd - xmin) * sx

    def Y(up):
        return py0 + (ymax - up) * sy

    for g in range(-140, 41, 20):
        b += f'<line x1="{px0}" y1="{Y(g):.1f}" x2="{px1}" y2="{Y(g):.1f}" stroke="{GRID}" stroke-width="1"/>'
        b += txt(px1 + 6, Y(g) + 4, f"{g:g}", 10.5, MUTED)
    for g in range(-40, 41, 20):
        b += f'<line x1="{X(g):.1f}" y1="{py0}" x2="{X(g):.1f}" y2="{py1}" stroke="{GRID}" stroke-width="1"/>'
        b += txt(X(g), py1 + 18, f"{g:g}", 10.5, MUTED, anchor="middle")
    b += (f'<text x="14" y="{(py0 + py1) / 2}" font-size="11.5" fill="{MUTED}" '
          f'transform="rotate(-90 14 {(py0 + py1) / 2})" text-anchor="middle">up (mm)</text>')
    b += txt((px0 + px1) / 2, py1 + 31, "forward (mm)", 11.5, MUTED, anchor="middle")

    pts = [(X(p[2]), Y(p[1])) for p in MASTER_WOMAN_LANDMARKS]
    # faint guide joining the landmarks in profile order
    d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts)
    b += f'<path d="{d}" fill="none" stroke="#45617d" stroke-width="1.4" stroke-dasharray="4 5"/>'
    for i, ((name, up, fwd, _), (x, y)) in enumerate(zip(MASTER_WOMAN_LANDMARKS, pts)):
        b += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="10" fill="{ORANGE}" opacity="0.16"/>'
        b += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="{ORANGE}"/>'
        b += txt(x + 13 if fwd >= 0 else x - 13, y - 7, f"{i + 1}", 12.5, FM,
                 anchor="start" if fwd >= 0 else "end", weight="700")

    # legend / table
    tx = 720
    b += txt(tx, 98, "#  landmark          up    fwd   what it is", 12.5, MUTED, weight="700")
    for i, (name, up, fwd, what) in enumerate(MASTER_WOMAN_LANDMARKS):
        y = 128 + i * 50
        b += f'<rect x="{tx - 8}" y="{y - 17}" width="430" height="42" rx="6" fill="{BOX}" opacity="0.7"/>'
        b += txt(tx + 2, y, f"{i + 1}", 13, ORANGE, weight="700")
        b += txt(tx + 24, y, name, 13.5, FM, weight="600")
        b += txt(tx + 184, y, f"{up:+.1f}", 12.5, FM, anchor="end")
        b += txt(tx + 232, y, f"{fwd:+.1f}", 12.5, FM, anchor="end")
        b += txt(tx + 250, y, what, 11.5, MUTED)
    b += txt(26, H - 16, "Nasion = (0, 0).  Landmark dots are the measured points; the dashed guide is a reading aid, not a mesh.",
             11.5, MUTED)
    open(os.path.join(OUT, "face-landmarks.svg"), "w").write(svg(W, H, b))


# ---------------------------------------------------------------- gap chart
def gap_chart():
    W = 1160
    row_h = 46
    top = 106
    H = top + len(GAP_ROWS) * row_h + 44
    b = title_block(W, "What master produces vs. what the references look like",
                    "female reference range and mean · master scanned-woman mean · master 37-seed random_scanned range")
    b += f'<rect x="26" y="70" width="18" height="10" fill="{TEAL}" opacity="0.35"/><line x1="26" y1="75" x2="44" y2="75" stroke="{TEAL}" stroke-width="1.5"/>'
    b += txt(52, 79, "female refs (range, mean tick)", 11.5, MUTED)
    b += f'<line x1="272" y1="75" x2="300" y2="75" stroke="{ORANGE}" stroke-width="2"/>' + txt(308, 79, "master scanned seeds", 11.5, MUTED)
    b += f'<path d="M 508 75 l 7 -5 l 7 5 l -7 5 z" fill="{RED}"/>' + txt(528, 79, "master mean woman", 11.5, MUTED)
    xx0, xx1 = 210, 890
    for i, (label, unit, akey, mkey) in enumerate(GAP_ROWS):
        y = top + i * row_h
        a = AGG[akey]
        mv = MASTER_WOMAN[mkey]
        smin, smax = SURVEY[mkey]
        lo = min(a["min"], mv, smin, a["mean"])
        hi = max(a["max"], mv, smax, a["mean"])
        pad = (hi - lo) * 0.10 or abs(hi) * 0.1 or 1
        lo -= pad
        hi += pad
        def X(v):
            return xx0 + (v - lo) / (hi - lo) * (xx1 - xx0)
        b += txt(26, y + 5, label, 13.5, FM, weight="600")
        if unit:
            b += txt(26, y + 19, unit, 11, MUTED)
        b += f'<line x1="{xx0}" y1="{y + 3}" x2="{xx1}" y2="{y + 3}" stroke="{GRID}" stroke-width="1"/>'
        # survey range
        b += f'<line x1="{X(smin):.1f}" y1="{y + 3}" x2="{X(smax):.1f}" y2="{y + 3}" stroke="{ORANGE}" stroke-width="3" opacity="0.75"/>'
        for s in (smin, smax):
            b += f'<line x1="{X(s):.1f}" y1="{y - 2}" x2="{X(s):.1f}" y2="{y + 8}" stroke="{ORANGE}" stroke-width="1.5"/>'
        # female range box
        b += (f'<rect x="{X(a["min"]):.1f}" y="{y - 5}" width="{max(X(a["max"]) - X(a["min"]), 1):.1f}" '
              f'height="16" rx="3" fill="{TEAL}" opacity="0.28" stroke="{TEAL}" stroke-width="1.1"/>')
        b += f'<line x1="{X(a["mean"]):.1f}" y1="{y - 8}" x2="{X(a["mean"]):.1f}" y2="{y + 14}" stroke="{TEAL}" stroke-width="2.2"/>'
        # master mean diamond
        xm = X(mv)
        b += f'<path d="M {xm:.1f} {y - 11} l 7 8 l -7 8 l -7 -8 z" fill="{RED}" stroke="{BG}" stroke-width="1.2"/>'
        if unit == "mm":
            right = f"master {mv:.1f} · ref {a['min']:.1f}–{a['max']:.1f} ({a['mean']:.1f})"
        elif unit == "°":
            right = f"master {mv:.1f}° · ref {a['min']:.1f}–{a['max']:.1f} ({a['mean']:.1f})"
        else:
            right = f"master {mv:.2f} · ref {a['min']:.2f}–{a['max']:.2f} ({a['mean']:.2f})"
        b += txt(906, y + 2, right, 11.2, MUTED)
    b += txt(26, H - 18, "Sources: docs/people/reference-face-measurements.json (female n=4) and the 40-seed scanned survey in the report (37 measured).",
             11.5, MUTED)
    open(os.path.join(OUT, "face-gap.svg"), "w").write(svg(W, H, b))


# ---------------------------------------------------------------- slider reach
def slider_reach():
    rows = [
        ("face width", "FaceWidth", 10.8, 4.7),
        ("jaw width", "JawWidth", 23.9, 2.4),
        ("chin projection", "ChinForward", 7.7, 2.8),
        ("lower face", "FaceLength", 12.8, 5.8),
        ("nose width", "NoseWidth", 5.5, 4.0),
        ("tip projection", "NoseTip (master is under)", 1.9, 3.3),
        ("brow ridge", "BrowRidge", 0.4, 1.6),
    ]
    W = 1160
    row_h = 56
    top = 120
    H = top + len(rows) * row_h + 76
    b = title_block(W, "What a +2 SD ScanFeature step can reach",
                    "|master mean − female reference mean| (mm) compared with the measured change at +2 SD on the mean scanned woman")
    b += f'<rect x="26" y="76" width="18" height="11" fill="#8ea7bf"/>' + txt(52, 87, "gap: master mean − female reference mean", 11.5, MUTED)
    b += f'<rect x="360" y="76" width="18" height="11" fill="{TEAL}"/>' + txt(386, 87, "measured |change| at +2 SD, same unit", 11.5, MUTED)
    xx0, xx1 = 270, 900
    maxv = 24.5
    def X(v):
        return xx0 + min(v, maxv) / maxv * (xx1 - xx0)
    for i, (label, slider, gap, reach) in enumerate(rows):
        y = top + i * row_h
        b += txt(26, y + 6, label, 13.5, FM, weight="600")
        b += txt(26, y + 22, slider, 11.5, MUTED)
        b += f'<rect x="{xx0}" y="{y - 12}" width="{X(gap) - xx0:.1f}" height="13" rx="3" fill="#8ea7bf" opacity="0.8"/>'
        b += f'<rect x="{xx0}" y="{y + 5}" width="{X(reach) - xx0:.1f}" height="13" rx="3" fill="{TEAL}" opacity="0.9"/>'
        b += txt(X(gap) + 8, y - 1, f"{gap:.1f}", 12, FM)
        b += txt(X(reach) + 8, y + 16, f"{reach:.1f}", 12, FM)
        sd = gap / (reach / 2.0)
        b += txt(xx1 + 28, y + 5, f"≈ {sd:.1f} SD", 12.5, RED if sd > 2 else ORANGE, weight="700")
        b += txt(W - 24, y + 5, "beyond ±2 SD" if sd > 2 else "within ±2 SD", 11.2, MUTED, anchor="end")
    b += txt(26, H - 32, "SD needed = gap ÷ (change at +2 SD ÷ 2).  Flat bars are clipped at 24.5 mm.  Tip projection: master is 1.9 mm under the female mean; the slider raises it.",
             11.3, MUTED)
    b += txt(26, H - 14, "Negative directions mirror the measured +2 SD change (ScanFaces::shape is linear). FaceLength also shortens the upper face 1.0 mm and the whole face 4.8 mm at +2 SD.",
             11.3, MUTED)
    open(os.path.join(OUT, "face-slider-reach.svg"), "w").write(svg(W, H, b))


# ---------------------------------------------------------------- eye fissures
def eye_fissures():
    W = 1160
    order = ["Mandy", "Vicki", "Nicole", "James", "Tina"]
    top = 118
    rh = 116
    H = top + len(order) * rh + 70
    b = title_block(W, "Measured palpebral fissures at a common scale",
                    "eyeball sphere vs. skin front depth · almond = measured width × height, centred at the measured globe centres (mm)")
    b += f'<line x1="{W / 2}" y1="84" x2="{W / 2}" y2="{H - 66}" stroke="{GRID}" stroke-width="1" stroke-dasharray="3 6"/>'
    scale = 2.35
    for i, name in enumerate(order):
        y = top + i * rh + rh / 2 - 8
        e = REF[name].get("eyes") or {}
        b += txt(26, y + 2, name, 17, FM, weight="700")
        l, r = e.get("left"), e.get("right")
        if not l or not r:
            b += txt(26, y + 24, "no eyeball mesh — eye metrics null", 11.5, MUTED)
            continue
        ipd = abs(l["globe_center_x_mm"] - r["globe_center_x_mm"])
        b += txt(26, y + 24, f"IPD {ipd:.1f} · intercanthal {REF[name]['metrics']['intercanthal_mm']:.1f}", 11.5, MUTED)
        for side, e2 in ((1, l), (-1, r)):
            cx = W / 2 + side * ipd / 2 * scale
            w = e2["fissure_width_mm"] * scale
            h = e2["fissure_height_mm"] * scale
            rx, ry = w / 2, h / 2
            # pointed almond: quadratics with endpoints at the canthi, height = 2*ry
            d = (f"M {cx - rx:.1f} {y:.1f} Q {cx:.1f} {y - 2 * ry:.1f} {cx + rx:.1f} {y:.1f} "
                 f"Q {cx:.1f} {y + 2 * ry:.1f} {cx - rx:.1f} {y:.1f} Z")
            b += f'<path d="{d}" fill="#e9f1fa" opacity="0.82" stroke="{ORANGE}" stroke-width="1.3"/>'
            b += f'<circle cx="{cx:.1f}" cy="{y:.1f}" r="1.8" fill="{BG}" opacity="0.6"/>'
        b += txt(700, y - 6, f"L  {l['fissure_width_mm']:.1f} × {l['fissure_height_mm']:.1f}   ·   R  {r['fissure_width_mm']:.1f} × {r['fissure_height_mm']:.1f}",
                 13, FM)
        b += txt(700, y + 14, f"tilt {l['canthal_tilt_deg']:+.1f}° / {r['canthal_tilt_deg']:+.1f}°   ·   globe ⌀ {2 * l['globe_radius_mm']:.1f} mm (mesh)",
                 11.3, MUTED)
    b += txt(26, H - 36, "Almond outlines show the measured aperture box; real lid shapes differ. Jason has no eyeball geometry, so his eye row is null. MetaHuman globe meshes include an outer eye shell (~16.5 mm radius).",
             11.2, MUTED)
    b += txt(26, H - 16, "Reference palpebral fissure width 20.5–29.0 mm, height 7.5–11.4 mm, IPD 58.2–62.6 mm (n = 5).",
             11.2, MUTED)
    open(os.path.join(OUT, "eye-fissures.svg"), "w").write(svg(W, H, b))


if __name__ == "__main__":
    landmarks()
    gap_chart()
    slider_reach()
    eye_fissures()
    print("wrote", os.path.relpath(OUT, ROOT),
          sorted(os.listdir(OUT)))
