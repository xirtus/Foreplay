#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Draw docs/people/figures/pelvic-gates.svg for docs/people/pelvic-system.html.

    python3 scripts/people/make_pelvic_report_figures.py

The numbers are the last recorded engine gate results in
docs/people/pelvic-system.md (Apple M5, wgpu; 60 x 1/60 s, activation 1.0,
GennyConfig::pelvic()). Stdlib only. These are not Houdini proxy numbers: the
Houdini look-dev probe is a separate, external comparison and is not charted
as an engine gate.
"""
import os
from html import escape

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "docs", "people", "figures")
os.makedirs(OUT, exist_ok=True)

BG = "#111a26"
BOX = "#172334"
FM = "#e8f0fa"
MUTED = "#93a7bc"
TEAL = "#64d7c4"
ORANGE = "#ffb86c"
RED = "#ff6b7a"
GRID = "#2a3b50"


def svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,'
            f'Helvetica,Arial,sans-serif">\n<rect width="{w}" height="{h}" fill="{BG}"/>\n'
            f'{body}\n</svg>\n')


def txt(x, y, s, size=13, fill=FM, anchor="start", weight="normal", opacity=1.0):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" opacity="{opacity}">{escape(str(s))}</text>')


def main():
    W, H = 1160, 760
    b = (txt(26, 34, "Dynamic pelvic gates — last recorded engine run", 21, FM, weight="700") +
         txt(26, 55, "Apple M5 · wgpu · 60 × 1/60 s steps · activation 1.0 on the named group(s) · "
                     "GennyConfig::pelvic()", 12.5, MUTED) +
         txt(26, 72, "Bars = percentage contraction of the lumen ring / mean radial (higher = more closure). "
                     "Values from docs/people/pelvic-system.md.", 12.5, MUTED))
    # --- contraction bars
    rows = [
        ("vaginal canal ring", "all canal-wall + perineal/levator groups", 19.17, "pass · gate ≥ 5%",
         "ratios 0.8905 / 0.8695 / 0.8397 / 0.8083 / 0.8524"),
        ("anal canal ring", "pelvic_anal_canal_wall only", 18.71, "pass · gate ≥ 5%",
         "ratios 0.8342 / 0.8129 / 0.8443 / 0.8952"),
        ("foreskin ring · best ring", "pelvic_foreskin only", 4.74, "pass · best ring < 0.97 (mean −3.27%)",
         "per-ring 0.9845 / 0.9638 / 0.9526 / 0.9681"),
        ("scrotum ring · mean radial", "pelvic_scrotum only", 4.57, "pass · gate < 0.96",
         "mean radial 0.02091 → 0.01996 m (ratio 0.9543)"),
        ("anus quadrants · all four", "pelvic_anus_quadrant_ant/right/post/left", 1.74,
         "pass · gate < 0.99", "mean radial 0.02438 → 0.02396 m (ratio 0.9826)"),
    ]
    top = 126
    rh = 70
    x0, x1 = 330, 700
    scale_max = 22.0
    def X(v):
        return x0 + v / scale_max * (x1 - x0)
    b += (txt(26, 100, "structure", 12.5, MUTED, weight="700") +
          txt(330, 100, "contraction", 12.5, MUTED, weight="700") +
          txt(760, 100, "result", 12.5, MUTED, weight="700"))
    for i, (name, how, val, verdict, detail) in enumerate(rows):
        y = top + i * rh
        b += txt(26, y + 4, name, 14, FM, weight="650")
        b += txt(26, y + 20, how, 10.8, MUTED)
        b += f'<rect x="{x0}" y="{y - 14}" width="{X(22) - x0:.1f}" height="20" rx="3" fill="{GRID}" opacity="0.55"/>'
        b += f'<rect x="{x0}" y="{y - 14}" width="{X(val) - x0:.1f}" height="20" rx="3" fill="{TEAL}" opacity="0.85"/>'
        b += txt(X(val) + 8, y + 1, f"{val:.2f} %", 14, FM, weight="700")
        b += txt(760, y - 1, verdict, 11.5, TEAL)
        b += txt(760, y + 14, detail, 10.2, MUTED)
    # 5% gate line only applies to canal/anal
    gx = X(5.0)
    b += f'<line x1="{gx:.1f}" y1="{top - 26}" x2="{gx:.1f}" y2="{top + 2 * rh - 24}" stroke="{ORANGE}" stroke-width="1.4" stroke-dasharray="5 4"/>'
    b += txt(gx + 4, top - 30, "5 % canal / anal gate", 10.5, ORANGE)
    # --- skin coupling stat cards
    sy = top + len(rows) * rh + 20
    b += txt(26, sy + 18, "Skin coupling gate — foreplay-people external pelvic layer", 15, FM, weight="700")
    cards = [
        ("19,481", "external layer verts"),
        ("11,507", "embed into new pelvic tets"),
        ("9.39 mm", "max displacement"),
        ("1.895 mm", "mean displacement"),
        ("0.8890", "introitus mean |x| ratio"),
        ("−11.10 %", "introitus aperture change"),
    ]
    cw = (W - 52 - 5 * 12) / 6
    for i, (num, sub) in enumerate(cards):
        x = 26 + i * (cw + 12)
        b += f'<rect x="{x:.1f}" y="{sy + 30}" width="{cw:.1f}" height="64" rx="9" fill="{BOX}" stroke="{GRID}"/>'
        b += txt(x + 12, sy + 58, num, 19 if i < 4 else 17, TEAL, weight="750")
        b += txt(x + 12, sy + 78, sub, 10.2, MUTED)
    b += txt(26, sy + 116,
             "Latest record also has mean 1.895 mm; the earlier run before the anus-quadrant guides recorded "
             "ratio 0.8916 (−10.84 %). The introitus value is the fixed 1,210-vertex band around y_pubis − 0.0205 h.",
             11.2, MUTED)
    b += txt(26, sy + 134,
             "The raw max−min x-span is outlier-sensitive and is not a gate (0.03218 → 0.03319 m). "
             "Product API: PelvicSkinCoupling::corrected_mesh matches corrected_layer; normals finite/unit.",
             11.2, MUTED)
    b += txt(26, H - 28,
             "CPU asset counts: female 2,536 tets / 1,255 tet verts / 1,440 skin verts / 36 groups; "
             "male 2,128 / 1,059 / 1,400 / 38.  Separate Houdini Vellum proxy (not charted here): ×3.063 aperture, −39.8 % band.",
             11.0, MUTED)
    open(os.path.join(OUT, "pelvic-gates.svg"), "w").write(svg(W, H, b))
    print("wrote", os.path.relpath(os.path.join(OUT, "pelvic-gates.svg"), ROOT))


if __name__ == "__main__":
    main()
