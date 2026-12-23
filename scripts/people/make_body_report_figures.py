#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Draw the figures for docs/people/reference-body-measurements.html.

    python3 scripts/people/make_body_report_figures.py

Reads docs/people/reference-form-measurements.json and writes plain SVG under
docs/people/figures/. No third-party modules. Numbers only: the outlines are
normalised arrays from the JSON, no mesh or vertex data is copied here.
"""
import json
import os
from html import escape

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DOC = os.path.join(ROOT, "docs", "people")
OUT = os.path.join(DOC, "figures")
os.makedirs(OUT, exist_ok=True)
DATA = json.load(open(os.path.join(DOC, "reference-form-measurements.json")))
REFS = DATA["references"]
AGG = DATA["aggregate"]

BG = "#111a26"
BOX = "#172334"
FM = "#e8f0fa"
MUTED = "#93a7bc"
TEAL = "#64d7c4"
ORANGE = "#ffb86c"
RED = "#ff6b7a"
GRID = "#2a3b50"
COLOR = {
    "vicki": "#ffb86c", "mandy": "#ff8fb1", "nicole": "#64d7c4", "tina": "#ffe066",
    "james": "#7bc8ff", "jason": "#b39dff",
}
FEMALE = ["vicki", "mandy", "nicole", "tina"]
MALE = ["james", "jason"]


def svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,'
            f'Helvetica,Arial,sans-serif">\n<rect width="{w}" height="{h}" fill="{BG}"/>\n'
            f'{body}\n</svg>\n')


def txt(x, y, s, size=13, fill=FM, anchor="start", weight="normal", opacity=1.0):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" opacity="{opacity}">{escape(str(s))}</text>')


def title_block(w, heading, sub):
    return (txt(26, 34, heading, 21, FM, weight="700") +
            txt(26, 55, sub, 12.5, MUTED))


def legend_refs(x0, y0, ids, names):
    out = ""
    for i, (rid, nm) in enumerate(zip(ids, names)):
        x = x0 + i * 92
        out += f'<circle cx="{x}" cy="{y0 - 4}" r="5" fill="{COLOR[rid]}"/>'
        out += txt(x + 9, y0, nm, 12, MUTED)
    return out


def ref_name(rid):
    return {"vicki": "Vicki", "mandy": "Mandy", "nicole": "Nicole", "tina": "Tina",
            "james": "James", "jason": "Jason"}[rid]


def refs_by_sex(sex):
    return [r for r in REFS if r["sex"] == sex]


def summary(rid, key):
    for r in REFS:
        if r["id"] == rid:
            return r["measurements"]["summary"].get(key)
    return None


# ------------------------------------------------------------------ outlines
def outlines():
    W, H = 1160, 1140
    b = title_block(W, "Normalized body outlines — front / back and side",
                    "height band u = height above ground ÷ stature · widths and extents also divided by stature "
                    "(128 bands; arm-weighted triangles excluded)")
    b += legend_refs(690, 46, FEMALE, ["Vicki", "Mandy", "Nicole", "Tina"])
    b += legend_refs(690, 68, MALE, ["James", "Jason"])
    panels = [
        ("female", "front", 30, 95, 540, 440),
        ("female", "side", 590, 95, 540, 440),
        ("male", "front", 30, 585, 540, 440),
        ("male", "side", 590, 585, 540, 440),
    ]
    for sex, view, ox, oy, pw, ph in panels:
        ids = [r["id"] for r in refs_by_sex(sex)]
        rlist = refs_by_sex(sex)
        mean = AGG[sex]["outline_mean"]
        uarr = rlist[0]["measurements"]["outlines"]["u"]
        b += f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" rx="12" fill="{BOX}" stroke="{GRID}"/>'
        label = {"front": "front / back silhouette — half-width", "side": "side profile — front & back extent"}[view]
        b += txt(ox + 14, oy + 24, f"{sex} · {label}", 13.5, FM, weight="650")
        b += txt(ox + 14, oy + 40, f"n={'4' if sex == 'female' else '2'} references · mean line = thick · (× stature)",
                 10.8, MUTED)
        px0, px1 = ox + 22, ox + pw - 22
        py0, py1 = oy + 62, oy + ph - 36
        top_pad = py0 + 4

        def Y(u):
            return py1 - u * (py1 - top_pad)

        cx = (px0 + px1) / 2
        if view == "front":
            # half-widths: mean plus each reference's own left/right silhouette
            scale = (px1 - px0) * 0.44 / 0.175
            def X(v):
                return cx + v * scale
            for r in rlist:
                o = r["measurements"]["outlines"]
                for key, sign in (("front_view_half_width_left", -1), ("front_view_half_width_right", 1)):
                    pts = [f"{X(sign * o[key][i]):.1f} {Y(o['u'][i]):.1f}" for i in range(0, 128, 2)]
                    b += f'<polyline points="{" ".join(pts)}" fill="none" stroke="{COLOR[r["id"]]}" stroke-width="1.15" opacity="0.55"/>'
            # mean filled silhouette
            ml, mr = mean["front_view_half_width_left"], mean["front_view_half_width_right"]
            right = [f"{X(mr[i]):.1f} {Y(uarr[i]):.1f}" for i in range(0, 128, 2)]
            left = [f"{X(-ml[i]):.1f} {Y(uarr[i]):.1f}" for i in range(126, -1, -2)]
            b += f'<polygon points="{" ".join(right + left)}" fill="{TEAL}" opacity="0.12" stroke="{TEAL}" stroke-width="1.8"/>'
            b += txt(px0, py0 + 6, "0", 10, MUTED, anchor="middle")
            b += txt(cx, py1 + 20, "half-width (× stature)", 11, MUTED, anchor="middle")
        else:
            scale = (px1 - px0) * 0.44 / 0.12
            def X(v):
                return cx + v * scale
            for r in rlist:
                o = r["measurements"]["outlines"]
                for key, sign in (("side_view_front_extent", -1), ("side_view_back_extent", 1)):
                    pts = [f"{X(sign * o[key][i]):.1f} {Y(o['u'][i]):.1f}" for i in range(0, 128, 2)]
                    b += f'<polyline points="{" ".join(pts)}" fill="none" stroke="{COLOR[r["id"]]}" stroke-width="1.15" opacity="0.55"/>'
            front = mean["side_view_front_extent"]
            back = mean["side_view_back_extent"]
            pts = ([f"{X(-front[i]):.1f} {Y(uarr[i]):.1f}" for i in range(0, 128, 2)] +
                   [f"{X(back[i]):.1f} {Y(uarr[i]):.1f}" for i in range(126, -1, -2)])
            b += f'<polygon points="{" ".join(pts)}" fill="{TEAL}" opacity="0.12" stroke="{TEAL}" stroke-width="1.8"/>'
            b += f'<line x1="{cx:.1f}" y1="{py0}" x2="{cx:.1f}" y2="{py1}" stroke="{GRID}" stroke-width="1" stroke-dasharray="3 5"/>'
            b += txt(cx - 10, py0 + 6, "front ←", 10.5, MUTED, anchor="end")
            b += txt(cx + 10, py0 + 6, "→ back", 10.5, MUTED)
            b += txt(cx, py1 + 20, "extent from the waist mid-plane (× stature)", 11, MUTED, anchor="middle")
        # height ticks
        for u in (0.0, 0.25, 0.5, 0.75, 1.0):
            b += txt(px0 - 2, Y(u) + 4, f"{u:.2f}", 9.5, MUTED, anchor="end")
        b += txt(ox + 14, py0 - 8, "u (height)", 10.5, MUTED)
    # footer note
    b += txt(26, H - 42, "Back view is the mirror of the front view (back left = front right); the outline arrays are in the JSON.",
             11.3, MUTED)
    b += txt(26, H - 24, "The lines are the measured rest-pose bodies with hair, clothes, teeth, eyes and accessories excluded. Not a population sample.",
             11.3, MUTED)
    open(os.path.join(OUT, "body-outlines.svg"), "w").write(svg(W, H, b))


# ---------------------------------------------------------------- strip chart
def strip_chart(filename, heading, sub, rows, sex, unit_note=""):
    ids = [r["id"] for r in refs_by_sex(sex)]
    W = 1160
    top = 128
    rh = 40
    H = top + len(rows) * rh + 70
    b = title_block(W, heading, sub)
    b += legend_refs(30, 92, ids, [ref_name(i) for i in ids])
    b += txt(560, 92, f"observed range = the {len(ids)} references · tick = mean", 11.5, MUTED)
    xx0, xx1 = 280, 870
    for i, (label, unit, key) in enumerate(rows):
        y = top + i * rh
        vals = [summary(rid, key) for rid in ids]
        vals = [v for v in vals if v is not None]
        if len(vals) != len(ids):
            continue
        lo, hi = min(vals), max(vals)
        mean = sum(vals) / len(vals)
        pad = (hi - lo) * 0.14 or max(abs(hi) * 0.05, 1.0)
        a, z = lo - pad, hi + pad
        def X(v):
            return xx0 + (v - a) / (z - a) * (xx1 - xx0)
        b += txt(26, y + 4, label, 13.2, FM, weight="600")
        if unit:
            b += txt(26, y + 18, unit, 10.8, MUTED)
        b += f'<line x1="{xx0}" y1="{y}" x2="{xx1}" y2="{y}" stroke="{GRID}" stroke-width="1"/>'
        b += (f'<rect x="{X(lo):.1f}" y="{y - 5}" width="{max(X(hi) - X(lo), 2):.1f}" height="15" '
              f'rx="3" fill="{TEAL}" opacity="0.22" stroke="{TEAL}" stroke-width="1"/>')
        b += f'<line x1="{X(mean):.1f}" y1="{y - 8}" x2="{X(mean):.1f}" y2="{y + 14}" stroke="{TEAL}" stroke-width="2.2"/>'
        for rid, v in zip(ids, [summary(rid, key) for rid in ids]):
            b += f'<circle cx="{X(v):.1f}" cy="{y + 2.5}" r="4.4" fill="{COLOR[rid]}" stroke="{BG}" stroke-width="1"/>'
        if unit == "°":
            right = f"mean {mean:.1f}° · {lo:.1f}–{hi:.1f}"
        elif unit == "%":
            right = f"mean {mean:.1f}% · {lo:.1f}–{hi:.1f}"
        else:
            right = f"mean {mean:.1f} · {lo:.1f}–{hi:.1f}"
        b += txt(890, y + 2, right, 11.6, MUTED)
    b += txt(26, H - 32, unit_note or f"Per-reference dots, observed range and mean across these {len(ids)} references. "
             "Sample is not a population; see the reliability notes in the report.", 11.3, MUTED)
    open(os.path.join(OUT, filename), "w").write(svg(W, H, b))


def breast_chart():
    rows = [
        ("apex height", "mm", "breast_apex_height_mm"),
        ("bulge projection", "mm", "breast_projection_mm"),
        ("base width", "mm", "breast_base_width_mm"),
        ("base height", "mm", "breast_base_height_mm"),
        ("volume proxy", "cm³", "breast_volume_proxy_cm3"),
        ("area proxy", "cm²", "breast_area_proxy_cm2"),
        ("inter-apex spacing", "mm", "inter_apex_spacing_mm"),
        ("cleavage gap (min)", "mm", "cleavage_gap_min_mm"),
        ("cleavage depth at apex", "mm", "cleavage_depth_at_apex_mm"),
        ("upper slope", "°", "breast_upper_slope_deg"),
        ("lower slope", "°", "breast_lower_slope_deg"),
        ("IMF-proxy height", "mm", "inframammary_fold_height_mm"),
        ("fold below apex", "mm", "inframammary_fold_below_apex_mm"),
        ("volume asymmetry", "%", "breast_volume_asymmetry_pct"),
    ]
    strip_chart("breast-metrics.svg",
                "Breast / nipple-proxy measurements — four female references",
                "no nipple or IMF vertex exists in the reference body: apex, fold and slopes are geometric proxies "
                "(vertical bulge amplitudes, not chest-wall distance)",
                rows, "female",
                "Male breast fields are pectoral contour only (low confidence) and are not used as targets. "
                "Dots = Vicki, Mandy, Nicole, Tina; band = min–max; tick = mean.")


def buttock_chart():
    rows = [
        ("width", "mm", "buttock_width_mm"),
        ("apex height", "mm", "buttock_apex_height_mm"),
        ("vertical extent", "mm", "buttock_vertical_extent_mm"),
        ("bulge projection", "mm", "buttock_projection_mm"),
        ("fold-proxy height", "mm", "gluteal_fold_height_mm"),
        ("fold below apex", "mm", "gluteal_fold_below_apex_mm"),
        ("cleft depth", "mm", "gluteal_cleft_depth_mm"),
        ("volume proxy", "cm³", "buttock_volume_proxy_cm3"),
        ("volume asymmetry", "%", "buttock_volume_asymmetry_pct"),
        ("lumbar reference projection", "mm", "buttock_projection_lumbar_mm"),
    ]
    strip_chart("buttock-metrics.svg",
                "Buttock measurements — four female references",
                "posterior bulge map; projection is the vertical bulge amplitude over its local baseline, not a distance from bone",
                rows, "female",
                "Dots = Vicki, Mandy, Nicole, Tina; band = min–max; tick = mean. "
                "Male rows exist in the JSON (n=2) but are not pooled.")


if __name__ == "__main__":
    outlines()
    breast_chart()
    buttock_chart()
    print("wrote", sorted(f for f in os.listdir(OUT) if f.startswith("body-") or f.endswith("-metrics.svg") or f == "breast-metrics.svg"))
