#!/usr/bin/env python3
"""Build docs/people/reference-body-views.html from the body-view manifest.

The manifest is written by
`cargo run --release -p foreplay-persona --example persona_body_benchmark`.
Only the Python standard library is used.
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs" / "people"
MANIFEST = DOCS / "figures" / "body-views" / "manifest.json"
OUT = DOCS / "reference-body-views.html"
BASELINE = DOCS / "body-baseline.md"

# (manifest group, heading, intro, columns)
GROUPS = [
    (
        "full",
        "Full body",
        "Front, back and side, all three in one fitted frame. The people stand in the "
        "rest (T) pose with real hands, bare feet and a shaved scalp. The frame is fitted "
        "over every loaded person, so all the silhouettes are at exactly the same scale.",
        3,
    ),
    (
        "chest",
        "Chest close-ups",
        "Front and three-quarter. Framed below the face so the head is out of the "
        "picture, with both sides of the chest in view.",
        4,
    ),
    (
        "pelvis",
        "Pelvis close-ups",
        "Front and three-quarter. Person::mesh is called with real_genitalia = true, "
        "so the appended procedural external pelvic anatomy layer is in these images.",
        4,
    ),
    (
        "rear",
        "Rear close-ups",
        "The buttocks from behind, at the same close-up scale as the chest and pelvis "
        "frames.",
        3,
    ),
]

CSS = """
:root{color-scheme:dark;--bg:#0b1018;--panel:#131c29;--panel2:#192535;--line:#2b3d52;--text:#dce8f5;--muted:#93a6ba;--accent:#7bc8ff;--teal:#64d7c4;--orange:#ffb86c;--red:#ff6b7a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
main{max-width:1200px;margin:auto;padding:28px 26px 80px}
a{color:var(--accent)}
header{padding:30px 32px;border:1px solid var(--line);background:linear-gradient(135deg,#142033,#101824);border-radius:18px}
.eyebrow{margin:0 0 6px;color:var(--teal);font-size:12px;letter-spacing:.14em;text-transform:uppercase;font-weight:700}
h1{font-size:44px;line-height:1.08;margin:0 0 12px;letter-spacing:-.02em}
.lede{max-width:960px;color:#b9cce0;margin:10px 0 16px;font-size:17px}
.badge{display:inline-block;border:1px solid var(--line);background:var(--panel);border-radius:999px;padding:4px 12px;margin:2px 4px 2px 0;font-size:12px;color:#b8cce0}
nav.toc{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}
nav.toc a{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:5px 11px;text-decoration:none;font-size:13px;color:var(--accent)}
h2{font-size:28px;margin:52px 0 8px;border-top:1px solid var(--line);padding-top:28px;letter-spacing:-.01em}
h3{font-size:18px;margin:26px 0 6px}
p{margin:10px 0}
.small{font-size:13px;color:var(--muted)}
.note{border-left:3px solid var(--accent);background:var(--panel2);padding:10px 16px;border-radius:0 8px 8px 0;color:#bfd3e8;margin:14px 14px 14px 0;font-size:14px}
.warn{border-left-color:var(--orange);color:#f3d6ae}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:18px 0}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px 18px}
.card .num{font-size:30px;font-weight:750;color:var(--accent);line-height:1.1}
.card .sub{font-size:13px;color:var(--muted);margin-top:4px}
.contact{display:grid;gap:14px;margin:18px 0 8px}
.contact.full{grid-template-columns:repeat(3,minmax(0,1fr))}
.contact.rear{grid-template-columns:repeat(2,minmax(0,1fr))}
.contact.chest,.contact.pelvis{grid-template-columns:repeat(4,minmax(0,1fr))}
figure.shot{margin:0;background:var(--panel);border:1px solid var(--line);border-radius:14px;overflow:hidden;display:flex;flex-direction:column}
figure.shot>a{display:block;line-height:0;background:#05070c}
figure.shot img{display:block;width:100%;height:auto}
figure.shot figcaption{padding:9px 12px 11px;color:var(--muted);font-size:13px;border-top:1px solid var(--line)}
figure.shot figcaption b{display:block;color:var(--text);font-size:14px;font-weight:650}
figure.shot figcaption .viewmeta{display:block;margin-top:2px;font-size:12px}
table{border-collapse:collapse;width:100%;margin:14px 0;font-size:13.5px}
th,td{border-bottom:1px solid var(--line);padding:7px 9px;text-align:left;vertical-align:top}
th{color:var(--accent);font-weight:650;font-size:12.5px;letter-spacing:.02em}
td.num,th.num{text-align:right;white-space:nowrap}
.scroll{overflow-x:auto;border:1px solid var(--line);border-radius:10px;margin:14px 0}
.scroll table{margin:0;min-width:900px}
.scroll th,.scroll td{padding:6px 8px}
code{background:#0e1622;border:1px solid #233247;border-radius:5px;padding:1px 5px;font-size:13px;color:#cfe6fa}
pre{background:#0e1622;border:1px solid #233247;border-radius:10px;padding:14px 16px;overflow:auto;font-size:12.5px;line-height:1.5;color:#cfe6fa}
ul{margin:8px 0 8px 20px;padding:0}
li{margin:5px 0}
.foot{margin-top:44px;padding-top:18px;border-top:1px solid var(--line);color:var(--muted);font-size:13px}
@media (max-width:900px){.contact.full,.contact.rear,.contact.chest,.contact.pelvis{grid-template-columns:repeat(2,minmax(0,1fr))} h1{font-size:34px}}
@media (max-width:560px){.contact.full,.contact.rear,.contact.chest,.contact.pelvis{grid-template-columns:1fr}}
"""


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def preset_href(preset: str) -> str | None:
    """Path from docs/people/reference-body-views.html to the preset file."""
    candidate = Path(preset)
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    try:
        return candidate.resolve().relative_to(DOCS).as_posix()
    except ValueError:
        return None


def short_hash(value: str) -> str:
    return value[:12]


def join_names(names: list[str]) -> str:
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def parse_markdown_tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    """Minimal pipe-table reader for body-baseline.md (header, rows)."""
    tables, block = [], []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            block.append([c.replace("**", "").strip() for c in s[1:-1].split("|")])
        elif block:
            tables.append(block)
            block = []
    if block:
        tables.append(block)
    out = []
    for block in tables:
        if len(block) >= 2 and all(set(c) <= set("-: ") for c in block[1]):
            out.append((block[0], block[2:]))
    return out


def read_baseline() -> tuple[dict, dict, dict]:
    """{ref: {header: cell}} for the fit-results, IoU and per-region tables."""
    fit: dict = {}
    iou: dict = {}
    gaps: dict = {}
    if not BASELINE.exists():
        return fit, iou, gaps
    for header, rows in parse_markdown_tables(BASELINE.read_text(encoding="utf-8")):
        low = [h.strip().lower() for h in header]
        if not low or low[0] != "ref":
            continue
        for row in rows:
            cells = {h.strip().lower(): v for h, v in zip(header, row)}
            key = cells.get("ref", "").strip().lower()
            if "closeness cm" in low:
                fit[key] = cells
            elif "front iou" in low:
                iou[key] = cells
            elif "hips/buttocks" in low:
                gaps[key] = cells
    return fit, iou, gaps


def worst_gap(gap_row: dict) -> tuple[float, str] | None:
    best = None
    for k, v in gap_row.items():
        if k == "ref":
            continue
        try:
            x = float(v)
        except ValueError:
            continue
        if best is None or x > best[0]:
            best = (x, k)
    return best


def fmt_cell(value: object) -> str:
    return "—" if value is None else html.escape(str(value))


def iou_range(iou: dict, field: str) -> tuple[float, float] | None:
    vals = []
    for row in iou.values():
        try:
            vals.append(float(row[field]))
        except (KeyError, ValueError):
            pass
    return (min(vals), max(vals)) if vals else None


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    people = manifest["people"]
    views = manifest["views"]
    seed = manifest["seed"]
    person_by_slug = {p["slug"]: p for p in people}
    title_names = join_names([p["name"].title() for p in people])
    per_person = len(views) // max(len(people), 1)
    baseline_fit, baseline_iou, baseline_gaps = read_baseline()

    lines: list[str] = []
    add = lines.append
    add("<!doctype html>")
    add('<html lang="en">')
    add("<head>")
    add('<meta charset="utf-8">')
    add('<meta name="viewport" content="width=device-width,initial-scale=1">')
    add(f"<title>Generated Genny body views — {esc(title_names)}</title>")
    add("<style>" + CSS + "</style>")
    add("</head>")
    add("<body><main>")
    add("")
    add("<header>")
    add('<p class="eyebrow">Genny · foreplay-people · generated body views</p>')
    add(f"<h1>Generated body views: {esc(title_names)}</h1>")
    add(
        f'<p class="lede">Actual headless CPU renders of {len(people)} procedural Genny '
        "<code>Person</code> bodies built from the current scan-bearing numeric presets — "
        + esc(title_names)
        + ". Full body in three views, then chest, pelvis and rear close-ups at one "
        "scale, camera and light. These are generated bodies, not reference pixels.</p>"
    )
    add(
        '<span class="badge">Procedural generated bodies</span>'
        '<span class="badge">Not reference pixels</span>'
        f'<span class="badge">{len(people)} presets × {per_person} views</span>'
        f'<span class="badge">seed {seed}</span>'
        '<span class="badge">No anatomy-accuracy claim</span>'
    )
    add(
        '<p><a href="snapshots/reference-body-views.png">Open the saved Quick Look page '
        "snapshot (PNG, 1600×1600)</a></p>"
    )
    add('<nav class="toc">')
    for gi, (group, heading, _intro, _cols) in enumerate(GROUPS, 1):
        add(f'<a href="#{group}">{gi} · {esc(heading)}</a>')
    add('<a href="#presets">5 · Presets &amp; fit baseline</a>')
    add('<a href="#method">6 · How the views are made</a>')
    add("</nav>")
    add("</header>")
    add("")
    add(
        '<div class="note"><b>Generated bodies, not reference captures.</b> Every image '
        "on this page is rendered from a Genny <code>Person</code> that "
        "<code>foreplay_people</code> built inside this repository from a numbers-only "
        "<code>.fpbody</code> preset (20 MHR shape components plus 19 body sliders). No "
        "reference model, mesh, texture, photo or other source pixels are stored here or "
        "drawn into these images. The page makes no claim that the procedural body "
        "matches a reference shape; the pre-wrap fit baseline's own numbers and caveats "
        'are in <a href="body-baseline.md">body-baseline.md</a> and summarised below.</div>'
    )
    add("")
    cards: list[str] = []
    cards.append('<div class="cards">')
    cards.append(
        f'<div class="card"><div class="num">{len(people)} × {per_person}</div>'
        f'<div class="sub">generated people × views: {len(views)} direct PNGs</div></div>'
    )
    cards.append(
        f'<div class="card"><div class="num">{manifest["full_body_span_m"]:.2f} m</div>'
        '<div class="sub">shared full-body frame height; close-ups '
        f'{manifest["closeup_span_m"]:.2f} m</div></div>'
    )
    cards.append(
        f'<div class="card"><div class="num">{manifest["camera_distance_m"]:g} m</div>'
        '<div class="sub">camera distance for every view; the subject turns, the light does not</div></div>'
    )
    cards.append(
        f'<div class="card"><div class="num">700 × 1000</div>'
        '<div class="sub">full-body PNGs; close-ups are 700 × 700</div></div>'
    )
    fr = iou_range(baseline_iou, "front iou")
    if fr:
        cards.append(
            f'<div class="card"><div class="num">{fr[0]:.3f}–{fr[1]:.3f}</div>'
            '<div class="sub">front silhouette IoU range (body-baseline.md; 1 = exact). '
            "None is an exact match.</div></div>"
        )
    cards.append("</div>")
    cards.append("")

    for group, heading, intro, _cols in GROUPS:
        add(f'<section id="{group}">')
        add(f"<h2>{esc(heading)}</h2>")
        add(f"<p>{esc(intro)}</p>")
        add(f'<div class="contact {group}">')
        for person in people:
            for view in views:
                if view["group"] != group or view["slug"] != person["slug"]:
                    continue
                png = f"figures/body-views/{view['png']}"
                label = f"{person['name'].title()} · {view['label']}"
                alt = (
                    f"Generated Genny Person {person['name'].title()}, "
                    f"{view['label']} ({view['width']}×{view['height']})"
                )
                add('<figure class="shot">')
                add(f'<a href="{esc(png)}"><img src="{esc(png)}" alt="{esc(alt)}" '
                    f'width="{view["width"]}" height="{view["height"]}"></a>')
                kind = (
                    f"scan {person.get('scan_components', 0)} components"
                    if person.get("uses_scan")
                    else "slider-only"
                )
                add(
                    f"<figcaption><b>{esc(label)}</b>"
                    f'<span class="viewmeta">generated Person · numeric preset · {kind} · '
                    f'seed {seed} · <a href="{esc(png)}">open PNG ↗</a></span></figcaption>'
                )
                add("</figure>")
        add("</div>")
        add(
            '<p class="small">Click a picture to open its direct PNG '
            "(700 × 1000 full body, 700 × 700 close-ups).</p>"
        )
        add("</section>")
        add("")
        if group == "full":
            # The body sheet comes first; the summary cards sit below it so
            # the page (and its Quick Look snapshot) opens on actual bodies.
            lines.extend(cards)

    add('<section id="presets">')
    add("<h2>Presets &amp; fit baseline</h2>")
    add('<p>Current 2026-12-23 files: each preset has a sculpted-body fit (<code>sculpt=1</code>, <code>measured=1</code>), the fitted face and a <code>NAME.fpwrap</code> sidecar with one numeric rest offset per vertex of our own 18,439-vertex body. The gallery loads the wrap with <code>BodyPreset::load</code>, so these images are the wrapped bodies. Silhouette IoU for all six (0.9903–0.9949 mean, every view ≥0.99028) and surface distances: <a href="body-wrap-baseline.md">body-wrap-baseline.md</a>.</p>')
    add(
        "<p>The six presets are the current sculpted-body fit + dense-wrap presets (2026-12-23, base <code>f4f9d045</code>, <a href=\"body-wrap-baseline.md\">body-wrap-baseline.md</a>). They supersede the 2026-12-22 scan-bearing reference fits from the "
        "2026-12-22 body-shape baseline (commit <code>7cef3898</code>, "
        '<a href="body-baseline.md">body-baseline.md</a>): each <code>.fpbody</code> carries '
        "the 19 body sliders and a line of 20 <code>scan = ...</code> MHR body-shape "
        "components. The earlier slider-only Vicky/Mandy presets are superseded; "
        '<a href="vicky-fit-check.md">vicky-fit-check.md</a> and '
        '<a href="mandy-fit-check.md">mandy-fit-check.md</a> are kept as historical fitter '
        "notes, not current output. The SHA-256 of each <code>.fpbody</code> at render time "
        'is recorded below and in <a href="figures/body-views/manifest.json">'
        "<code>figures/body-views/manifest.json</code></a>, so a later preset change is "
        'visible. Baseline method and per-reference reports: '
        '<a href="body-baseline.md">body-baseline.md</a> · '
        '<a href="reference-body-measurements.html">reference-body-measurements.html</a> · '
        '<a href="body-fit.md">body-fit.md</a>.</p>'
    )
    add('<div class="scroll"><table>')
    add(
        '<tr><th>person</th><th>numeric preset</th><th>preset SHA-256</th>'
        '<th class="num">sex</th><th class="num">height m</th><th class="num">mass kg</th>'
        '<th class="num">body fat</th><th class="num">scan comps</th>'
        '<th class="num">mesh verts</th><th class="num">tris</th>'
        '<th class="num">pelvic layer verts</th></tr>'
    )
    for person in people:
        href = preset_href(person["preset"])
        preset_label = esc(Path(person["preset"]).name)
        preset_cell = (
            f'<a href="{esc(href)}">{preset_label}</a>' if href else preset_label
        )
        sha = person["preset_sha256"]
        add(
            f"<tr><td><b>{esc(person['name'].title())}</b></td><td>{preset_cell}</td>"
            f'<td><code title="{esc(sha)}">{esc(short_hash(sha))}…</code></td>'
            f'<td class="num">{person["sex"]:.3f}</td>'
            f'<td class="num">{person["height_m"]:.3f}</td>'
            f'<td class="num">{person["mass_kg"]:.1f}</td>'
            f'<td class="num">{person["body_fat"]:.3f}</td>'
            f'<td class="num">{person.get("scan_components", 0)}</td>'
            f'<td class="num">{person["mesh_vertices"]:,}</td>'
            f'<td class="num">{person["mesh_triangles"]:,}</td>'
            f'<td class="num">{person["pelvic_layer_vertices"]:,}</td></tr>'
        )
    add("</table></div>")
    add(
        '<p class="small">The gallery does not re-run the fitter: it renders the committed '
        "numeric presets through the current Person code. These pictures are not evidence "
        "that the fit is good; the fitter baseline's own numbers are next.</p>"
    )

    add('<h3>Pre-wrap silhouette IoU — <a href="body-baseline.md">body-baseline.md</a></h3>')
    fr = iou_range(baseline_iou, "front iou")
    sr = iou_range(baseline_iou, "side iou")
    frange = f"{fr[0]:.3f}–{fr[1]:.3f}" if fr else "—"
    srange = f"{sr[0]:.3f}–{sr[1]:.3f}" if sr else "—"
    add(
        "<p><b>These are pre-wrap slider-only numbers from the 2026-12-22 baseline; the current wrapped gate is 0.9903–0.9949 mean / min 0.99028 and passes all seven views (see <a href=\"body-wrap-baseline.md\">body-wrap-baseline.md</a>).</b> Pre-wrap baseline: 64-slice outline-band probe, 20 scan components + 19 "
        "sliders, 2 mm common-origin orthographic silhouette raster. <b>None of the six is "
        "an exact match.</b> The mask includes the head, which the fitter does not fit "
        "(Halloween's side IoU is low chiefly from its unfitted high-detail head/nose). "
        f"Front IoU spans {frange} and side IoU {srange}. These are single-body checks, not "
        "population norms.</p>"
    )
    add('<div class="scroll"><table>')
    add(
        '<tr><th>reference</th><th class="num">closeness cm</th><th class="num">start cm</th>'
        '<th class="num">front IoU</th><th class="num">side IoU</th>'
        '<th>largest region gap (cm)</th><th>at limit</th></tr>'
    )
    for person in people:
        key = person["slug"]
        frow = baseline_fit.get(key, {})
        irow = baseline_iou.get(key, {})
        grow = baseline_gaps.get(key, {})
        wg = worst_gap(grow)
        gap_txt = f"{wg[1]} {wg[0]:.2f}" if wg else "—"
        add(
            f"<tr><td><b>{esc(person['name'].title())}</b></td>"
            f'<td class="num">{fmt_cell(frow.get("closeness cm"))}</td>'
            f'<td class="num">{fmt_cell(frow.get("start cm"))}</td>'
            f'<td class="num">{fmt_cell(irow.get("front iou"))}</td>'
            f'<td class="num">{fmt_cell(irow.get("side iou"))}</td>'
            f"<td>{esc(gap_txt)}</td><td>{fmt_cell(frow.get('at limit'))}</td></tr>"
        )
    add("</table></div>")
    add(
        '<p class="small">Source: <a href="body-baseline.md">body-baseline.md</a>. The '
        "largest region gap is the worst of that page's six gaps (lower legs, thighs, "
        "hips/buttocks, waist/belly, chest/breasts, shoulders/neck). The baseline's own "
        "caveats stand: the biggest named-tape misses remain breast spacing, cleavage, fold "
        "height, hips girth/depth and shoulders/neck — a useful silhouette, not a 99% "
        "match.</p>"
    )
    add("</section>")
    add("")

    add('<section id="method">')
    add("<h2>How the views are made</h2>")
    add("<ul>")
    add(
        "<li><b>Build</b> — <code>BodyPreset::load</code> (reads the <code>.fpwrap</code> sidecar and fitted face). When <code>scan</code> is "
        "present (all six presets here), <code>preset.person(seed)</code> applies the 20 "
        "MHR body-shape components through <code>Person::from_body_coefficients</code>; a "
        "slider-only preset falls back to "
        "<code>persona_person(&amp;preset.recipe(seed))</code>. The same seed "
        f"({seed}) is used for all six. The bare-skin setup follows "
        "<code>foreplay-people/examples/pelvic_study.rs</code>: skin albedo copied into the "
        "outfit top/bottom/shoes, <code>Hair::Shaved</code>, <code>barefoot = true</code>. "
        "<code>real_genitalia</code> stays <code>true</code> (default).</li>"
    )
    add(
        "<li><b>Mesh</b> — <code>Person::mesh(&amp;person.rest_skin())</code> in the rest "
        "(T) pose, including real hands, toes and the appended external pelvic anatomy "
        "layer. No reference mesh or reference pixels are inputs.</li>"
    )
    add(
        "<li><b>Render</b> — the existing headless CPU raster "
        "<code>foreplay-persona/examples/common/closeup_raster.rs</code> with "
        "<code>Look::Skin</code>, 2× supersampling, the same key/fill/rim light rig and "
        "dark studio gradient for every view. The subject rotates for the views; the "
        "camera and lights do not move.</li>"
    )
    add(
        f"<li><b>Framing</b> — one 10 m camera; the full-body frame is fitted over all "
        f"loaded people ({manifest['full_body_span_m']:.3f} m at the target plane) so they "
        f"share one scale. Close-ups use one shared span ({manifest['closeup_span_m']:.3f} m) "
        "with the centre placed by each person's own rest height. Nothing is clipped: "
        "the full-body shots include every vertex, and the chest frame sits below the "
        "face.</li>"
    )
    add(
        "<li><b>Not included</b> — no pose deformation, no texture maps, no tissue/bone "
        "x-ray layer, no hair cards, no clothing and no environment. Frame and rendering "
        "choices are this page's, not a photo or a reference render.</li>"
    )
    add("</ul>")
    add("<h3>Reproduce</h3>")
    add("<pre># one command: example, PPM → PNG (sips), this page, Quick Look snapshot\n"
        "bash scripts/people/render_body_views.sh\n\n"
        "# or just the headless PPM render\n"
        "cargo run --release -p foreplay-persona --example persona_body_benchmark -- \\\n"
        "  --out docs/people/figures/body-views --seed "
        + str(seed)
        + " \\\n  "
        + " ".join(f"{p['name']}={p['preset']}" for p in people)
        + "</pre>")
    add(
        '<p class="small">Output: <a href="figures/body-views/manifest.json">'
        "<code>manifest.json</code></a> plus "
        f"{len(views)} PNGs in <a href=\"figures/body-views/\"><code>docs/people/figures/body-views/</code></a>. "
        "A run rewrites the images from the current presets and current Person code; "
        "preset SHA-256 values in the manifest show which numbers were used.</p>"
    )
    add("</section>")
    add("")
    add('<p class="foot">Generated Genny body views · '
        '<a href="body-baseline.md">body-baseline.md</a> · '
        '<a href="reference-body-measurements.html">body measurements</a> · '
        '<a href="body-fit.md">body-fit.md</a> · '
        '<a href="vicky-fit-check.md">Vicky fit check (historical)</a> · '
        '<a href="mandy-fit-check.md">Mandy fit check (historical)</a> · '
        '<a href="pelvic-anatomy.md">pelvic-anatomy.md</a> · '
        '<a href="README.md">people README</a></p>')
    add("</main></body></html>")

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(views)} views, {len(people)} people)")


if __name__ == "__main__":
    main()
