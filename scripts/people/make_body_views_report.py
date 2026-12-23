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

# (manifest group, heading, intro, columns)
GROUPS = [
    (
        "full",
        "Full body",
        "Front, back and side, all three in one fitted frame. The people stand in the "
        "rest (T) pose with real hands, bare feet and a shaved scalp. The frame is fitted "
        "over every loaded person, so both silhouettes are at exactly the same scale.",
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


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    people = manifest["people"]
    views = manifest["views"]
    seed = manifest["seed"]
    person_by_slug = {p["slug"]: p for p in people}
    title_names = " and ".join(p["name"].title() for p in people)
    per_person = len(views) // max(len(people), 1)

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
        '<p class="lede">Actual headless CPU renders of the procedural Genny '
        "<code>Person</code> bodies built from the historical numeric Vicky and Mandy "
        "presets: full body in three views, then chest, pelvis and rear close-ups at one "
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
    add('<a href="#presets">5 · Preset versions</a>')
    add('<a href="#method">6 · How the views are made</a>')
    add("</nav>")
    add("</header>")
    add("")
    add(
        '<div class="note"><b>Generated bodies, not reference captures.</b> Every image '
        "on this page is rendered from a Genny <code>Person</code> that "
        "<code>foreplay_people</code> built inside this repository from a numbers-only "
        "<code>.fpbody</code> preset. No reference model, mesh, texture, photo or other "
        "source pixels are stored here or drawn into these images. The page makes no "
        "claim that the procedural body matches a reference shape; shape comparison is "
        'still measurement-only in the <a href="reference-body-measurements.html">body '
        "measurement report</a>.</div>"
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
                add(
                    f"<figcaption><b>{esc(label)}</b>"
                    f'<span class="viewmeta">generated Person · numeric preset · seed {seed} · '
                    f'<a href="{esc(png)}">open PNG ↗</a></span></figcaption>'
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
    add("<h2>Preset versions</h2>")
    add(
        "<p>Both presets are the historical Vicky / Mandy fits saved with the "
        "2026-12-22 slider-only fit pass (commit <code>1466b1f9</code>). They contain only "
        "numbers and body-slider values, no scan coefficients. A separate scan-space fitter "
        "(commit <code>a2d1dc9b</code>) can also fit the 20 MHR shape components and store "
        "them in a preset as <code>scan = ...</code>; these two files were not re-fit with "
        "it. The SHA-256 of each "
        "<code>.fpbody</code> file at render time is recorded below and in "
        '<a href="figures/body-views/manifest.json"><code>figures/body-views/manifest.json</code></a>, '
        "so a later preset change is visible. Baseline notes: "
        '<a href="reference-body-measurements.html">reference-body-measurements.html</a> · '
        '<a href="vicky-fit-check.md">vicky-fit-check.md</a> · '
        '<a href="mandy-fit-check.md">mandy-fit-check.md</a> · '
        '<a href="body-fit.md">body-fit.md</a>.</p>'
    )
    add('<div class="scroll"><table>')
    add(
        '<tr><th>person</th><th>numeric preset</th><th>preset SHA-256</th>'
        '<th class="num">sex</th><th class="num">height m</th><th class="num">mass kg</th>'
        '<th class="num">body fat</th><th class="num">mesh verts</th><th class="num">tris</th>'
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
            f'<td class="num">{person["sex"]:.3}</td>'
            f'<td class="num">{person["height_m"]:.3}</td>'
            f'<td class="num">{person["mass_kg"]:.1f}</td>'
            f'<td class="num">{person["body_fat"]:.3}</td>'
            f'<td class="num">{person["mesh_vertices"]:,}</td>'
            f'<td class="num">{person["mesh_triangles"]:,}</td>'
            f'<td class="num">{person["pelvic_layer_vertices"]:,}</td></tr>'
        )
    add("</table></div>")
    add(
        '<p class="small">The new gallery does not re-run the fitter. It renders the '
        "committed numeric presets through the current Person code. These pictures are "
        "not evidence that the fit is good; the residual tape differences in the fit "
        "checks above are unchanged by this page, and these older presets stay limited to "
        "the shape their sliders can reach. Re-fitting them with the current scan-space "
        "fitter is a separate step.</p>"
    )
    add("</section>")
    add("")

    add('<section id="method">')
    add("<h2>How the views are made</h2>")
    add("<ul>")
    add(
        "<li><b>Build</b> — <code>BodyPreset::from_text</code> → "
        "<code>persona_person(&amp;preset.recipe(seed))</code> with the same "
        f"seed ({seed}) for both presets. The bare-skin setup follows "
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
        '<a href="reference-body-measurements.html">body measurements</a> · '
        '<a href="vicky-fit-check.md">Vicky fit check</a> · '
        '<a href="mandy-fit-check.md">Mandy fit check</a> · '
        '<a href="body-fit.md">body-fit.md</a> · '
        '<a href="pelvic-anatomy.md">pelvic-anatomy.md</a> · '
        '<a href="README.md">people README</a></p>')
    add("</main></body></html>")

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(views)} views, {len(people)} people)")


if __name__ == "__main__":
    main()
