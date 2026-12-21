#!/usr/bin/env python3
"""Turn Flora's native capture and the SideFX study into a portable HTML report."""
from __future__ import annotations

import argparse
import csv
import html
from pathlib import Path
import re

import markdown


STUDIES = {
    "dog-rose": "Five open petals around a ring of stamens and serrate compound foliage.",
    "apothecary-rose": "An overlapping cup of staggered petals, with curled margins and layered opening.",
    "wild-geranium": "Radially arranged, softly veined petals above palmately divided foliage.",
    "moth-orchid": "A bilateral blossom with sepals, broad lateral petals and a lower labellum.",
    "naked-lady": "A leafless scape with an umbel of pink, trumpet-shaped flowers.",
    "red-spider-lily": "Narrow reflexed tepals and long, exposed stamens on a bare scape.",
    "oxeye-daisy": "A ring of white ray florets around a golden disk with spiraled packing.",
    "sea-thrift": "A dense head of individual pink florets above a low grasslike cushion.",
    "english-bluebell": "Nodding bells on a one-sided flowering stem with separate basal leaves.",
    "bearded-iris": "Upright standards, draped falls and raised beard detail.",
    "corn-poppy": "Wide folded petals around a dark central crown on a slender stem.",
    "daffodil": "Six tepals radiating around a distinct trumpet with a ruffled lip.",
    "red-fescue": "Fine rolled blades with slender, open seed panicles.",
    "tufted-hair-grass": "Flexible basal blades below airy sprays of seed heads.",
    "american-beachgrass": "Stiffer, rolled dune blades with narrow upright spikes.",
    "kentucky-bluegrass": "A low spreading tuft with boat-shaped tips and branching seed heads.",
    "sword-fern": "Leathery, once-divided fronds with toothed, asymmetric pinnae.",
    "lady-fern": "Twice-divided fronds with individually modeled pinnules.",
    "harts-tongue": "Broad undivided strap fronds with a wavy edge and raised midrib.",
    "maidenhair": "Dark forked stems carrying small fan-shaped pinnules.",
    "wood-sorrel": "Three notched leaflets sharing a petiole, with separate lamina flex.",
    "ribwort": "A low rosette of narrow leaves with raised longitudinal ribs.",
}

SOURCES = {
    "dog-rose": ("RHS", "https://www.rhs.org.uk/plants/16017/rosa-canina-s/details"),
    "wild-geranium": ("UMass Extension", "https://www.umass.edu/agriculture-food-environment/landscape/publications-resources/weed-identification/wild-geranium--geranium-maculatum"),
    "moth-orchid": ("Kew", "https://powo.science.kew.org/taxon/urn:lsid:ipni.org:names:650501-1/general-information"),
    "naked-lady": ("Cambridge Botanic Garden", "https://www.botanic.cam.ac.uk/the-garden/plant-list/amaryllis-belladonna/"),
    "red-spider-lily": ("Smithsonian Gardens", "https://si.gardenexplorer.org/taxon-36546.aspx"),
    "english-bluebell": ("RHS", "https://www.rhs.org.uk/plants/8890/hyacinthoides-non-scripta/details"),
    "red-fescue": ("NC State Extension", "https://plants.ces.ncsu.edu/plants/festuca-rubra/"),
    "tufted-hair-grass": ("NC State Extension", "https://plants.ces.ncsu.edu/plants/deschampsia-cespitosa/"),
    "kentucky-bluegrass": ("NC State Extension", "https://plants.ces.ncsu.edu/plants/poa-pratensis/"),
    "sword-fern": ("Oregon State University", "https://landscapeplants.oregonstate.edu/plants/polystichum-munitum"),
    "lady-fern": ("US Forest Service", "https://research.fs.usda.gov/download/treesearch/30420.pdf#page=36"),
    "harts-tongue": ("RHS", "https://www.rhs.org.uk/plants/25910/asplenium-scolopendrium/details"),
    "maidenhair": ("Missouri Department of Conservation", "https://mdc.mo.gov/discover-nature/field-guide/maidenhair-ferns"),
    "ribwort": ("NC State Extension", "https://content.ces.ncsu.edu/buckhorn-plantain"),
}

CSS = """
:root{color-scheme:dark;--ink:#edf1df;--sub:#b6c3aa;--muted:#91a38a;--bg:#111a15;--panel:#18241b;--line:#354637;--accent:#d3e5a4}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;color:var(--ink);background:var(--bg);font:16px/1.59 system-ui,-apple-system,sans-serif}
a{color:var(--accent);text-underline-offset:.19em}
a:focus-visible,summary:focus-visible{outline:2px solid var(--accent);outline-offset:4px}
p{margin:.5em 0 1em}h1,h2,h3{margin:0;font-weight:500;line-height:1.08}
h1,h2{font-family:Georgia,serif}
h1{font-size:clamp(3.6rem,9.1vw,8.6rem);letter-spacing:-.075em;max-width:7ch}
h2{font-size:clamp(2.2rem,5vw,4.5rem);letter-spacing:-.055em}
h3{font-size:1.2rem}
nav,header,main,footer{width:min(1240px,calc(100% - 72px));margin-inline:auto}
nav{display:flex;justify-content:space-between;gap:12px;align-items:center;padding:22px 0;border-bottom:1px solid var(--line)}
nav a{text-decoration:none}nav strong{font-weight:650;letter-spacing:.09em}nav div{display:flex;flex-wrap:wrap;gap:8px 20px;font-size:.84rem;color:var(--sub)}
.hero{margin-top:22px;display:grid;grid-template-columns:minmax(275px,0.78fr) minmax(310px,1.38fr);background:#1d291d;border:1px solid var(--line)}
.hero-content{padding:clamp(24px,4.2vw,68px);display:flex;flex-direction:column;justify-content:center}
.hero-content p{font-size:clamp(.95rem,1.48vw,1.1rem);color:var(--sub);margin:24px 0 0;max-width:36ch}
.hero figure{height:100%;min-height:330px;margin:0}
.hero-image{width:100%;height:100%;display:block;object-fit:cover;object-position:55% 58%}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;border-bottom:1px solid var(--line);padding:21px 0;color:var(--muted);font-size:.88rem}
.stats b{display:block;color:var(--ink);font-size:1.21rem;line-height:1.25;font-weight:550}
section{padding-top:64px}
.intro{display:flex;justify-content:space-between;align-items:flex-end;gap:22px;margin-bottom:21px}
.intro p{max-width:47ch;color:var(--sub);margin:0}
.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}
.specimen{background:var(--panel);border:1px solid var(--line);display:flex;flex-direction:column;min-width:0}
.specimen > a{display:block;background:#202b20}
.specimen img{width:100%;height:auto;display:block}
.caption{padding:16px 17px 18px;display:flex;flex-direction:column;flex:1}
.caption i{display:block;color:var(--muted);font-family:Georgia,serif;font-size:.97rem;margin-top:4px}
.caption p{font-size:.88rem;color:var(--sub);margin:9px 0 14px}
.caption .links{margin-top:auto;font-size:.78rem;display:flex;flex-wrap:wrap;gap:11px}
.split{display:grid;grid-template-columns:1.45fr 1fr;gap:24px;align-items:center;margin-top:18px}
video{width:100%;display:block;background:#263123;border:1px solid var(--line)}
.panel{padding:24px;background:var(--panel);border:1px solid var(--line)}
.panel p,.note{color:var(--sub)}
.stages{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-top:17px}
.stages figure,.proxies figure{margin:0}
.stages img,.proxies img{width:100%;height:auto;display:block;background:var(--panel);border:1px solid var(--line)}
figcaption{color:var(--sub);font-size:.85rem;margin-top:6px}
.proxies{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;margin:18px 0}
.proxy-pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px;margin-top:9px}
.scroll{overflow-x:auto;border:1px solid var(--line);margin-top:18px}
table{width:100%;border-collapse:collapse;background:var(--panel);font-size:.87rem;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{text-align:right;padding:8px 12px;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}tr:last-child td{border-bottom:none}
th{color:var(--accent);font-weight:600}td{color:var(--sub)}
.bets{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:18px 0}
details{border:1px solid var(--line);background:var(--panel);border-radius:1px;align-self:start}
summary{cursor:pointer;padding:12px 15px;font-size:1rem;color:var(--ink)}
details .detail{padding:0 18px 12px;font-size:.89rem;color:var(--sub)}
details li{margin:.55em 0}details ul{padding-left:20px}
code{color:#dae2c0;overflow-wrap:anywhere}
footer{margin-top:58px;padding:17px 0 32px;border-top:1px solid var(--line);font-size:.87rem;color:var(--muted)}
@media(max-width:930px){nav,header,main,footer{width:calc(100% - 44px)}.cards{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:670px){nav,header,main,footer{width:calc(100% - 28px)}.hero,.split{grid-template-columns:1fr}.hero figure{min-height:0}.hero-image{aspect-ratio:16/9}.intro{display:block}.intro p{margin-top:9px}.cards,.bets,.proxies{grid-template-columns:1fr}.stats,.stages{grid-template-columns:repeat(2,minmax(0,1fr))}section{padding-top:47px}nav{align-items:flex-start}nav div{gap:4px 10px;font-size:.79rem}}
"""


def render(destination: Path, study: Path) -> None:
    with (destination / "specimens.tsv").open() as stream:
        specimens = list(csv.DictReader(stream, delimiter="\t"))
    capture = html.escape((destination / "adapter.txt").read_text().strip())
    meadow_tris = int((destination / "meadow.txt").read_text())
    proxy_bytes = sum(int(row["splat_bytes"]) for row in specimens)
    by_slug = {row["slug"]: row for row in specimens}
    image = lambda filename: f"images/{filename}.png"

    def figure(filename: str, description: str, small: bool = False) -> str:
        path = image(filename)
        w, h = (544, 375) if small else (512, 478)
        return (f'<figure><a href="{path}"><img src="{path}" width="{w}" height="{h}" '
                f'loading="lazy" alt="{html.escape(description)}"></a><figcaption>{html.escape(description)}</figcaption></figure>')

    def card(row: dict[str, str]) -> str:
        slug, title, scientific = (html.escape(row[k]) for k in ("slug", "name", "species"))
        flower = row["family"] == "Flowers"
        primary = image(f"{slug}-bloom" if flower else slug)
        more = f'<a href="{image(slug)}">Whole plant</a>' if flower else f'<a href="{primary}">Full image</a>'
        source = SOURCES.get(slug)
        if source:
            label, url = source
            more += f'<a href="{html.escape(url)}">{html.escape(label)}</a>'
        return (f'<article class="specimen"><a href="{primary}"><img src="{primary}" width="768" height="678"'
                f' loading="lazy" alt="Native Flora render of {title}"></a><div class="caption">'
                f'<h3>{title}</h3><i>{scientific}</i><p>{html.escape(STUDIES[slug])}</p>'
                f'<div class="links">{more}</div></div></article>')

    def cards(family: str) -> str:
        return "".join(card(row) for row in specimens if row["family"] == family)

    source_report = study.read_text()
    # Absolute web citations remain clickable. Source tree links are shown as
    # text so this portable report can travel without the worktree beside it.
    source_report = re.sub(r"\[([^\]]+)\]\((?!https?://)[^)]+\)", r"\1", source_report)
    sections = re.split(r"^### (\d+\. [^\n]+)\n", source_report, flags=re.M)
    if len(sections) != 25:
        raise ValueError("expected twelve numbered SideFX bets")
    last, plan = sections[-1].split("## What to build first", 1)
    sections[-1] = last
    bets = "".join(
        f'<details><summary>{html.escape(title)}</summary><div class="detail">'
        f'{markdown.markdown(content)}</div></details>'
        for title, content in zip(sections[1::2], sections[2::2], strict=True)
    )
    plan = markdown.markdown(plan.strip())
    stages = "".join(figure(f"rose-stage-{i}", text) for i, text in enumerate(("Bud", "Opening", "Open", "Spent")))
    proxies = "".join(
        f'<div><h3>{html.escape(by_slug[slug]["name"])}</h3><div class="proxy-pair">'
        f'{figure(slug + "-mesh-distance", "Far mesh", True)}'
        f'{figure(slug + "-gauss-distance", "Gaussian proxy", True)}</div></div>'
        for slug in ("sword-fern", "moth-orchid", "kentucky-bluegrass")
    )
    stats_keys = ("close_tris", "mid_tris", "far_tris", "splats", "splat_bytes")
    table = "".join(
        f'<tr><td>{html.escape(row["name"])}</td>'
        + "".join(f'<td>{int(row[key]):,}</td>' for key in stats_keys) + '</tr>' for row in specimens
    )
    document = f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Foreplay Flora — Botanical Studies</title><link rel="icon" href="data:,"><style>{CSS}</style></head>
<body><nav aria-label="Report sections"><strong>FOREPLAY / FLORA</strong><div>
<a href="#flowers">Flowers</a><a href="#grasses">Grass</a><a href="#understory">Understory</a>
<a href="#motion">Motion</a><a href="#cost">LOD</a><a href="#sidefx">SideFX study</a>
</div></nav>
<header><div class="hero"><div class="hero-content"><h1>Botanical studies</h1>
<p>Native screenshots of seeded flowers, grasses, ferns, and groundcovers growing from indexed surfaces, with rooted wind motion and relightable Gaussian proxies.</p></div>
<figure><a href="{image("woodland-study")}"><img class="hero-image" src="{image("woodland-study")}" width="1440" height="900"
alt="Native Flora scene with mixed grasses, ferns, wildflowers and groundcovers"></a></figure></div>
<div class="stats"><div><b>12</b>flower recipes</div><div><b>4</b>grass recipes</div><div><b>6</b>understory recipes</div><div><b>{capture}</b>native capture</div></div></header>
<main>
<section id="flowers"><div class="intro"><h2>Flowers</h2><p>The close views show petal curl, venation, and differences in flower structure. Open any whole plant to inspect the stalk, leaves, and bloom placement.</p></div>
<div class="cards">{cards("Flowers")}</div></section>
<section id="development"><div class="intro"><h2>One rose, four stages</h2><p>The same seed and plant architecture drive a bud, an opening corolla, a full bloom, and the spent shape.</p></div>
<div class="stages">{stages}</div></section>
<section id="grasses"><div class="intro"><h2>Grasses</h2><p>Curved blades retain their roots through a gust or touch. Mature specimens grow separate culms and species-shaped heads. The views show four tufts per recipe.</p></div><div class="cards">{cards("Grasses")}</div></section>
<section id="understory"><div class="intro"><h2>Ferns &amp; groundcover</h2><p>Fronds carry their own frames and flex. Their leaflets move with the parent frond, then bend locally around their attachments.</p></div><div class="cards">{cards("Understory")}</div></section>
<section id="motion"><div class="intro"><h2>Wind in the planting</h2></div><div class="split">
<video controls muted playsinline preload="metadata" poster="{image("woodland-study")}" width="864" height="540">
<source src="woodland-wind.mp4" type="video/mp4"><source src="woodland-wind.webm" type="video/webm"><a href="woodland-wind.mp4">Download the wind capture</a></video>
<div class="panel"><h3>A fixed camera, a single gust field</h3>
<p>Grass bends along each blade. Ferns respond along the frond and at the pinnae. Flowers move at the stalk and again at each flexible surface.</p>
<p>48 frames at 24 fps. The combined fixture draws {meadow_tris:,} plant triangles before the soil plane. Wind reaches approximately 3.9 m/s in the input field.</p>
</div></div></section>
<section id="cost"><div class="intro"><h2>Geometry at distance</h2><p>Area-weighted spatial covariance fits the middle mesh to packed, 48-byte relightable Gaussians. The GPU preview decodes their axes, opacity, pigment and transmission.</p></div>
<div class="proxies">{proxies}</div>
<p class="note">The paired views hold the camera fixed. The proxy smooths over gaps and thin edges, especially in grass. These are still-pose bakes. The gallery does not establish a production switching distance or measure transition error.</p>
<div class="scroll"><table><thead><tr><th>Specimen</th><th>Close tris</th><th>Middle tris</th><th>Far tris</th><th>Splats</th><th>Splat bytes</th></tr></thead><tbody>{table}</tbody></table></div>
<p class="note">The 22 raw proxy bakes total {proxy_bytes:,} bytes for this fixture. The figures exclude runtime buffers, metadata, and screenshots. <a href="specimens.tsv" download>Download the geometry counts</a></p>
</section>
<section id="sidefx"><div class="intro"><h2>12 SideFX-inspired bets</h2><p>Ideas for Polymour and Foreplay grounded in the current code. Each proposal specifies the authoring workflow, the first experiment, a pass condition, and a tradeoff.</p></div>
<div class="bets">{bets}</div><div class="panel"><h3>What to build first</h3>{plan}</div></section>
</main><footer>
<p>Flora botanical fixture. All images and motion are generated from the Rust recipes. Shapes are based on published morphology. Validation against photographs of measured specimens, the production GPU wind path, and scene-wide Rainline and Fernbank rollout are separate work.</p>
</footer></body></html>"""
    (destination / "index.html").write_text(document)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("gallery", type=Path)
    cli.add_argument("--study", type=Path, default=Path("docs/sidefx-foreplay-moonshots.md"))
    args = cli.parse_args()
    render(args.gallery, args.study)


if __name__ == "__main__":
    main()
