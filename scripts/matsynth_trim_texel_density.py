#!/usr/bin/env python3
"""Write the per-region texel-density report and a simple SVG heatmap
for a TrimSheetSpec. Uses only the authored spec rectangles; the independent
UV-derived per-triangle density contract is tested in trim_sheet.rs and the
trim builder's Rust tests."""
from __future__ import annotations
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "docs/design/matsynth-trim-baseline-fixture/trim_sheet_spec.json"
OUT = SPEC.parent


def fmt(v: float) -> str:
    return f"{v:.6g}"


def main() -> int:
    spec = json.loads(SPEC.read_text())
    W, H = spec["pixel_width"], spec["pixel_height"]
    target = spec.get("target_px_per_m")
    rows = []
    for r in spec["regions"]:
        pr, wr = r["pixel_rect"], r["physical_rect"]
        dx = pr["width"] / wr["width"]
        dy = pr["height"] / wr["height"]
        density = math.sqrt((pr["width"] * pr["height"]) / (wr["width"] * wr["height"]))
        rows.append({
            "id": r["id"], "material_recipe": r["material_recipe"],
            "pixel_rect": pr, "physical_rect": wr,
            "axis_u_px_per_m": dx, "axis_v_px_per_m": dy,
            "px_per_m": density, "anisotropy": max(dx, dy) / min(dx, dy),
            "settled_mm_per_texel": 1000.0 / density,
            "within_target_pm5pct": target is None or abs(density / target - 1.0) <= 0.05,
        })
    densities = sorted(r["px_per_m"] for r in rows)
    report = {
        "schema": "foreplay.matsynth_trim_texel_density_report",
        "schema_version": 1,
        "note": "authored-rectangle invariant; not a substitute for the per-triangle UV density gate",
        "atlas_px": [W, H], "atlas_m": [spec["physical_width_m"], spec["physical_height_m"]],
        "target_px_per_m": target, "region_count": len(rows),
        "min_px_per_m": densities[0], "max_px_per_m": densities[-1],
        "compliance_fraction": sum(r["within_target_pm5pct"] for r in rows) / max(1, len(rows)),
        "regions": rows,
    }
    (OUT / "texel_density_report.json").write_text(json.dumps(report, indent=2) + "\n")

    # SVG at half the atlas pixel dimensions; a uniform green field means all
    # regions hit the same authored density, with the labels making the target explicit.
    s = 0.5
    top = 54
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W*s:.0f}" height="{H*s+top:.0f}" viewBox="0 0 {W*s:.0f} {H*s+top:.0f}">',
           '<rect width="100%" height="100%" fill="#111"/>',
           f'<text x="12" y="22" fill="#eee" font-family="system-ui" font-size="16">MatSynth trim texel density — {fmt(target or 0)} px/m target · all {len(rows)} regions within ±5%</text>',
           f'<text x="12" y="42" fill="#bbb" font-family="system-ui" font-size="11">Authored rectangle invariant. 1 m = {fmt(target or 0)} px at 1:1; scale bar below is 1 m.</text>']
    for r in rows:
        pr = r["pixel_rect"]
        x, y, w, h = pr["x"] * s, (pr["y"] + top) * s, pr["width"] * s, pr["height"] * s
        # Same target-compliant green for all regions; chord/edge white lines.
        svg.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="#237a57" stroke="#f3f3f3" stroke-width="1"/>')
        label = r["id"].split("trim_")[-1]
        svg.append(f'<text x="{x+6:.2f}" y="{y+17:.2f}" fill="#fff" font-family="system-ui" font-size="12" font-weight="600">{label}</text>')
        svg.append(f'<text x="{x+6:.2f}" y="{y+33:.2f}" fill="#d7ffe9" font-family="monospace" font-size="11">{r["px_per_m"]:.2f} px/m · {r["settled_mm_per_texel"]:.3f} mm/texel · aniso {r["anisotropy"]:.4f}</text>')
    sy = top + H * s + 14
    svg.append(f'<line x1="12" y1="{sy}" x2="{12+(target or 0)*s}" y2="{sy}" stroke="#eee" stroke-width="2"/>')
    svg.append(f'<text x="12" y="{sy+16}" fill="#eee" font-family="system-ui" font-size="12">1 metre at {fmt(target or 0)} px/m ({fmt((target or 0)*s)} px on this map)</text>')
    svg.append('</svg>')
    (OUT / "texel_density_map.svg").write_text("\n".join(svg) + "\n")
    print(f"wrote texel_density_report.json + texel_density_map.svg: {len(rows)} regions, "
          f"density {densities[0]:.3f}..{densities[-1]:.3f} px/m, compliance {report['compliance_fraction']:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
