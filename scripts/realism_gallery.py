#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Make an offline review page next to local player captures and native.json."""
import argparse
import hashlib
from html import escape
import json
from pathlib import Path
from urllib.parse import quote


def build(folder):
    report = json.loads((folder / "native.json").read_text())
    if report.get("schema") != "foreplay.native-realism/1":
        raise ValueError("Expected a native realism verification receipt")
    data = report["runs"]
    groups = {}
    for name in ("winter", "terrain", "cave", "fernbank", "trials"):
        items = []
        for stem, digest in data.get(name, {}).get("png_sha256", {}).items():
            if not stem or Path(stem).name != stem:
                raise ValueError("Invalid capture name")
            path = folder / name / (stem + ".png")
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Changed capture {path}")
            items.append([stem.replace("-", " ").title(), name + "/" + quote(path.name)])
        if items:
            groups[name.title()] = items
    if not groups:
        raise ValueError("No verified frames")
    gpu = report["gpu"]
    bench = data.get("benchmark", {})
    status = "Passed" if report["passed"] else "Incomplete"
    rows = "".join(
        f'<tr><td>{escape(t["game"].title())}</td><td>{t["medianMs"]:.2f}</td>'
        f'<td>{t["p95Ms"]:.2f}</td></tr>' for t in bench.get("trials", [])
    )
    settings = " · ".join([gpu["adapter"], gpu["backend"], report["profile"], status])
    checks = "".join(
        f'<li>{escape(name.title())} <span>{"Passed" if name in data else "Unchecked or failed"}</span></li>'
        for name in report["requested"]
    )
    write_gallery(folder, groups, checks, settings, rows=rows, frames=bench.get("frames", 0))


def write_gallery(folder, groups, checks, settings, *, rows="", frames=0, receipt="native.json"):
    template = Path(__file__).with_name("realism_gallery.html").read_text()
    page = (template.replace("/*GLASS*/", Path(__file__).with_name("sexos-glass.css").read_text())
            .replace('href="native.json"', f'href="{quote(receipt)}"')
            .replace("/*GROUPS*/", json.dumps(groups).replace("<", "\\u003c"))
            .replace("<!--ROWS-->", rows).replace("<!--CHECKS-->", checks)
            .replace("<!--COUNT-->", str(int(frames)))
            .replace("<!--SETTINGS-->", escape(settings)))
    (folder / "review.html").write_text(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    build(parser.parse_args().folder)
