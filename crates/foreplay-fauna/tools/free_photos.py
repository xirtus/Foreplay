#!/usr/bin/env python3
"""Free photographs of a wild kind, to look at and measure, never to commit.

    free_photos.py "Cyprinus carpio" 30 FOLDER

Takes only pictures under CC0 or CC BY from iNaturalist and writes them with
`list.json` (observation, photo, licence, who to credit, address) and one
sheet of all of them. FOLDER must lie outside the repository.
"""
import json
import pathlib
import sys
import urllib.parse
import urllib.request

from PIL import Image, ImageDraw


def get(url):
    ask = urllib.request.Request(url, headers={"User-Agent": "ref-study/1.0"})
    return urllib.request.urlopen(ask, timeout=30).read()


def main():
    name, many, folder = sys.argv[1], int(sys.argv[2]), pathlib.Path(sys.argv[3])
    folder.mkdir(parents=True, exist_ok=True)
    query = urllib.parse.urlencode({
        "taxon_name": name, "photo_license": "cc0,cc-by", "quality_grade": "research",
        "order_by": "votes", "per_page": many, "photos": "true",
    })
    out = []
    for seen in json.loads(get(f"https://api.inaturalist.org/v1/observations?{query}"))["results"]:
        for photo in seen["photos"][:2]:
            url = photo["url"].replace("square", "medium")
            try:
                (folder / f"{len(out):03}.jpg").write_bytes(get(url))
            except OSError as why:
                print(url, why)
                continue
            out.append([seen["id"], photo["id"], photo["license_code"], photo["attribution"], url])
    (folder / "list.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    wide = 7
    sheet = Image.new("RGB", (240 * wide, 210 * ((len(out) + wide - 1) // wide)))
    draw = ImageDraw.Draw(sheet)
    for i in range(len(out)):
        small = Image.open(folder / f"{i:03}.jpg").convert("RGB")
        small.thumbnail((240, 210))
        at = (i % wide * 240, i // wide * 210)
        sheet.paste(small, at)
        draw.text(at, f"{i:03}", fill="yellow")
    sheet.save(folder / "sheet.jpg")
    print(len(out), "photographs")


main()
