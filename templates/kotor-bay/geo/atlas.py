#!/usr/bin/env python3
"""Draw the regional roads, footways and terrain from the offline cook."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LightSource, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import substring

from cook import project

HERE = Path(__file__).resolve().parent
INK = "#f2eee2"
MID = "#b8c9c9"
BACKGROUND = "#101d24"
SEA = "#284d5b"
INSET = (3440, 4125, -3230, -2335)
LAND = LinearSegmentedColormap.from_list("boka", ["#7d886b", "#727c65", "#6f7567", "#a29e85"])
MAJOR = {"motorway", "trunk", "primary", "secondary", "tertiary"}


def xy(point):
    return (-point[0], point[1])


def lines(axes, features, color, lw, *, alpha=1.0, dashed=False, zorder=2):
    options = {"colors": color, "linewidths": lw, "alpha": alpha, "zorder": zorder, "capstyle": "round"}
    if dashed:
        options["linestyles"] = (0, (2.2, 1.8))
    axes.add_collection(LineCollection([list(map(xy, pts)) for pts in features], **options))


def marker(ax, point, text, offset, *, accent="#f9d394", inset=False):
    q = xy(point)
    ax.scatter(*q, color=accent, s=16 if inset else 12, edgecolors=BACKGROUND, linewidth=0.55, zorder=5)
    ax.annotate(text, q, xytext=offset, textcoords="offset points", fontweight="normal",
                fontsize=8 if inset else 9, color=INK, zorder=6,
                bbox={"facecolor": BACKGROUND, "edgecolor": "none", "alpha": 0.84, "pad": 2.2})


def terrain_image(data):
    dem = data["dem"]
    shape = (dem["height"], dem["width"])
    heights = np.fromfile(HERE / dem["file"], dtype="<i2").reshape(shape)[:, ::-1]
    water = np.fromfile(HERE / dem["water_mask"], dtype=np.uint8).reshape(shape)[:, ::-1].astype(bool)
    light = LightSource(azdeg=318, altdeg=39)
    image = light.shade(heights, cmap=LAND, vert_exag=1.25, dx=dem["step"], dy=dem["step"],
                        blend_mode="soft", vmin=0, vmax=1450)
    image[water, :3] = matplotlib.colors.to_rgb(SEA)
    min_x, min_z, max_x, max_z = data["bounds"]
    p = dem["step"] / 2
    return image, (-max_x-p, -min_x+p, min_z-p, max_z+p)


def base(ax, data, image, extent, *, inset=False):
    ax.imshow(image, extent=extent, origin="lower", interpolation="bilinear", zorder=1)
    lines(ax, data["shoreline"], "#abc3ad", 0.7, alpha=0.8)
    if inset:
        left, right, bottom, top = INSET
        rings = []
        for building in data["buildings"]:
            ring = list(map(xy, building["pts"]))
            x, z = zip(*ring)
            if max(x) >= left and min(x) <= right and max(z) >= bottom and min(z) <= top:
                rings.append(ring)
        ax.add_collection(PolyCollection(rings, closed=True, facecolors="#bbb099", edgecolors="#5a4e40",
                                         linewidths=0.30, zorder=2.1))
    lines(ax, [r["pts"] for r in data["paths"]], "#b8d9c4", 0.70 if inset else 0.48, dashed=True, alpha=0.86, zorder=3)
    lines(ax, [r["pts"] for r in data["roads"] if r["kind"].removesuffix("_link") not in MAJOR],
          "#f7e7bf", 0.64, alpha=0.62, zorder=3.05)
    lines(ax, [r["pts"] for r in data["roads"] if r["kind"].removesuffix("_link") in MAJOR],
          "#ffd18a", 0.92, alpha=0.96, zorder=3.1)
    lines(ax, [r["pts"] for r in data["roads"] if r["tunnel"]], BACKGROUND, 0.55, dashed=True, zorder=3.2)
    lines(ax, [r["pts"] for r in data["ferries"]], "#a5d3e8", 1.0, dashed=True, zorder=3.2)
    lines(ax, [r["pts"] for r in data["walls"]], "#f8a38b", 1.0 if inset else 0.70, zorder=3.3)
    ax.set_aspect("equal")
    ax.set_axis_off()


def main():
    matplotlib.rcParams.update({"svg.hashsalt": "foreplay-kotor-bay-atlas", "svg.fonttype": "none",
                               "font.family": "DejaVu Sans"})
    data = json.loads((HERE / "region.json").read_text())
    points = {p["id"]: p for p in data["pois"]}
    image, extent = terrain_image(data)
    fig = plt.figure(figsize=(14.8, 9.7), facecolor=BACKGROUND)
    fig.text(0.045, 0.956, "Kotor Bay", color=INK, fontsize=30, fontweight="bold", va="top")
    fig.text(0.047, 0.904, "Regional road and walking network", color=MID, fontsize=12)

    ax = fig.add_axes((0.045, 0.102, 0.60, 0.779))
    base(ax, data, image, extent)
    ax.set_xlim(extent[:2])
    ax.set_ylim(extent[2:])

    key_points = [
        ("n48069998", "Perast", (-10, 13)),
        ("n10975260927", "Ljuta", (7, 8)),
        ("n717410785", "Stoliv", (-28, 10)),
        ("n11944126590", "Lepetane ferry", (-58, 9)),
        ("n705225047", "Prčanj", (-44, -6)),
        ("n2026761099", "Muo", (-20, -10)),
        ("n705026141", "Dobrota", (5, 8)),
        ("n29052086", "Kotor", (7, -12)),
        ("n308687242", "Tivat", (7, -6)),
    ]
    for ident, title, offset in key_points:
        marker(ax, points[ident]["pt"], title, offset)

    pilot = next(r["pts"] for r in data["roads"] if r["id"] == 197886345)
    line = LineString(pilot)
    start = line.project(Point(project(42.46367, 18.73562)))
    end = line.project(Point(project(42.46550, 18.73105)))
    segment = substring(line, start, end)
    lines(ax, [segment.coords], "#d1f073", 2.6, zorder=4)
    marker(ax, segment.interpolate(0.5, normalized=True).coords[0], "Markov Rt pilot", (8, 9), accent="#d1f073")

    ax.text(-4650, 5600, "N", ha="center", va="bottom", fontsize=11, color=INK, weight="bold")
    ax.annotate("", xy=(-4650, 5530), xytext=(-4650, 5050),
                arrowprops={"arrowstyle": "-|>", "facecolor": INK, "edgecolor": INK, "lw": 1.25})
    ax.plot([-4920, -3920], [-4340, -4340], color=INK, linewidth=1.8)
    ax.text(-4420, -4590, "1 km", ha="center", color=INK, fontsize=9)
    ax.add_patch(Rectangle((3440, -3230), 685, 895, fill=False, ec="#f8a38b", lw=0.9, zorder=4))

    inset = fig.add_axes((0.658, 0.336, 0.302, 0.48))
    base(inset, data, image, extent, inset=True)
    inset.set_xlim(INSET[:2])
    inset.set_ylim(INSET[2:])
    fig.text(0.678, 0.84, "Kotor Old Town", color=INK, fontsize=16, fontweight="bold")
    for ident, title, offset, color in [
        ("n421915233", "Sea Gate", (6, -9), "#f8a38b"),
        ("n7004908570", "Kampana Tower", (0, 9), "#f8a38b"),
        ("w167167782", "Kamelija", (6, 3), "#f9d394"),
    ]:
        marker(inset, points[ident]["pt"], title, offset, accent=color, inset=True)

    legend = [
        ("#ffd18a", "-", "Through roads"),
        ("#f7e7bf", "-", "Local roads"),
        ("#b8d9c4", "--", "Paths and stairs"),
        ("#a5d3e8", "--", "Ferry routes"),
        ("#f8a38b", "-", "Fortification ways"),
        ("#d1f073", "-", "450 m Markov Rt pilot"),
    ]
    fig.legend(handles=[Line2D([0], [0], color=c, linestyle=style, lw=1.8, label=legend_name)
                        for c, style, legend_name in legend],
               loc="upper left", bbox_to_anchor=(0.663, 0.283), frameon=False, ncol=2,
               labelcolor=INK, fontsize=9, columnspacing=1.45, handlelength=2.3, labelspacing=1.1)
    fig.text(0.047, 0.068, "© OpenStreetMap contributors · ODbL 1.0 · Geofabrik Montenegro snapshot 2026‑12‑17",
             color=MID, fontsize=8)
    fig.text(0.047, 0.045, "Produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018",
             color=MID, fontsize=7.7)
    fig.text(0.047, 0.026, "provided under COPERNICUS by the European Union and ESA; all rights reserved.",
             color=MID, fontsize=7.7)
    fig.savefig(HERE / "ATLAS.webp", dpi=108, pil_kwargs={"quality": 82})
    plt.close(fig)


if __name__ == "__main__":
    main()
