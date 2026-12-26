#!/usr/bin/env python3
"""Check cooked grid, mapped landmarks, and geographic network connectivity."""

from array import array
from collections import defaultdict, deque
from math import cos, radians, dist
from pathlib import Path
import json
import sys
import unicodedata

HERE = Path(__file__).resolve().parent


def label(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))


def graph(features):
    nodes = defaultdict(set)
    for feature in features:
        path = [tuple(point) for point in feature["pts"]]
        for a, b in zip(path, path[1:]):
            nodes[a].add(b)
            nodes[b].add(a)
    return nodes


def connected(nodes, start):
    seen, queue = {start}, deque([start])
    while queue:
        for point in nodes[queue.popleft()] - seen:
            queue.append(point)
            seen.add(point)
    return seen


def nearest(nodes, pt):
    return min(nodes, key=lambda key: dist(key, pt))


def find_poi(pois, titles, kinds=None):
    names = {label(title) for title in titles}
    exact = [poi for poi in pois if label(poi["name"]) in names and
             (kinds is None or poi["kind"] in kinds)]
    if not exact:
        raise ValueError(f"Could not find mapped POI among: {titles}")
    return min(exact, key=lambda feature: feature["id"])


def grid_index(data, lat, lon):
    base_lat, base_lon = data["origin"]
    dem = data["dem"]
    x = -(lon - base_lon) * 111_195 * cos(radians(base_lat))
    z = (lat - base_lat) * 111_195
    i = round((x - dem["min_x"]) / dem["step"])
    j = round((z - dem["min_z"]) / dem["step"])
    if not (0 <= i < dem["width"] and 0 <= j < dem["height"]):
        raise ValueError("Check point outside game grid")
    return j * dem["width"] + i


def verify(folder):
    data = json.loads((folder / "region.json").read_text())
    assert data["schema"] == "foreplay.kotor.region/1"
    dem = data["dem"]
    cells = dem["width"] * dem["height"]
    heights = array("h")
    heights.frombytes((folder / dem["file"]).read_bytes())
    if sys.byteorder != "little":
        heights.byteswap()
    mask = (folder / dem["water_mask"]).read_bytes()
    assert len(heights) == len(mask) == cells
    assert set(mask) == {0, 1} and 0.05 < sum(mask) / cells < 0.75
    assert 800 <= max(heights) <= 1900
    assert mask[grid_index(data, 42.4735, 18.7425)] == 1, "central Kotor Bay is water"
    assert mask[grid_index(data, 42.4433, 18.7350)] == 0, "Vrmac ridge is land"
    assert mask[grid_index(data, 42.4243, 18.7714)] == 0, "Old Town is land"

    assert len(data["roads"]) > 1_000 and len(data["paths"]) > 500
    assert len(data["buildings"]) > 5_000 and len(data["shoreline"]) >= 3
    assert data["walls"] and data["ferries"] and data["piers"]
    assert any(r["bridge"] for r in data["roads"])
    assert any(r["tunnel"] for r in data["roads"])
    vehicle = graph(data["roads"])
    pedestrian = graph([road for road in data["roads"] if road.get("foot") != "no"] + data["paths"])
    towns = (
        ("Kotor",), ("Muo",), ("Prčanj",), ("Donji Stoliv", "Stoliv"), ("Lepetane",),
        ("Tivat",), ("Dobrota",), ("Perast",),
    )
    villages = {"city", "town", "village", "suburb", "hamlet", "neighbourhood"}
    road_stops = [find_poi(data["pois"], names, villages) for names in towns]
    road_stops.append(find_poi(data["pois"], ("Ljuta Beach",), {"beach"}))
    start = nearest(vehicle, road_stops[0]["pt"])
    continuous = connected(vehicle, start)
    for place in road_stops:
        reachable = nearest(continuous, place["pt"])
        gap = dist(reachable, place["pt"])
        assert gap < 350, f"{place['name']} is {gap:.1f} m from the connected road network"
        print(f"Road: {place['name']} ({place['id']}) · mapped stop {list(reachable)}, {gap:.1f} m from POI")
    steps = [path for path in data["paths"] if path["kind"] == "steps"]
    walk_component = connected(pedestrian, nearest(pedestrian, road_stops[0]["pt"]))
    connected_steps = sum(any(tuple(p) in walk_component for p in path["pts"]) for path in steps)
    assert connected_steps >= 25
    print(f"Shared road component: {len(continuous):,} points; Kotor walk component: {len(walk_component):,} points, {connected_steps} mapped stairways")
    print(f"Grid: {dem['width']}×{dem['height']}, {max(heights)} m max, water {sum(mask) / cells:.1%}")


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)
