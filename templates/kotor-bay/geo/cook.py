#!/usr/bin/env python3
"""Cook the pinned regional OSM data and the public GLO-30 tile into game coordinates."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import osmium
import rasterio
from shapely import contains_xy
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree

ORIGIN = (42.45, 18.725)
METRES_PER_DEG_LAT = 111_195.0
METRES_PER_DEG_LON = METRES_PER_DEG_LAT * math.cos(math.radians(ORIGIN[0]))
STEP = 30
LAT_LON_BOUNDS = (42.39, 18.64, 42.51, 18.81)
OSM_URL = "https://download.geofabrik.de/europe/montenegro-latest.osm.pbf"
DEM_TILE = "Copernicus_DSM_COG_10_N42_00_E018_00_DEM"
DEM_URL = f"https://copernicus-dem-30m.s3.amazonaws.com/{DEM_TILE}/{DEM_TILE}.tif"

MOTOR = {
    "motorway", "trunk", "primary", "secondary", "tertiary", "unclassified",
    "residential", "living_street", "service", "track", "busway",
}
WALKING = {"footway", "pedestrian", "path", "steps", "bridleway", "cycleway"}
SETTLEMENT = {"city", "town", "village", "suburb", "hamlet", "neighbourhood", "locality"}
HISTORIC = {"castle", "fort", "fortification", "city_gate", "monastery", "ruins", "archaeological_site", "monument"}
TOURISM = {"attraction", "museum", "viewpoint", "artwork", "gallery", "hotel", "guest_house", "hostel"}
AMENITIES = {"place_of_worship", "ferry_terminal", "marketplace", "restaurant", "cafe", "bar", "pub",
             "arts_centre", "theatre", "bank", "townhall", "library"}
BUILDING_TAGS = ("amenity", "tourism", "historic", "shop", "roof:shape", "building:material")
TRAVEL_TAGS = ("surface", "access", "motor_vehicle", "foot", "oneway", "ref")


def project(lat, lon):
    return (-(lon - ORIGIN[1]) * METRES_PER_DEG_LON, (lat - ORIGIN[0]) * METRES_PER_DEG_LAT)


def bounds():
    south, west, north, east = LAT_LON_BOUNDS
    left, bottom = project(south, east)
    right, top = project(north, west)
    return [math.floor(left / STEP) * STEP, math.floor(bottom / STEP) * STEP,
            math.ceil(right / STEP) * STEP, math.ceil(top / STEP) * STEP]


def point(pair):
    return [round(value, 1) for value in pair]


def pieces(geometry, kind):
    if geometry.is_empty:
        return
    if geometry.geom_type == kind:
        yield geometry
    elif hasattr(geometry, "geoms"):
        for child in geometry.geoms:
            yield from pieces(child, kind)


def coords(nodes):
    return [project(n.lat, n.lon) for n in nodes if n.location.valid()]


def feature_path(line):
    result = []
    for xy in line.coords:
        p = point(xy)
        if not result or result[-1] != p:
            result.append(p)
    return result


def name(tags):
    return tags.get("name:en") or tags.get("name") or tags.get("name:sr-Latn")


def numeric_tag(raw):
    if raw:
        number = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:m)?\s*", raw)
        if number:
            return float(number[1])
    return None


def project_tags(record, tags):
    label = name(tags)
    if label:
        record["name"] = label
    for key in TRAVEL_TAGS:
        if key in tags:
            record[key] = tags[key]


def poi_kind(tags):
    if tags.get("place") in SETTLEMENT:
        return tags["place"]
    if tags.get("historic") in HISTORIC:
        return tags["historic"]
    if tags.get("tourism") in TOURISM:
        return tags["tourism"]
    if tags.get("amenity") in AMENITIES:
        return tags["amenity"]
    if tags.get("shop") not in (None, "no", "vacant"):
        return tags["shop"]
    if tags.get("natural") in ("peak", "cape", "beach"):
        return tags["natural"]
    if tags.get("leisure") == "marina":
        return "marina"
    return None


class FerryRelations(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.members = {}

    def relation(self, relation):
        if relation.tags.get("route") != "ferry":
            return
        tags = dict(relation.tags)
        for member in relation.members:
            if member.type == "w":
                self.members[member.ref] = tags


class Region(osmium.SimpleHandler):
    def __init__(self, boundary, ferry_members):
        super().__init__()
        self.boundary = boundary
        self.extent = boundary.bounds
        self.roads, self.paths, self.buildings = [], [], []
        self.walls, self.piers, self.ferries = [], [], []
        self.coasts, self.waters, self.pois = [], [], []
        self.ferry_members = ferry_members

    def overlaps(self, points):
        x, z = zip(*points)
        min_x, min_z, max_x, max_z = self.extent
        return max(x) >= min_x and min(x) <= max_x and max(z) >= min_z and min(z) <= max_z

    def add_poi(self, osm_id, tags, location):
        kind = poi_kind(tags)
        label = name(tags)
        if kind and label and self.boundary.covers(location):
            self.pois.append({"id": osm_id, "kind": kind, "name": label, "pt": point(location.coords[0])})

    def node(self, node):
        location = node.location
        lon, lat = location.lon, location.lat
        min_lat, min_lon, max_lat, max_lon = LAT_LON_BOUNDS
        if not (min_lon - 0.0005 <= lon <= max_lon + 0.0005 and min_lat - 0.0005 <= lat <= max_lat + 0.0005):
            return
        raw = node.tags
        if not (raw.get("name") or raw.get("name:en") or raw.get("name:sr-Latn")):
            return
        tags = dict(raw)
        if poi_kind(tags):
            self.add_poi(f"n{node.id}", tags, Point(project(lat, lon)))

    def way(self, way):
        tags = dict(way.tags)
        highway = tags.get("highway", "")
        motor = highway.removesuffix("_link") in MOTOR
        walking = highway in WALKING
        coast = tags.get("natural") == "coastline"
        wall = (tags.get("barrier") == "city_wall" or tags.get("historic") in ("citywalls", "city_wall", "fortification")
                or tags.get("man_made") == "city_wall")
        pier = tags.get("man_made") in ("pier", "breakwater", "groyne")
        ferry = tags.get("route") == "ferry" or way.id in self.ferry_members
        if ferry and way.id in self.ferry_members:
            tags = {**self.ferry_members[way.id], **tags}
        named = poi_kind(tags) and name(tags)
        if not (motor or walking or coast or wall or pier or ferry or named):
            return
        self.process_line(way.id, coords(way.nodes), tags, highway, motor, walking, coast, wall, pier, ferry, named)

    def process_line(self, osm_id, points, tags, highway, motor, walking, coast, wall, pier, ferry, named):
        if len(points) < 2 or not self.overlaps(points):
            return
        original = LineString(points)
        cropped = original.intersection(self.boundary)
        for line in pieces(cropped, "LineString"):
            pts = feature_path(line)
            if len(pts) < 2:
                continue
            if coast:
                # Keep the coastline oriented. OSM specifies land on the left.
                if original.project(Point(line.coords[0])) > original.project(Point(line.coords[-1])):
                    line = LineString(list(line.coords)[::-1])
                self.coasts.append(line)
            if motor or walking:
                record = {"id": osm_id, "kind": highway, "pts": pts,
                          "bridge": enabled(tags.get("bridge")), "tunnel": enabled(tags.get("tunnel")),
                          "layer": int(tags.get("layer", 0)) if re.fullmatch(r"-?\d+", tags.get("layer", "0")) else 0}
                project_tags(record, tags)
                width = numeric_tag(tags.get("width"))
                if width:
                    record["width"] = width
                lanes = tags.get("lanes", "")
                if re.fullmatch(r"[1-9][0-9]*", lanes):
                    record["lanes"] = int(lanes)
                (self.roads if motor else self.paths).append(record)
            for use, out, kind in (
                (wall, self.walls, "fortification"),
                (pier, self.piers, tags.get("man_made")),
                (ferry, self.ferries, "ferry"),
            ):
                if use:
                    record = {"id": osm_id, "kind": kind, "pts": pts}
                    project_tags(record, tags)
                    out.append(record)
        if named and not cropped.is_empty:
            self.add_poi(f"w{osm_id}", tags, cropped.representative_point())

    def area(self, area):
        raw = area.tags
        building = enabled(raw.get("building"))
        water = raw.get("natural") == "water" or raw.get("waterway") == "riverbank"
        if not (building or water):
            return
        for outer in area.outer_rings():
            nodes = coords(outer)
            if len(nodes) < 4 or not self.overlaps(nodes):
                continue
            tags = dict(raw)
            holes = [coords(ring) for ring in area.inner_rings(outer)]
            original = Polygon(nodes, [ring for ring in holes if len(ring) >= 4])
            if not original.is_valid:
                original = original.buffer(0)
            cropped = original.intersection(self.boundary)
            for polygon in pieces(cropped, "Polygon"):
                if polygon.area < 1.0:
                    continue
                if water:
                    self.waters.append(polygon)
                if building:
                    polygon = orient(polygon)
                    record = {"id": area.orig_id(), "osm_type": "way" if area.from_way() else "relation",
                              "kind": tags["building"], "pts": feature_path(polygon.exterior)}
                    height = numeric_tag(tags.get("height"))
                    levels = numeric_tag(tags.get("building:levels"))
                    if height:
                        record["height"] = height
                    if levels:
                        record["levels"] = levels
                    project_tags(record, tags)
                    for key in BUILDING_TAGS:
                        if key in tags:
                            record[key] = tags[key]
                    if polygon.interiors:
                        record["holes"] = [feature_path(ring) for ring in polygon.interiors]
                    self.buildings.append(record)
            if not area.from_way() and poi_kind(tags) and name(tags) and not cropped.is_empty:
                self.add_poi(f"r{area.orig_id()}", tags, cropped.representative_point())


def enabled(value):
    return value is not None and value != "no"


def raster_water(region, xx, zz):
    coast = region.coasts
    if not coast:
        raise ValueError("OSM extract does not cover the bay coastline")
    segments = [LineString([a, b]) for line in coast for a, b in zip(line.coords, list(line.coords)[1:]) if a != b]
    nearest = STRtree(segments)
    faces = list(polygonize(unary_union([region.boundary.boundary, *coast])))
    if len(faces) < 3:
        raise ValueError("Incomplete coastline could not separate the bay from land")
    water = []
    for face in faces:
        p = face.representative_point()
        a, b = segments[nearest.nearest(p)].coords
        # The local projection uses west-positive X, reversing the planar
        # winding from conventional east-positive map coordinates.
        side = (b[0] - a[0]) * (p.y - a[1]) - (b[1] - a[1]) * (p.x - a[0])
        if side > 0.0:
            water.append(face)
    return contains_xy(unary_union([*water, *region.waters]), xx, zz).astype(np.uint8)


def elevation(dem_path, extent, region, output):
    min_x, min_z, max_x, max_z = extent
    xs = np.arange(min_x, max_x + 1, STEP, dtype=np.float64)
    zs = np.arange(min_z, max_z + 1, STEP, dtype=np.float64)
    xx, zz = np.meshgrid(xs, zs)
    lon = ORIGIN[1] - xx / METRES_PER_DEG_LON
    lat = ORIGIN[0] + zz / METRES_PER_DEG_LAT
    with rasterio.open(dem_path) as ds:
        if ds.crs.to_epsg() != 4326:
            raise ValueError(f"Expected a WGS84 geographic DEM, got {ds.crs}")
        col, row = ~ds.transform * (lon, lat)
        row -= 0.5
        col -= 0.5
        i, j = np.floor(row).astype(int), np.floor(col).astype(int)
        if i.min() < 0 or j.min() < 0 or i.max() + 1 >= ds.height or j.max() + 1 >= ds.width:
            raise ValueError("DEM tile does not cover the requested game grid")
        heights = ds.read(1)
        u, v = row - i, col - j
        grid = ((1-u) * ((1-v) * heights[i, j] + v * heights[i, j+1])
                + u * ((1-v) * heights[i+1, j] + v * heights[i+1, j+1]))
    water = raster_water(region, xx, zz)
    if not np.all(np.isfinite(grid)) or np.any(grid < -500):
        raise ValueError("DEM has uncovered values in the game grid")
    (output / "elevation.i16").write_bytes(np.rint(grid).astype("<i2").tobytes(order="C"))
    (output / "water.u8").write_bytes(water.tobytes(order="C"))
    return {"file": "elevation.i16", "water_mask": "water.u8", "min_x": min_x, "min_z": min_z,
            "step": STEP, "width": len(xs), "height": len(zs)}


def stream_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def key(feature):
    return str(feature["id"]), feature.get("kind", ""), feature.get("pts") or feature.get("pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--osm", required=True, type=Path)
    parser.add_argument("--dem", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    extent = bounds()
    boundary = box(*extent)
    ferries = FerryRelations()
    ferries.apply_file(str(args.osm))
    print(f"Read {len(ferries.members)} ferry relation member ways", flush=True)
    region = Region(boundary, ferries.members)
    region.apply_file(str(args.osm), locations=True, idx="flex_mem")
    print(f"Read {len(region.roads)} roads and {len(region.buildings)} building outlines", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    dem = elevation(args.dem, extent, region, args.out)
    osm_reader = osmium.io.Reader(str(args.osm))
    try:
        source_time = osm_reader.header().get("osmosis_replication_timestamp")
    finally:
        osm_reader.close()
    data = {
        "schema": "foreplay.kotor.region/1",
        "origin": ORIGIN, "bounds": extent, "dem": dem,
        "sources": {"openstreetmap": {"license": "ODbL 1.0", "url": OSM_URL, "replication_timestamp": source_time,
                                     "sha256": stream_hash(args.osm)},
                    "copernicus_dem": {"tile": DEM_TILE, "url": DEM_URL, "sha256": stream_hash(args.dem)}},
        "shoreline": [feature_path(line) for line in region.coasts],
    }
    for name_key in ("roads", "paths", "buildings", "pois", "walls", "piers", "ferries"):
        data[name_key] = sorted(getattr(region, name_key), key=key)
    data["shoreline"].sort()
    (args.out / "region.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    print(f"{dem['width']}×{dem['height']} GLO-30 grid. " +
          ", ".join(f"{name_key}={len(data[name_key])}" for name_key in
                    ("roads", "paths", "buildings", "shoreline", "walls", "piers", "ferries", "pois")))


if __name__ == "__main__":
    main()
