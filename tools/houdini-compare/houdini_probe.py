"""Black-box measurements of stock Houdini SOPs, run with hython.

Builds small scenes from primitives, cooks them, and writes only numbers (counts, sizes,
timings, errors) to a JSON file. Saves no scene and exports no geometry.

    hython houdini_probe.py OUT.json
"""
import json
import math
import statistics
import sys
import time
import traceback

import hou

OUT = sys.argv[1] if len(sys.argv) > 1 else "houdini_probe.json"
RESULTS = {}
GEO = hou.node("/obj").createNode("geo", "probe")


def node(kind, inputs=(), **parms):
    n = GEO.createNode(kind)
    for i, src in enumerate(inputs):
        n.setInput(i, src)
    missing = []
    for name, value in parms.items():
        target = n.parmTuple(name) if isinstance(value, (tuple, list)) else n.parm(name)
        if target is None:
            missing.append(name)
            continue
        target.set(value)
    if missing:
        RESULTS.setdefault("_missing_parms", {})[n.type().name()] = {
            "asked": missing,
            "available": sorted(p.name() for p in n.parms())[:200],
        }
    return n


def timed(n, repeats=5):
    """Median recook time of this node alone, with its inputs already cooked."""
    n.geometry()
    out = []
    for _ in range(repeats):
        start = time.perf_counter()
        n.cook(force=True)
        out.append((time.perf_counter() - start) * 1000.0)
    return round(statistics.median(out), 3)


def stats(n):
    g = n.geometry()
    sides, edges = {}, {}
    directed = {}
    area = volume = 0.0
    lengths = []
    for prim in g.prims():
        if prim.type() != hou.primType.Polygon:
            continue
        pts = [v.point() for v in prim.vertices()]
        ids = [p.number() for p in pts]
        pos = [p.position() for p in pts]
        if not prim.isClosed():
            lengths += [(b - a).length() for a, b in zip(pos, pos[1:])]
            continue
        sides[len(ids)] = sides.get(len(ids), 0) + 1
        for i in range(1, len(pos) - 1):
            c = (pos[i] - pos[0]).cross(pos[i + 1] - pos[0])
            area += c.length() / 2.0
            volume += pos[0].dot(pos[i].cross(pos[i + 1])) / 6.0
        for i, a in enumerate(ids):
            b = ids[(i + 1) % len(ids)]
            directed[(a, b)] = directed.get((a, b), 0) + 1
            key = (min(a, b), max(a, b))
            if key not in edges:
                lengths.append((pos[(i + 1) % len(pos)] - pos[i]).length())
            edges[key] = edges.get(key, 0) + 1
    box = g.boundingBox()
    out = {
        "points": len(g.points()),
        "prims": len(g.prims()),
        "sides": {str(k): v for k, v in sorted(sides.items())},
        "area": area,
        "volume": abs(volume),
        "open_edges": sum(1 for v in edges.values() if v == 1),
        "nonmanifold_edges": sum(1 for v in edges.values() if v > 2),
        "bbox_min": list(box.minvec()),
        "bbox_max": list(box.maxvec()),
        "groups": {x.name(): len(x.prims()) for x in g.primGroups()},
        "errors": list(n.errors()),
        "warnings": list(n.warnings()),
    }
    if lengths:
        s = sorted(lengths)
        out["edge_length"] = {
            "min": s[0], "p05": s[int(0.05 * (len(s) - 1))], "median": s[len(s) // 2],
            "p95": s[int(0.95 * (len(s) - 1))], "max": s[-1], "mean": statistics.fmean(s),
        }
    return out


def radius_error(n, radius):
    d = [p.position().length() - radius for p in n.geometry().points()]
    return {"mean": statistics.fmean(d), "max_abs": max(abs(x) for x in d)}


def fixture(name):
    def wrap(fn):
        start = time.perf_counter()
        try:
            RESULTS[name] = fn()
        except Exception:
            RESULTS[name] = {"failed": traceback.format_exc()[-1500:]}
        print("%-24s %.1fs" % (name, time.perf_counter() - start), flush=True)
        return fn
    return wrap


def report(n, **extra):
    return dict(stats(n), cook_ms=timed(n), node=n.type().name(), **extra)


def box():
    return node("box", type="polymesh", size=(1, 1, 1))


def ball(freq=20, radius=1.0):
    return node("sphere", type="poly", rad=(radius, radius, radius), freq=freq)


@fixture("bevel_cube")
def _():
    return {"divs%d_offset%s" % (d, o): report(node("polybevel::3.0", [box()], offset=o, divisions=d))
            for d in (1, 4) for o in (0.1, 0.2)}


@fixture("bevel_overlap")
def _():
    return report(node("polybevel::3.0", [box()], offset=0.7, divisions=1))


@fixture("extrude_cube")
def _():
    return {"dist0.2_inset0.1": report(node("polyextrude::2.0", [box()], splittype=0, dist=0.2, inset=0.1)),
            "divs3": report(node("polyextrude::2.0", [box()], splittype=0, dist=0.3, divs=3))}


@fixture("subdivide_cube")
def _():
    return {str(i): report(node("subdivide", [box()], iterations=i)) for i in (1, 2, 4)}


@fixture("bevel_extrude_subdivide")
def _():
    b = node("polybevel::3.0", [box()], offset=0.1, divisions=2)
    return report(node("subdivide", [node("polyextrude::2.0", [b], dist=0.05)], iterations=2))


@fixture("remesh_sphere")
def _():
    out = {}
    for target in (0.1, 0.05):
        n = node("remesh::2.0", [ball(20)], sizing=0, targetsize=target)
        out[str(target)] = report(n, radius_error=radius_error(n, 1.0))
    return out


@fixture("remesh_82k")
def _():
    return report(node("remesh::2.0", [ball(64)], sizing=0, targetsize=0.0215))


@fixture("quadremesh_sphere")
def _():
    n = node("quadremesh", [ball(20)])
    return report(n, radius_error=radius_error(n, 1.0))


def level_set(voxel):
    return node("vdbfrompolygons", [ball(40)], voxelsize=voxel)


@fixture("sdf_ops")
def _():
    out = {}
    for voxel in (0.05, 0.02):
        src = level_set(voxel)
        out["from_polygons_%s" % voxel] = {"cook_ms": timed(src)}
        for label, op in (("dilate", "vdbreshapesdf"), ("smooth", "vdbsmoothsdf")):
            n = node(op, [src])
            mesh = node("convertvdb", [n], conversion="poly")
            out["%s_%s" % (label, voxel)] = {
                "cook_ms": timed(n),
                "parms": {p.name(): str(p.eval()) for p in n.parms()},
                "radius_error": radius_error(mesh, 1.0),
            }
    return out


@fixture("convert_vdb_adaptive")
def _():
    out = {}
    for adaptivity in (0.0, 0.1, 0.5):
        n = node("convertvdb", [level_set(0.03)], conversion="poly", adaptivity=adaptivity)
        out[str(adaptivity)] = report(n, radius_error=radius_error(n, 1.0))
    return out


def helix():
    code = ("for(int i=0;i<200;i++){float t=i/199.0;float a=t*6*PI;"
            "addpoint(0,set(cos(a),t*3,sin(a)));}int p=addprim(0,'polyline');"
            "for(int i=0;i<200;i++)addvertex(0,p,i);")
    return node("attribwrangle", [], **{"class": "detail", "snippet": code})


@fixture("resample_helix")
def _():
    return report(node("resample", [helix()], length=0.1))


@fixture("sweep_helix")
def _():
    return report(node("sweep::2.0", [helix()], surfaceshape="tube", radius=0.1, cols=12, endcaptype="single"))


@fixture("fracture_box")
def _():
    pts = node("scatter::2.0", [node("isooffset", [box()])], npts=30, seed=1)
    n = node("voronoifracture::2.0", [box(), pts])
    return report(n)


@fixture("connectivity")
def _():
    merged = node("merge", [box(), node("xform", [box()], t=(3, 0, 0))])
    n = node("connectivity", [merged])
    values = {p.attribValue("class") for p in n.geometry().points()}
    return {"classes": sorted(values), "cook_ms": timed(n)}


@fixture("shortest_path_grid")
def _():
    grid = node("grid", rows=50, cols=50, size=(1, 1))
    n = node("findshortestpath", [grid], startpts="0", endpts="2499")
    s = report(n)
    s["path_length"] = sum((b.point().position() - a.point().position()).length()
                           for prim in n.geometry().prims()
                           for a, b in zip(prim.vertices(), prim.vertices()[1:]))
    return s


RESULTS["_meta"] = {
    "houdini": hou.applicationVersionString(),
    "license": str(hou.licenseCategory()),
    "max_threads": hou.maxThreads(),
    "timing": "median of 5 forced recooks of the node alone, inputs cached",
}
with open(OUT, "w") as f:
    json.dump(RESULTS, f, indent=1, sort_keys=True)
print("wrote", OUT, flush=True)
