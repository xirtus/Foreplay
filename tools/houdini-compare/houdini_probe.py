"""Black-box measurements of stock Houdini SOPs, run with hython.

Builds small scenes from primitives, cooks them, and writes only numbers (counts, sizes,
timings) and short error texts to a JSON file. Saves no scene and exports no geometry.

    hython houdini_probe.py results.json

The file is rewritten after every fixture, so an interrupted run keeps what it has. A node type,
parameter or menu value this version does not know is listed under "_skipped"; the run goes on.
The other half is crates/foreplay-polyamour/examples/reference_compare.rs, which writes the same
layout for our operators and compares the two.
"""
import json
import math
import os
import re
import statistics
import sys
import time

import hou

OUT = sys.argv[1] if len(sys.argv) > 1 else "houdini_probe.json"
RESULTS = {"_skipped": {}}
GEO = None
# Repeated cooks of one node stop after this many seconds.
TIMING_BUDGET_S = 20.0


# ---------------------------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------------------------

def clean_text(value):
    """One short line without file paths."""
    text = " ".join(str(value).split())
    return re.sub(r"(?:[A-Za-z]:)?(?:[/\\][^\s/\\:'\"]+){2,}", "<path>", text)[:300]


def plain(value):
    """JSON has no NaN or infinity, and hou types are not JSON at all."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [plain(v) for v in value]
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return clean_text(value)


def save():
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(plain(RESULTS), f, indent=1, sort_keys=True)
    os.replace(tmp, OUT)


def reason(err):
    text = err.instanceMessage() if hasattr(err, "instanceMessage") else str(err)
    return clean_text("%s: %s" % (type(err).__name__, text))


# ---------------------------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------------------------

def skipped(type_name, what, value):
    entry = RESULTS["_skipped"].setdefault(type_name, {})
    items = entry.setdefault(what, [])
    if value not in items:
        items.append(value)


def set_parm(n, names, values):
    """Sets the first parameter of `names` that takes one of `values`. Never raises."""
    names = names if isinstance(names, (list, tuple)) else [names]
    kind = n.type().name()
    refused = []
    for name in names:
        for value in values:
            vector = isinstance(value, (tuple, list))
            target = n.parmTuple(name) if vector else n.parm(name)
            if target is None:
                continue
            try:
                target.set(value)
                return True
            except Exception as err:
                refused.append("%s=%r: %s" % (name, value, reason(err)))
    for text in refused:
        skipped(kind, "refused_values", text)
    if not refused:
        skipped(kind, "unknown_parms", "/".join(names))
        RESULTS["_skipped"][kind]["available_parms"] = sorted(p.name() for p in n.parms())[:400]
    return False


class Any(object):
    """Alternatives for one parameter: other names it may have, and other spellings of the value."""

    def __init__(self, *values, **options):
        self.values = values
        self.names = options.get("names", ())


def node(kind, inputs=(), **parms):
    """Creates a node. `kind` may be a list of type names; the first one that exists is used."""
    kinds = kind if isinstance(kind, (list, tuple)) else [kind, kind.split("::")[0]]
    n = None
    for k in kinds:
        try:
            n = GEO.createNode(k)
            break
        except hou.Error:
            if k != kinds[-1]:
                skipped(k, "unknown_type", True)
    if n is None:
        raise ValueError("no node type named " + " or ".join(kinds))
    for i, src in enumerate(inputs):
        n.setInput(i, src)
    for name, value in parms.items():
        if isinstance(value, Any):
            set_parm(n, (name,) + tuple(value.names), value.values)
        else:
            set_parm(n, name, (value,))
    return n


def geometry(n):
    g = n.geometry()
    if g is None or n.errors():
        raise ValueError("%s did not cook: %s" % (n.type().name(), "; ".join(n.errors())))
    return g


def timed(n, repeats=5):
    """Median recook time of this node alone, with its inputs already cooked."""
    geometry(n)
    out = []
    begin = time.perf_counter()
    for _ in range(repeats):
        start = time.perf_counter()
        n.cook(force=True)
        out.append((time.perf_counter() - start) * 1000.0)
        if time.perf_counter() - begin > TIMING_BUDGET_S:
            break
    return round(statistics.median(out), 3)


# ---------------------------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------------------------

def edge_stats(lengths):
    s = sorted(lengths)
    return {
        "min": s[0], "p05": s[int(0.05 * (len(s) - 1))], "median": s[len(s) // 2],
        "p95": s[int(0.95 * (len(s) - 1))], "max": s[-1], "mean": statistics.fmean(s),
    }


def stats(n):
    g = geometry(n)
    where = [p.position() for p in g.points()]
    sides, edges, directed = {}, {}, {}
    area = volume = 0.0
    lengths, line, other = [], 0.0, 0
    # Union-find over points, for the number of connected parts.
    parent = list(range(len(where)))
    used = set()

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for prim in g.prims():
        if prim.type() != hou.primType.Polygon:
            other += 1
            continue
        ids = [v.point().number() for v in prim.vertices()]
        pos = [where[i] for i in ids]
        used.update(ids)
        for a in ids[1:]:
            parent[root(a)] = root(ids[0])
        if not prim.isClosed():
            step = [(b - a).length() for a, b in zip(pos, pos[1:])]
            lengths += step
            line += sum(step)
            continue
        sides[len(ids)] = sides.get(len(ids), 0) + 1
        # Summed before taking the length: the fan of a concave face has negative triangles.
        normal = hou.Vector3(0, 0, 0)
        for i in range(1, len(pos) - 1):
            normal += (pos[i] - pos[0]).cross(pos[i + 1] - pos[0])
            volume += pos[0].dot(pos[i].cross(pos[i + 1])) / 6.0
        area += normal.length() / 2.0
        for i, a in enumerate(ids):
            b = ids[(i + 1) % len(ids)]
            directed[(a, b)] = directed.get((a, b), 0) + 1
            key = (min(a, b), max(a, b))
            if key not in edges:
                lengths.append((where[b] - where[a]).length())
            edges[key] = edges.get(key, 0) + 1
    out = {
        "points": len(where),
        "prims": len(g.prims()),
        "other_prims": other,
        "parts": len(set(root(a) for a in used)),
        "sides": {str(k): v for k, v in sorted(sides.items())},
        "area": area,
        "open_edges": sum(1 for v in edges.values() if v == 1),
        "nonmanifold_edges": sum(1 for v in edges.values() if v > 2),
        # Neighbours that run along their shared edge in the same direction.
        "misturned_edges": sum(1 for v in directed.values() if v > 1),
        "groups": {x.name(): len(x.prims()) for x in g.primGroups()},
        "errors": [clean_text(x) for x in n.errors()],
        "warnings": [clean_text(x) for x in n.warnings()],
    }
    if line > 0.0:
        out["line_length"] = line
    if edges and out["open_edges"] == 0:
        out["volume"] = abs(volume)
        # Faces of this program are clockwise seen from outside, which gives a negative sum.
        out["faces_outward"] = volume < 0.0
    if where:
        low = [min(p[k] for p in where) for k in range(3)]
        high = [max(p[k] for p in where) for k in range(3)]
        out["bbox_min"], out["bbox_max"] = low, high
        # Sorted, so that another choice of axes does not count as another shape.
        out["extent"] = sorted(b - a for a, b in zip(low, high))
    if lengths:
        out["edge_length"] = edge_stats(lengths)
    return out


def radius_error(n, radius):
    d = [p.position().length() - radius for p in geometry(n).points()]
    if not d:
        raise ValueError("no points to measure")
    return {"mean": statistics.fmean(d), "max_abs": max(abs(x) for x in d)}


def uv_stats(n):
    """Charts, flips, stretch and fill of the `uv` attribute."""
    g = geometry(n)
    on_vertex = g.findVertexAttrib("uv") is not None
    if not on_vertex and g.findPointAttrib("uv") is None:
        raise ValueError("no uv attribute")
    tris = []
    faces = []
    for prim in g.prims():
        if prim.type() != hou.primType.Polygon or not prim.isClosed():
            continue
        face = []
        for v in prim.vertices():
            p = v.point()
            uv = (v if on_vertex else p).attribValue("uv")
            face.append((p.number(), tuple(p.position()), (float(uv[0]), float(uv[1]))))
        faces.append(face)
        for i in range(1, len(face) - 1):
            tris.append((face[0], face[i], face[i + 1]))
    # Faces belong to one chart when they share an edge with equal uv at both ends.
    parent = list(range(len(faces)))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    seen = {}
    for f, face in enumerate(faces):
        for i, a in enumerate(face):
            b = face[(i + 1) % len(face)]
            key = tuple(sorted((c[0], round(c[2][0], 5), round(c[2][1], 5)) for c in (a, b)))
            if key in seen:
                parent[root(f)] = root(seen[key])
            else:
                seen[key] = f
    rows, world, signed, unsigned = [], 0.0, 0.0, 0.0
    lo, hi = [math.inf, math.inf], [-math.inf, -math.inf]
    for t in tris:
        p, u = [c[1] for c in t], [c[2] for c in t]
        for c in u:
            for k in (0, 1):
                lo[k], hi[k] = min(lo[k], c[k]), max(hi[k], c[k])
        e = [[p[i][k] - p[0][k] for k in range(3)] for i in (1, 2)]
        aa, bb = sum(x * x for x in e[0]), sum(x * x for x in e[1])
        ab = sum(x * y for x, y in zip(e[0], e[1]))
        area = 0.5 * math.sqrt(max(aa * bb - ab * ab, 0.0))
        if not area > 1e-6 * max(aa, bb):
            continue
        x = [u[1][k] - u[0][k] for k in (0, 1)]
        y = [u[2][k] - u[0][k] for k in (0, 1)]
        s = 0.5 * (x[0] * y[1] - x[1] * y[0])
        energy = sum(x[k] ** 2 * bb - 2 * x[k] * y[k] * ab + y[k] ** 2 * aa for k in (0, 1))
        rows.append((area, s, energy / (4.0 * area * area)))
        world += area
        signed += s
        unsigned += abs(s)
    if not rows or unsigned <= 0.0:
        raise ValueError("uv has no area")
    mean = unsigned / world
    turn = 1.0 if signed >= 0.0 else -1.0
    ratios, angle, angle_max = [], 0.0, 0.0
    for area, s, energy in rows:
        r = abs(s) / area
        ratios.append(r / mean)
        h = 0.5 * energy / max(r, 1e-300)
        a = min(h + math.sqrt(max(h * h - 1.0, 0.0)), 1e6)
        angle += area * a
        angle_max = max(angle_max, a)
    return {
        "charts": len(set(root(f) for f in range(len(faces)))),
        "flipped": sum(1 for _, s, _ in rows if not s * turn > 0.0),
        "area_stretch_min": min(ratios), "area_stretch_max": max(ratios),
        "angle_stretch_mean": angle / world, "angle_stretch_max": angle_max,
        # Part of the unit square covered, when no two charts overlap.
        "fill": unsigned, "uv_min": lo, "uv_max": hi,
    }


def neighbour_stats(points, area):
    """Distance to the nearest neighbour, in units of the mean gap sqrt(area / count)."""
    unit = math.sqrt(area / len(points))
    cells = {}
    for i, p in enumerate(points):
        cells.setdefault(tuple(int(math.floor(x / unit)) for x in p), []).append(i)
    out = []
    for i, p in enumerate(points):
        home = [int(math.floor(x / unit)) for x in p]
        best, ring = math.inf, 1
        while best > ring * unit and ring < 9:
            best = math.inf
            span = range(-ring, ring + 1)
            for a in span:
                for b in span:
                    for c in span:
                        for j in cells.get((home[0] + a, home[1] + b, home[2] + c), ()):
                            if j != i:
                                best = min(best, math.dist(p, points[j]))
            ring += 1
        out.append(best / unit)
    mean = statistics.fmean(out)
    return {"mean": mean, "min": min(out), "p05": sorted(out)[int(0.05 * (len(out) - 1))],
            "variation": statistics.pstdev(out) / mean}


# ---------------------------------------------------------------------------------------------
# Running fixtures
# ---------------------------------------------------------------------------------------------

def attempt(fn, *args, **kw):
    """The result of `fn`, or why there is none."""
    try:
        return fn(*args, **kw)
    except Exception as err:
        return {"failed": reason(err)}


def fixture(name):
    def wrap(fn):
        global GEO
        start = time.perf_counter()
        try:
            # A network of its own, removed afterwards: the big meshes do not pile up.
            GEO = hou.node("/obj").createNode("geo", "probe_" + name)
            # Not drawn: inside the full program a redraw of a hidden window can stall a cook.
            GEO.setDisplayFlag(False)
            for child in GEO.children():
                child.destroy()
        except Exception as err:
            RESULTS[name] = {"failed": reason(err)}
        else:
            RESULTS[name] = attempt(fn)
            try:
                GEO.destroy()
            except Exception:
                pass
        RESULTS["_meta"]["seconds"][name] = round(time.perf_counter() - start, 1)
        attempt(save)
        print("%-26s %.1fs" % (name, time.perf_counter() - start), flush=True)
        return fn
    return wrap


def cases(items):
    """Runs each {key: function}; one that fails does not stop the others."""
    return {str(k): attempt(fn) for k, fn in items.items()}


def report(n, **extra):
    """`extra` values are functions of the node, guarded one by one."""
    out = stats(n)
    out["cook_ms"] = attempt(timed, n)
    out["node"] = n.type().name()
    for key, fn in extra.items():
        out[key] = attempt(fn, n)
    return out


def sphere_error(n):
    return radius_error(n, 1.0)


def box(size=(1, 1, 1), **parms):
    # "polymesh" would cut every side into a grid; "poly" is the plain six-sided box.
    return node("box", type="poly", size=size, **parms)


def ball(freq=20, radius=1.0):
    return node("sphere", type="poly", rad=(radius, radius, radius), freq=freq)


def torus():
    # As many rows as columns, so it does not matter which one runs around the hole.
    return node("torus", type="poly", rad=(1.0, 0.4), rows=48, cols=48)


def grid(size, points):
    return node("grid", type="poly", rows=points, cols=points, size=(size, size))


def bevel(src, offset, divisions):
    return node("polybevel::3.0", [src], offset=offset, divisions=divisions,
                filletshape=Any("round"))


def extrude(src, each_face, **parms):
    split = Any("elements", 0) if each_face else Any("components", 1)
    return node("polyextrude::2.0", [src], splittype=split, **parms)


def remesh(src, target):
    return node("remesh::2.0", [src], sizing=Any("uniform", 0), targetsize=target)


try:
    RESULTS["_meta"] = {
        "houdini": hou.applicationVersionString(),
        "license": clean_text(hou.licenseCategory()),
        "max_threads": hou.maxThreads(),
    }
except Exception as error:
    RESULTS["_meta"] = {"failed": reason(error)}
RESULTS["_meta"]["timing"] = "median of up to 5 forced recooks of the node alone, inputs cached"
RESULTS["_meta"]["seconds"] = {}
if hou.isUIAvailable():
    # In manual mode a forced cook does nothing and every mesh comes back empty.
    hou.setUpdateMode(hou.updateMode.AutoUpdate)
attempt(save)


@fixture("cooks")
def _():
    # Stops at once if nothing cooks, instead of writing a file full of zeros.
    points = len(geometry(box()).points())
    return {"box_points": points}


if RESULTS["cooks"].get("box_points") != 8:
    attempt(save)
    raise SystemExit("nodes do not cook here: %s" % RESULTS["cooks"])


@fixture("primitives")
def _():
    return cases({
        "cube": lambda: report(box()),
        "sphere_freq20": lambda: report(ball(20), radius_error=sphere_error),
        "torus": lambda: report(torus()),
        "grid": lambda: report(grid(10, 11)),
    })


@fixture("bevel_cube")
def _():
    return cases({"divs%d_offset%s" % (d, o): lambda d=d, o=o: report(bevel(box(), o, d))
                  for d in (1, 4) for o in (0.1, 0.2)})


@fixture("bevel_overlap")
def _():
    return report(bevel(box(), 0.7, 1))


@fixture("extrude_cube")
def _():
    return cases({
        "dist0.2_inset0.1": lambda: report(extrude(box(), True, dist=0.2, inset=0.1)),
        "divs3": lambda: report(extrude(box(), True, dist=0.3, divs=3)),
    })


@fixture("subdivide_cube")
def _():
    return cases({i: lambda i=i: report(node("subdivide", [box()], iterations=i))
                  for i in (1, 2, 4)})


@fixture("bevel_extrude_subdivide")
def _():
    out = extrude(bevel(box(), 0.1, 2), False, dist=0.05)
    return report(node("subdivide", [out], iterations=2))


@fixture("remesh_sphere")
def _():
    return cases({t: lambda t=t: report(remesh(ball(20), t), radius_error=sphere_error)
                  for t in (0.1, 0.05)})


@fixture("remesh_82k")
def _():
    return report(remesh(ball(64), 0.0215), radius_error=sphere_error)


@fixture("quadremesh_sphere")
def _():
    return report(node("quadremesh", [ball(20)]), radius_error=sphere_error)


def level_set(voxel):
    return node("vdbfrompolygons", [ball(40)], voxelsize=voxel)


def level_set_case(op, voxel):
    n = node(op, [level_set(voxel)]) if op else level_set(voxel)
    mesh = node("convertvdb", [n], conversion=Any("poly"))
    out = report(mesh, radius_error=sphere_error)
    out["cook_ms"] = attempt(timed, n)
    out["node"] = n.type().name()
    return out


@fixture("sdf_ops")
def _():
    return cases({"%s_%s" % (label, v): lambda op=op, v=v: level_set_case(op, v)
                  for v in (0.05, 0.02)
                  for label, op in (("from_polygons", None), ("dilate", "vdbreshapesdf"),
                                    ("smooth", "vdbsmoothsdf"))})


@fixture("convert_vdb_adaptive")
def _():
    return cases({a: lambda a=a: report(
        node("convertvdb", [level_set(0.03)], conversion=Any("poly"), adaptivity=a),
        radius_error=sphere_error) for a in (0.0, 0.1, 0.5)})


def wrangle(inputs, over, code):
    return node("attribwrangle", inputs, **{"class": Any(over), "snippet": code})


def helix():
    # Three turns of radius 1, three units high.
    return wrangle([], "detail", (
        "int ids[]; for (int i = 0; i < 200; i++) { float t = i / 199.0;"
        " float a = t * 6 * 3.14159265358979;"
        " append(ids, addpoint(0, set(cos(a), t * 3, sin(a)))); }"
        " int p = addprim(0, 'polyline'); foreach (int q; ids) addvertex(0, p, q);"))


@fixture("resample_helix")
def _():
    return report(node("resample", [helix()], length=0.1))


@fixture("sweep_helix")
def _():
    return report(node("sweep::2.0", [helix()], surfaceshape=Any("tube"), radius=0.1, cols=12,
                       endcaptype=Any("single")))


@fixture("fracture_box")
def _():
    pts = node("scatter::2.0", [node("isooffset", [box()])], npts=30, seed=1)
    return report(node("voronoifracture::2.0", [box(), pts]))


@fixture("connectivity")
def _():
    merged = node("merge", [box(), node("xform", [box()], t=(3, 0, 0))])
    n = node("connectivity", [merged])
    g = geometry(n)
    # The class is a point or a primitive attribute, by setting and version.
    items = g.points() if g.findPointAttrib("class") else g.prims()
    values = {p.attribValue("class") for p in items}
    return {"classes": len(values), "cook_ms": attempt(timed, n), "node": n.type().name()}


@fixture("shortest_path_grid")
def _():
    n = node("findshortestpath", [grid(1, 50)], startpts="0", endpts="2499")
    return report(n)


# ---- operators of the second round --------------------------------------------------------------

def scatter_case(relax):
    src = ball(20)
    n = node("scatter::2.0", [src], npts=2000, seed=1, relaxpoints=int(relax))
    pts = [tuple(p.position()) for p in geometry(n).points()]
    if len(pts) < 2:
        raise ValueError("no points")
    octants = [0] * 8
    for p in pts:
        octants[sum(1 << k for k in range(3) if p[k] >= 0.0)] += 1
    return {
        "points": len(pts),
        "radius_error": radius_error(n, 1.0),
        "gap": neighbour_stats(pts, stats(src)["area"]),
        "octant_share": {"min": min(octants) / len(pts), "max": max(octants) / len(pts)},
        "cook_ms": attempt(timed, n),
        "node": n.type().name(),
    }


@fixture("scatter_sphere")
def _():
    return cases({"random": lambda: scatter_case(False), "relaxed": lambda: scatter_case(True)})


def auto_uv(src):
    seams = node("uvautoseam", [src])
    groups = [x.name() for x in geometry(seams).edgeGroups()]
    flat = node(["uvflatten::3.0", "uvflatten::2.0", "uvflatten"], [seams])
    if groups:
        set_parm(flat, ["seams", "seamgroup", "seamsgroup"], [groups[0]])
    else:
        skipped("uvautoseam", "no_edge_group", True)
    pack = node(["uvlayout::3.0", "uvlayout::2.0", "uvlayout"], [flat])
    out = stats(pack)
    out["uv"] = attempt(uv_stats, pack)
    out["uv_flat"] = attempt(uv_stats, flat)
    parts = {"seams": seams, "flatten": flat, "layout": pack}
    times = {k: attempt(timed, x) for k, x in parts.items()}
    out["cook_ms_parts"] = times
    if all(isinstance(t, float) for t in times.values()):
        out["cook_ms"] = sum(times.values())
    out["node"] = " ".join(x.type().name() for x in parts.values())
    return out


@fixture("auto_uv")
def _():
    return cases({"cube": lambda: auto_uv(box()), "torus": lambda: auto_uv(torus())})


def boolean(op):
    # The sphere sticks out of the six sides but stays inside the edges.
    return node("boolean::2.0", [box(), ball(20, 0.65)], booleanop=Any(op))


@fixture("boolean_box_sphere")
def _():
    ops = ("union", "intersect", "subtract")
    out = cases({op: lambda op=op: report(boolean(op)) for op in ops})
    out["uniform"] = cases({op: lambda op=op: report(remesh(boolean(op), 0.06)) for op in ops})
    return out


@fixture("bend_bar")
def _():
    def case(degrees):
        # From 0 to 2 along Y with a 0.2 x 0.2 section, 40 cuts along the length.
        bar = node("box", type=Any("polymesh"), size=(0.2, 2, 0.2), t=(0, 1, 0),
                   divrate=(2, 41, 2))
        n = node("bend", [bar], bend=Any(float(degrees), names=("bendangle", "angle")),
                 origin=Any((0, 0, 0), names=("captureorigin",)),
                 dir=Any((0, 1, 0), names=("direction", "capturedir")),
                 length=Any(2.0, names=("capturelength",)))
        return report(n)
    return cases({"deg90": lambda: case(90), "deg180": lambda: case(180)})


@fixture("match_size")
def _():
    def target():
        return box(size=(2, 2, 2), t=(5, 1, 0))

    def fit():
        n = node("matchsize", [box(size=(1, 2, 3)), target()], doscale=1, uniformscale=1,
                 scaleaxis=Any("min", "smallest", "best", names=("scale_axis", "uniformscaleaxis")))
        return report(n)

    def stand():
        n = node("matchsize", [box(size=(1, 2, 3)), target()], doscale=0,
                 justify_y=Any("min", 1), goal_y=Any("max", 3, names=("justifygoal_y",)))
        return report(n)
    return cases({"fit_inside": fit, "stand_on_top": stand})


@fixture("foreach_extrude")
def _():
    # A 10 x 10 sheet of 100 faces in ten strips; each strip is extruded by itself.
    strips = wrangle([grid(10, 11)], "primitive", "i@strip = @primnum / 10;")
    begin = node("block_begin", [strips], method=Any("piece", 1))
    body = extrude(begin, False, dist=0.5, outputback=1)
    end = node("block_end", [body], itermethod=Any("pieces", 1), method=Any("merge", 1),
               useattrib=1, attrib="strip")
    set_parm(end, "class", ("primitive", "prim", 0))
    for name in ("blockpath", "templatepath"):
        set_parm(end, name, ("../" + begin.name(),))
    set_parm(begin, "blockpath", ("../" + end.name(),))
    return report(end)


attempt(save)
print("wrote", OUT, flush=True)
