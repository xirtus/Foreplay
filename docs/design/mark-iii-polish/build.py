"""Build the original Mark III exterior and cockpit over the accepted dimensions."""

import argparse
from contextlib import contextmanager
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import bpy
from mathutils import Matrix, Vector


HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / "mark-iii-review" / "study.blend"
WHEELBASE = 2976.88
TRACK_HALF = 787.4
LOADED_RADIUS = 340.0
ROOF_HEIGHT = 1343.66
NOSE = -1240.0
TAIL = 4248.94


def metre(point):
    return Vector(point) * 0.001


def linear_hex(value):
    channels = bytes.fromhex(value)
    return tuple(c / 12.92 if c < 0.04045 else ((c + 0.055) / 1.055) ** 2.4
                 for c in (n / 255 for n in channels)) + (1,)


def coat(name, color, roughness, metal=0.0, clear=0.0, noise=0.0, bump=0.0):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = linear_hex(color)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    for key, value in {
        "Base Color": mat.diffuse_color, "Metallic": metal, "Roughness": roughness,
        "Coat Weight": clear, "Coat Roughness": 0.16
    }.items():
        shader.inputs[key].default_value = value
    if noise:
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        texture = nodes.new("ShaderNodeTexNoise")
        texture.inputs["Scale"].default_value = noise
        coords = nodes.new("ShaderNodeTexCoord")
        links.new(coords.outputs["Object"], texture.inputs["Vector"])
        surface = nodes.new("ShaderNodeBump")
        surface.inputs["Strength"].default_value = 0.28
        surface.inputs["Distance"].default_value = bump
        links.new(texture.outputs["Fac"], surface.inputs["Height"])
        links.new(surface.outputs["Normal"], shader.inputs["Normal"])
    return mat


def walnut():
    mat = coat("Burl walnut | original analytic grain", "6D3F20", 0.28, clear=0.6)
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    coord = nodes.new("ShaderNodeTexCoord")
    stretch = nodes.new("ShaderNodeVectorMath")
    stretch.operation = "MULTIPLY"
    stretch.inputs[1].default_value = (25, 2.4, 55)
    links.new(coord.outputs["Object"], stretch.inputs[0])
    grain = nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 4
    grain.inputs["Detail"].default_value = 4
    links.new(stretch.outputs["Vector"], grain.inputs["Vector"])
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.24
    ramp.color_ramp.elements[0].color = linear_hex("35201A")
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = linear_hex("AB7451")
    links.new(grain.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs[0], nodes.get("Principled BSDF").inputs["Base Color"])
    return mat


def clear_glass(name, color, transparency):
    mat = coat(name, color, 0.15)
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    thin = nodes.new("ShaderNodeBsdfTransparent")
    thin.inputs[0].default_value = linear_hex("F8FFF9")
    mix = nodes.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = transparency
    links.new(nodes.get("Principled BSDF").outputs[0], mix.inputs[1])
    links.new(thin.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], nodes.get("Material Output").inputs["Surface"])
    return mat


class Fabric:
    def __init__(self, scene):
        self.scene = scene
        self.collection = scene.collection
        self.parent = None

    @contextmanager
    def part(self, name, pivot=None):
        previous = self.collection, self.parent
        self.collection = bpy.data.collections.new(name)
        self.scene.collection.children.link(self.collection)
        self.parent = None
        if pivot is not None:
            empty = bpy.data.objects.new(f"Pivot | {name}", None)
            empty.location = metre(pivot)
            empty.empty_display_size = 0.1
            self.collection.objects.link(empty)
            self.parent = empty
        yield self.parent
        self.collection, self.parent = previous

    def place(self, obj, material):
        for other in list(obj.users_collection):
            other.objects.unlink(obj)
        self.collection.objects.link(obj)
        if self.parent:
            obj.parent = self.parent
            obj.matrix_parent_inverse = Matrix.Translation(-self.parent.location)
        if material:
            obj.data.materials.append(material)
        return obj

    def mesh(self, name, points, faces, material, smooth=True, solid=0):
        data = bpy.data.meshes.new(name)
        data.from_pydata([metre(point) for point in points], [], faces)
        data.update()
        obj = self.place(bpy.data.objects.new(name, data), material)
        for face in data.polygons:
            face.use_smooth = smooth
        if solid:
            obj.modifiers.new("Sheet thickness", "SOLIDIFY").thickness = 0.001 * solid
        return obj

    def grid(self, name, rows, material, **kwargs):
        width = len(rows[0])
        faces = [(y * width + x, (y + 1) * width + x, (y + 1) * width + x + 1, y * width + x + 1)
                 for y in range(len(rows) - 1) for x in range(width - 1)]
        return self.mesh(name, [point for row in rows for point in row], faces, material, **kwargs)

    def tube(self, name, points, radius, material, closed=False, smooth=False):
        data = bpy.data.curves.new(name, "CURVE")
        data.dimensions = "3D"
        data.resolution_u = 12
        data.bevel_depth = radius * 0.001
        data.bevel_resolution = 3
        spline = data.splines.new("BEZIER" if smooth else "POLY")
        if smooth:
            spline.bezier_points.add(len(points) - 1)
            for point, value in zip(spline.bezier_points, points):
                point.co = metre(value)
                point.handle_left_type = "AUTO"
                point.handle_right_type = "AUTO"
        else:
            spline.points.add(len(points) - 1)
            for point, value in zip(spline.points, points):
                point.co = (*metre(value), 1)
        spline.use_cyclic_u = closed
        return self.place(bpy.data.objects.new(name, data), material)

    def box(self, name, at, size, material, radius=0):
        x, y, z = [part * 0.5 for part in size]
        points = [(i*x, j*y, k*z) for k in (-1, 1) for j in (-1, 1) for i in (-1, 1)]
        faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (1, 3, 7, 5), (0, 4, 6, 2)]
        obj = self.mesh(name, points, faces, material, smooth=False)
        obj.location = metre(at)
        if radius:
            bevel = obj.modifiers.new("Rolled edges", "BEVEL")
            bevel.width = radius * 0.001
            bevel.segments = 6
            obj.modifiers.new("Stable face normals", "WEIGHTED_NORMAL")
        return obj

    def cylinder(self, name, a, b, radius, material, vertices=32):
        a, b = metre(a), metre(b)
        axis = b - a
        bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius * 0.001,
                                           depth=axis.length, location=(a + b) / 2)
        obj = bpy.context.object
        obj.name = name
        obj.rotation_euler = axis.to_track_quat("Z", "Y").to_euler()
        for face in obj.data.polygons:
            face.use_smooth = len(face.vertices) == 4
        return self.place(obj, material)

    def text(self, name, string, at, size, material):
        data = bpy.data.curves.new(name, "FONT")
        data.body = string
        data.align_x = "CENTER"
        data.align_y = "CENTER"
        data.size = size * 0.001
        obj = bpy.data.objects.new(name, data)
        obj.location = metre(at)
        obj.rotation_euler = Matrix(((0, 0, 1), (1, 0, 0), (0, 1, 0))).to_euler()
        return self.place(obj, material)


def sample(a, b, count):
    return [a + (b - a) * i / count for i in range(count + 1)]


def ease(t):
    t = max(0, min(1, t))
    return t * t * (3 - 2 * t)


def gaussian(value, radius):
    return math.exp(-(value / radius) ** 2)


def outline(x):
    """Belt, maximum half width and lower edge along the reference envelope."""
    y = 1008.38 - 48 * (1 - ease((x + 1170) / 600)) - 40 * ease((x - 3660) / 585)
    belt = 845 + 27 * ease((x + 870) / 1740) + 47 * ease((x - 1460) / 915)
    belt -= 34 * ease((x - 3160) / 1045)
    low = 247 + 65 * (1 - ease((x + 1170) / 740)) + 95 * ease((x - 3390) / 870)
    # Local wheel arch banks, with actual opening radius well clear of the tyre.
    for center, half_width, top in ((0, 390, 728), (WHEELBASE, 390, 675)):
        u = abs(x - center) / half_width
        if u < 1:
            low = max(low, 248 + (top - 248) * (1 - u ** 3.2) ** 0.58)
    return y, belt, low


def panel_point(x, u, side):
    width, belt, low = outline(x)
    z = low + (belt - low) * u
    tumble = 73 * (1 - u) ** 2.2 + 42 * u ** 9
    crease = 6 * gaussian(u - 0.62, 0.055)
    peak = 46 * gaussian(x - 2730, 610) * gaussian(u - 0.86, 0.17)
    weight = min(1.0, (belt - low) / 280.0)
    return x, side * min(width, width - tumble + crease + weight * peak), z


def v2_line(x, side, z_frac=0.78):
    p = panel_point(x, z_frac, side)
    return p[0], p[1] + 1.5 * side, p[2]


def shell(f, m):
    with f.part("01 | Body shell and fixed quarter panels"):
        for s in (-1, 1):
            for name, a, b in (("Front fender", -1180, 806), ("Rear quarter", 2158, 4208)):
                f.grid(f"{name} {s}", [[panel_point(x, u, s) for u in sample(0, 1, 26)]
                                      for x in sample(a, b, 115)], m.paint, solid=2)
            f.tube(f"Rocker brightwork {s}", [(x, s * (outline(x)[0] - 61), 309)
                                             for x in sample(418, 2490, 32)], 4.0, m.chrome)
            for wheel in (0, WHEELBASE):
                f.tube(f"Wheel opening trim {s} {wheel}", [panel_point(x, 0.012, s)
                        for x in sample(wheel - 388, wheel + 388, 70)], 4.0, m.chrome)
                inset = [(x, s * (abs(y) - 12), z - 10)
                         for x, y, z in [panel_point(x, 0, s) for x in sample(wheel - 388, wheel + 388, 70)]]
                f.tube(f"Rolled return {s} {wheel}", inset, 11, m.rubber)
        f.box("Floor pan", (1605, 0, 372), (2380, 1770, 92), m.carpet, 22)
        f.box("Front inner firewall", (725, 0, 650), (80, 1580, 510), m.vinyl, 28)
        f.box("Rear parcel shelf", (2670, 0, 844), (655, 1545, 100), m.vinyl, 29)
        f.box("Dark core under bumper", (1490, 0, 345), (5030, 1510, 95), m.frame, 36)
    for s, label in ((-1, "Left"), (1, "Right")):
        with f.part(f"02 | {label} door", (821, s * 850, 622)):
            f.grid(f"{label} door skin", [[panel_point(x, u, s) for u in sample(0, 1, 30)]
                   for x in sample(810, 2154, 95)], m.paint, solid=2)
            f.tube(f"{label} belt trim", [v2_line(x, s, 0.94) for x in sample(813, 2150, 52)], 3, m.chrome)
            hx, hy, hz = v2_line(2001, s, 0.80)
            f.box(f"{label} handle base", (hx, hy, hz), (136, 12, 25), m.chrome, 5)
            f.box(f"{label} handle pad", (hx + 4, hy + s * 9, hz), (109, 15, 19), m.chrome, 4)
            f.cylinder(f"{label} key barrel", (hx + 68, hy, hz - 28),
                       (hx + 68, hy + s * 4, hz - 28), 6.2, m.chrome)
            f.box(f"{label} door liner", (1473, s * 859, 604), (1330, 86, 510), m.vinyl, 40)
            f.box(f"{label} upper door pad", (1450, s * 829, 815), (1325, 88, 91), m.vinyl, 24)
            f.box(f"{label} door walnut", (1435, s * 808, 738), (1235, 11, 79), m.wood, 2)
            f.tube(f"{label} inner armrest stitch", [(1150, s * 766, 640), (1435, s * 767, 639),
                   (1788, s * 771, 638)], 1.2, m.stitch, smooth=True)
            f.box(f"{label} inner armrest", (1549, s * 785, 640), (464, 149, 74), m.vinyl, 22)
            f.box(f"{label} inside door release", (1280, s * 799, 723), (97, 17, 22), m.chrome, 4)
            for i in range(4 if s == -1 else 1):
                f.box(f"{label} window key {i}", (1510 + i * 28, s * 752, 677), (19, 31, 8), m.chrome, 2)


def top_value(x, t, lid):
    width, belt, _ = outline(x)
    half_width = width - 49
    surface = belt + 8 * (1 - t ** 2) + 22 * gaussian(t, 0.27)
    if lid == "Deck":
        # One continuous skin forms both the broad deck and the spare embossing.
        surface += 76 * ease((x - 3655) / 495) * gaussian(t, 0.30)
    else:
        surface += 25 * gaussian(t, 0.13) * (1 - ease((x - 440) / 390))
        surface -= 28 * (1 - ease((x + 1170) / 260)) * (1 - gaussian(t, 0.26))
    return x, t * half_width, surface


def lids_and_face(f, m):
    for name, start, end, pivot in (
        ("Hood", -1170, 731, (721, 0, 830)),
        ("Deck", 3046, 4208, (3060, 0, 899)),
    ):
        with f.part(f"03 | {name}", pivot):
            f.grid(f"{name} outer skin", [[top_value(x, t, name) for t in sample(-1, 1, 54)]
                   for x in sample(start, end, 95)], m.paint, solid=2)
            for side in (-1, 1):
                f.tube(f"{name} weather seal {side}", [top_value(x, side, name)
                       for x in sample(start, end, 100)], 2, m.rubber)
    with f.part("04 | Face, bumpers and lamps"):
        f.box("Under grille shadow", (-1163, 0, 614), (95, 627, 433), m.rubber, 28)
        frame_y = 308
        frames = [(-1238, -frame_y + 24, 432), (-1238, frame_y - 24, 432),
                  (-1237, frame_y + 8, 470), (-1230, frame_y - 4, 847), (-1225, frame_y - 40, 895),
                  (-1222, 0, 913), (-1225, -frame_y + 40, 895), (-1230, -frame_y + 4, 847),
                  (-1237, -frame_y - 8, 470)]
        frames = [(max(NOSE + 8, x), y, z) for x, y, z in frames]
        f.tube("Grille cast chrome perimeter", frames, 7.5, m.chrome, closed=True, smooth=False)
        f.box("Grille dark cavity", (-1211, 0, 667), (23, 571, 452), m.dark, 27)
        for index, y in enumerate(sample(-286, 286, 53)):
            top = 896 - 26 * (abs(y) / 288) ** 2
            inset = 0.018 * abs(y)
            f.tube(f"Grille vertical fin {index:02}", [(-1238 + inset, y, 447),
                   (-1238 + inset, y, 654), (-1226 + inset, y * 0.97, top)], 1.45, m.chrome, smooth=True)
        f.tube("Hood emblem front", [(-1172, 0, 919), (-1172, 0, 972)], 3.4, m.chrome)
        f.tube("Hood emblem crossbar", [(-1172, -16, 945), (-1172, 16, 945)], 2.2, m.chrome)
        for s in (-1, 1):
            shutter = [(x, s * y, z) for x, y, z in [
                (-1198, 317, 468), (-1166, 947, 475), (-1178, 952, 708), (-1208, 317, 727)]]
            f.grid(f"Radiused nose brow {s}", [[
                (-1172 - 35*(1-t)**2 * (1-u*0.67), s * (310+629*u),
                 (739-17*u) + t*(94 - 12*u) - 9*math.sin(math.pi*t))
               for t in sample(0,1,16)] for u in sample(0,1,32)], m.paint, solid=5)
            f.mesh(f"Concealed headlamp door {s}", shutter, [(0, 1, 2, 3)], m.paint, smooth=False, solid=12)
            f.tube(f"Headlamp aperture outline {s}", shutter, 5, m.chrome, closed=True)
            f.box(f"Lower bright insert {s}", (-1126, s * 318, 369), (64, 614, 126), m.dark, 20)
            f.box(f"Amber front marker {s}", (-1107, s * 950, 455), (113, 35, 73), m.amber, 12)
            f.box(f"Vertical quarter lamp surround {s}", (4176, s * 889, 610), (79, 112, 341), m.chrome, 19)
            f.box(f"Vertical red lens {s}", (4215, s * 888, 621), (26, 84, 293), m.lens, 9)
            for j in range(17):
                z = 495 + 14 * j
                f.tube(f"Tail lens prism {s} {j}", [(4230, s * 854, z), (4230, s * 922, z)], 1.1, m.red_shade)
            f.box(f"White reversing lens {s}", (4230, s * 663, 545), (11, 164, 48), m.ivory, 9)
            f.grid(f"Rounded quarter wrap to rear lamp {s}", [[
                (4190 + 45*t, s*(957 - u*105 + 8*math.sin(math.pi*t)),
                 432 + 432*u - 8*t + 17*gaussian(u-.80, 0.13))
                 for t in sample(0,1,16)] for u in sample(0,1,28)], m.paint, solid=3)
        for end, x, z in (("Front", -1191, 371), ("Rear", 4205, 403)):
            sign = -1 if end == "Front" else 1
            colors = [(0, 0), (27, -29), (41, -4), (43, 40), (18, 68), (-8, 75)]
            spans = sample(-981, 981, 62)
            f.grid(f"{end} wrapped bumper skin", [[(x + sign * (dx - 108 * (abs(y) / 981) ** 7),
                   y, z + dz + 27 * (abs(y) / 981) ** 4) for dx, dz in colors] for y in spans],
                   m.chrome, solid=9)
            f.tube(f"{end} stamped bumper molding", [(x + sign * (42 - 106 * (abs(y) / 981) ** 7),
                   y, z + 22 + 27 * (abs(y) / 981) ** 4) for y in spans], 2, m.chrome)
        rows = []
        for t in sample(-1, 1, 60):
            x_top, y_top, z_top = top_value(4208, t, "Deck")
            rows.append([(4230 + (x_top + 4 - 4230) * u**2,
                          902 * t + (y_top - 902 * t) * u,
                          469 + (z_top - 472) * u) for u in sample(0, 1, 24)])
        f.grid("Deck waterfall | pressed spare profile", rows, m.paint, solid=3)
        f.box("Rear plate cavity", (4239, 0, 564), (12, 278, 125), m.chrome, 6)
        f.box("Rear plate backing", (4247, 0, 564), (3, 259, 108), m.dark, 6)
        f.text("Rear model mark", "M A R K   I I I", (4243, 0, 741), 24, m.chrome)


def roof_and_glass(f, m):
    def roof_row(s, t):
        x = 1220 + 1340 * s
        w = 728 + 46 * math.sin(math.pi * s) - 15 * s
        z = 1328 + (ROOF_HEIGHT - 1328) * math.sin(math.pi * s)
        return x - 33 * t * t * (s - 0.5), t * w, z - 44 * abs(t) ** 3

    with f.part("05 | Vinyl roof, pillars and fixed glass"):
        f.grid("Scuttle panel below windshield", [[(x, 854*t,
               top_value(731, t, "Hood")[2] - 7 * (x-735)/71) for t in sample(-1,1,40)]
               for x in sample(735, 806, 19)], m.paint, solid=3)
        grid = [[roof_row(s, t) for t in sample(-1, 1, 50)] for s in sample(0, 1, 40)]
        f.grid("Crowned steel roof under vinyl", grid, m.roof, solid=5)
        for t in (-0.8, 0.8):
            f.tube("Vinyl seam", [roof_row(s, t) for s in sample(0, 1, 47)], 0.9, m.roof)
        for s in (-1, 1):
            q0 = (2222, s * 754, 1286)
            q1 = (2553, s * 702, 1287)
            q2 = (3045, s * 860, 911)
            q3 = (2348, s * 886, 924)
            sail = []
            for u in sample(0, 1, 32):
                sail.append([])
                for v in sample(0, 1, 27):
                    p = Vector(q0).lerp(Vector(q3), u).lerp(Vector(q1).lerp(Vector(q2), u), v)
                    p.y += s * 15 * math.sin(math.pi * u) * math.sin(math.pi * v)
                    sail[-1].append(p)
            f.grid(f"Sail panel {s}", sail, m.roof, solid=11)
            f.tube(f"Sail chrome edge {s}", [q1, q2, q3, q0], 5, m.chrome)
            f.tube(f"Windshield pillar {s}", [(749, s * 829, 860), (979, s * 785, 1075),
                   (1229, s * 731, 1287)], 17, m.paint, smooth=True)
            f.tube(f"Window drip moulding {s}", [roof_row(t, s) for t in sample(0, 1, 36)], 4.2, m.chrome)
            f.box(f"C pillar badge base {s}", (2611, s * 789, 1082), (28, 10, 39), m.chrome, 4)
        for tag, a, b in (
            ("Laminated windshield", (743, 831, 857), (1225, 729, 1290)),
            ("Heated backlight", (3062, 853, 909), (2540, 694, 1285)),
        ):
            def screen(u, v):
                x, width, z = Vector(a).lerp(Vector(b), u)
                curve = (1 - v * v) * (14 + 22 * math.sin(math.pi * u))
                return x + curve * (-1 if tag.startswith("Laminated") else 1), v * width, z + 6 * (1 - v*v)

            f.grid(tag, [[screen(u, v) for v in sample(-1, 1, 40)] for u in sample(0, 1, 28)], m.glass)
            edge = [screen(0, v) for v in sample(-1, 1, 30)]
            edge += [screen(u, 1) for u in sample(0.04, 1, 12)]
            edge += [screen(1, v) for v in sample(0.96, -1, 30)]
            edge += [screen(u, -1) for u in sample(0.96, 0.04, 12)]
            f.tube(f"{tag} rubber seal", edge, 8.0, m.rubber, closed=True)
            f.tube(f"{tag} polished surround", [(x, y, z + 4) for x, y, z in edge], 3.8, m.chrome, closed=True)
        for s in (-1, 1):
            bottom = ((762, s * 819, 860), (2342, s * 878, 918))
            top = ((1247, s * 727, 1281), (2220, s * 748, 1290))
            rows = [[Vector(bottom[0]).lerp(Vector(bottom[1]), u).lerp(
                    Vector(top[0]).lerp(Vector(top[1]), u), t)
                     for u in sample(0, 1, 27)] for t in sample(0, 1, 14)]
            # Separate preview glass keeps the door skin independently editable.
            f.grid(f"Side window {s}", rows, m.glass)
            f.tube(f"Quarter glass channel {s}", [(2081, s * 862, 908), (2053, s * 746, 1288)],
                   3.8, m.chrome)
        for i, y in enumerate((-396, 284)):
            f.tube(f"Wiper arm {i}", [(783, y, 882), (804, y + 143, 904), (796, y + 369, 908)],
                   3, m.dark)
        f.box("Left chrome mirror pedestal", (908, -900, 905), (66, 99, 29), m.chrome, 12)
        f.box("Left chrome mirror head", (952, -981, 945), (60, 131, 77), m.chrome, 19)
        f.box("Left mirror dark gasket", (980, -981, 946), (5, 116, 60), m.rubber, 4)
        f.box("Left mirror polished glass", (984, -981, 946), (3, 109, 54), m.chrome, 4)


def tyres(f, m):
    section = [(-100, 192), (-110, 234), (-110, 273), (-103, 313),
               (-85, 333), (-66, 339), (-36, 340), (12, 340), (54, 340),
               (76, 337), (91, 327), (101, 308), (109, 272), (108, 234), (100, 192)]
    for name, x, side in (("FL", 0.0, -1), ("FR", 0.0, 1),
                          ("RL", WHEELBASE, -1), ("RR", WHEELBASE, 1)):
        y = side * TRACK_HALF
        center = (x, y, LOADED_RADIUS)
        def ring(t, radius, offset):
            return x + radius * math.cos(t), y + side * offset, LOADED_RADIUS + radius * math.sin(t)

        with f.part(f"06 | {name} rolling assembly", center):
            angles = sample(0.0, 2 * math.pi, 192)
            f.grid(f"{name} radial tire carcass", [[ring(a, r, u) for u, r in section] for a in angles], m.rubber)
            for offset, radius in ((106, 212), (110, 242), (109, 274)):
                f.tube(f"{name} molded sidewall ring {radius}", [ring(a, radius, offset) for a in angles[:-1]],
                       1.0, m.sidewall, closed=True)
            f.tube(f"{name} thin period whitewall", [ring(a, 248, 110.6) for a in angles[:-1]], 3.7, m.ivory, closed=True)
            for offset in (-49, 0, 47):
                f.tube(f"{name} circumferential tread groove {offset}",
                       [ring(a, 339.4, offset) for a in angles[:-1]], 2.25, m.dark, closed=True)
                for i in range(54):
                    a = i * math.tau / 54
                    f.tube(f"{name} tread sipe {offset} {i}", [ring(a, 340, offset - 10),
                           ring(a + 0.032, 340, offset + 11)], 1.05, m.dark)
            wheel = [(-77, 184), (-56, 189), (75, 199), (98, 194), (102, 189), (94, 178),
                     (89, 144), (100, 96), (118, 54), (121, 0)]
            f.grid(f"{name} pressed chrome cover", [[ring(a, r, u) for u, r in wheel] for a in angles], m.chrome)
            f.cylinder(f"{name} inset steel wheel", (x, y - 45*side, 340), (x, y + 77*side, 340), 173, m.frame)
            for i in range(44):
                a = i * math.tau / 44
                f.tube(f"{name} turbine vane {i}", [ring(a - 0.035, 91, 104), ring(a, 119, 99),
                       ring(a + 0.07, 168, 96), ring(a + 0.12, 183, 99)], 3.6, m.blade, smooth=True)
            f.cylinder(f"{name} center medallion", (x, y + side*118, 340),
                       (x, y + side*125, 340), 51, m.dark, 64)
            f.tube(f"{name} center bright ring", [ring(a, 51, 124) for a in angles[:-1]], 2.7, m.chrome, closed=True)
            f.tube(f"{name} medallion star Y", [ring(math.pi * 0.5, 31, 126),
                   ring(math.pi * 1.5, 31, 126)], 1.9, m.chrome)
            f.tube(f"{name} medallion star X", [ring(0, 16, 126), ring(math.pi, 16, 126)], 1.7, m.chrome)


def ring_rect(center, width, height, radius):
    x, y, z = center
    points = []
    for dy, dz, a in [(width/2-radius, height/2-radius, 0), (-width/2+radius, height/2-radius, 90),
                      (-width/2+radius, -height/2+radius, 180), (width/2-radius, -height/2+radius, 270)]:
        for i in range(7):
            theta = math.radians(a + 90*i/6)
            points.append((x, y + dy + radius * math.cos(theta), z + dz + radius * math.sin(theta)))
    return points


def cockpit(f, m):
    with f.part("07 | Driver cockpit"):
        # Cap two differently curved surfaces across the full dash, rather than a flat slab.
        ys = sample(-810, 810, 48)
        f.grid("Padded dash with raised instrument brow", [[(x + 23 * (abs(y) / 810) ** 3,
                y, z + 30 * gaussian(y + 384, 365) - 24 * (abs(y) / 810) ** 4)
            for x, z in [(732, 830), (804, 863), (914, 881), (1013, 890), (1129, 871), (1150, 837)]]
            for y in ys], m.vinyl, solid=15)
        f.box("Lower dash support", (983, 0, 706), (299, 1596, 240), m.vinyl, 50)
        f.box("Full walnut dash fascia", (1131, 0, 771), (13, 1547, 138), m.wood, 7)
        f.tube("Full width top chrome", [(1141,y,839) for y in ys], 3.2, m.chrome)
        f.tube("Full width lower chrome", [(1141,y,704) for y in ys], 3.2, m.chrome)
        for i, (y, label) in enumerate(zip((-645, -470, -295, -120), ("FUEL", "MPH", "CLOCK", "TEMPERATURE"))):
            c = (1144, y, 771)
            f.box(f"{label} recessed binnacle", c, (11, 148, 117), m.dark, 8)
            f.tube(f"{label} chrome bezel", ring_rect((1150, y, 771), 149, 121, 12),
                   2.4, m.chrome, closed=True)
            f.text(f"{label} legend", label, (1152, y, 736), 11, m.letter)
            n = 42 if i == 1 else 12
            for j in range(n + 1):
                a = math.radians(-122 + j*244/n + 90)
                low = 33 if j % 3 == 0 else 37
                f.tube(f"{label} tick {j}", [(1152, y + r * math.cos(a), 783 + r * math.sin(a))
                                           for r in (low, 43)], 0.55, m.letter)
            if i in (1, 2):
                for j in range(7):
                    a = math.radians(-122 + j*244/6 + 90)
                    f.text(f"{label} number {j}", str(10 + 20*j if i == 1 else (j + 1)),
                           (1154, y + 27*math.cos(a), 783 + 27*math.sin(a)), 8.1, m.letter)
            for angle, length in ([(205, 37), (43, 26)] if i == 2 else [(210 + 15 * i, 40)]):
                a = math.radians(angle)
                f.tube(f"{label} hand {angle}", [(1156, y, 783), (1156, y + length*math.cos(a), 783 + length*math.sin(a))],
                       1.08, m.needle)
            f.cylinder(f"{label} hub", (1154, y, 783), (1158, y, 783), 4, m.chrome)
        f.box("Glove box", (1137, 449, 766), (15, 561, 103), m.wood, 7)
        f.tube("Glove box polished perimeter", ring_rect((1145, 449, 766), 564, 106, 7), 1.5, m.chrome, closed=True)
        f.box("Glove box latch", (1152, 450, 795), (9, 41, 21), m.chrome, 3)
        f.text("Glove box script", "C O N T I N E N T A L", (1148, 649, 737), 13, m.chrome)
        f.box("AM/FM and climate fascia", (1140, -10, 655), (20, 416, 85), m.wood, 5)
        f.box("Radio dial", (1154, -18, 673), (5, 179, 31), m.dark, 1.8)
        f.text("Radio scale", "AM    6   8   10   12   14   16", (1157, -18, 675), 9.5, m.letter)
        for y in (-147, 111):
            f.cylinder("Radio bright knob", (1151, y, 660), (1176, y, 660), 17, m.chrome)
            f.cylinder("Radio inset knob", (1174, y, 660), (1184, y, 660), 12.2, m.dark)
        for y in sample(-74, 46, 7):
            f.box("Mechanical preset key", (1158, y, 645), (13, 13, 10), m.chrome, 2)
        for y in (-541, -305, 352, 597):
            f.box("Air register", (1128, y, 626), (15, 112, 44), m.rubber, 5)
            for h in (613, 620, 627, 634, 641):
                f.tube("Air register vane", [(1138, y-50, h), (1138, y+50, h)], 1.8, m.chrome)
        f.tube("Padded transmission tunnel", [(790, 0, 472), (1270, 0, 491), (1700, 0, 480), (2180, 0, 449)],
               92, m.carpet, smooth=True)
        f.tube("Brake arm", [(914, -448, 626), (1000, -450, 465), (1028, -449, 442)], 10, m.frame, smooth=True)
        f.box("Treaded brake pad", (1033, -448, 438), (31, 104, 68), m.rubber, 11)
        f.box("Accelerator pedal", (979, -290, 431), (19, 45, 109), m.rubber, 10)
        for i in range(4):
            f.tube("Brake tread", [(1050, -484, 421+i*11), (1050, -410, 421+i*11)], 1.3, m.sidewall)
        f.box("Header rear mirror stalk", (1065, 0, 1196), (35, 26, 82), m.vinyl, 9)
        f.box("Rear-view mirror", (1107, 0, 1169), (25, 244, 68), m.dark, 13)
        f.box("Rear-view mirror silver", (1121, 0, 1169), (5, 225, 50), m.chrome, 8)
    with f.part("08 | Steering wheel and column", (1347, -402, 824)):
        f.cylinder("Steering column shroud", (1001, -402, 691), (1347, -402, 824), 31, m.vinyl)
        center = (1355, -402, 824)
        def wheel_point(a, r):
            return center[0] - r * math.sin(a) * 0.40, center[1] + r * math.cos(a), center[2] + r * math.sin(a)

        angles = sample(0.0, math.tau, 135)[:-1]
        f.tube("Wood steering rim", [wheel_point(a, 183) for a in angles], 12.2, m.wood, closed=True)
        f.tube("Steering front inlay", [(x+6, y, z) for x,y,z in [wheel_point(a, 185) for a in angles]], 1.3, m.chrome, closed=True)
        for angle in (math.pi, 0):
            f.tube("Steering horn bright spoke", [wheel_point(angle, r) for r in (71, 113, 179)], 11, m.chrome)
        f.box("Padded steering horn center", (1370, -402, 824), (44, 243, 60), m.vinyl, 15)
        f.box("Steering walnut inset", (1392, -402, 831), (6, 218, 23), m.wood, 2)
        f.cylinder("Horn center medallion", (1395, -402, 828), (1401, -402, 828), 15, m.chrome)
        f.tube("Column selector", [(1270, -373, 799), (1272, -288, 823), (1281, -241, 819)], 3.5, m.chrome, smooth=True)
        f.box("Column selector grip", (1280, -237, 824), (19, 34, 18), m.dark, 5)
        f.tube("Indicator stalk", [(1280, -425, 799), (1277, -526, 793), (1280, -552, 794)], 3.2, m.chrome, smooth=True)


def seats(f, m):
    with f.part("09 | Cabin soft trim and seats"):
        for side, y in ((-1, -381), (1, 381)):
            f.box(f"Seat runner {side}", (1700, y, 400), (565, 552, 66), m.frame, 17)
            f.box(f"Seat cushion base {side}", (1700, y, 438), (625, 692, 121), m.vinyl, 37)
            def seat_point(u, v):
                pleat = 3.5 * math.cos(13.0 * math.pi * v) * (1 - abs(v)**3) * (1 - u**2)
                return (1700 + u * 309, y + v * (343 - 45 * abs(u) ** 3),
                        500 + 31 * (1-u*u) + 22 * abs(v)**7 + pleat)
            def back_point(u, v):
                pleat = 4.1 * math.cos(13.0 * math.pi * v) * (0.7 + 0.3*u)
                return (1921 + 155*u - 33*(1-v*v) - pleat, y + v*(335-43*u*u), 508 + 549*u)
            f.grid(f"Seat upholstered face {side}", [[seat_point(u,v) for v in sample(-1,1,75)]
                   for u in sample(-1,1,22)], m.cloth, solid=34)
            f.grid(f"Seat stitched backrest {side}", [[back_point(u,v) for v in sample(-1,1,73)]
                   for u in sample(0,1,28)], m.cloth, solid=49)
            for edge in (-0.91, 0.91):
                f.tube(f"Seat cushion piping {side}:{edge}", [seat_point(u, edge) for u in sample(-1, 1, 32)],
                       2.7, m.vinyl)
                f.tube(f"Backrest piping {side}:{edge}", [back_point(u, edge) for u in sample(0,1,32)],
                       2.9, m.vinyl)
            f.box(f"Seat side power bank {side}", (1640, y+side*314, 474), (234, 25, 35), m.chrome, 6)
            for i in range(2):
                f.box(f"Seat power lever {side}:{i}", (1585+50*i, y+side*332, 472), (31, 21, 13), m.vinyl, 2.4)
        for x, z, name in ((2460, 521, "Rear split bench cushion"), (2610, 683, "Rear stitched bench base")):
            f.box(name, (x, 0, z), (335, 1400, 211 if z < 600 else 475), m.vinyl, 49)
        for i, y in enumerate(sample(-608, 608, 21)):
            f.tube(f"Rear bench seam {i}", [(2299, y, 555), (2450, y, 625), (2533, y, 703),
                   (2548, y, 879)], 1.7, m.stitch, smooth=True)
        f.box("Center fold-down arm rest", (1755, 0, 612), (364, 172, 108), m.vinyl, 27)


def make_materials():
    materials = SimpleNamespace(
        paint=coat("Midnight blue metallic | clear lacquer", "224762", 0.305, 0.54, 0.48, 485, 0.000018),
        chrome=coat("Polished stamped chrome", "DFEBF0", 0.19, 1.0, 0.22),
        blade=coat("Brushed turbine cap", "CFD9DC", 0.32, 0.91),
        roof=coat("Black vinyl top | fine embossed grain", "131A22", 0.72, 0, 0.00, 1190, 0.00052),
        frame=coat("Satin black underbody steel", "30363B", 0.57, 0.48),
        steel=coat("Cast alloy", "777E87", 0.53, 0.66, 0, 360, 0.00021),
        glass=clear_glass("Pale green laminated automotive glazing", "CBDDDA", 0.97),
        dark=coat("Recessed charcoal", "171A1D", 0.62),
        vinyl=coat("Blue charcoal padded vinyl", "293949", 0.44, clear=0.19, noise=1220, bump=0.00030),
        cloth=coat("Dark blue nylon pleat weave", "344C60", 0.82, noise=1510, bump=0.00038),
        carpet=coat("Graphite short pile floor carpet", "283038", 0.97, noise=940, bump=0.00105),
        rubber=coat("Carbon black molded rubber", "24272A", 0.69, noise=1450, bump=0.00026),
        sidewall=coat("Tire edge emboss and pedal ridges", "363C40", 0.56),
        ivory=coat("Warm period rubber and reverse lens", "D5D3C1", 0.45),
        lens=coat("Red molded lamp prism", "971E1C", 0.22, metal=0.12, clear=0.64),
        red_shade=coat("Red lamp flutes", "5E1213", 0.32, clear=0.52),
        amber=coat("Amber side marker prism", "C9690E", 0.29, metal=0.18, clear=0.44),
        wood=walnut(),
        letter=coat("Period dashboard silk screen", "F0DB9B", 0.47),
        stitch=coat("Dark blue upholstery thread", "445C70", 0.8),
        needle=coat("Gauge hand enamel", "FBA369", 0.35),
        floor=coat("Studio floor", "4A5460", 0.62, metal=0.04, noise=55, bump=0.00008),
    )
    roof_shader = materials.roof.node_tree.nodes.get("Principled BSDF")
    roof_shader.inputs["Specular IOR Level"].default_value = 0.055
    return materials


def area(f, name, position, target, energy, size, size_y, rgb):
    data = bpy.data.lights.new(name, "AREA")
    data.shape = "RECTANGLE"
    data.size = size
    data.size_y = size_y
    data.energy = energy
    data.color = rgb
    lamp = bpy.data.objects.new(name, data)
    lamp.location = metre(position)
    lamp.rotation_euler = (metre(target)-lamp.location).to_track_quat("-Z", "Y").to_euler()
    return f.place(lamp, None)


def lighting(f, m):
    world = bpy.data.worlds.new("Neutral studio ambient")
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (0.32, 0.39, 0.48, 1)
    background.inputs["Strength"].default_value = 0.28
    f.scene.world = world
    with f.part("10 | Studio set"):
        f.box("Infinite studio floor", (1450, 0, -40), (150000, 150000, 77), m.floor)
    with f.part("11 | Lighting rig"):
        area(f, "Key softbox | Front", (-5300, -4260, 3900), (500, 0, 770), 800, 4.1, 1.8, (0.85, 0.93, 1.0))
        area(f, "High warm fill | Passenger", (1400, 4750, 4740), (1120, -380, 640), 600, 5.2, 1.9, (1.0, 0.91, 0.80))
        area(f, "Roof strip reflection", (1620, -350, 3850), (1540, 180, 750), 180, 5.2, 0.62, (0.91, 0.97, 1))
        area(f, "Rear strip reflection", (6150, 1350, 3460), (2590, 0, 690), 860, 4.5, 1.6, (0.74, 0.88, 1))
        area(f, "Low bounce | Camera side", (1450, -4260, 1220), (1330, -200, 530), 270, 6.8, 1.13, (0.76, 0.88, 1))
        cabin_lights = (
            area(f, "Windshield and instrument bounce", (5, -1520, 1790), (1310, -330, 700), 129, 2.0, 1.42, (0.84, 0.91, 1)),
            area(f, "Interior rim", (1990, 1170, 1650), (1350, -541, 617), 48, 1.0, 1.3, (1.0, 0.85, 0.67)),
        )
        for lamp in cabin_lights:
            lamp.hide_render = True


def add_camera(f, name, position, target, lens):
    data = bpy.data.cameras.new(name)
    data.lens = lens
    data.clip_start = 0.028
    data.clip_end = 300
    obj = bpy.data.objects.new(name, data)
    obj.location = metre(position)
    obj.rotation_euler = (metre(target) - obj.location).to_track_quat("-Z", "Y").to_euler()
    return f.place(obj, None)


def verify(model_at, f, m, cameras):
    # Preserve chassis geometry against the accepted source while keeping it selectable.
    meshes = [obj for obj in f.scene.objects if obj.type == "MESH"
              and obj.name != "Infinite studio floor"]
    assert len(meshes) > 105 and len([o for o in f.scene.objects if o.type == "CURVE"]) > 550
    for obj in meshes:
        assert len(obj.data.vertices) >= 3 and obj.data.materials[0] is not None, obj.name
    root_positions = {}
    for n in ("FL", "FR", "RL", "RR"):
        root_positions[n] = bpy.data.objects[f"Pivot | 06 | {n} rolling assembly"].location
    for a, b, millimetres in (("FL", "FR", 2*TRACK_HALF), ("RL", "RR", 2*TRACK_HALF),
                               ("FL", "RL", WHEELBASE), ("FR", "RR", WHEELBASE)):
        measured = (root_positions[a]-root_positions[b]).length*1000
        assert abs(measured - millimetres) < 0.005, (a, b, measured, millimetres, root_positions)
    for name in ("Pivot | 02 | Left door", "Pivot | 02 | Right door", "Pivot | 03 | Hood",
                 "Pivot | 03 | Deck", "Pivot | 08 | Steering wheel and column"):
        assert len(bpy.data.objects[name].children) >= 3, name
    for n in ("front", "rear", "driver", "profile"):
        ref = bpy.data.objects[n]
        assert (ref.location-cameras[n].location).length < 1e-6
        delta = ref.rotation_euler.to_matrix() - cameras[n].rotation_euler.to_matrix()
        assert max(row.length for row in delta) < 1e-6
    assert all(image.type != "IMAGE" or image.source in {"GENERATED", "VIEWER"}
               for image in bpy.data.images)
    bpy.context.view_layer.update()
    body_meshes = [obj for obj in meshes
                   if not any(trim in obj.name.casefold() for trim in ("mirror", "handle"))]
    all_coords = [obj.matrix_world @ vertex.co for obj in body_meshes for vertex in obj.data.vertices]
    envelope = tuple(round((max(v[i] for v in all_coords) - min(v[i] for v in all_coords))*1000, 2) for i in range(3))
    assert abs(envelope[0] - (TAIL - NOSE)) < 12, envelope
    widest = sorted(((max(abs((obj.matrix_world @ p.co).y) for p in obj.data.vertices), obj.name)
                     for obj in body_meshes), reverse=True)[:4]
    assert abs(envelope[1] - 2016.76) < 18, (envelope, widest)
    assert abs(envelope[2] - ROOF_HEIGHT) < 4, envelope
    print(f"Verified {len(meshes)} meshes, four wheel pivots, five moving groups, four matched cameras")
    print(f"Body envelope excluding mirror and handle projections {envelope} mm, "
          f"wheelbase {WHEELBASE} mm, tracks {2*TRACK_HALF} mm", flush=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(model_at))


def configure(scene, args):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.glossy_bounces = 3
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0.12
    scene.render.resolution_x = args.width
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.file_format = "PNG"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--samples", type=int, default=36)
    parser.add_argument("--views", nargs="*", default=["front", "rear", "driver"])
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    model_at = output / "mark-iii.blend"
    if not args.render_only:
        bpy.ops.wm.open_mainfile(filepath=str(MODEL))
        sc = bpy.context.scene
        f = Fabric(sc)
        mats = make_materials()
        for coll in list(sc.collection.children):
            code = int(coll.name[:2]) if coll.name[:2].isdigit() else None
            if code and code >= 5:
                for obj in list(coll.objects):
                    bpy.data.objects.remove(obj, do_unlink=True)
                bpy.data.collections.remove(coll)
            elif code:
                for obj in coll.objects:
                    obj.data.materials.clear()
                    obj.data.materials.append(mats.steel if code == 2 else mats.frame)
        shell(f, mats)
        lids_and_face(f, mats)
        roof_and_glass(f, mats)
        tyres(f, mats)
        cockpit(f, mats)
        seats(f, mats)
        lighting(f, mats)
        with f.part("12 | Review cameras"):
            cameras = {}
            for name in ("front", "rear", "profile", "driver"):
                ref = bpy.data.objects[name]
                cam = bpy.data.objects.new(f"Matched {name}", ref.data.copy())
                cam.location = ref.location
                cam.rotation_mode = ref.rotation_mode
                cam.rotation_euler = ref.rotation_euler
                cam.data.clip_start = 0.028
                f.place(cam, None)
                cameras[name] = cam
            cameras["hero"] = add_camera(f, "Beauty exterior", (-4670, -5880, 2170), (1370, -12, 681), 54)
            cameras["entry"] = add_camera(f, "Beauty cabin", (1945, 735, 1170), (1100, -302, 700), 17)
        configure(sc, args)
        sc.camera = cameras["front"]
        sc.render.resolution_y = args.width // 2
        for screen in bpy.data.screens:
            for panel in screen.areas:
                if panel.type == "VIEW_3D":
                    panel.spaces.active.region_3d.view_perspective = "CAMERA"
        verify(model_at, f, mats, cameras)
    else:
        bpy.ops.wm.open_mainfile(filepath=str(model_at))
        sc = bpy.context.scene
        configure(sc, args)
        cameras = {view: bpy.data.objects[f"Matched {view}"] for view in ("front", "rear", "profile", "driver")}
        cameras["hero"] = bpy.data.objects["Beauty exterior"]
        cameras["entry"] = bpy.data.objects["Beauty cabin"]

    for view in args.views:
        sc.camera = cameras[view]
        for name in ("Windshield and instrument bounce", "Interior rim"):
            bpy.data.objects[name].hide_render = view not in {"driver", "entry"}
        aspect = {"front": 2.0, "rear": 2.0, "profile": 3.0, "driver": 1.78, "hero": 1.78, "entry": 1.78}[view]
        sc.render.resolution_y = round(args.width/aspect)
        sc.render.filepath = str(output / f"{view}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
