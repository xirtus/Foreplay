"""Stage the Mark III studio model as an articulated vehicle asset."""

import argparse
from contextlib import contextmanager
import importlib.util
import math
from pathlib import Path
import sys

import bpy
from mathutils import Euler, Matrix, Vector


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "mark-iii-polish"
spec = importlib.util.spec_from_file_location("mark_iii_studio", SOURCE / "build.py")
studio = importlib.util.module_from_spec(spec)
spec.loader.exec_module(studio)

Fabric = studio.Fabric
metre = studio.metre
sample = studio.sample
ease = studio.ease
gaussian = studio.gaussian
outline = studio.outline

HUBS = {
    "FL": ("WheelFrontL", (0.0, -787.4, 340.0)),
    "FR": ("WheelFrontR", (0.0, 787.4, 340.0)),
    "RL": ("WheelRearL", (2976.88, -787.4, 340.0)),
    "RR": ("WheelRearR", (2976.88, 787.4, 340.0)),
}
LID_X = (3046.0, 4208.0)
LID_PIVOT = (3060.0, 0.0, 899.0)


def mat(prefix):
    return next(material for material in bpy.data.materials if material.name.startswith(prefix))


def named(name):
    return bpy.data.objects[name]


def discard(*names):
    for name in names:
        bpy.data.objects.remove(named(name), do_unlink=True)


def grouping(f, name, at, collection=None):
    obj = bpy.data.objects.new(name, None)
    obj.location = metre(at)
    obj.empty_display_size = 0.09
    (collection or f.collection).objects.link(obj)
    return obj


def attach(children, parent):
    bpy.context.view_layer.update()
    transforms = [(child, child.matrix_world.copy()) for child in children]
    for child, world in transforms:
        child.parent = parent
        child.matrix_parent_inverse = Matrix.Identity(4)
        child.matrix_world = world


@contextmanager
def in_part(f, parent):
    previous = f.parent
    f.parent = None
    initial = set(f.collection.objects[:])
    yield
    attach([child for child in f.collection.objects if child not in initial], parent)
    f.parent = previous


def trim_and_mounts(f):
    chassis_paint = mat("Midnight blue")
    bright = mat("Polished stamped")
    seal = mat("Carbon black")
    ivory = mat("Warm period")
    navy = mat("Blue charcoal")
    studio_parent = dict(
        Hood="Pivot | 03 | Hood",
        Trunk="Pivot | 03 | Deck",
        Door_L="Pivot | 02 | Left door",
        Door_R="Pivot | 02 | Right door",
        SteeringWheel="Pivot | 08 | Steering wheel and column",
    )
    for name, previous in studio_parent.items():
        named(previous).name = name

    with f.part("13 | Swaged edges and detachable trim"):
        for k, (name, position) in HUBS.items():
            wheel = named(f"Pivot | 06 | {k} rolling assembly")
            wheel.name = name
            wheel["mount_axis_blender"] = "+Y"
            cap = grouping(f, f"Hubcap{k}", position)
            attach([cap], wheel)
            rings = [obj for obj in wheel.children if any(word in obj.name for word in (
                     "pressed chrome cover", "turbine vane", "medallion", "center bright ring"))]
            attach(rings, cap)
            # A dark plain wheel and distinct lug heads remain when a cover leaves.
            x, y, z = position
            side = math.copysign(1.0, y)
            with in_part(f, wheel):
                f.cylinder(f"{k} exposed steel wheel disc", (x, y + side * 77, z),
                           (x, y + side * 83, z), 155, navy, 48)
                for i in range(5):
                    a = math.tau * i / 5
                    offset = (x + 68*math.cos(a), z + 68*math.sin(a))
                    f.cylinder(f"{k} lug head {i}", (offset[0], y + side * 81, offset[1]),
                               (offset[0], y + side * 100, offset[1]), 8.5, bright, 6)
        for end, origin in (("Front", (-1189, 0, 401)), ("Rear", (4212, 0, 434))):
            node = grouping(f, "Bumper" + end, origin)
            attach([named(f"{end} wrapped bumper skin"), named(f"{end} stamped bumper molding")], node)
        for side, label, door in ((-1, "Left", "Door_L"), (1, "Right", "Door_R")):
            pivot = (929, side * 926, 914)
            mirror = grouping(f, f"SideMirror{label}", pivot)
            attach([mirror], named(door))
            if label == "Left":
                discard("Left chrome mirror pedestal", "Left chrome mirror head",
                        "Left mirror dark gasket", "Left mirror polished glass")
            with in_part(f, mirror):
                f.box(f"{label} door mirror foot", (929, side * 918, 906),
                      (94, 52, 24), bright, 10)
                f.tube(f"{label} swaged mirror arm", [pivot, (934, side * 978, 944),
                       (943, side * 1025, 949)], 12, bright, smooth=True)
                f.box(f"{label} tapered mirror shell", (941, side * 1044, 954),
                      (65, 120, 71), bright, 19)
                f.box(f"{label} mirror perimeter seal", (969, side * 1044, 953),
                      (6, 110, 63), seal, 6)
                f.box(f"{label} mirror optical plate", (974, side * 1044, 953),
                      (4, 104, 56), bright, 6)
        # A painted break and narrow metal edge across each cowl are visible at wheel height.
        for side in (-1, 1):
            f.tube(f"Stainless fender top lip {side}",
                   [(x, side * (outline(x)[0] - 41), outline(x)[1] + 0.7)
                    for x in sample(-1138, 775, 70)], 1.6, bright)
            f.tube(f"Quarter-to-sill accent {side}",
                   [(x, side * (outline(x)[0] - 62), 302 + 15 * ease((x-2200)/524))
                    for x in sample(2161, 2495, 38)], 2.1, bright)
        with in_part(f, named("Hood")):
            for y in (-430, 430):
                f.tube("Hood underside stiffening bead", [(x, y, studio.top_value(x, y/900, "Hood")[2]-38)
                       for x in sample(-1083, 677, 48)], 9, chassis_paint)
            f.box("Hood latch catch", (-1108, 0, 804), (117, 71, 26), bright, 6)
        f.box("Front lower marker optical splitter", (-1190, 0, 366), (33, 114, 19), ivory, 6)


def deck_point(x, side):
    width, belt, _ = outline(x)
    w = width - 136 + 18 * math.sin(math.pi * (x - LID_X[0]) / (LID_X[1] - LID_X[0]))
    hump = 81 * ease((x - 3505) / 680) * gaussian(side, 0.325)
    height = belt + 16 * (1 - side * side) + hump
    return x, side * w, height


def rear_shell(f):
    paint = mat("Midnight blue")
    seal = mat("Carbon black")
    frame = mat("Satin black underbody")
    bright = mat("Polished stamped")
    text = mat("Period dashboard")
    cloth = studio.coat("Trunk charcoal loop carpet", "393D43", 0.94, noise=1500, bump=0.001)
    edge = studio.coat("Trunk binding and cargo lining", "626466", 0.88, noise=1450, bump=0.0006)
    stamp = studio.coat("Trunk inner recessed stamped metal", "294251", 0.48, metal=0.38)
    tool = studio.coat("Jack steel and spare wheel liner", "67686C", 0.62, metal=0.23)
    paper = studio.coat("Warm paper service label", "CFBE99", 0.67, noise=1540, bump=0.0003)

    discard("Deck outer skin", "Deck weather seal -1", "Deck weather seal 1",
            "Deck waterfall | pressed spare profile")
    lid = named("Trunk")
    # The donor's contour is in the closing lid. Stays, trunk floor and sill live in the body.
    with f.part("14 | Formed deck aperture and luggage well"):
        with in_part(f, lid):
            f.grid("Trunk exterior deck pressing", [[deck_point(x, t) for t in sample(-1,1,44)]
                   for x in sample(*LID_X, 80)], paint, solid=2)
            waterfall = []
            for t in sample(-1,1,45):
                x, y, z = deck_point(LID_X[1], t)
                waterfall.append([(x + 17*u*u, y * (1 - 0.012*u), z - u*(z-552))
                                  for u in sample(0,1,17)])
            f.grid("Trunk exterior rolled waterfall", waterfall, paint, solid=2.5)
            f.grid("Trunk rolled inner reinforcement", [[(x, y * 0.96, z-27 - 12*(1-t*t))
                   for t in sample(-1,1,30) for _,y,z in [deck_point(x,t)]]
                   for x in sample(3077,4174,47)], stamp, solid=2)
            f.grid("Trunk inner waterfall lip", [[(x+12, y*0.975, z-17)
                   for x,y,z in row] for row in waterfall], stamp, solid=2)
            for y in (-425, -192, 192, 425):
                f.tube(f"Inner deck ridge {y}", [
                    (x, y * (0.74 + 0.26*math.sin(math.pi * (x-3086)/1060)),
                     deck_point(x,y/820)[2]-45) for x in sample(3086,4144,30)], 9.2, stamp)
            for side in (-1,1):
                f.tube(f"Deck turned edge seam {side}", [
                    (x, y*0.997, z-9) for x in sample(*LID_X,67) for _,y,z in [deck_point(x,side)]],
                    3.2, paint)
                hinge = [(3060,side*643,896),(3080,side*642,875),(3199,side*652,853),(3336,side*661,851)]
                f.tube(f"Trunk curved hinge carrier {side}", hinge, 14, stamp, smooth=True)
                f.box(f"Trunk hinge flange {side}", (3160,side*650,866), (104,55,13), paint, 5)
            f.box("Deck latch striker", (4210, 0, 567), (35,92,31), bright, 8)
            sticker_z = deck_point(3730,0.43)[2]-54
            f.box("Jack instruction card", (3730, 345, sticker_z), (105,179,1.5), paper, 3)
            for i, string in enumerate(("JACK USAGE", "AND STORAGE")):
                label = f.text("Jack card type " + str(i), string, (3755-i*27,345,sticker_z-1.7), 14, frame)
                label.rotation_euler = Matrix(((0,1,0),(1,0,0),(0,0,-1))).to_euler()
        attach([named("Rear plate cavity"), named("Rear plate backing"), named("Rear model mark")], lid)
        # Lipped opening. Continuous outside panels and gasket are body-owned.
        for side in (-1,1):
            strips = []
            for x in sample(*LID_X,67):
                p = deck_point(x, side)
                wide, belt, _ = outline(x)
                strips.append([(x, side*(abs(p[1])+9+(wide-40-abs(p[1])-9)*u),
                                  p[2]+(belt-p[2])*u - 7*math.sin(math.pi*u)) for u in sample(0,1,15)])
            f.grid(f"Fixed deck quarter bridge {side}", strips, paint, solid=3)
            f.tube(f"Trunk gasket side {side}", [(x, y*0.984, z-14)
                   for x in sample(3038,4200,75) for _,y,z in [deck_point(x,side)]], 7, seal)
            f.box(f"Fixed hinge pedestal {side}", (3062,side*646,854), (88,82,63), stamp, 11)
            f.cylinder(f"Trunk hinge pin {side}", (3060,side*615,899),
                       (3060,side*674,899), 9.0, bright, 18)
        f.tube("Trunk front gutter seal", [(3047,y,z-15)
               for t in sample(-1,1,50) for _,y,z in [deck_point(3047,t)]], 7, seal)
        f.tube("Trunk threshold gasket", [(4219,820*t,550+6*(1-t*t)) for t in sample(-1,1,49)], 7.0, seal)
        f.box("Real trunk threshold back panel", (4208,0,495), (70,1705,133), paint, 11)
        f.box("Cargo lock striker receiver", (4178,0,551), (55,138,21), bright, 6)
        f.tube("Polished threshold sweep", [(4189, 839*t,558 + 5*(1-t*t)) for t in sample(-1,1,75)],
               3.3, bright)
        def tub(x, t):
            width = 741 - 158*gaussian(x-3099,258) + 72*gaussian(x-3650,355)
            skirt = 30+20*gaussian(x-3164,263)
            base = 511 - 24*gaussian(x-3824,385)
            return x, width*t, base + skirt*abs(t)**8
        f.grid("Continuous loop carpet cargo floor", [[tub(x,t) for t in sample(-1,1,50)]
               for x in sample(3004,4178,78)], cloth, solid=8)
        for side in (-1,1):
            def wall(x, u):
                _, y, z = tub(x,side)
                _, rim_y, rim_z = deck_point(x,side)
                return x, y + (rim_y-y)*u, z + (rim_z-z-20)*u - 19*math.sin(math.pi*u)
            f.grid(f"Luggage well inner wheelhouse {side}", [
                   [wall(x,u) for u in sample(0,1,25)] for x in sample(3020,4169,58)], cloth, solid=4)
            f.tube(f"Cargo carpet binding {side}", [tub(x,side*.978) for x in sample(3020,4169,53)],
                   2.2, edge)
            f.box(f"Leatherette cargo side wear pad {side}", (3831,side*750,540), (186,56,16), edge, 5)
        f.grid("Cargo forward bulkhead", [[(3012+12*u,y,520 + 367*u) for u in sample(0,1,20)]
               for y in sample(-721,721,34)], cloth, solid=8)
        # Full-size horizontal spare with a pressed hold-down and on-board jack.
        ring = [(253,567),(305,573),(332,601),(336,647),(319,678),(279,691),
                (214,680),(181,659),(177,632),(187,595),(253,567)]
        f.grid("Mounted spare rubber carcass", [[(3447+r*math.cos(a), -183+r*math.sin(a), z)
               for r,z in ring] for a in sample(0, math.tau, 110)], seal)
        f.cylinder("Spare painted steel dish", (3447,-183,600), (3447,-183,662), 176, tool, 72)
        f.cylinder("Spare central hold-down rod", (3447,-183,655), (3447,-183,703), 8, bright, 20)
        f.tube("Spare two-ear retainer", [(3425,-183,697),(3447,-183,702),(3469,-183,697)], 4.9, bright)
        for a in sample(0,math.tau*(9/10),9):
            x, y = 3447+137*math.cos(a), -183+137*math.sin(a)
            f.cylinder("Spare dish vent recess", (x,y,656), (x,y,663), 11.2, frame, 18)
        f.box("Secured bumper-jack rack", (3654,559,550), (533,89,31), frame, 10)
        f.tube("Steel bumper jack", [(3407,570,577),(3921,570,577)], 14, tool)
        f.box("Ratchet lifting head", (3687,570,590), (83,71,51), tool, 8)
        f.box("Black jack base plate", (3974,536,553), (119,115,16), frame, 11)
        f.tube("Trunk jack retainer strap", [(3740,514,558),(3740,542,600),(3740,601,600),
               (3740,623,559)], 5.4, edge)
        f.box("Luggage lamp housing", (3054,420,833), (21,94,40), tool, 5)
        f.box("Luggage lamp ribbed lens", (3066,420,833), (6,75,28), paper, 4)


def cabin_detail(f):
    bright = mat("Polished stamped")
    dark = mat("Recessed charcoal")
    navy = mat("Blue charcoal")
    wood = mat("Burl walnut")
    glyphs = mat("Period dashboard")
    fabric = studio.coat("Blue-gray cloth headliner", "65717E", 0.94, noise=1210, bump=0.00052)
    glass = studio.coat("Mark III transparent safety glass", "ABBCC0", 0.18, clear=0.06)
    alpha = 0.115
    glass.diffuse_color = (*glass.diffuse_color[:3], alpha)
    shader = glass.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Alpha"].default_value = alpha
    shader.inputs["Specular IOR Level"].default_value = 0.19
    glass.surface_render_method = "BLENDED"
    for name in ("Laminated windshield", "Heated backlight", "Side window -1", "Side window 1"):
        sheet = named(name)
        sheet.data.materials.clear()
        sheet.data.materials.append(glass)
        sheet["transparent_glazing"] = True
    # Door glass and seals follow the actual door visual group, leaving fixed surround on the body.
    attach([named("Side window -1")], named("Door_L"))
    attach([named("Side window 1")], named("Door_R"))
    discard("Glove box", "Glove box polished perimeter", "Glove box latch", "Glove box script",
            "Full walnut dash fascia", "Lower dash support")
    with f.part("15 | Cabin enclosure, radio and glovebox"):
        # Recessed dash pocket with its own hinged cover.
        f.box("Driver-section structural dash core", (988, -327, 701),
              (287, 939, 222), navy, 25)
        f.box("Passenger dash lower undertray", (1002, 430, 653), (257, 711, 97), navy, 18)
        f.box("Passenger dash shell top", (1010, 447, 827), (270, 701, 43), navy, 20)
        f.box("Left continuous dash veneer", (1131,-296,771), (13,956,138), wood, 6)
        for y in (144, 754):
            f.box("Veneer over glovebox side jamb", (1130,y,770), (14,47,135), wood, 5)
        f.box("Walnut over glovebox lower strip", (1130,449,711), (14,600,19), wood, 3)
        f.box("Walnut over glovebox upper strip", (1130,449,832), (14,600,18), wood, 3)
        f.box("Glovebox compartment recessed back", (1009,449,769), (19,580,112), dark, 8)
        f.box("Glovebox felt tray base", (1072,449,718), (127,568,12), navy, 5)
        for y in (166, 732):
            f.box("Glovebox enclosure side wall", (1072,y,768), (127,16,108), dark, 5)
        f.box("Glovebox hinge pin", (1140,449,720), (19,565,15), bright, 6)
        glove = grouping(f, "Glovebox", (1139,449,720))
        with in_part(f, glove):
            f.box("Glovebox shaped walnut face", (1137,449,770), (15,556,103), wood, 7)
            f.tube("Glovebox fine chrome surround", studio.ring_rect((1145,449,769),552,104,8),
                   1.8, bright, closed=True)
            f.box("Glovebox latch pull", (1151,450,798), (8,45,18), bright, 3)
            f.text("Passenger continental trim", "C O N T I N E N T A L", (1147,633,742), 14, bright)
            f.box("Interior of the glovebox door", (1127,449,768), (9,543,83), navy, 6)
        for i, (label, y) in enumerate((("HEAT", -173), ("FAN", -12), ("AIR", 137))):
            f.text("Heat controls printed legend", label, (1153,y,621), 9, glyphs)
            f.box(f"Climate rail {i}", (1142,y,611), (18,71,9), dark, 3)
            f.box(f"Chrome climate slider {i}", (1150,y+12-i*11,611), (12,9,17), bright, 3)
        f.text("Pushbutton radio legend", "S E L E C T", (1161,-19,633), 8.2, glyphs)
        f.box("Above-dash perforated speaker bezel", (872,222,860), (102,306,4), dark, 8)
        for i in range(22):
            y = 80+13*i
            f.tube("Above-dash speaker slots", [(829,y,864),(914,y,871)], 0.9, navy)
        f.grid("Interior headliner", [[(x,t*(704+35*math.sin(math.pi * (x-1240)/1270)),
                  1316 + 15*math.sin(math.pi*(x-1240)/1270)-38*abs(t)**3)
                  for t in sample(-1,1,35)] for x in sample(1240,2510,32)], fabric, solid=4)
        for y in (-408,408):
            f.box("Visor with bound cloth edges", (1228,y,1289), (137,491,25), fabric, 12)
        for side in (-1,1):
            f.tube(f"Wrapped inner pillar {side}", [(771,side*811,863),(998,side*773,1070),
                   (1242,side*720,1283)], 11, navy, smooth=True)
            f.tube(f"Upper door buffer {side}", [(1280,side*741,1291),(1610,side*750,1299),
                   (2185,side*751,1296)], 7, dark, smooth=True)


def compact_export(scene):
    curves = [obj for obj in scene.objects if obj.type in {"CURVE", "FONT"}]
    bpy.ops.object.select_all(action="DESELECT")
    for obj in curves:
        obj.data.bevel_resolution = min(1, obj.data.bevel_resolution)
        obj.data.resolution_u = min(4, obj.data.resolution_u)
        obj.select_set(True)
    bpy.context.view_layer.objects.active = curves[0]
    bpy.ops.object.convert(target="MESH")
    for obj in scene.objects:
        eligible = obj.type in {"MESH", "EMPTY"} and obj.name != "Infinite studio floor"
        obj.select_set(eligible)
        if not eligible or obj.type != "MESH":
            continue
        for modifier in obj.modifiers:
            if modifier.type == "BEVEL":
                modifier.segments = min(2, modifier.segments)
        polygons = len(obj.data.polygons)
        if polygons >= 64:
            optimize = obj.modifiers.new("Export surface simplification", "DECIMATE")
            optimize.use_collapse_triangulate = True
            optimize.ratio = 0.15 if polygons >= 1500 else (0.18 if polygons >= 480 else 0.26)


def export_native(f, out):
    scene = f.scene
    asset = [item for item in scene.objects if item.type in {"MESH","CURVE","FONT","EMPTY"}
             and item.name != "Infinite studio floor"]
    exported_root = grouping(f, "MarkIII", (0,0,0))
    attach([item for item in asset if item.parent is None], exported_root)
    # Blender axes x rear, y right, z up. After Blender's Y-up export, world x is right and z rear.
    exported_root.rotation_euler[2] = -math.pi * 0.5
    bpy.context.view_layer.update()
    compact_export(scene)
    bpy.ops.export_scene.gltf(filepath=str(out), export_format="GLB", use_selection=True,
                             export_apply=True, export_yup=True, export_texcoords=True,
                             export_animations=False, export_cameras=False, export_lights=False,
                             export_extras=True)
    exported_root.rotation_euler[2] = 0
    bpy.context.view_layer.update()
    for item in scene.objects:
        item.select_set(False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--phase", choices=("all","build","render"), default="all")
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--views", nargs="+", default=("exterior","cabin","trunk"))
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    stage = out/"MarkIII.blend"
    if args.phase != "render":
        bpy.ops.wm.open_mainfile(filepath=str(SOURCE/"mark-iii.blend"))
        scene = bpy.context.scene
        f = Fabric(scene)
        trim_and_mounts(f)
        rear_shell(f)
        cabin_detail(f)
        with f.part("16 | Articulated asset and cameras"):
            studio.add_camera(f, "Trunk review", (6480,-2450,2390), (3600,-90,984), 42)
            studio.add_camera(f, "Open glovebox review", (1905,737,1170), (1070,360,732), 29)
            bpy.context.preferences.filepaths.save_version = 0
            scene.camera = named("Matched front")
            bpy.ops.wm.save_as_mainfile(filepath=str(stage))
            export_native(f, out/"MarkIII.glb")
        if args.phase == "all":
            bpy.ops.wm.open_mainfile(filepath=str(stage))
            scene = bpy.context.scene
    if args.phase == "build":
        return
    if args.phase == "render":
        bpy.ops.wm.open_mainfile(filepath=str(stage))
        scene = bpy.context.scene

    studio.configure(scene, args)
    views = {
        "exterior": ("Matched front", 2.0),
        "rear": ("Matched rear", 2.0),
        "cabin": ("Beauty cabin", 1.78),
        "driver": ("Matched driver", 1.78),
        "trunk": ("Trunk review", 1.55),
        "glovebox": ("Open glovebox review", 1.6),
    }
    for view in args.views:
        cam, aspect = views[view]
        named("Trunk").rotation_euler[1] = math.radians(-61 if view == "trunk" else 0)
        named("Glovebox").rotation_euler[1] = math.radians(67 if view == "glovebox" else 0)
        for name in ("Windshield and instrument bounce", "Interior rim"):
            named(name).hide_render = view not in {"cabin","driver","glovebox"}
        lamp = named("Low bounce | Camera side")
        lamp.hide_render = view == "trunk"
        scene.camera = named(cam)
        scene.render.resolution_y = round(args.width/aspect)
        scene.render.filepath = str(out/f"{view}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
