"""Author an original regular-cab short Fleetside exterior and cabin."""
import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

OUT = Path(__file__).resolve().parent
REVIEW = OUT.parent / "k10-review" / "K10703.blend"
BLENDER_ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
parser = argparse.ArgumentParser()
parser.add_argument("--phase", choices=("assets", "render", "before", "all"), default="all")
parser.add_argument("--size", type=int, default=1480)
parser.add_argument("--engine", choices=("cycles","eevee"), default="cycles")
parser.add_argument("--shots", default="front,cockpit,rear,profile,open_cab")
args = parser.parse_args(BLENDER_ARGS)

RISE = 230.15
WHEELBASE = 2984.5
WHEEL_Y = 871.0
WHEEL_Z = 444.5
NOSE = -858.52
TAIL = 4064.0
ROOF = 2094.51
scene = None
collection = None
parent = None


def mm(value):
    return Vector(value) * .001


def body(value):
    x, y, z = value
    return mm((x, y, z + RISE))


def group(name):
    global collection, parent
    collection = bpy.data.collections.new(name)
    scene.collection.children.link(collection)
    parent = None
    return collection


def place(obj, name, mat=None):
    obj.name = name
    for owner in list(obj.users_collection):
        owner.objects.unlink(obj)
    collection.objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    if parent is not None:
        world = obj.matrix_world.copy()
        obj.parent = parent
        obj.matrix_world = world
    return obj


def pivot(name, point):
    global parent
    parent = None
    root = place(bpy.data.objects.new(name, None), name)
    root.empty_display_type = 'PLAIN_AXES'
    root.empty_display_size = .08
    root.location = body(point)
    bpy.context.view_layer.update()
    parent = root
    return root


def material(name, rgb, metallic=0, rough=.45, coat=0, noise=0, alpha=1, glow=None):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb, alpha)
    mat.use_nodes = True
    node = mat.node_tree.nodes.get("Principled BSDF")
    node.inputs["Base Color"].default_value = (*rgb, alpha)
    node.inputs["Metallic"].default_value = metallic
    node.inputs["Roughness"].default_value = rough
    node.inputs["Coat Weight"].default_value = coat
    node.inputs["Coat Roughness"].default_value = .20
    node.inputs["Alpha"].default_value = alpha
    if alpha < 1:
        mat.surface_render_method = "DITHERED"
    if glow is not None:
        node.inputs["Emission Color"].default_value = (*rgb, 1)
        node.inputs["Emission Strength"].default_value = glow
    if noise:
        tex = mat.node_tree.nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = noise
        tex.inputs["Detail"].default_value = 2
        tex.inputs["Roughness"].default_value = .75
        bump = mat.node_tree.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = .17
        bump.inputs["Distance"].default_value = .0008
        mat.node_tree.links.new(tex.outputs["Fac"], bump.inputs["Height"])
        mat.node_tree.links.new(bump.outputs["Normal"], node.inputs["Normal"])
    return mat


def round_edges(obj, radius, segments=3):
    if radius:
        bevel = obj.modifiers.new("Pressed edge radius", "BEVEL")
        bevel.width = radius*.001
        bevel.segments = segments
        bevel.affect = "EDGES"
        for face in obj.data.polygons:
            face.use_smooth = True
        normal = obj.modifiers.new("Face weighted normals", "WEIGHTED_NORMAL")
        normal.keep_sharp = True
        normal.weight = 70
    return obj


def box(name, location, size, mat, bevel=4, transform=body):
    x,y,z = [half*.5 for half in size]
    verts=[(-x,-y,-z),(-x,-y,z),(-x,y,z),(-x,y,-z),
           (x,-y,-z),(x,y,-z),(x,y,z),(x,-y,z)]
    faces=[(0,1,2,3),(4,5,6,7),(0,4,7,1),(3,2,6,5),(0,3,5,4),(1,7,6,2)]
    obj=raw(name,verts,faces,mat,mm,False)
    center=transform(location)
    obj.location=center if parent is None else parent.matrix_world.inverted()@center
    return round_edges(obj,bevel)


def tube(name, start, end, radius, mat, vertices=20, transform=body):
    a,b=transform(start),transform(end)
    axis=b-a
    rotation=axis.to_track_quat("Z","Y")
    ring=[(radius*math.cos(i*math.tau/vertices),radius*math.sin(i*math.tau/vertices))
          for i in range(vertices)]
    verts=[tuple(rotation @ mm((x,y,z))+(a+b)*.5)
           for z in [-500*axis.length,500*axis.length] for x,y in ring]
    faces=[tuple(reversed(range(vertices))),tuple(range(vertices,2*vertices))]
    for i in range(vertices):
        j=(i+1)%vertices
        faces.append((i,j,j+vertices,i+vertices))
    return round_edges(raw(name,verts,faces,mat,Vector),min(3,radius*.22),2)


def line(name, points, radius, mat, transform=body, mesh=False):
    positions=[transform(p) for p in points]
    verts=[]
    count=8
    pose=None
    for i,p in enumerate(positions):
        tangent=(positions[min(len(positions)-1,i+1)]-positions[max(0,i-1)]).normalized()
        if pose is None:
            pose=tangent.to_track_quat("Z","Y") @ Vector((1,0,0))
        a=(pose-tangent*pose.dot(tangent)).normalized()
        if a.length<.5:
            a=tangent.to_track_quat("Z","Y") @ Vector((1,0,0))
        pose=a
        b=tangent.cross(a)
        verts.extend(tuple(p+radius*.001*(math.cos(t)*a+math.sin(t)*b)) for t in
                     [math.tau*j/count for j in range(count)])
    faces=[(i*count+j,i*count+(j+1)%count,(i+1)*count+(j+1)%count,(i+1)*count+j)
           for i in range(len(positions)-1) for j in range(count)]
    return raw(name,verts,faces,mat,Vector)


def raw(name, verts, faces, mat, transform=body, smooth=True, thickness=0, material_ids=(), mats=()):
    data = bpy.data.meshes.new(name)
    data.from_pydata([transform(p) for p in verts], [], faces)
    data.validate()
    data.update()
    obj = place(bpy.data.objects.new(name, data), name, mat)
    for extra in mats:
        data.materials.append(extra)
    for face in data.polygons:
        face.use_smooth = smooth
    for face, index in zip(data.polygons, material_ids):
        face.material_index = index
    if thickness:
        mod = obj.modifiers.new("Sheet returns", "SOLIDIFY")
        mod.thickness = thickness*.001
        mod.offset = -1
        mod.use_quality_normals = True
    return obj


def patch(name, rows, mat, flip=False, transform=body, thickness=0, bands=None, mats=()):
    width = len(rows[0])
    faces = []
    ids = []
    for i in range(len(rows)-1):
        for j in range(width-1):
            a = i*width+j
            face = (a,a+1,a+1+width,a+width)
            faces.append(face[::-1] if flip else face)
            if bands is not None:
                ids.append(bands[j])
    return raw(name, [p for row in rows for p in row], faces, mat, transform, True, thickness, ids, mats)


def sample(lo, hi, n):
    return [lo+(hi-lo)*i/n for i in range(n+1)]


def loop(name, center, r, width, mat, axis="X"):
    x,y,z = center
    points = []
    for a in sample(0, math.tau, 56):
        i, j = r*math.cos(a), r*math.sin(a)
        points.append((x,y+i,z+j) if axis=="X" else (x+i,y,z+j))
    return line(name, points, width, mat, mesh=True)


def text(name, content, loc, size, mat, orientation):
    curve = bpy.data.curves.new(name,'FONT')
    curve.body = content
    curve.align_x = 'CENTER'
    curve.align_y = 'CENTER'
    curve.size = size*.001
    curve.extrude = .00022
    obj = place(bpy.data.objects.new(name, curve), name, mat)
    obj.rotation_euler = orientation
    obj.location = body(loc) if parent is None else parent.matrix_world.inverted() @ body(loc)
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.convert(target='MESH')
    return bpy.context.object


# All authored dimensions are in mm. The Z offset is the reviewed lift.
def arch(dx):
    d = abs(dx)
    if d <= 391:
        return 843+38*(1-(d/391)**2)
    return max(505,843-(d-391)*2.15)


def side_y(x,z,axle):
    stations = [(505,890),(560,931),(623,979),(800,997),(978,1009),
                (1029,1010.92),(1056,1003),(1075,999),(1100,995),
                (1175,991),(1265,978),(1300,960)]
    y = 960
    if z <= 505:
        y = 890
    for (a,p),(b,q) in zip(stations,stations[1:]):
        if a <= z <= b:
            t = (z-a)/(b-a)
            y = p+(q-p)*t
            break
    if x < -535:
        y -= ((-535-x)/240)**2*19
    if x > 3820:
        y -= ((x-3820)/210)**2*7
    if axle is not None and abs(x-axle)<580:
        y += 7*max(0,1-abs(z-arch(x-axle)-22)/55)*max(0,1-(abs(x-axle)/580)**4)
    return y


def side(name, lo, hi, s, top, axle=None):
    rows=[]
    zs=[505,560,623,800,978,1007,1029,1040,1056,1075,1100,1140,1175,1209,1265,1300]
    for x in sample(lo,hi,max(18,int((hi-lo)/23))):
        wheel = arch(x-axle) if axle is not None else 505
        edge = top(x)
        # Keep the stripe above the wheel opening and continuous at panel joins.
        vals=[wheel+(1056-wheel)*(z-505)/551 if z <= 1056
              else 1056+(edge-1056)*(z-1056)/244 for z in zs]
        rows.append([(x,s*side_y(x,z,axle),z) for z in vals])
    patch(name,rows,paint,flip=(s<0),thickness=1.2,
          bands=[0]*7+[2]+[1]*4+[2]+[0]*2,mats=(cream,seal))
    if axle is None:
        return
    lower=[]
    for x in sample(max(lo,axle-548),min(hi,axle+548),65):
        z=arch(x-axle)
        if z<508: continue
        y=side_y(x,z,axle)
        lower.append([(x,s*(y-31),z+3),(x,s*(y-10),z-1),(x,s*(y+1),z+3),(x,s*(y+4),z+11)])
    patch(name+"_arch_return",lower,paint,flip=s>0,thickness=.9)
    line(name+"_arch_bead",[(p[-1][0],p[-1][1],p[-1][2]) for p in lower],2.5,bright,mesh=True)


def uv_glass(name, points, corners, trim=10):
    def interp(c0,c1,t):
        return tuple(a+(b-a)*t for a,b in zip(c0,c1))
    a,b,c,d = points
    # Quad bow follows the opening and blends smoothly to its seal.
    rows=[]
    for t in sample(0,1,16):
        row=[]
        for u in sample(0,1,20):
            p=list(interp(interp(a,b,u),interp(d,c,u),t))
            p[corners[0]]+=corners[1]*math.sin(math.pi*u)*math.sin(math.pi*t)
            row.append(tuple(p))
        rows.append(row)
    patch(name,rows,glass,thickness=1.4)
    loop_points=rows[0]+[r[-1] for r in rows[1:]]+rows[-1][-2::-1]+[r[0] for r in rows[-2::-1]]
    line(name.replace("Glass_","Seal_"),loop_points,trim,seal,mesh=True)


def instrument(name,y,z,r,major=False):
    tube(name+"_barrel",(1020,y,z),(1037,y,z),r+5,dash,36)
    tube(name+"_face",(1037,y,z),(1040,y,z),r,black,40)
    loop(name+"_bezel",(1041,y,z),r+1,2,bright)
    for i in range(13 if major else 8):
        angle=math.radians(226-i*(273/(12 if major else 7)))
        def point(rho):
            return 1044,y+rho*math.cos(angle),z+rho*math.sin(angle)
        line(name+"_tick",[point(r*.91),point(r*(.72 if i%3==0 else .83))],1.35,dial_mark,mesh=True)
    angle=1.8 if major else 1.4
    line(name+"_needle",[(1045,y,z),(1045,y+r*.76*math.cos(angle),z+r*.76*math.sin(angle))],2,needle,mesh=True)
    tube(name+"_hub",(1046,y,z),(1049,y,z),4,black,14)
    if major:
        text(name+"_units","MPH" if y< -500 else "DIESEL",(1043,y,z-23),9,dial_mark,(math.pi/2,0,math.pi/2))


def load_review():
    global scene
    bpy.ops.wm.open_mainfile(filepath=str(REVIEW))
    scene=bpy.context.scene
    bpy.context.preferences.filepaths.save_version=0


def design():
    global paint, cream, seal, bright, glass, dash, black, dial_mark, needle, parent
    load_review()
    # Original parts and names come from the approved mechanical study.
    for coll in list(bpy.data.collections):
        if coll.name[:2] in {"08","09","10","11","12"}:
            for obj in list(coll.objects):
                bpy.data.objects.remove(obj,do_unlink=True)
            bpy.data.collections.remove(coll)
    for obj in list(scene.objects):
        if obj.type in {'CAMERA','LIGHT'}:
            bpy.data.objects.remove(obj,do_unlink=True)
    paint=material("Aqua • clearcoat over pigmented base",(.051,.222,.237),.39,.31,.52)
    cream=material("Almond • two-tone acrylic",(.56,.47,.32),.11,.38,.31)
    seal=material("EPDM gaskets",(.021,.024,.025),0,.71,noise=110)
    bright=material("Bright anodized aluminum",(.52,.56,.60),.86,.26,.08)
    chrome=material("Plated bumper",(.48,.52,.56),.98,.205,.04)
    black=material("Dark textured ABS",(.019,.024,.026),0,.52,noise=115)
    glass=material("Faint gray-green safety glass",(.32,.43,.40),0,.19,coat=.07,alpha=.12)
    glass.node_tree.nodes.get("Principled BSDF").inputs["Specular IOR Level"].default_value=.17
    lamp=material("Clear ribbed lamp optics",(.71,.82,.89),.18,.24,.25,glow=.10)
    amber=material("Amber reflector",(.86,.205,.018),.1,.25,.3,glow=.08)
    red=material("Red rear optics",(.51,.024,.019),.2,.24,.38,glow=.08)
    white=material("Reverse lamp lens",(.61,.66,.55),.15,.26,.3)
    metal=material("Bed steel • scuffed graphite",(.058,.073,.075),.44,.54,noise=28)
    wheelmat=material("Satin utility wheel powdercoat",(.25,.28,.29),.66,.31)
    rub=material("All terrain rubber",(.009,.010,.011),0,.77,noise=120)
    tread=material("Exposed tread blocks",(.015,.017,.019),0,.84,noise=104)
    dash=material("Chocolate dashboard vinyl",(.090,.056,.035),0,.56,noise=85)
    vinyl=material("Saddle seat vinyl",(.283,.143,.081),0,.43,.05,noise=110)
    fabric=material("Woven saddle seat insert",(.331,.205,.113),0,.79,noise=160)
    carpet=material("Floor loop carpet",(.091,.054,.029),0,.91,noise=140)
    stitch=material("Tan welt and thread",(.57,.35,.16),0,.74)
    headliner=material("Perforated light headliner",(.44,.35,.26),0,.9,noise=144)
    dial_mark=material("Warm gauge numerals",(.76,.73,.55),0,.43,glow=.13)
    needle=material("Instrument needle",(.88,.206,.047),0,.45,glow=.10)

    for coll in scene.collection.children:
        if coll.name[:2] not in {f"0{i}" for i in range(1,8)}: continue
        for obj in coll.objects:
            if obj.type!='MESH': continue
            rgb=tuple(obj.color)[:3]
            mat=metal if max(rgb)<.48 else wheelmat
            if coll.name.startswith("06"):
                if any(k in obj.name for k in ("barrel","reservoir","tower","rib","gusset")):
                    mat=material("Coated "+obj.name,rgb,.47,.28,.25)
                elif "rod" in obj.name:
                    mat=chrome
            if coll.name.startswith("07"):
                mat=rub if any(k in obj.name for k in ("tyre","sidewall","tread","vent")) else wheelmat
            obj.data.materials.clear()
            obj.data.materials.append(mat)

    group("08 • Shaped body, edges and closures")
    for s,k in [(-1,"L"),(1,"R")]:
        side(k+"_pressed_fender",-777,615,s,lambda x:1289+max(-27,(x+250)*.039),0)
        side(k+"_cab_corner",1717,1917.70,s,lambda x:1300-2*((x-1717)/200)**2)
        pivot("Door_"+k,(635,s*937,1204))
        side(k+"_door_skin",625,1707,s,lambda x:1300-6*((x-900)/900)**2)
        for z,h,material_ in [(1113,33,bright),(806,13,black)]:
            line(k+"_door_trim_"+str(z),[(x,s*(side_y(x,z,None)+2),z) for x in sample(642,1687,20)],h*.24,material_,mesh=True)
        box(k+"_handle_recess",(1586,s*999,1184),(144,12,40),black,13)
        box(k+"_handle",(1590,s*1008,1188),(120,18,21),chrome,8)
        tube(k+"_lock",(1648,s*998,1150),(1648,s*1009,1150),7,bright,12)
        # Door frame, vent and tapered belt-side glass.
        low,high=(647,s*958,1283),(1704,s*950,1283)
        rear,front=(1704,s*839,1803),(953,s*823,1790)
        line(k+"_upper_door_frame",[low,front,rear,high,low],14,paint,mesh=True)
        uv_glass("Glass_"+k+"_main",[(929,s*945,1306),(1680,s*925,1307),(1679,s*823,1781),(1049,s*822,1779)],(1,s*5),7)
        uv_glass("Glass_"+k+"_vent",[(684,s*942,1306),(904,s*945,1306),(1027,s*824,1777),(961,s*819,1775)],(1,s*3),6)
        line(k+"_vent_divider",[(914,s*943,1309),(1035,s*824,1783)],8,bright,mesh=True)
        tube(k+"_mirror_bracket",(795,s*955,1280),(804,s*1078,1400),12,bright)
        tube(k+"_mirror_lower",(847,s*954,1256),(828,s*1080,1385),7,chrome)
        box(k+"_mirror_housing",(801,s*1086,1412),(92,134,160),chrome,27)
        box(k+"_mirror_face",(846,s*1086,1412),(7,111,139),bright,16)
        box(k+"_door_card",(1182,s*904,966),(990,52,570),vinyl,42)
        box(k+"_door_card_insert",(1169,s*872,1121),(921,7,170),fabric,22)
        for z in [1065,1092,1146,1175]:
            line(k+"_door_card_welt",[(x,s*866,z) for x in [747,921,1439,1583]],2.4,stitch,mesh=True)
        box(k+"_armrest",(1193,s*828,994),(298,103,60),dash,25)
        box(k+"_inside_latch",(1516,s*860,1131),(103,20,36),black,10)
        box(k+"_inside_handle",(1516,s*842,1133),(76,17,13),bright,5)
        tube(k+"_window_crank",(1432,s*865,1016),(1432,s*812,1016),11,chrome)
        tube(k+"_window_crank_arm",(1432,s*813,1016),(1494,s*797,999),7,bright)
        tube(k+"_window_crank_grip",(1494,s*797,999),(1494,s*771,999),13,black)
        parent=None
        line(k+"_sill_channel",[(x,s*947,544) for x in [633,855,1600,1712]],12,bright,mesh=True)
        line(k+"_front_quarter_moulding",[(x,s*(side_y(x,1113,0)+4),1113) for x in sample(-688,599,25)],5,bright,mesh=True)
        line(k+"_pillar_reveal",[(604,s*928,1282),(771,s*870,1547),(947,s*830,1810)],22,paint,mesh=True)
        line(k+"_drip_rail",[(952,s*850,1801),(1040,s*895,1834),(1792,s*909,1830),(1898,s*868,1795)],5,bright,mesh=True)
        patch(k+"_sail",[
            [(1708,s*962,1290),(1810,s*957,1293),(1917.7,s*932,1298)],
            [(1707,s*921,1535),(1812,s*919,1536),(1912,s*906,1541)],
            [(1706,s*850,1798),(1815,s*870,1811),(1885,s*853,1800)]],paint,flip=(s>0),thickness=2)
    group("09 • Roof, cowl and glass")
    roof=[]
    for x in sample(940,1908,37):
        t=(x-940)/(1908-940)
        width=824+55*math.sin(math.pi*t)**.62
        roof.append([(x,width*u,1864.36-26*abs(u)**4-34*abs(2*t-1)**4) for u in sample(-1,1,44)])
    patch("Roof_cap",roof,paint,flip=True,thickness=1.8)
    box("Rear_cab_below_glass",(1877,0,1004),(81,1817,588),paint,35)
    box("Cab_floor_tub",(1266,0,601),(1236,1815,73),metal,36)
    box("Front_bulkhead",(666,0,899),(93,1773,663),metal,30)
    box("Cowl_panel",(618,0,1271),(127,1773,37),paint,18)
    for y in sample(-704,704,27):
        box("Cowl_vent",(624,y,1293),(45,15,3),black,3)
    uv_glass("Glass_windshield",[(614,-916,1295),(614,916,1295),(948,821,1797),(948,-821,1797)],(0,-19),11)
    uv_glass("Glass_sliding_rear",[(1915,-808,1318),(1915,808,1318),(1884,782,1785),(1884,-782,1785)],(0,5),9)
    for y in [-228,234]:
        line("Rear_glass_divider",[(1919,y,1320),(1892,y,1782)],7,seal,mesh=True)
    for y in [-492,255]:
        line("Wiper_arm",[(626,y,1308),(671,y+109,1373),(723,y-96,1460)],5,black,mesh=True)
        line("Wiper_blade",[(715,y-331,1451),(723,y-97,1460),(733,y+95,1472)],7,black,mesh=True)
    box("Headliner_panel",(1443,0,1816),(912,1581,18),headliner,8)
    box("Dome_light",(1629,0,1798),(83,137,16),white,12)
    for s in [-1,1]:
        box("Sunvisor",(1000,s*423,1767),(137,520,39),headliner,15).rotation_euler.y=-.07
    pivot("Hood",(579,0,1296))
    hood_rows=[]
    for x in sample(-789,563,52):
        t=(x+789)/(563+789)
        w=884+40*math.sin(math.pi*t)
        base=1250+57*math.sin(t*1.51)
        hood_rows.append([(x,w*u,base+21*(1-u*u)+16*(1-min(1,abs(u)*1.33))**.53-15*abs(u)**8) for u in sample(-1,1,56)])
    patch("Hood_skin",hood_rows,paint,flip=True,thickness=2)
    for end,label,low in [(0,"leading",1234),(-1,"trailing",1284)]:
        lip=hood_rows[end]
        patch("Hood_"+label+"_closed_return",[
            [(x,y,z) for x,y,z in lip],
            [(x+(3 if end==0 else -3),y,min(low,z-8)) for x,y,z in lip]],
            paint,flip=(end==0),thickness=1.1)
    for s in [-1,1]:
        line("Hood_fold",[(p[0],p[1],p[2]+1) for p in [r[9 if s<0 else -10] for r in hood_rows]],1.2,paint,mesh=True)
    parent=None

    group("10 • Fascias and lamps")
    box("Front_core_support",(-747,0,1032),(76,1952,408),paint,32)
    box("Front_lower_valance",(-764,0,743),(132,1944,140),paint,32)
    box("Front_bumper",((NOSE-713)/2,0,694),(-713-NOSE,2008,126),chrome,24)
    box("Front_bumper_rubber",(-848,0,707),(20,1937,26),black,6)
    box("Front_plate_recess",(-853,0,683),(8,315,73),black,7)
    box("Grille_outer_frame",(-802,0,1054),(48,1268,349),bright,22)
    box("Grille_black_support",(-830,0,1054),(27,1215,303),black,12)
    for i in range(7):
        box("Grille_horizontal_bar",(-848,0,920+44*i),(22,1208,8),bright,3)
    for y in sample(-555,555,19):
        box("Grille_recessed_upright",(-842,y,1053),(10,8,280),wheelmat,1)
    box("Grille_center_bar",(-849,0,1061),(25,1200,29),chrome,5)
    box("Grille_Diesel_plate",(-855,0,1059),(4,112,35),black,4)
    text("Grille_Diesel","D I E S E L",(-858,0,1059),10,dial_mark,(math.pi/2,0,-math.pi/2))
    for s,k in [(-1,"L"),(1,"R")]:
        box(k+"_headlamp_bezel",(-806,s*801,1062),(47,335,344),chrome,26)
        box(k+"_headlamp_recess",(-832,s*801,1064),(25,301,310),black,18)
        for j,z in enumerate((981,1146)):
            box(k+"_headlamp_lens"+str(j),(-848,s*801,z),(15,270,110),lamp,13)
            for y in sample(s*801-115,s*801+115,12):
                line(k+"_lamp_vertical_rib",[(-854,y,z-40),(-855,y,z+40)],1.25,white,mesh=True)
            for dz in [-28,-9,10,28]:
                line(k+"_lamp_horizontal_rib",[(-855,s*801-120,z+dz),(-855,s*801+120,z+dz)],.7,white,mesh=True)
            for yoff in [-144,144]:
                tube("Headlamp_screw",(-853,s*801+yoff,z),(-857,s*801+yoff,z),3,bright)
        box(k+"_turn_lamp",(-833,s*801,830),(27,245,41),amber,7)
        for dy in sample(-105,105,16):
            line(k+"_turn_optics",[(-846,s*801+dy,816),(-846,s*801+dy,844)],.9,amber,mesh=True)
        box(k+"_side_marker",(-721,s*997,1021),(104,18,32),amber,8)

    group("11 • Fleetside box and tailgate")
    for s,k in [(-1,"L"),(1,"R")]:
        side(k+"_bed_quarter",1955,4007,s,lambda x:1302-5*((x-3030)/1100)**2,WHEELBASE)
        line(k+"_bed_side_moulding",[(x,s*(side_y(x,1113,WHEELBASE)+3),1113) for x in sample(1978,3974,45)],5,bright,mesh=True)
        box(k+"_bed_cap",(2970,s*912,1298),(2030,183,39),paint,17)
        box(k+"_bed_cap_pad",(2967,s*909,1318),(2014,140,7),black,3)
        box(k+"_inner_bed_wall",(2974,s*817,1060),(1996,31,451),paint,12)
        tub_rows=[]
        for x in sample(WHEELBASE-520,WHEELBASE+520,24):
            f=max(0,1-((x-WHEELBASE)/525)**2)
            tub_rows.append([(x,s*(635+u*178),816+219*f*(math.sin(math.pi*u)**.51)) for u in sample(0,1,22)])
        patch(k+"_tub",tub_rows,metal,flip=(s>0),thickness=2)
        box(k+"_rear_light_bezel",(4013,s*901,1037),(53,168,358),bright,19)
        box(k+"_rear_light_housing",(4031,s*901,1037),(34,147,334),black,16)
        for z,d,m in [(1116,157,red),(1012,42,white),(926,100,red)]:
            box(k+"_tail_light_lens",(4047,s*901,z),(17,127,d),m,11)
            for p in sample(-53,53,11):
                line(k+"_tail_optic",[(4052,s*901+p,z-d*.37),(4052,s*901+p,z+d*.37)],1.35,m,mesh=True)
        box(k+"_rear_marker",(3901,s*1004,1005),(83,16,36),red,7)
    box("Bed_floor_pan",(2972,0,797),(1986.28,1651,35),metal,7)
    for y in sample(-597,597,22):
        box("Bed_floor_stamped_rib",(2972,y,821),(1953,24,11),metal,5)
    box("Box_headboard",(1961,0,1056),(38,1667,477),paint,9)
    for y in sample(-725,725,10):
        box("Headboard_rib",(1980,y,1050),(14,38,398),paint,10)
    for s in [-1,1]:
        for x in [2044,3884]:
            loop("Tie_down",(x,s*801,890),20,4,bright,axis="Y")
    pivot("Tailgate",(3990,0,822))
    box("Tailgate_skin",(4000,0,1054),(63,1651,462),paint,16)
    box("Tailgate_center_panel",(4032,0,1070),(9,1585,171),cream,10)
    box("Tailgate_handle_recess",(4034,0,1200),(16,188,54),black,12)
    box("Tailgate_pull",(4046,0,1203),(14,128,24),bright,5)
    for y in sample(-700,700,20):
        box("Tailgate_inner_rib",(3964,y,1030),(10,25,336),paint,5)
    text("Tailgate_trim_script","F L E E T S I D E",(4041,0,1070),42,dash,(math.pi/2,0,math.pi/2))
    parent=None
    box("Rear_stamped_bumper",(3985,0,675),(158,1976,135),chrome,25)
    box("Step_pad",(3987,0,743),(117,1716,15),black,6)
    for y in sample(-781,781,38):
        box("Step_pad_rib",(3988,y,751),(78,10,5),rub,2)
    box("Rear_receiver",(3989,0,574),(141,98,96),metal,11)
    box("Rear_receiver_open",(4058,0,574),(7,52,52),black,4)

    group("12 • Upholstery and controls")
    box("Carpet_floor",(1299,0,680),(1142,1741,43),carpet,19)
    box("Tunnel_carpet",(1191,0,719),(945,364,145),carpet,54)
    for s,k in [(-1,"L"),(1,"R")]:
        box(k+"_floor_mat",(1049,s*468,704),(430,397,13),rub,10)
        for y in sample(s*468-183,s*468+183,22):
            box(k+"_mat_rib",(1058,y,713),(384,6,5),rub,2)
        box(k+"_kick_panel",(780,s*820,894),(170,55,365),dash,16)
    box("Dash_steel_lower",(873,0,1021),(338,1745,238),paint,30)
    box("Dash_upper_padding",(862,0,1194),(451,1773,117),dash,43)
    box("Dash_face",(1014,0,1126),(83,1714,247),dash,18)
    box("Instrument_cluster",(1053,-420,1155),(70,770,196),black,21)
    box("Gauge_bezel_lip",(1090,-420,1155),(10,739,172),dash,18)
    # The instrument surfaces are offset to the instrument face, rearward from the dash.
    for name,y,z,r,major in [("Speed", -601,1155,65,True),("Fuel",-434,1155,58,True),
                             ("Temp",-290,1186,28,False),("Oil",-204,1186,28,False),
                             ("Volts",-290,1114,28,False),("Clock",-204,1114,28,False)]:
        before=set(bpy.data.objects)
        instrument(name,y,z,r,major)
        for obj in set(bpy.data.objects)-before:
            obj.location.x+=.064
    box("Passenger_glovebox",(1061,532,1107),(16,486,162),dash,12)
    box("Glove_latch",(1070,525,1143),(12,69,22),bright,8)
    for y in [-774,-16,115,772]:
        box("Dash_vent_bezel",(1073,y,1206),(21,83,55),black,8)
        for z in [1190,1201,1212,1223]:
            box("Dash_vent_louvre",(1084,y,z),(9,69,4),dash,1.5)
    box("AM_FM_and_HVAC",(1074,112,1115),(25,252,161),black,8)
    box("Radio_face",(1092,113,1135),(20,211,51),black,5)
    box("Radio_tuning_scale",(1103,113,1147),(4,132,16),dial_mark,2)
    for y in [26,200]:
        tube("Radio_knob",(1100,y,1138),(1117,y,1138),11,dash,18)
    for y in sample(71,158,5):
        box("Radio_preset_button",(1107,y,1124),(15,12,6),bright,2)
    line("HVAC_travel_slot",[(1090,-4,1084),(1090,229,1084)],2.3,seal,mesh=True)
    for y in [36,174]:
        box("HVAC_slider",(1109,y,1084),(31,18,13),bright,5)
    box("Bench_base",(1504,0,760),(563,1613,120),dash,37)
    box("Bench_saddle_cushion",(1484,0,837),(568,1638,145),vinyl,60)
    box("Bench_back_contour",(1743,0,1118),(176,1651,533),vinyl,69).rotation_euler.y=.10
    for s,k in [(-1,"L"),(1,"R")]:
        box(k+"_cloth_bottom",(1455,s*415,909),(393,628,23),fabric,11)
        box(k+"_cloth_back",(1662,s*413,1119),(31,627,359),fabric,14).rotation_euler.y=.10
        for offset in sample(-276,276,13):
            y=s*414+offset
            line(k+"_seat_bottom_stitch",[(1272,y,917),(1453,y,922),(1639,y,917)],1.05,stitch,mesh=True)
            line(k+"_seat_back_stitch",[(1653,y,959),(1647,y,1099),(1674,y,1258)],1.1,stitch,mesh=True)
        line(k+"_seat_welt",[(1254,s*720,890),(1431,s*808,898),(1695,s*795,891),(1713,s*750,881)],3.6,stitch,mesh=True)
        box(k+"_belt_buckle",(1633,s*135,899),(72,38,50),black,11)
        box(k+"_belt_release",(1633,s*135,925),(40,27,6),red,4)
    tube("Steering_column",(911,-429,996),(1239,-429,1216),27,dash,44)
    wheel_center=(1228,-429,1223)
    steer_ring=[]
    for a in sample(0,math.tau,78):
        steer_ring.append((wheel_center[0]+77*math.sin(a),wheel_center[1]+191*math.cos(a),
                           wheel_center[2]+171*math.sin(a)))
    line("Steering_wheel_rim",steer_ring,14,black,mesh=True)
    box("Steering_horn_pad",(1229,-429,1221),(52,266,64),black,21)
    for dy in [-1,1]:
        tube("Steering_spoke",(1229,-429+dy*92,1221),(1229,-429+dy*179,1221),12,dash)
    text("Horn_diesel","DIESEL",(1256,-429,1221),13,dial_mark,(math.pi/2,0,math.pi/2))
    tube("Turn_indicator_stalk",(1186,-461,1221),(1194,-570,1241),5,bright)
    tube("Turn_indicator_grip",(1194,-570,1241),(1198,-607,1244),8,black)
    for y,k,w in [(-576,"Clutch",59),(-450,"Brake",76),(-320,"Throttle",43)]:
        tube(k+"_pedal_arm",(876,y,926),(938,y,757),9,metal)
        box(k+"_pedal",(951,y,754),(25,w,70),black,7).rotation_euler.y=.24
        for z in [730,742,754,766,778]:
            line(k+"_pedal_step",[(965,y-w*.36,z),(965,y+w*.36,z)],1.7,rub,mesh=True)
    for y,z,name in [(68,1099,"Main_shifter"),(242,948,"Range_shifter")]:
        box(name+"_boot",(1105,y,795),(137,113,68),seal,28)
        for scale in [1,.84,.68,.53]:
            box(name+"_bellows",(1105,y,820+(1-scale)*89),(124*scale,102*scale,18),rub,8)
        line(name+"_lever",[(1104,y,826),(1116,y,884),(1164,y,z-24)],8,bright,mesh=True)
        box(name+"_knob",(1166,y,z-16),(44,46,41),black,17)
    line("Cab_window_welting",[(1900,-792,1314),(1892,0,1317),(1898,792,1314)],11,seal,mesh=True)

    group("13 • Moving wheel refinement")
    # Keep all name contracts. New wheel-detail prefixes map to the same four pose transforms.
    for x,ax in [(0,"F"),(WHEELBASE,"R")]:
        for s,k in [(-1,"L"),(1,"R")]:
            prefix=ax+k
            for i in range(38):
                a=i*math.tau/38
                # Offset shoulders break the circumferential rhythm into a staggered tread.
                for shoulder_side in [-1,1]:
                    angle=a+shoulder_side*.017
                    o=box(prefix+".wheel_shoulder_tread",(x+428*math.sin(angle),s*WHEEL_Y+shoulder_side*129,WHEEL_Z+428*math.cos(angle)),
                          (48,64,19),tread,5,mm)
                    o.rotation_euler.y=angle
            face_y=s*(WHEEL_Y+151)
            # Satin rim, valve, subtle sidewall rings and locking-hub hardware.
            for r in [211,222,306,364,394]:
                pts=[(x+r*math.cos(a),face_y,WHEEL_Z+r*math.sin(a)) for a in sample(0,math.tau,64)]
                line(prefix+".wheel_face_ring",pts,2.1,bright if r<250 else rub,mm,True)
            for i in range(6):
                a=i*math.tau/6
                p=(x+81*math.cos(a),s*(WHEEL_Y+188),WHEEL_Z+81*math.sin(a))
                tube(prefix+".wheel_nut",p,(p[0],p[1]+s*14,p[2]),12,bright,6,mm)
            tube(prefix+".wheel_valve",(x+178,face_y,WHEEL_Z+107),(x+182,face_y+s*19,WHEEL_Z+115),4,seal,12,mm)

    bpy.ops.object.select_all(action="DESELECT")
    export_objects=[o for o in scene.objects if o.type in ("MESH","EMPTY","CURVE")]
    for obj in export_objects:
        obj.select_set(True)
    export_file=OUT/"K10.rebuild.glb"
    bpy.ops.export_scene.gltf(filepath=str(export_file),export_format="GLB",use_selection=True,
                             export_apply=True,export_yup=True,export_animations=False,export_cameras=False,
                             export_lights=False,export_texcoords=False)
    export_file.replace(OUT/"K10.glb")
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT/"K10.blend"))
    print("K10 asset exported", len(export_objects), "objects")


def studio(before=False):
    global scene
    bpy.ops.wm.open_mainfile(filepath=str(REVIEW if before else OUT/"K10.blend"))
    scene=bpy.context.scene
    if not before and args.engine=="eevee":
        pane=bpy.data.materials.get("Faint gray-green safety glass")
        if pane:
            pane.surface_render_method="BLENDED"
    if before:
        study_materials={}
        for obj in scene.objects:
            if obj.type not in {"MESH","CURVE"} or obj.hide_render:
                continue
            rgb=tuple(obj.color)[:3]
            if rgb not in study_materials:
                study_materials[rgb]=material("Study color "+str(len(study_materials)),rgb)
            obj.data.materials.clear()
            obj.data.materials.append(study_materials[rgb])
    group("14 • Studio only")
    floor=material("Studio tarmac gray",(.11,.113,.113),0,.67,noise=22)
    box("Cyclorama",(1480,0,-80),(200000,200000,160),floor,0,mm)
    world=bpy.data.worlds.new("Studio charcoal sky")
    scene.world=world
    world.use_nodes=True
    bg=world.node_tree.nodes.get('Background')
    bg.inputs[0].default_value=(.32,.38,.45,1)
    bg.inputs[1].default_value=.22

    def area(name, loc, look, energy, size, color, size_y):
        light=bpy.data.lights.new(name,'AREA')
        light.energy=energy
        light.shape='RECTANGLE'
        light.size=size
        light.size_y=size_y
        light.color=color
        obj=bpy.data.objects.new(name,light)
        collection.objects.link(obj)
        obj.location=loc
        obj.rotation_euler=(Vector(look)-obj.location).to_track_quat("-Z","Y").to_euler()

    area("Warm long key",(1,-3.9,5.15),(1.2,0,1),2300,6,(1,.91,.80),2.4)
    area("Cool paint rim",(.5,4.15,4.4),(1.5,0,.9),2700,6,(.76,.89,1),2.3)
    area("Front grille card",(-4.0,-.3,2.7),(-.4,0,1),840,3.2,(.9,.95,1),2.5)
    area("Rear fill",(7.7,-2.0,4.1),(3.0,0,1),1050,4.2,(1,.86,.75),2.7)
    area("Interior dash softbox",(1.7,-1.45,2.56),(1.1,-.2,1.43),73,1.8,(1,.88,.72),.95)
    scene.render.engine="CYCLES" if args.engine=="cycles" else "BLENDER_EEVEE"
    scene.cycles.samples=14
    scene.cycles.use_denoising=True
    scene.cycles.max_bounces=6
    scene.cycles.transparent_max_bounces=12
    scene.render.film_transparent=False
    scene.view_settings.view_transform='AgX'
    scene.view_settings.exposure=-.32
    scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_mode='RGB'
    scene.render.resolution_percentage=100

    def take(name, pos, aim, lens, aspect=1.55, ortho=None):
        if not before and name not in args.shots.split(","):
            return
        data=bpy.data.cameras.new(name)
        data.clip_end=2000
        camera=bpy.data.objects.new(name,data)
        collection.objects.link(camera)
        camera.location=pos
        camera.rotation_euler=(Vector(aim)-camera.location).to_track_quat("-Z","Y").to_euler()
        camera.data.lens=lens
        if ortho is not None:
            data.type="ORTHO"
            data.ortho_scale=ortho
        scene.camera=camera
        scene.render.resolution_x=args.size
        scene.render.resolution_y=round(args.size/aspect)
        scene.render.filepath=str(OUT/(name+".png"))
        bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(camera,do_unlink=True)

    if before:
        take("before_front",(-4.75,-6.4,2.92),(1.48,0,1.04),48)
        # Clear the opaque study windshield from the matched inside view.
        for col in scene.collection.children:
            if col.name.startswith("09"):
                col.hide_render=True
        take("before_cockpit",(1.669,.412,1.780),(.88,-.30,1.41),22,1.63)
        return
    take("front",(-4.75,-6.4,2.92),(1.48,0,1.04),48)
    take("cockpit",(1.669,.412,1.780),(.88,-.30,1.41),22,1.63)
    take("rear",(7.25,-6.4,3.35),(1.68,0,1.03),50)
    take("profile",(1.603,-9,1.0),(1.603,0,1.0),50,1.9,5.6)
    bpy.data.objects["Door_L"].rotation_euler.z=-1.12
    take("open_cab",(1.86,-2.9,1.79),(1.2,-.12,1.31),40,1.55)


if args.phase in {"assets","all"}:
    design()
if args.phase in {"render","all"}:
    studio()

if args.phase == "before":
    studio(before=True)
