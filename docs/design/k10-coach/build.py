"""Second coachwork pass. Helpers and matched cameras from ../k10-polish/build.py."""
import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector, Matrix

OUT = Path(__file__).resolve().parent
REVIEW = OUT.parent / "k10-polish" / "K10.blend"
BLENDER_ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
parser = argparse.ArgumentParser()
parser.add_argument("--phase", choices=("assets", "render", "before", "all"), default="all")
parser.add_argument("--size", type=int, default=1480)
parser.add_argument("--engine", choices=("cycles","eevee"), default="cycles")
parser.add_argument("--shots", default="front,cockpit,rear,wheel,radio,open_cab")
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
def adopt(child, root):
    pose=child.matrix_world.copy()
    child.parent=root
    child.matrix_world=pose

def shape(name,verts,faces,mat,smooth=True,where=None,bevel=0):
    # Replace geometry while keeping object names and local origins.
    obj=bpy.data.objects.get(name)
    if obj is None:
        obj=raw(name,verts,faces,mat,mm,smooth)
    else:
        obj.modifiers.clear()
        data=bpy.data.meshes.new(name)
        data.from_pydata([mm(p) for p in verts],[],faces)
        data.validate()
        data.update()
        obj.data=data
        data.materials.append(mat)
        for f in data.polygons:f.use_smooth=smooth
    obj.matrix_world=Matrix.Translation(mm(where or (0,0,0)))
    return round_edges(obj,bevel,1)

def revolve(name,center,profile,mat,s,n=72):
    verts=[];faces=[]
    for r,y in profile:
        verts.extend([(r*math.sin(a),s*y,r*math.cos(a)) for a in [math.tau*i/n for i in range(n)]])
    for j in range(len(profile)-1):
        for i in range(n):
            a=j*n+i;b=j*n+(i+1)%n
            f=(a,b,b+n,a+n)
            faces.append(f[::-1] if s>0 else f)
    return shape(name,verts,faces,mat,True,center)

def lug(name,center,angle,parts,mat):
    # Each footprint is an independent angular polygon. The crown tapers into the sidewall.
    verts=[];faces=[]
    for path in parts:
        base=len(verts);cnt=len(path)
        winding=sum(a*d-b*c for (a,b),(c,d) in zip(path,path[1:]+path[:1]))
        if winding<0:path=path[::-1]
        for depth in [23,0]:
            for t,y in path:
                r=444.5-6*(y/153)**2-15*(y/153)**8-depth
                a=angle+t/444.5
                verts.append((math.sin(a)*r,y,math.cos(a)*r))
        faces.append(tuple(reversed(range(base,base+cnt))))
        faces.append(tuple(range(base+cnt,base+2*cnt)))
        for i in range(cnt):
            a=base+i;b=base+(i+1)%cnt
            faces.append((a,b,b+cnt,a+cnt))
    return shape(name,verts,faces,mat,False,center,1.55)

def design():
    global scene,collection,parent
    bpy.ops.wm.open_mainfile(filepath=str(REVIEW))
    scene=bpy.context.scene
    objects=bpy.data.objects
    mat=bpy.data.materials
    paint=mat['Aqua • clearcoat over pigmented base']
    cream=mat['Almond • two-tone acrylic']
    bright=mat['Bright anodized aluminum']
    chrome=mat['Plated bumper']
    rubber=mat['All terrain rubber']
    seal=mat['EPDM gaskets']
    tread=mat['Exposed tread blocks']
    dash=mat['Chocolate dashboard vinyl']
    black=mat['Dark textured ABS']
    amber=mat['Amber reflector']
    saddle=mat['Saddle seat vinyl']
    fabric=mat['Woven saddle seat insert']
    stitch=mat['Tan welt and thread']
    ivory=mat['Warm gauge numerals']
    dark=material("Deep grille and painted recess",(.006,.009,.011),.13,.53)
    bead=material("Molded sidewall relief",(.026,.031,.035),0,.69,noise=100)
    aluminum=material("Machined forged rim",(.45,.47,.46),.82,.255,.22)
    alloy=material("Dished cast centers",(.122,.144,.16),.68,.32)
    letter=material("Buffed ivory rubber",(.49,.46,.37),0,.79)
    bodyshade=material("Shadowed aqua undercuts",(.022,.093,.111),.32,.37)
    group("15 • Radial carcasses, forged wheels, caps")
    def indexed(prefix,index):return prefix+(f'.{index:03}' if index else '')
    for x,ax in [(0,'F'),(WHEELBASE,'R')]:
        for s,k in [(-1,'L'),(1,'R')]:
            prefix=ax+k+'.'
            center=(x,s*WHEEL_Y,WHEEL_Z)
            # Positive lateral ordinate faces outboard. Follow the section from outer bead over crown.
            section=[(212,125),(225,135),(242,137),(263,145),(283,152),(314,158),(345,159),(365,157),(387,154),(403,150),(416,141),(421,129),(425,107),(427,81),(428,47),(429,0)]
            revolve(prefix+'tyre',center,section+[(r,-y) for r,y in section[-2::-1]]+[(204,-112),(204,112),(212,125)],rubber,s,96)
            revolve(prefix+'sidewall',center,[(265,145),(268,150),(279,154),(291,155),(299,154)],bead,s)
            for j,(r,off) in enumerate([(236,140),(252,143),(305,158),(374,157),(389,154)]):
                revolve(indexed(prefix+'wheel_face_ring',j),center,[(r-3,off-1),(r-1,off+2),(r+1,off+2),(r+3,off-1)],bead,s,60)
            for i in range(40):
                a=i*math.tau/40
                paths=[]
                for sign in [-1,1]:
                    shift=sign*(10 if i%2 else 7)
                    for points in [[(-23,4),(9,4),(20,20),(3,25),(-3,17),(-19,21)],
                                   [(-17,28),(0,27),(19,23),(27,64),(9,79),(-11,72),(-24,46),(-7,43)]]:
                        paths.append([(t+shift,y*sign) for t,y in points])
                lug(indexed(prefix+'tread',i),center,a,paths,tread)
            for i in range(38):
                for j,side in enumerate([-1,1]):
                    edge=154 if (i+j)%2==0 else 146
                    path=[(-29,90),(-5,78),(19,88),(24,111),(8,115),(24,120),(21,edge),(-19,edge),(-25,122),(-13,112)]
                    lug(indexed(prefix+'wheel_shoulder_tread',2*i+j),center,(i+side*.21)*math.tau/38,[[(t,y*side) for t,y in path]],bead)
            revolve(prefix+'lip',center,[(194,126),(195,151),(207,165),(216,166),(221,161),(221,154),(214,144),(212,132),(211,-129),(218,-137),(216,-145),(203,-146),(199,-133),(193,126)],aluminum,s)
            revolve(prefix+'wheel',center,[(45,146),(94,146),(103,148),(111,142),(118,126),(128,116),(160,106),(174,106),(180,112),(193,149),(205,156),(207,151),(199,131),(187,95),(180,91),(113,92),(89,102),(45,128)],alloy,s)
            revolve(prefix+'hub',center,[(1,173),(50,173),(58,170),(64,155),(71,153),(102,154),(108,151),(111,144),(100,142),(1,142)],aluminum,s)
            for i in range(8):
                a=i*math.pi/4
                v=(x+153*math.cos(a),s*(WHEEL_Y+114),WHEEL_Z+153*math.sin(a))
                rim=revolve(indexed(prefix+'vent',i),v,[(.02,6),(22,6),(25,7),(26,11),(27,11),(28,3)],dark,s,28)
                rim.data.materials.append(aluminum)
                for f in list(rim.data.polygons)[84:]:f.material_index=1
            for i in range(6):
                a=(i+.5)*math.tau/6
                p=(x+82*math.cos(a),s*(WHEEL_Y+154),WHEEL_Z+82*math.sin(a))
                revolve(indexed(prefix+'wheel_lug_pocket',i),p,[(1,2),(16,2),(19,1),(20,-3)],dark,s,24)
                nut=revolve(indexed(prefix+'wheel_nut',i),p,[(1,19),(9,19),(13,15),(13,4),(15,2),(15,0)],bright,s,6)
                for f in nut.data.polygons:f.use_smooth=False
            caproot=place(bpy.data.objects.new('Hubcap'+ax+k,None),'Hubcap'+ax+k)
            caproot.location=mm((x,s*(WHEEL_Y+184),WHEEL_Z))
            caproot.empty_display_size=.045
            bpy.context.view_layer.update()
            cap=revolve(prefix+'cap.001',center,[(1,189),(35,189),(42,194),(49,192),(53,187),(54,156),(53,151)],chrome,s,56)
            adopt(cap,caproot)
            parent=caproot
            revolve(prefix+'wheel_cap_lock',center,[(1,193),(32,193),(36,191),(40,186)],dark,s,48)
            revolve(prefix+'wheel_cap_telltale',center,[(21,193),(22,195),(28,195),(29,193)],amber if ax=='F' else bright,s,48)
            box(prefix+'wheel_cap_selector',(x,s*(WHEEL_Y+196),WHEEL_Z),(52,9,13),aluminum,4,mm).rotation_euler.y=.5
            parent=None
            for label,angle in [('ALL  TERRAIN',0),('35  X  12.50  R17',math.pi)]:
                o=text(prefix+'wheel_lettering',label,(0,0,0),34,letter,(0,0,0))
                o.rotation_euler=(0,0,0)
                for v in o.data.vertices:
                    xx,yy,zz=v.co*1000
                    a=angle-s*xx/337
                    r=337+yy
                    v.co=mm((r*math.sin(a),s*(160.8+zz),r*math.cos(a)))
                o.location=mm(center)
            for i in range(44):
                a=i*math.tau/44
                if abs(math.sin(a))<.53:continue
                line(prefix+'wheel_side_ridge',[(x+r*math.sin(a+d),s*(WHEEL_Y+b),WHEEL_Z+r*math.cos(a+d)) for r,d,b in [(311,0,158),(345,.03,160),(368,.036,157)]],1.35,bead,mm,True)

    group("16 • Formed panels and glazing")
    glass=mat["Faint gray-green safety glass"]
    glass.surface_render_method='BLENDED'
    glass.use_backface_culling=False
    glass.diffuse_color=(.18,.32,.34,.2)
    bs=glass.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Alpha"].default_value=.2
    bs.inputs["Base Color"].default_value=(.18,.32,.34,1.)
    bs.inputs["Roughness"].default_value=.1
    for o in list(scene.objects):
        if o.name.startswith("Glass_"):o.modifiers.clear()
    for s,k in [(-1,'L'),(1,'R')]:
        root=objects['Door_'+k]
        name='SideMirror'+('Left' if s<0 else 'Right')
        mirror=place(bpy.data.objects.new(name,None),name)
        mirror.empty_display_size=.05
        mirror.location=body((795,s*955,1280))
        bpy.context.view_layer.update()
        adopt(mirror,root)
        bpy.context.view_layer.update()
        for obj in list(objects):
            if obj.name.startswith(k+'_mirror'):adopt(obj,mirror)
        parent=mirror
        box(k+'_mirror_collar',(795,s*962,1279),(119,28,46),seal,12)
        box(k+'_mirror_backplate',(847,s*1086,1412),(9,123,151),seal,9)
        parent=None
        # Crown the wheel surrounds and round away sharp corners of the early polygonal apertures.
        for panel,axle in [('_pressed_fender',0),('_bed_quarter',WHEELBASE)]:
            def bevel_arch(d):
                if d<318:return 0
                if d>469:return 0
                return -25*math.exp(-((d-391)/34)**2)
            for suffix in ['', '_arch_return', '_arch_bead']:
                o=objects[k+panel+suffix]
                for v in o.data.vertices:
                    x,y,z=v.co*1000;z-=RISE
                    d=abs(x-axle)
                    arch=max(505,843+38*(1-(d/391)**2) if d<=391 else 843-(d-391)*2.15)
                    v.co.z+=bevel_arch(d)*.001*max(0,1-abs(z-arch)/152)
                    v.co.y+=s*.016*math.exp(-((z-arch-28)/67)**2)*max(0,min(1,(578-d)/72))
            rows=[]
            for x in sample(-539,539,100):
                d=abs(x)
                z=(843+38*(1-(d/391)**2) if d<=391 else 843-(d-391)*2.15)+bevel_arch(d)
                y=979+(z-623)*.087
                rows.append([(axle+x,s*(y-36),z+3),(axle+x,s*(y-16),z+1),(axle+x,s*(y-4),z+6),(axle+x,s*(y-7),z+13)])
            patch(k+panel+'_rolled_lip',rows,bright,flip=(s>0),thickness=1)
            patch(k+panel+'_inner_apron',[[(axle+x,s*957,z+16),(axle+x,s*904,z+58),(axle+x,s*687,z+91),(axle+x,s*637,z+28)] for row in rows for x,_,z in [(row[0][0]-axle,0,row[0][2])]],bodyshade,thickness=2)
        for label in ['_pressed_fender','_door_skin','_cab_corner','_bed_quarter']:
            o=objects[k+label]
            for v in o.data.vertices:
                z=v.co.z*1000-RISE
                v.co.y+=s*.010*math.exp(-((z-1012)/50)**2)-s*.013*math.exp(-((z-626)/61)**2)
        for lo,hi,name in [(-688,608,'nose'),(633,1699,'door'),(1725,1901,'cab'),(1960,3971,'bed')]:
            if name=='door':parent=root
            pts=[(x,s*(998-19*max(0,(-535-x)/240)**2-7*max(0,(x-3820)/210)**2),1106) for x in sample(lo,hi,28)]
            line(k+'_'+name+'_inlay',pts,5.6,black,mesh=True)
            line(k+'_'+name+'_chrome_edge',[(x,y,z+5) for x,y,z in pts],2.3,bright,mesh=True)
            parent=None
        # Fill the long crease from lamp arch into the hood and windshield header.
        rows=[]
        for x in sample(-775,608,64):
            t=(x+789)/1352
            width=884+40*math.sin(math.pi*t)
            low=1289+max(-27,(x+250)*.039)
            high=1250+57*math.sin(t*1.51)-15
            rows.append([(x,s*(width+3),high-15),(x,s*(width+4),high+1),(x,s*(width+14),high+5),(x,s*944,low+4),(x,s*959,low-1),(x,s*972,low-16)])
        patch(k+'_quarter_crown',rows,paint,flip=s>0,thickness=2)
        line(k+'_hood_gap',[(x,y,z+1) for x,y,z in [r[1] for r in rows]],2,seal,mesh=True)
        patch(k+'_A_pillar', [[(611+333*t,s*(914-93*t),1295+504*t),(618+335*t,s*(938-110*t),1290+510*t),(649+305*t,s*(958-114*t),1283+515*t)] for t in sample(0,1,18)],paint,thickness=4)
        patch(k+'_cantrail',[[(x,s*(824+55*math.sin(math.pi*t)**.62),1864.36-26-34*abs(2*t-1)**4),(x,s*(832+59*math.sin(math.pi*t)**.62),1821-19*abs(2*t-1)**4),(x,s*843,1793)] for t in sample(0,1,42) for x in [940+968*t]],paint,thickness=2)
        line(k+'_rubber_belt',[(x,s*949,1303) for x in sample(654,1703,12)],9,seal,mesh=True)
        for j in range(2):
            z=981+165*j
            box(k+'_lamp_retainer',(-846,s*801,z),(16,284,124),aluminum,11)
            box(k+'_lamp_dark_bead',(-848,s*801,z),(13,276,116),dark,8)
            for off in [-94,-48,0,48,94]:
                line(k+'_lamp_flute',[(-855.7,s*801+off,z-44),(-856,s*801+off,z+44)],1.7,bright,mesh=True)
        box(k+'_turn_bezel',(-827,s*801,830),(27,268,60),bright,10)
        box(k+'_bumper_return',(-758,s*976,694),(156,54,121),chrome,23)
        for y in [441,697,891]:
            tube(k+'_bumper_carriage_bolt',(-855,s*y,673),(-860,s*y,673),9,bright,16)
    for x,z,name,width in [(941,1796,'Windshield_header',822),(1885,1784,'Backlight_header',803)]:
        patch(name,[[(x,y,z),(x+(-5 if x<1000 else 9),y,z+16),(x+(6 if x<1000 else -5),y,1832-26*abs(y/824)**4)] for y in sample(-width,width,48)],paint,thickness=3)
    # Pressed hood shoulders and deeper curved center panel.
    parent=objects['Hood']
    for label in ['Hood_skin','Hood_leading_closed_return','Hood_trailing_closed_return','Hood_fold','Hood_fold.001']:
        for v in objects[label].data.vertices:
            x,y,z=v.co*1000
            f=min(1,max(0,(x+789)/1352))
            v.co.z+=.025*math.sin(math.pi*f)**.75*math.exp(-(abs(y)/510)**8)
    for s,k in [(-1,'L'),(1,'R')]:
        line('Hood_'+k+'_crease',[(x,s*(590+46*t),1250+57*math.sin(t*1.51)+15) for t in sample(0,1,44) for x in [-789+1352*t]],2.5,paint,mesh=True)
    parent=None
    for o in list(objects):
        if o.name.startswith('Grille_horizontal_bar') or o.name.startswith('Grille_center_bar'):
            for v in o.data.vertices:
                if v.co.z<0:v.co.x+=.004
    box("Grille_shadow",(-840,0,1050),(6,1205,295),dark,3)
    box("Front_air_dam",(-795,0,606),(61,1777,66),black,15)
    for s in [-1,1]:
        box("Air_dam_slot",(-826,s*379,607),(7,455,29),dark,5)
        for i in range(6):
            box("Intake_vane",(-831,s*(197+72*i),606),(10,6,30),alloy,2)

    # The original hidden full-width pan pierced the inner tire at max cross-axle.
    # Terminate it at the inner feet of the wheel tubs and fill the four ends only.
    for v in objects['Bed_floor_pan'].data.vertices:
        v.co.y *= 1270/1651
    for k,s in [('L',-1),('R',1)]:
        for x0,x1 in [(1978.86,WHEELBASE-520),(WHEELBASE+520,3965.14)]:
            box(k+'_floor_wing',((x0+x1)/2,s*730.25,797),(x1-x0,190.5,35),mat['Bed steel • scuffed graphite'],3)
    # Bed-side rolled rear flange, lockable filler, twin slide tracks and cab hem.
    for s,k in [(-1,"L"),(1,"R")]:
        box(k+"_cab_hem",(1894,s*907,920),(48,111,696),bodyshade,17)
        box(k+"_bed_hem",(1974,s*899,966),(35,128,632),paint,14)
        for z in [865,903]:
            box(k+"_tailgate_hinge",(4005,s*799,z),(42,69,27),bright,8)
        for x in [2038,2984,3903]:
            box(k+"_stake_recess",(x,s*903,1321),(79,48,8),dark,4)
        for z in [1318,1784]:
            box(k+"_rear_window_track",(1916 if z==1318 else 1885,s*398,z),(22,794,17),seal,6)
    box("Fuel_door_gasket",(2287,-1006,965),(165,13,117),dark,7)
    box("Fuel_door",(2287,-1013,965),(157,14,109),paint,7)
    box("Fuel_pull",(2350,-1021,969),(11,7,38),bodyshade,3)
    group("17 • Instrument faces, seat pleats and glovebox")
    orientation=(math.pi/2,0,math.pi/2)
    veneer=material('Walnut instrument fascia',(.135,.053,.02),.06,.35,.18)
    box('Glovebox_reveal',(1066,530,1107),(15,505,173),dark,8)
    box('Glovebox_pad',(1072,530,1107),(14,485,155),saddle,6)
    box('Glovebox_inlay',(1080,530,1140),(9,465,39),veneer,4)
    box('Glovebox_trim',(1084,530,1161),(7,467,4),bright,2)
    box('Glovebox_catch',(1088,527,1139),(13,72,25),chrome,5)
    tube('Glovebox_keyhole',(1094,528,1138),(1098,528,1138),7,black,20)
    text('Glovebox_badge','S I L V E R A D O',(1086,691,1140),12,ivory,orientation)
    for y in [337,721]:
        tube('Glovebox_hinge',(1080,y-27,1029),(1080,y+27,1029),5,alloy)
    box('Radio_satin_bezel',(1097,113,1133),(12,226,63),bright,6)
    box('Radio_dial_shadow',(1103,113,1133),(7,217,56),dark,3)
    box('Radio_frequency_band',(1107,113,1145),(4,137,24),bodyshade,2)
    for i in range(29):
        box('Radio_index',(1110,50+4.5*i,1139),(1.6,.65,6 if i%4==0 else 3),ivory,.28)
    text('Radio_numerals','88   92   96   100   104   108',(1111,113,1149),9,ivory,orientation)
    box('Radio_pointer',(1113,127,1144),(2,1.5,20),amber,.7)
    for y in [26,200]:
        tube('Radio_knurled_band',(1110,y,1138),(1118,y,1138),14,aluminum,28)
        tube('Radio_knob_face',(1118,y,1138),(1125,y,1138),11,black,28)
        line('Radio_knob_marker',[(1126,y,1143),(1126,y,1148)],1,ivory,mesh=True)
    for i in range(5):
        box('Radio_key',(1112,69+i*22,1120),(15,17,10),alloy,2)
    text('Heater_scale','COLD          TEMP          HOT      /      DEFROST',(1090,113,1060),9,ivory,orientation)
    for y in [-774,-16,115,772]:
        box('Vent_shadow',(1086,y,1206),(10,86,55),dark,4)
        for z in [1188,1199,1210,1221]:
            box('Vent_vane',(1093,y,z),(8,76,4),alloy,1)
    for s,k in [(-1,'L'),(1,'R')]:
        for i in range(12):
            y0=s*414-276+i*46
            rows=[]
            for v in sample(0,1,17):
                z=942+353*v
                rows.append([(1641+35*v-9*math.sin(math.pi*t)**.6,y0+46*t,z) for t in sample(0,1,6)])
            patch(k+'_pleated_back',rows,fabric,flip=True,thickness=2)
            patch(k+'_pleated_seat',[[(1259+376*v,y0+46*t,917+7*math.sin(math.pi*t)**.62-15*abs(2*v-1)**6) for t in sample(0,1,6)] for v in sample(0,1,16)],fabric,flip=True,thickness=1)
        line(k+'_seat_edge',[(1637+35*v,s*697,945+348*v) for v in sample(0,1,18)],3,stitch,mesh=True)
        line(k+'_lap_belt',[(1577,s*801,903),(1545,s*787,857),(1619,s*776,717)],13,dark,mesh=True)
    tube('Rear_view_stem',(937,0,1764),(1052,0,1672),9,black)
    box('Rear_view_housing',(1063,0,1665),(34,264,70),black,16)
    box('Rear_view_reflector',(1080,0,1665),(6,251,59),aluminum,6)
    box('Key_switch_base',(1194,-384,1181),(32,27,28),alloy,11)
    text('Transmission_pattern','1  3   R',(1183,68,1089),7,ivory,orientation)
    text('Transfer_label','2H  4H  N  4L',(1189,242,932),5,ivory,orientation)
    bpy.context.view_layer.update()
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
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT/"K10.blend"))
    print("K10 asset exported", len(export_objects), "objects")


def studio(before=False):
    global scene
    bpy.ops.wm.open_mainfile(filepath=str(REVIEW if before else OUT/"K10.blend"))
    scene=bpy.context.scene
    if args.engine=="eevee":
        pane=bpy.data.materials.get("Faint gray-green safety glass")
        if pane:
            pane.surface_render_method="BLENDED"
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
        if name not in args.shots.split(","):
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
        scene.render.filepath=str(OUT/(("before_" if before else "")+name+".png"))
        bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(camera,do_unlink=True)

    take("wheel",(-.61,-2.19,.635),(0,-.96,.48),39,1.3)
    take("radio",(1.637,.233,1.543),(1.05,.303,1.357),26,1.68)
    take("front",(-4.75,-6.4,2.92),(1.48,0,1.04),48)
    take("cockpit",(1.669,.412,1.780),(.88,-.30,1.41),22,1.63)
    take("rear",(7.25,-6.4,3.35),(1.68,0,1.03),50)
    take("profile",(1.603,-9,1.0),(1.603,0,1.0),50,1.9,5.6)
    if 'lock' in args.shots.split(','):
        # Neutral spring heights, maximum left rack command. Wheel pose only.
        turn=WHEELBASE/math.tan(math.pi/6)
        for side,sign in [('L',-1),('R',1)]:
            yaw=math.atan(WHEELBASE/(turn+sign*WHEEL_Y))
            center=mm((0,sign*WHEEL_Y,WHEEL_Z))
            pose=Matrix.Translation(center)@Matrix.Rotation(yaw,4,'Z')@Matrix.Translation(-center)
            for ob in scene.objects:
                if ob.name=='HubcapF'+side or (ob.parent is None and ob.name.startswith('F'+side+'.') and
                       (ob.name[3:].startswith('wheel_') or ob.name[3:].split('.')[0] in {'tyre','sidewall','lip','wheel','hub','vent','tread'})):
                    ob.matrix_world=pose@ob.matrix_world
        take("lock",(-2.36,-2.96,1.27),(.1,-.805,.79),44,1.45)
    bpy.data.objects["Door_L"].rotation_euler.z=-1.12
    take("open_cab",(1.86,-2.9,1.79),(1.2,-.12,1.31),40,1.55)
if args.phase in {"assets","all"}:
    design()
if args.phase in {"render","all"}:
    studio()

if args.phase == "before":
    studio(before=True)
