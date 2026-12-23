"""Blender 5.2 • millimetre inputs • driver at negative Y."""
import bpy as b, math as m, csv
from pathlib import Path
from mathutils import Vector
out = Path(__file__).parent
b.ops.wm.read_factory_settings(use_empty=True)
sc = b.context.scene
sc.unit_settings.length_unit='MILLIMETERS'
sc.render.engine='BLENDER_WORKBENCH'
sh=sc.display.shading
sh.light='STUDIO'
sh.studio_light='paint.sl'
sh.color_type='OBJECT'
sh.show_cavity=True
sh.cavity_type='BOTH'
sh.curvature_ridge_factor=1.1
sh.curvature_valley_factor=1.3
sc.render.film_transparent=True
sc.render.resolution_percentage=100
sc.view_settings.view_transform='Standard'
sc.render.image_settings.color_mode='RGBA'
b.context.preferences.filepaths.save_version=0
clay=(.57,.565,.535)
ash=(.30,.32,.33)
dark=(.045,.052,.06)
glass=(.115,.165,.20)
steel=(.175,.215,.25)
rust=(.78,.22,.066)
gold=(.97,.56,.12)
blue=(.048,.41,.52)
points=[]
def group(name):
    global g
    g=b.data.collections.new(name)
    sc.collection.children.link(g)
    return g
def obj(o,n,c,bevel=0):
    o.name=n
    o.color=(*c,1)
    for col in list(o.users_collection): col.objects.unlink(o)
    g.objects.link(o)
    if bevel:
        md=o.modifiers.new('Edge radius','BEVEL')
        md.width=bevel*.001
        md.segments=3
    return o
def v(p):return Vector(p)*.001
def box(n,p,d,c=clay,e=10):
    b.ops.mesh.primitive_cube_add(size=1,location=v(p))
    o=b.context.object
    for a in o.data.vertices:
        a.co=Vector(i*j*.001 for i,j in zip(a.co,d))
    return obj(o,n,c,e)
def rod(n,a,z,r=24,c=steel):
    axis=v(z)-v(a)
    b.ops.mesh.primitive_cylinder_add(vertices=48,radius=r*.001,depth=axis.length,location=(v(a)+v(z))/2)
    o=b.context.object
    o.rotation_euler=axis.to_track_quat('Z','Y').to_euler()
    return obj(o,n,c,min(5,r*.18))
def link(n,a,z,c=rust,r=23):
    points.append((n,*a,*z))
    return rod(n,a,z,r,c)
def loft(n,rows,c=clay,e=0):
    N=len(rows[0])
    data=b.data.meshes.new(n)
    faces=[list(range(N))[::-1]]
    for j in range(len(rows)-1):
        for i in range(N):
            a=j*N+i
            q=j*N+(i+1)%N
            faces.append([a,q,q+N,a+N])
    faces.append(list(range((len(rows)-1)*N,len(rows)*N)))
    data.from_pydata([v(a) for row in rows for a in row],[],faces)
    return obj(b.data.objects.new(n,data),n,c,e)

# Shared geometry. Suspension uses the raised truck's frame coordinates.
import numpy as np
W,L,R=2984.5,-858.52,4064
T=871
radius=444.5
rise=152.4+radius-366.75
H=1864.36+rise
paint=(.41,.566,.572)
trim=(.82,.79,.68)
tire=(.030,.036,.041)
sides=[(-1,'L'),(1,'R')]
ends=[(0,'F',401,574,1),(W,'R',503,638,-1)]
def ring(n,p,r,t,c):
    b.ops.mesh.primitive_torus_add(major_radius=.001*r,minor_radius=.001*t,location=v(p),
                                  rotation=(m.pi/2,0,0),major_segments=64,minor_segments=10)
    return obj(b.context.object,n,c)
def pin(n,p,r=22,half=55,c=ash):
    x,y,z=p
    return rod(n,(x,y-half,z),(x,y+half,z),r,c)

frame=group('01   Frame and cab mounts')
rails=[(-800,400,830),(-525,400,844),(216,400,845),(795,436,730),
       (1880,436,750),(2380,436,852),(3370,436,852),(3800,436,780),(3990,436,780)]
for s,k in sides:
    loft(k+'.rail',[[(x,s*y+a,z+h) for a,h in [(-38,-72),(38,-72),(38,72),(-38,72)]]
                     for x,y,z in rails],steel,12)
    for x,y,z in [rails[i] for i in [1,3,4,5,6,7]]:
        box(k+'.outrigger',(x,s*(y+77),z),(94,170,72),steel)
        rod(k+'.body_mount',(x,s*(y+140),z+34),(x,s*(y+140),z+116),43,dark)
for x,y,z in [rails[i] for i in (0,2,3,4,5,6,8)]:
    if x in (795,1880):
        drop=225 if x==795 else -85
        for s,k in sides:
            box(k+'.riser',(x,s*(y-60),z-drop/2),(88,86,abs(drop)+38),steel)
        z-=drop
    box('Crossmember',(x,0,z),(101,2*y,116),steel)
power=group('02   Diesel and two-speed transfer')
box('6.2 block',(91,0,955),(740,435,396),ash,49)
for s,k in sides:
    box(k+'.cylinder_bank',(74,s*213,1080),(718,212,266),steel,29).rotation_euler.x=-s*.51
rod('Filter',(125,0,1187),(125,0,1290),201,dark)
rod('Gearbox',(429,0,895),(1010,0,793),143,ash)
box('NP208',(1110,119,759),(294,461,285),ash,62)
rod('Front prop',(1120,224,695),(124,224,radius),44,steel)
rod('Rear prop',(1250,0,729),(W-120,0,radius),47,steel)
axles=group('03   Rigid axles and brakes')
for x,e,y,h,q in ends:
    diff=224 if e=='F' else 0
    rod(e+'.tube',(x,-T,radius),(x,T,radius),57,steel)
    rod(e+'.diff',(x-132,diff,radius),(x+132,diff,radius),161,ash)
    rod(e+'.cover',(x-146*q,diff,radius),(x-129*q,diff,radius),132,steel)
    for s,k in sides:
        pin(e+k+('.disc' if e=='F' else '.drum'),(x,s*(T-112),radius),
            11.86*12.7 if e=='F' else 11.15*12.7,15 if e=='F' else 35,ash)
        if e=='F':
            box('Caliper'+k,(x+109,s*(T-112),radius+42),(90,97,123),rust)
            rod('Knuckle'+k,(x,s*704,357),(x+23,s*698,552),42,steel)
steer=group('04   Push pull and tie rod')
box('Box',(-566,-446,791),(150,170,180),ash)
link('Pitman',(-566,-446,726),(-566,-629,703),blue,35)
link('Drag',(-566,-629,703),(-7,-631,594),blue,22)
link('Steering arm',(-7,-631,594),(0,-704,493),blue,33)
link('Tie',(-156,-689,428),(-156,689,428),blue,21)
for s,k in sides:
    link(k+'.steer',(-156,s*689,428),(0,s*704,454),blue)
    link(k+'.bar_leg',(-343,s*319,687),(-15,s*319,565),ash,16)
    rod(k+'.stabilizer_mount',(-343,s*319,687),(-343,s*400,835),21,ash)
rod('Stabilizer',(-343,-319,687),(-343,319,687),16,ash)

# Leaf kinematics. Each side has a fixed front eye, moving seat and two-circle
# intersection at the rear eye. Endpoint separation sets the rigid axle attitude.
def leaf(h,dz):
    def pt(x,z):return np.array([x,z],float)
    eye=pt(-h,659)
    pivot=pt(h-57,779)
    a=pt(0,541)
    tail=pt(h,659)
    span=np.linalg.norm(a-eye)
    sling=np.linalg.norm(tail-pivot)
    z=541+dz
    seat=pt(-h+m.sqrt(span**2-(z-eye[1])**2),z)
    delta=pivot-seat
    D=np.linalg.norm(delta)
    t=(D*D+span*span-sling*sling)/(2*D)
    normal=pt(delta[1],-delta[0])
    rear=seat+(delta*t+normal*m.sqrt(span**2-t**2))/D
    for u,v0,d in [(eye,seat,span),(rear,seat,span),(pivot,rear,sling)]:
        assert abs(np.linalg.norm(u-v0)-d)<1e-7
    return eye,seat,rear,pivot

def shock(x,s,q,y):
    # stagger rear shocks
    u=q if x==0 else s
    return (x+u*100,s*(y+69),409),(x+u*280,s*(y+22),940 if x==0 else 947)

packs=group('05   Leaves • hangers • shackles')
for x,e,y,h,q in ends:
    for s,k in sides:
        n=e+k
        A,B,C,D=[(x+a,s*y,z) for a,z in leaf(h,0)]
        for a,b0 in [(A,'eye'),(C,'rear_eye'),(D,'pivot')]:
            pin(n+'.'+b0,a,35,52,dark)
            pin(n+'.'+b0+'_bolt',a,17,68,ash)
        for j in [-1,1]:
            link(n+'.shackle'+str(j),(C[0],s*y+j*46,C[2]),(D[0],s*y+j*46,D[2]),rust,21)
        box(n+'.hanger',(A[0],s*y,726),(125,96,134),rust,19)
        box(n+'.rear_anchor',(D[0],s*y,783),(104,153,89),rust)
        points.extend([(n+'.front_half',*A,*B),(n+'.rear_half',*B,*C)])
        for i,r in enumerate([1,.85,.67,.47]+([.33] if e=='R' else [])):
            rows=[]
            for a in range(-18,19):
                f=r*a/18
                z=541+118*f*f-i*10
                rows.append([(x+f*h,s*y+t,z+d) for t,d in [(-34,-4),(34,-4),(34,4),(-34,4)]])
            loft(n+'.leaf'+str(i),rows,steel if i%2==0 else ash,2)
        box(n+'.clamp_plate',(x,s*y,560),(181,139,24),rust,7)
        for dx in [-66,66]:
            for dy in [-48,48]:
                rod(n+'.U_leg',(x+dx,s*y+dy,392),(x+dx,s*y+dy,590),9,ash)
            rod(n+'.U_bridge',(x+dx,s*y-48,392),(x+dx,s*y+48,392),10,ash)
        box(n+'.strike',(x,s*y,579),(120,94,14),ash,5)
        box(n+'.stop_stand',(x,s*(y-22),804),(132,161,65),steel)
        box(n+'.stop',(x,s*y,735),(108,89,98),dark,23)

dampers=group('06   Reservoir dampers and reinforcement')
for x,e,y,h,q in ends:
    for s,k in sides:
        n=e+k
        a,z=shock(x,s,q,y)
        points.append((n+'.shock',*a,*z))
        top=Vector(z)
        base=Vector(a)
        axis=(top-base).normalized()
        pin(n+'.low',a,34,52,ash)
        pin(n+'.high',z,36,59,ash)
        rod(n+'.rod',a,top-264*axis,16,trim)
        rod(n+'.barrel',top-287*axis,z,39,gold)
        rod(n+'.seal',top-293*axis,top-263*axis,43,dark)
        rod(n+'.cap',top-55*axis,top-15*axis,42,steel)
        shift=Vector((0,80*s,0))
        rod(n+'.reservoir',top+shift-226*axis,top+shift-31*axis,29,rust)
        for t in [53,194]:
            rod(n+'.band',top+shift-t*axis,top-t*axis,15,steel)
        rod(n+'.tab',a,(x,s*(y+69),radius),31,rust)
        cx,cy,cz=z
        Y=s*(446 if x==0 else 489)
        loft(n+'.tower', [[(cx+a,Y+w,z0+d) for a,d in
             [(-150,0),(150,0),(136,97),(54,cz-z0+38),(-54,cz-z0+38),(-136,97)]]
             for w,z0 in [(-17,769),(17,769)]],rust,8)
        for dx in [-98,98]:
            pin(n+'.bolt',(cx+dx,Y,823),17,34,ash)
        rod(n+'.gusset',(cx-118,Y+s*24,798),(cx,Y+s*24,cz-25),12,rust)
        rod(n+'.rib',(cx+118,Y+s*24,798),(cx,Y+s*24,cz-25),12,rust)

wheels=group('07   35 inch package')
corners={}
for x,e,y,h,q in ends:
    for s,k in sides:
        n=e+k
        start=len(wheels.objects)
        def disk(label,offset,width,r,c):
            return pin(n+'.'+label,(x,s*(T+offset),radius),r,width/2,c)
        disk('tyre',0,302,430,tire).modifiers[0].width=.056
        ring(n+'.sidewall',(x,s*(T+118),radius),326,39,tire)
        ring(n+'.lip',(x,s*(T+150),radius),223,14,ash)
        disk('wheel',131,34,222,steel)
        disk('hub',154,60,104,ash)
        disk('cap',185,18,62,dark)
        for j in range(8):
            t=j*m.pi/4
            pin(n+'.vent',(x+159*m.cos(t),s*(T+148),radius+159*m.sin(t)),34,5,tire)
        for j in range(40):
            t=j*m.pi/20
            o=box(n+'.tread',(x+436*m.sin(t),s*T,radius+436*m.cos(t)),(52,263,17),dark,6)
            o.rotation_euler.y=t
        corners[n]=list(wheels.objects)[start:]

cab=group('08   Regular cab and front clip')
def arch(u):
    a=abs(u)
    if a<391:return 843+38*(1-(a/391)**2)
    return max(505,843-(a-391)*2.15)
def wall(n,a,d,s,axle=None):
    rows=[]
    for x in sorted(set([a,d]+list(range(int(a)+5,int(d),9)))):
        z=arch(x-axle) if axle!=None else 505
        btm=505 if axle==None else z
        top=1303.02 if axle==W else 1292+min(0,x-240)*.067
        outline=[(882,btm),(953,btm),(988,btm+68),(1002,1030),(1010.92,1084),
                 (981,1107),(976,top-37),(945,top),(825.5,top),(825.5,btm+35)]
        rows.append([(x,s*y,z0) for y,z0 in outline][::s])
    loft(n,rows,paint,5)
    box(n+'.bodyline',((a+d)/2,s*1002,1080),(d-a,14,40),trim,5)
    if axle!=None:
        rows=[]
        for dx in range(-548,549,8):
            z=arch(dx)
            rows.append([(axle+dx,s*y,z+h) for y,h in [(947,0),(999,0),(1008,21),(969,41)]][::s])
        loft(n+'.opening',rows,trim,4)
for s,k in sides:
    wall(k+'.fender',-752,615,s,0)
    wall(k+'.door',626,1705,s)
    wall(k+'.cab_corner',1715,1917.7,s)
    box(k+'.handle',(1585,s*997,1190),(148,39,29),steel)
    box(k+'.sill',(1250,s*964,527),(1320,81,62),steel)
    box(k+'.mirror',(783,s*1080,1415),(104,118,165),ash,23)
    rod(k+'.mirror_arm',(804,s*945,1260),(796,s*1069,1385),18,ash)
    rod(k+'.A',(587,s*926,1284),(949,s*827,1817),44,paint)
    rod(k+'.vent',(913,s*946,1277),(1021,s*850,1812),16,ash)
    loft(k+'.pillar',[[(x,s*y,z) for x,y in [(a,w),(d,w),(d,w-108),(a,w-108)]]
                       for a,d,w,z in [(1660,1917,970,1275),(1653,1874,848,1832)]],paint,23)
box('Roof',(1391,0,1823.36),(1041,1782,82),paint,39)
box('Brow',(1403,0,1794),(1073,1799,27),trim,11)
box('Firewall',(690,0,911),(116,1731,646),steel)
box('Back',(1860,0,932),(110,1848,761),paint)
box('Pan',(1294,0,647),(1257,1826,94),ash,27)
loft('Hood',[[(x,y,z+u) for y,u in [(-866,-69),(866,-69),(866,-7),(786,10),
                         (492,15),(401,34),(-401,34),(-492,15),(-786,10),(-866,-7)]]
                        for x,z in [(-758,1220),(-679,1253),(460,1315),(614,1314)]],paint,9)
box('Bumper',(-770,0,624),(177.04,1980,159),ash,29)
box('Valance',(-683,0,802),(152,1897,265),paint,20)
box('Face',(-738,0,1018),(83,1912,439),trim,28)
box('Grille',(-785,0,1015),(58,1200,389),dark,14)
for i in range(7):
    box('Grille fin',(-818,0,860+i*52),(18,1191,11),steel,3)
box('Header',(-827,0,1022),(28,1914,36),ash,5)
for s,k in sides:
    box(k+'.surround',(-791,s*779,1036),(43,334,348),steel)
    for z in [950,1120]:
        box(k+'.lamp',(-816,s*779,z),(31,279,127),trim,17)
    box(k+'.turn',(-796,s*772,786),(30,277,57),gold,9)
glassset=group('09   Glazing')
for s,k in sides:
    loft(k+'.window',[[(a,s*y,z),(d,s*y,z),(d,s*(y-18),z),(a,s*(y-18),z)]
                  for a,d,y,z in [(618,1671,957,1272),(934,1665,846,1800)]],glass)
for n,a,d in [('Screen',595,934),('Rear light',1879,1842)]:
    loft(n,[[(x,-w,z),(x,w,z),(x+25,w,z),(x+25,-w,z)]
            for x,w,z in [(a,910,1275),(d,822,1807)]],glass)
bed=group('10   E63 bed and gate')
for s,k in sides:
    wall(k+'.bed',1950,3997,s,W)
    box(k+'.cap',(2973,s*915,1295),(2054,191,41),paint,14)
    box(k+'.tub',(W,s*737,892),(1098,204,246),paint,75)
    box(k+'.lamp',(4001,s*897,1035),(42,157,386),rust,18)
box('Bed floor',(2971,0,788),(2010,1664,49.6),steel)
for y in range(-590,591,59):
    box('Bed rib',(2971,y,815),(1950,25,10),ash,5)
box('Headboard',(1968,0,1054),(36,1676,488),paint)
box('Tailgate',(3999.28,0,1054),(54.0,1651,488),paint,17)
box('Insert',(4029,0,1074),(16,1585,164),trim)
box('Gate handle',(4042,0,1216),(28,236,51),steel)
box('Rear bumper',(3964,0,646),(200,1976,147),ash,26)
inside=group('11   Bench and controls')
box('Tunnel',(1195,0,714),(915,409,301),steel,79)
box('Dash',(856,0,1185),(375,1710,221),steel,45)
box('Bench',(1445,0,829),(538,1650,191),trim,65)
box('Backrest',(1666,0,1140),(173,1663,590),trim,82).rotation_euler.y=.22
box('Binnacle',(1044,-452,1193),(98,708,177),dark,24)
for y in [-697,-540,-383,-226]:
    rod('Dial',(1088,y,1190),(1100,y,1190),66,ash)
rod('Column',(895,-450,993),(1230,-450,1218),40,steel)
b.ops.mesh.primitive_torus_add(major_radius=.188,minor_radius=.015,location=v((1230,-450,1218)),rotation=(0,.99,0))
obj(b.context.object,'Wheel',dark)
box('Horn',(1230,-450,1218),(63,363,57),dark,23)
for y in [0,148]:
    rod('Shift',(1037,y,674),(1161,y,1057-y),18,steel)
    box('Knob',(1161,y,1057-y),(55,56,69),dark,23)
coach=[o for col in [cab,glassset,bed,inside] for o in col.objects]
def move(d):
    for o in coach:o.location.z+=d*.001
move(rise)
sc.world=b.data.worlds.new('Neutral')
def camera(name,p,target,span,aspect=2):
    b.ops.object.camera_add(location=v(p))
    o=b.context.object
    o.name=name
    o.rotation_euler=(v(target)-v(p)).to_track_quat('-Z','Y').to_euler()
    sc.camera=o
    if span:
        o.data.type='ORTHO'
        o.data.ortho_scale=span*.001
    else:o.data.lens=17
    sc.render.resolution_x=1920
    sc.render.resolution_y=int(1920/aspect)
    sc.render.filepath=str(out/(name+'.png'))
    b.ops.render.render(write_still=True)
mid=(L+R)*.5
camera('profile',(mid,-9000,H/2),(mid,0,H/2),5720,2.2)
move(-rise)
for col in [frame,axles,power,packs,dampers,steer,wheels]:col.hide_render=True
stock=group('12   Stock comparison wheels only')
for x,e,y,h,q in ends:
    for s,k in sides:
        pin('Stock tyre',(x,s*808,366.75),366.75,117.5,tire).modifiers[0].width=.039
        pin('Stock rim',(x,s*808,366.75),190.5,124,ash)
        pin('Stock hub',(x,s*808,366.75),93,137,steel)
camera('stock',(mid,-9000,H/2),(mid,0,H/2),5720,2.2)
stock.hide_render=stock.hide_viewport=True
for col in [frame,axles,power,packs,dampers,steer,wheels]:col.hide_render=False
move(rise)
camera('front',(-5110,-7600,3450),(mid,0,980),5830,1.74)
camera('rear',(7190,-7100,4340),(mid,0,987),6100,1.6)
move(1810)
camera('exploded',(-3990,-8700,6230),(mid,0,1880),5940,1.13)
move(-1810)
glassset.hide_render=True
camera('driver',(1550,-446,1760),(-620,-394,744),0,1.74)
for o in coach:o.hide_render=True
camera('under',(mid,0,-9000),(mid,0,0),5570,2.44)
wheels.hide_render=True
camera('running',(-3180,-7220,4989),(mid,0,722),5230,1.87)
power.hide_render=True
camera('front_axle',(-1595,-2960,1786),(0,0,651),2300,1.58)
camera('rear_axle',(4520,-2800,1523),(W,0,660),2390,1.58)
camera('tower',(935,-1660,1115),(118,-400,662),1110,1.49)
for o in coach:o.hide_render=False
for col in [glassset,power,wheels]:col.hide_render=False
sc.camera=b.data.objects['front']
sc.render.resolution_y=1103
sc.render.filepath='//review.png'
b.context.view_layer.update()
verts=[o.matrix_world@p.co for o in sc.objects if o.type=='MESH' for p in o.data.vertices]
print('Bounds',[(min(p[i] for p in verts)*1000,max(p[i] for p in verts)*1000) for i in range(3)])
b.ops.wm.save_as_mainfile(filepath=str(out/'K10703.blend'))

assert abs(min(p.x for p in verts)*1000-L)<.001
assert abs(max(p.x for p in verts)*1000-R)<.001
assert abs(max(p.z for p in verts)*1000-H)<.001
assert abs(b.data.objects['RL.tyre'].location.x*1000-W)<.001
assert abs((b.data.objects['Tailgate'].location.x-b.data.objects['Headboard'].location.x)*1000-45-1986.28)<.001
with (out/'hardpoints.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['design_mm','ax','ay','az','bx','by','bz'])
    w.writerows(points)

# Seat motion defines beam direction. Inboard sweep is the support plane of
# a cylinder at steering lock. Compare to the outboard leaf edge.
norm=np.linalg.norm
def opening_gap(hub,x,ex,ey,ez,steer):
    # Sample circular sections of a 318 mm-wide tire including the shoulders.
    az=np.radians(np.arange(360))
    gaps=[]
    for yaw in np.radians(np.arange(-steer,steer+1,5)):
        f=m.cos(yaw)*ex+m.sin(yaw)*ey
        side=m.cos(yaw)*ey-m.sin(yaw)*ex
        circle=radius*(np.outer(np.cos(az),f)+np.outer(np.sin(az),ez))
        for off in np.linspace(-159,159,13):
            p=circle+hub+off*side
            valid=(abs(p[:,1])>=825.5)&(abs(p[:,1])<=1011)
            if valid.any():
                u=abs(p[valid,0]-x)
                lower=np.where(u<391,843+38*(1-(u/391)**2),np.maximum(505,843-(u-391)*2.15))
                gaps.append(np.min(lower+rise-p[valid,2]))
    return min(gaps)

def pose(x,e,y,h,q,left,right):
    zL,zR=np.array([left,right])*y/T+(left+right)/2*(1-y/T)
    seat=[leaf(h,d) for d in (zL,zR)]
    dx=seat[1][1][0]-seat[0][1][0]
    dz=zR-zL
    dy=m.sqrt((2*y)**2-dx**2-dz**2)
    ex=np.array([dy,-dx,0])/m.hypot(dx,dy)
    ey=np.array([dx,dy,dz])/(2*y)
    ez=np.cross(ex,ey)
    ctr=np.array([x+sum(t[1][0] for t in seat)*.5,0,541+(zL+zR)*.5])
    def move_point(p):
        a,b,c=p
        return ctr+(a-x)*ex+b*ey+(c-541)*ez
    hubs=[move_point((x,s*T,radius)) for s,k in sides]
    assert abs(norm(hubs[1]-hubs[0])-2*T)<1e-7
    prop=move_point((124,224,radius) if x==0 else (W-120,0,radius))
    prop_len=norm(prop-([1120,224,695] if x==0 else [1250,0,729]))
    for i,(s,k) in enumerate(sides):
        a,b0=shock(x,s,q,y)
        length=norm(move_point(a)-b0)
        lock=m.radians(30 if x==0 else 0)
        gap=100-[zL,zR][i]
        inner=T-159*m.cos(lock)-radius*m.sin(lock)-y-34
        roof=arch(0)+rise-hubs[i][2]-radius
        drag=norm(move_point((-7,-631,594))-[-566,-629,703]) if x==0 else 0
        assert 405<=length<=710 and gap>=0 and inner>0 and roof>0
        gap3d=opening_gap(hubs[i],x,ex,ey,ez,30 if x==0 else 0)
        assert gap3d>0
        yield [e+k,left,right,*hubs[i],length,gap,inner,roof,prop_len,drag, y-dy/2,gap3d]
rows=[]
for end in ends:
    for pair in [(0,0),(90,90),(-120,-120),(140,-140),(-140,140),(120,0),(0,120)]:
        rows.extend(pose(*end,*pair))
with (out/'sweep.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('corner L_input R_input hub_x hub_y hub_z shock_length stop_gap lock_leaf_gap crown_gap shaft_length straight_drag_length lateral_seat_residual arch_vertical_gap'.split())
    for n,*r in rows:w.writerow([n]+[round(i,3) for i in r])
for e in 'FR':
    samples=np.array([r[1:] for r in rows if r[0][0]==e])
    print(e,'min / max',np.round(samples.min(0),2),np.round(samples.max(0),2))
print('PASS envelope / bed / wheelbase / 28 corner positions')
