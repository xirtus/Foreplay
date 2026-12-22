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
W,T,H,L,R=2976.88,787.4,1343.66,-1240,4248.94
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
def coil(n,x,y,low,high,r):
    curve=b.data.curves.new(n,'CURVE')
    curve.dimensions='3D'
    curve.bevel_depth=.011
    curve.bevel_resolution=2
    p=curve.splines.new('POLY')
    p.points.add(200)
    for i,a in enumerate(p.points):
        t=i*m.pi/16
        a.co=(*v((x+r*m.cos(t),y+r*m.sin(t),low+(high-low)*i/200)),1)
    o=b.data.objects.new(n,curve)
    obj(o,n,gold)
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
frame=group('01   Perimeter frame')
for s,k in [(-1,'L'),(1,'R')]:
    rails=[(-1130,422,370),(-420,422,340),(300,422,320),(870,805,268),(1960,805,268),(2400,536,350),(2780,536,590),(3190,536,590),(3610,536,365),(4100,536,365)]
    loft(k+'.rail',[[(x,s*y+a,z+h) for a,h in [(-50,-66),(50,-66),(50,66),(-50,66)]] for x,y,z in rails],steel,12)
    for x,y,z in [rails[i] for i in (0,2,3,4,7,9)]:
        rod(k+'.isolator',(x,s*y,z+58),(x,s*y,z+108),52,dark)
for x,y,z in [(-972,422,370),(0,422,296),(970,805,252),(2250,648,340),(2680,536,520),(3920,536,366)]:
    box('Tie',(x,0,z),(130,2*y,102),steel)
power=group('02   460 / C6 • package volumes')
box('Sump',(56,0,418),(700,400,218),ash,42)
for s in [-1,1]:
    box('Bank',(56,s*189,604),(733,282,253),ash,35).rotation_euler.x=-s*.5
rod('Intake',(80,0,710),(80,0,798),204,steel)
rod('Bell',(399,0,448),(600,0,448),172,ash)
rod('C6',(600,0,448),(1130,0,391),112,ash)
rod('Prop',(1130,0,391),(W-110,0,340),48,ash)
front=group('03   Front independent')
rod('Steering relay',(135,-333,330),(135,333,330),21,blue)
rod('Antiroll',(-245,-568,322),(-245,568,322),16,blue)
for s,k in [(-1,'L'),(1,'R')]:
    a=(0,s*678,247)
    u=(18,s*639,515)
    box(k+'.tower',(0,s*401,515),(300,88,325),steel)
    box(k+'.cap',(0,s*446,665),(210,205,46),steel)
    link(k+'.lower',(0,s*282,276),a,rust,38)
    for x in [-116,152]:link(k+'.upper'+str(x),(x,s*400,535),u)
    link(k+'.spindle',a,u,ash,44)
    link(k+'.strut',(-691,s*422,330),(0,s*590,254))
    link(k+'.tie',(135,s*333,330),(118,s*674,335),blue,16)
    rod(k+'.lever',(118,s*674,335),(0,s*668,335),18,ash)
    rod(k+'.bar_end',(-245,s*568,322),(0,s*568,257),16,blue)
    link(k+'.front_shock',(0,s*501,260),(0,s*501,652),steel,27)
    coil(k+'.spring',0,s*501,295,640,76)
rear=group('04   Live rear')
rod('Beam',(W,-729,340),(W,729,340),65,steel)
rod('Carrier',(W-146,0,340),(W+130,0,340),146,steel)
link('Upper',(2250,130,390),(W,130,485),rust,35)
link('Track',(W+75,-536,508),(W+75,130,485),blue,24)
rod('Upper bracket',(W,130,350),(W+75,130,485),48,steel)
for s,k in [(-1,'L'),(1,'R')]:
    rod(k+'.bracket',(W,s*535,340),(W,s*535,234),48,steel)
    link(k+'.trailing',(2260,s*633,291),(W,s*535,234),rust,36)
    link(k+'.rear_shock',(W+87,s*618,260),(W+173,s*553,566),ash,29)
    coil(k+'.spring',W,s*535,397,536,80)
wheels=group('05   Contact')
for x,n in [(0,'F'),(W,'R')]:
    for s,k in [(-1,'L'),(1,'R')]:
        def hub(label,offset,width,r,c):
            return rod(n+k+'.'+label,(x,s*(T+offset-width/2),340),(x,s*(T+offset+width/2),340),r,c)
        hub('rubber',0,216,340,dark).modifiers[0].width=.034
        hub('rim',90,52,207,ash)
        hub('dish',115,16,176,clay)
        hub('hub',124,13,78,ash)
        hub('brake',-119,53,151,steel)
        points.append((n+k+'.contact',(x),s*T,0,x,s*T,340))
with (out/'links.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['inferred_mm','ax','ay','az','bx','by','bz'])
    w.writerows(points)
body=group('06   Coachwork')
def section(x):
    t=min(1,(x+1160)/450,(4170-x)/410)
    w=1008.38-55*(1-t)**2
    z=855+.042*min(x,2230)+22*max(0,min(1,(x-2000)/600))-.028*max(0,x-2600)
    h=230+max(0,-x-635)*.24+max(0,x-3400)*.17
    for a,r,peak in [(0,465,764),(W,480,700)]:
        u=abs(x-a)/r
        if u<1:h=max(h,280+(peak-280)*(1-u*u)**.73)
    return w,z,h
xs=sorted(set([-1160,4170,815,2150]+list(range(-1150,4170,12))))
def side(x,s):
    w,z,h=section(x)
    btm=w-80*max(0,(540-h)/310)
    return [(x,s*y,j) for y,j in [(btm-47,h),(btm,h),(w-6,h+(z-h)*.44),(w,z-86),(w-12,z-21),(w-43,z),(w-127,z-11),(w-158,z-48),(w-205,z-53),(w-205,h+12)]][::s]
for a,d,n in [(-1160,815,'Wing'),(815,2150,'Door'),(2150,4170,'Quarter')]:
    for s in [-1,1]:
        loft(n+str(s),[side(x,s) for x in xs if a<=x<=d],clay,2)
def slab(n,a,d):
    rows=[]
    for x in xs:
        if a<=x<=d:
            w,z,h=section(x)
            w-=153
            rows.append([(x,y,z+j) for y,j in [(-w,-100),(w,-100),(w,-43),(w*.87,-35),(148,-19),(0,-7),(-148,-19),(-w*.87,-35),(-w,-43)]])
    loft(n,rows,clay,4)
slab('Hood',-1160,815)
slab('Deck',2150,4170)
for x in [815,2150]:
    w,z,h=section(x)
    for s in [-1,1]:
        rod('Cutline',(x,s*(w-6),510),(x,s*(w-5),z-86),4,steel)
        rod('Cutline',(x,s*(w-5),z-86),(x,s*(w-12),z-21),4,steel)
        rod('Cutline',(x,s*(w-80),h),(x,s*(w-6),510),4,steel)
box('Pan',(1560,0,347),(2050,1680,76),ash)
box('Front valance',(-1088,0,568),(151,1844,371),clay,29)
box('Rear valance',(4090,0,609),(150,1860,511),clay,29)
box('Bumper F',(-1150,0,391),(180,1970,141),ash,38)
box('Bumper R',(4163,0,434),(171.88,1972,167),ash,42)
box('Grille volume',(-1160,0,654),(148,600,546),ash,28)
box('Grille plane',(-1234,0,653),(9,543,481),steel,4)
rod('Spare impression',(3970,0,685),(4234,0,685),308,clay).modifiers[0].width=.054
for s in [-1,1]:
    box('Shutter',(-1166,s*635,619),(34,575,180),ash,14)
    box('Tail',(4171,s*910,641),(36,90,300),steel,15)
    box('Sill',(1517,s*929,248),(2050,70,84),ash,14)
def roofrow(x,w,z):
    return [(x,y,z+j) for y,j in [(-w,-48),(w,-48),(w,-18),(.89*w,0),(0,0),(-.89*w,0),(-w,-18)]]
loft('Roof',[roofrow(*a) for a in [(1214,735,1305),(1350,760,1331),(1650,765,H),(2330,753,1339),(2480,735,1322),(2570,700,1285)]],clay,10)
glassgroup=group('07   Glazing • hide for driver')
def strip(n,a,d,c):
    loft(n,[[(x,y,z),(x+19,y,z),(x2+19,y2,z2),(x2,y2,z2)] for (x,y,z),(x2,y2,z2) in zip(a,d)],c)
for x1,x2,h,w,z in [(731,1243,850,732,1281),(3000,2520,917,677,1298)]:
    strip('Screen',[(x1,y*826,h) for y in [-1,1]],[(x2,y*w,z) for y in [-1,1]],glass)
for s in [-1,1]:
    loft('Side glass', [[(a,s*w,h),(a,s*(w-24),h),(d,s*(w-24),h),(d,s*w,h)] for a,d,w,h in [(741,2345,885,838),(1220,2230,748,1290)]],glass)
g=body
for s in [-1,1]:
    rod('A pillar',(742,s*848,847),(1240,s*736,1291),37,clay)
    rod('Divider',(2050,s*884,883),(2006,s*752,1294),14,clay)
    loft('Sail', [[(a,s*w,h),(a,s*(w-116),h),(d,s*(w-116),h),(d,s*w,h)] for a,d,w,h in [(2340,3070,882,901),(2230,2550,748,1299)]],clay,22)
    rod('Belt',(737,s*886,849),(2340,s*886,925),18,ash)
cabin=group('08   Driver package')
box('Tunnel',(1545,0,444),(1330,313,256),steel,103)
box('Dash',(911,0,761),(411,1610,200),steel,47)
box('Binnacle',(1100,-370,786),(131,740,161),dark,27)
for y in [-613,-454,-295,-136]:rod('Instrument',(1160,y,786),(1175,y,786),68,ash)
rod('Column',(983,-405,593),(1345,-405,835),39,dark)
b.ops.mesh.primitive_torus_add(major_radius=.188,minor_radius=.014,location=v((1345,-405,835)),rotation=(0,1.12,0))
obj(b.context.object,'Wheel',dark)
box('Horn',(1345,-405,835),(55,382,55),ash,22)
for s in [-1,1]:
    box('Cushion',(1680,s*394,464),(582,718,151),ash,61)
    box('Back',(1940,s*394,729),(184,715,604),ash,76).rotation_euler.y=.20
    box('Trim',(1520,s*803,598),(1285,58,471),steel,25)
box('Bench',(2310,0,508),(490,1440,198),ash,74)
box('Rear back',(2520,0,728),(203,1455,499),ash,69)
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
aim=(mid,0,670)
camera('profile',(mid,-9100,670),aim,6150,3)
camera('front',(-4900,-7700,2800),aim,6100)
camera('rear',(7900,-7700,2590),aim,6100)
glassgroup.hide_render=True
camera('driver',(1770,-405,1155),(-700,-320,0),0,1.78)
glassgroup.hide_render=False
coach=[o for col in [body,cabin,glassgroup] for o in col.objects]
for o in coach:o.location.z+=1.65
camera('exploded',(-3950,-9100,5900),(mid,0,1480),6050,1.28)
for o in coach:o.location.z-=1.65
for col in [body,cabin,glassgroup]:col.hide_render=True
camera('under',(mid,0,-9500),(mid,0,0),5950,2.56)
power.hide_render=wheels.hide_render=True
camera('front_links',(-1410,-1780,1400),(0,0,375),2760,1.6)
camera('rear_links',(4760,-990,1370),(W-200,0,366),2700,1.6)
for col in [body,cabin,glassgroup,power,wheels]:col.hide_render=False
sc.camera=b.data.objects['front']
sc.render.resolution_y=960
sc.render.filepath='//review.png'
b.context.view_layer.update()
coords=[o.matrix_world@p.co for o in sc.objects if o.type=='MESH' for p in o.data.vertices]
bounds=[round(1000*(max(p[i] for p in coords)-min(p[i] for p in coords)),2) for i in range(3)]
print('Bounds mm',bounds)
hub_centers=[b.data.objects[n+'.rubber'].location*1000 for n in ('FL','FR','RL','RR')]
for i,j,dist in [(0,2,W),(1,3,W),(0,1,2*T),(2,3,2*T)]:
    assert abs((hub_centers[i]-hub_centers[j]).length-dist)<.001
print('Wheelbase and tracks within 0.001 mm')
assert bounds==[5488.94,2016.76,1343.66]
b.ops.wm.save_as_mainfile(filepath=str(out/'study.blend'))

# Inverse kinematics checks, millimetres and radians. No steering or compliance.
import numpy as np
norm=np.linalg.norm
links={row[0]:np.array(row[1:],float).reshape(2,3) for row in points}
def solve(residual,n):
    q=np.zeros(n)
    for _ in range(10):
        y=residual(q)
        if max(abs(y))<1e-7: break
        D=np.column_stack([(residual(q+d)-y)/1e-6 for d in np.eye(n)*1e-6])
        q-=np.linalg.solve(D,y)
    assert max(abs(residual(q)))<1e-6
    return q
def rot(a):
    s,c=m.sin(a),m.cos(a)
    return np.array([[c,-s],[s,c]])
def rx(a):
    r=np.eye(3)
    r[1:,1:]=rot(a)
    return r
def axle(left,right):
    center=np.array([W,0,340])
    def move(q,p):
        x,y,pitch,yaw,roll,z=q
        matrix=np.roll(rx(yaw),(2,2),(0,1))@np.roll(rx(pitch),(1,1),(0,1))@rx(roll)
        return center+[x,y,z]+matrix@(p-center)
    hubs=[links[i+'.contact'][1] for i in ('RL','RR')]
    def residual(q):
        result=[]
        for name in ['L.trailing','R.trailing','Upper','Track']:
            a,z=links[name]
            result.append(norm(a-move(q,z))-norm(a-z))
        return np.array(result+[move(q,p)[2]-340-d for p,d in zip(hubs,[left,right])])
    q=solve(residual,6)
    assert abs(norm(move(q,hubs[0])-move(q,hubs[1]))-2*T)<1e-6
    return [left,right,*q[:2],*np.degrees(q[2:5]),max(abs(residual(q)))]
def arm(travel):
    a,l=links['R.lower'][:,1:]
    u,h=links['R.upper152'][:,1:]
    hub=links['FR.contact'][1,1:]
    def residual(q):
        y,z,angle=q
        move=lambda p:rot(angle)@(p-hub)+hub+[y,z]
        return np.array([norm(move(l)-a)-norm(l-a),norm(move(h)-u)-norm(h-u),z-travel])
    q=solve(residual,3)
    j=rot(q[2])@(l-hub)+hub+q[:2]
    return [travel,q[0],-m.degrees(q[2]),(j[1]-l[1])*(501-a[0])/(l[0]-a[0]),max(abs(residual(q)))]
for name,header,rows in [
 ('front_travel','hub_dz_mm,hub_dy_mm,camber_change_deg,seat_dz_mm,max_error_mm',[arm(i) for i in [-50,0,50]]),
 ('rear_travel','left_dz_mm,right_dz_mm,dx_mm,dy_mm,pitch_deg,yaw_deg,roll_deg,max_error_mm',[axle(i,j) for i,j in [(0,0),(-50,-50),(50,50),(50,0),(50,-50),(-50,50)]])]:
    print(name,'max residual mm',max(row[-1] for row in rows))
    np.savetxt(out/(name+'.csv'),rows,delimiter=',',header=header,comments='',fmt='%.9g')
