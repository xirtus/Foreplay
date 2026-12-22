"""Finite triangle overlap checks of actual tread, shoulders and sidewall against painted bodywork."""
from pathlib import Path
import csv, math
import bpy
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

root=Path(__file__).resolve().parent
bpy.ops.wm.open_mainfile(filepath=str(root/'K10.blend'))
scene=bpy.context.scene
deps=bpy.context.evaluated_depsgraph_get()

def triangles(objects):
    verts=[];faces=[]
    for o in objects:
        ev=o.evaluated_get(deps)
        m=ev.data
        w=ev.matrix_world
        offset=len(verts)
        m.calc_loop_triangles()
        verts.extend(w@v.co for v in m.vertices)
        faces.extend(tuple(offset+i for i in f.vertices) for f in m.loop_triangles)
    return verts,faces

panels=[o for o in scene.objects if o.type=='MESH' and any(c.name[:2] in ('08','09','10','11','16') for c in o.users_collection)]
pv,pf=triangles(panels)
owners=[o.name for o in panels for t in o.evaluated_get(deps).data.loop_triangles]
body=BVHTree.FromPolygons(pv,pf,all_triangles=True)
poses=list(csv.DictReader((root.parent/'k10-review/sweep.csv').open()))
def hub(row):
    return Vector(tuple(float(row['hub_'+k])*.001 for k in 'xyz'))
def basis(left,right):
    y=(right-left).normalized()
    x=Vector((y.y,-y.x,0)).normalized()
    return Matrix((x,y,x.cross(y))).transposed()
turn=2984.5/math.tan(math.pi/6)
inner,outer=[math.atan(2984.5/(turn+d)) for d in (-871,871)]
results=[]
for ax in ['F','R']:
    rows=[r for r in poses if r['corner'][0]==ax]
    for i,side in enumerate('LR'):
        prefix=ax+side+'.'
        parts=[o for o in scene.objects if o.type=='MESH' and o.name.startswith(prefix) and o.name[len(prefix):].startswith(('tyre','sidewall','wheel_side_ridge','wheel_lettering','wheel_shoulder','tread'))]
        xyz,faces=triangles(parts)
        rel=[p-hub(rows[i]) for p in xyz]
        for j in range(0,len(rows),2):
            q=rows[j+i]
            beam=basis(hub(rows[j]),hub(rows[j+1]))
            center=hub(q)
            for yaw in ([(-outer,-inner)[i],0,(inner,outer)[i]] if ax=='F' else [0]):
                mat=beam@Matrix.Rotation(yaw,3,'Z')
                tire=BVHTree.FromPolygons([mat@p+center for p in rel],faces,all_triangles=True)
                count=len(tire.overlap(body))
                results.append([ax+side,q['L_input'],q['R_input'],round(math.degrees(yaw),3),count])
                if count:print("CONTACT",results[-1],set(owners[b] for a,b in tire.overlap(body)))
with (root/'clearance.csv').open('w') as f:
    writer=csv.writer(f)
    writer.writerow(['corner','left_mm','right_mm','steer_deg','triangle_pairs'])
    writer.writerows(results)
print('POSES',len(results),'HITS',sum(r[-1] for r in results),'panels',len(panels))
assert len(results)==56 and not any(r[-1] for r in results)
