"""Run beside Blender outputs. Requires Pillow and the macOS Arial font."""
from PIL import Image, ImageDraw, ImageFont
import csv
ink='#192c39'
teal='#006779'
warm='#ad481b'
grey='#687884'
def label(x,y,t,size=24,c=ink,b=False,anchor='lm'):
    f=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if b else '')+'.ttf',size)
    draw.text((x,y),t,c,font=f,anchor=anchor)
def line(a,b,c=grey,w=2):
    draw.line([a,b],fill=c,width=w)
def begin(n,title,h):
    global page,draw
    page=Image.new('RGB',(1800,h),'#f5f5f1')
    draw=ImageDraw.Draw(page)
    label(70,66,'CAUSEWAY    /    VEHICLE STUDIES                                         1985    CHEVROLET K10    •    FLEETSIDE',22,teal,True)
    label(1730,66,'02    •    '+n,22,teal,True,'rm')
    line((70,105),(1730,105))
    label(70,165,title,54,ink,True)
def paste(name,x,y,w):
    a=Image.open(name+'.png')
    a=a.resize((w,round(w*a.height/a.width)),Image.Resampling.LANCZOS)
    page.paste(a,(x,y),a)
def save(n):
    page.save(n+'.jpg',quality=94,subsampling=0)
begin('A','K10    /    Six-inch lift and 35-inch tires',1680)
paste('front',70,185,1380)
label(1710,313,'K10703',40,teal,True,'rm')
for i,t in enumerate(['Regular cab','Short box','6.2 L diesel','Four-speed','NP208  4×4']):
    label(1710,386+i*46,t,29,ink,False,'rm')
line((70,1000),(1730,1000))
for x,n,t,s in [(30,'stock','Stock height    /    GM reference','1 864.36 mm    •    P235/75R15'),(930,'profile','Causeway    /    Custom suspension','2 094.51 mm    •    +230.15 mm at roof')]:
    label(x+46,1074,t,30,teal,True)
    paste(n,x,1111,840)
    line((x+34,1456),(x+804,1456))
    label(x+46,1506,s,27)
line((70,1560),(1730,1560))
label(70,1617,'Wheelbase   2 984.50 mm      /      Length   4 922.52 mm      /      Box interior   1 986.28 mm',26,teal,True)
save('stance')
begin('B','Body lifted clear of the rolling chassis',1920)
paste('exploded',58,205,1684)
line((70,1712),(1730,1712))
label(70,1770,'1 810 mm display separation     /     Doors, hood, bed and tailgate remain individual meshes.',28,teal,True)
label(70,1830,'Both live axles ride on longitudinal leaves. The dampers attach to separate reinforced towers.',27)
save('assembly')
begin('C','Reservoir shocks and reinforced mounts',1940)
paste('tower',50,246,1070)
for i,(title,lines) in enumerate([
    ('Tower plate',['Ribs support the upper eye.','Two bolts locate the side plate.']),
    ('Reservoir shock',['Gold damper body, pale rod','and separate orange canister.']),
    ('Spring clamp',['U-bolts retain the leaf pack.','The stop meets the strike pad.'])]):
    y=323+i*197
    label(1187,y,title,32,warm,True)
    for j,t in enumerate(lines): label(1187,y+55+j*42,t,26)
line((70,1001),(1730,1001))
paste('front_axle',25,1044,849)
paste('rear_axle',912,1044,849)
label(70,1603,'Front    /    Push-pull steering',31,teal,True)
label(940,1603,'Rear    /    Staggered dampers',31,teal,True)
label(70,1663,'Blue shows the drag link, tie rod and steering arms.')
label(940,1663,'The axle sits below the pack and helper leaf.')
label(70,1713,'The forward eye stays fixed as the rear shackle swings.')
label(940,1713,'The two rear shocks lean in opposite directions.')
line((70,1807),(1730,1807))
label(70,1866,'Virtual design    /    Plate shape, spring curves, shock travel and mounts are inferred.',27,teal,True)
save('hardware')
begin('D','Articulation    /    Seven axle poses',1800)
paste('running',156,167,1462)
rows=list(csv.DictReader(open('sweep.csv')))
label(70,976,'Rear axle viewed from behind',33,ink,True)
label(1730,976,'Wheel heights relative to the frame    •    mm',26,teal,True,'rm')
for j,(i,name) in enumerate([(0,'Rest'),(3,'Left up'),(4,'Right up')]):
    x=327+569*j
    label(x,1057,name,28,ink,True,'mm')
    h=rows[14+2*i:16+2*i]
    pts=[(x+float(r['hub_y'])*.226,1171-(float(r['hub_z'])-444.5)*.226) for r in h]
    line((x-221,1171),(x+221,1171),'#bac6c7',3)
    line(*pts,teal,14)
    for (u,z),r in zip(pts,h):
        draw.rounded_rectangle((u-19,z-55,u+19,z+55),radius=9,fill=ink)
        label(u,1297,f"{float(r['hub_z'])-444.5:+.1f}",23,teal,True,'mm')
    label(x,1361,'Shock eyes    '+'  /  '.join(f"{float(r['shock_length']):.1f}" for r in h),24,warm,True,'mm')
line((70,1418),(1730,1418))
for j,(a,z) in enumerate([(0,14),(14,28)]):
    x=70+864*j
    label(x,1484,['Front','Rear'][j],32,ink,True)
    for i,(k,t) in enumerate([('shock_length','Shock eye span'),('shaft_length','Prop shaft span'),('stop_gap','Stop clearance')]):
        v=[float(r[k]) for r in rows[a:z]]
        label(x,1554+i*52,t,26)
        label(x+615,1554+i*52,f'{min(v):.1f} – {max(v):.1f} mm',26,teal,True,'rm')
label(70,1743,'Geometric sweep only    /    Joint limits, tire contact forces and closed steering motion remain open.',25,grey)
save('travel')
