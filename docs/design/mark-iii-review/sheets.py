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
    label(70,66,'CAUSEWAY    /    VEHICLE STUDIES                                         1969    LINCOLN CONTINENTAL MARK III',22,teal,True)
    label(1730,66,'01    •    '+n,22,teal,True,'rm')
    line((70,105),(1730,105))
    label(70,165,title,54,ink,True)
def paste(name,x,y,w):
    a=Image.open(name+'.png')
    a=a.resize((w,round(w*a.height/a.width)),Image.Resampling.LANCZOS)
    page.paste(a,(x,y),a)
def save(n):
    page.save(n+'.jpg',quality=94,subsampling=0)
begin('A','Body envelope    /    Loaded stance',1350)
paste('profile',0,208,1800)
scale=1800/6150
def X(a):return round(900+scale*(a-1504.47))
def Z(z):return round(508+scale*(670-z))
for x in [-1240,4248.94]:
    line((X(x),259),(X(x),540))
line((X(-1240),272),(X(4248.94),272))
label(900,243,'5 488.94 mm   •   overall',25,teal,True,'mm')
for x in [0,2976.88]:
    line((X(x),Z(340)),(X(x),775),teal)
    draw.ellipse((X(x)-7,Z(340)-7,X(x)+7,Z(340)+7),teal)
line((X(0),760),(X(2976.88),760),teal)
line((48,Z(0)),(1760,Z(0)))
line((47,Z(0)),(47,Z(1343.66)),teal)
line((47,Z(1343.66)),(815,Z(1343.66)))
label(125,345,'1 343.66 mm',24,teal,True)
label(900,786,'2 976.88 mm   •   axle centres',25,teal,True,'mm')
label(95,763,'1 240   est.',23,warm)
label(1502,763,'1 272.06   est.',23,warm)
paste('front',40,815,850)
paste('rear',900,815,850)
line((70,1253),(1730,1253))
label(70,1298,'Width   2 016.76 mm      /      Both tracks   1 574.80 mm',24,teal,True)
label(1730,1298,'Ford brochure p. 14     •     Hub height 340 mm estimated',23,grey,False,'rm')
save('envelope')
begin('B','Coachwork lifted 1 650 mm',1920)
paste('exploded',62,196,1670)
line((70,1515),(1730,1515))
label(70,1565,'01    Shell, glazing and cabin',31,ink,True)
label(920,1565,'02    Frame and running gear',31,ink,True)
label(70,1624,'The roof and belt line follow the donor side view.')
label(70,1667,'Separate doors span 1 335 mm along the car.')
label(70,1710,'Hood and rear deck spans are package estimates.')
label(920,1624,'Twelve provisional mounts sit above the rails.')
label(920,1667,'The 460 and C6 drive a single rear housing.')
label(920,1710,'Axle pickups and rail kick-ups await measurement.')
line((70,1780),(1730,1780))
label(70,1838,'Neutral blockout     /     Estimated panel breaks, frame sections and interface heights',25,teal,True)
save('assembly')
begin('C','Suspension geometry    /    Inferred pickups',1830)
paste('front_links',20,228,860)
paste('rear_links',920,228,860)
label(70,786,'Front    /    Independent',33,ink,True)
label(929,786,'Rear    /    Live axle',33,ink,True)
label(70,845,'Upper and lower arms, forward strut, coil on lower arm')
label(929,845,'One upper, two lowers, track bar to the left frame rail')
for x,t,c in [(70,'Control arms and struts',warm),(568,'Steering, stabilizer and track bar',teal),(1260,'Coil springs','#936006')]:
    label(x,924,t,25,c,True)
line((70,985),(1730,985))
label(70,1045,'Rigid rear axle    /    End view from behind',32,ink,True)
label(70,1104,'Dimensions in mm. The beam joins hub centres 1 574.8 apart. Grey marks rest. Lateral displacement is tabulated.')
rows=list(csv.reader(open('rear_travel.csv')))[1:]
for i,k in enumerate([0,2,1,3,4,5]):
    x=327+570*(i%3)
    y=1270+306*(i//3)
    a,b,dx,dy,p,yaw,r,e=map(float,rows[k])
    label(x,y-76,['Rest','Bump','Rebound','Left bump','Left up • right down','Left down • right up'][i],26,ink,True,'mm')
    line((x-235,y),(x+235,y),'#c6cdd1',4)
    points=[(x-220+dy*.28,y-a*.28),(x+220+dy*.28,y-b*.28)]
    line(*points,teal,7)
    for (u,z),d in zip(points,[a,b]):
        draw.ellipse((u-10,z-10,u+10,z+10),fill=teal)
        label(u,y+50,f'{d:+.0f}',23,teal,True,'mm')
    label(x,y+102,f'Y  {dy:+.2f} mm      Roll  {r:+.2f}°',24,ink,False,'mm')
line((70,1726),(1730,1726))
label(70,1777,'Geometric study only     /     Four fixed link lengths     /     No compliance, tire forces or spring rates',24,teal,True)
save('support')
