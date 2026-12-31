#!/usr/bin/env python3
"""Cuts the pictures of scripts/town_film.py into a film, with captions from the log: the time,
who it is, what they are about and what hurts.

  python3 scripts/town_film_cut.py DIR OUT.mp4

Draw the pictures at 2560x1440; here every four points become one. LIFT opens the lens of the
darker scenes, as a camera would.
"""
import re,sys,glob,subprocess,os
from PIL import Image,ImageDraw,ImageFont
D,OUT=sys.argv[1],sys.argv[2]
FB=next(f for f in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]+glob.glob("/usr/share/fonts/**/*Bold*.ttf",recursive=True) if os.path.exists(f))
FR=next(f for f in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]+glob.glob("/usr/share/fonts/**/*Regular*.ttf",recursive=True) if os.path.exists(f))
said={}
for l in open(D+"/log",errors="replace"):
    m=re.match(r"\[play\] (k\d)_\d+ (.*)",l)
    if m: said.setdefault(m[1],[]).append([x.strip() for x in m[2].split(" | ")])
segs=sorted({os.path.basename(p)[:2] for p in glob.glob(D+"/k*_*.png")})
W,H=1280,720
LIFT={"k0":0.72,"k4":0.74,"k5":0.72,"k6":0.86,"k3":0.92}
p=subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r","24","-i","-","-c:v","libx264","-crf","17","-preset","slow","-pix_fmt","yuv420p","-movflags","+faststart",OUT],stdin=subprocess.PIPE)
for s in segs:
    lines=said.get(s,[])
    who=max({x[1] for x in lines},key=lambda w:sum(x[1]==w for x in lines)) if lines else ""
    x=next((x for x in lines if x[1]==who),None)
    cap=Image.new("RGBA",(W,130),(0,0,0,0)); d=ImageDraw.Draw(cap)
    if x:
        h=float(x[0].split()[0]); t=f"{int(h):02d}:{int(h%1*60):02d}   {who}"
        rows=[x[2][:1].upper()+x[2][1:]]+([x[3].split(";")[0][:1].upper()+x[3].split(";")[0][1:]] if len(x)>3 else [])
        for y in range(130): d.line([(0,y),(W,y)],fill=(0,0,0,int(215*min(1,y/60))))
        d.text((40,18),t,font=ImageFont.truetype(FB,30),fill="white")
        for k,r in enumerate(rows): d.text((40,58+k*30),r,font=ImageFont.truetype(FR,23),fill=(235,235,235))
        print(s,t,rows)
    for f in sorted(glob.glob(f"{D}/{s}_*.png")):
        im=Image.open(f).convert("RGB").resize((W,H),Image.BOX).point([int(255*(v/255)**LIFT.get(s,1.0)+.5) for v in range(256)]*3)
        im.paste(cap,(0,H-130),cap); p.stdin.write(im.tobytes())
p.stdin.close(); p.wait()
