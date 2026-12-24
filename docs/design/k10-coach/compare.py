"""Assemble matched-camera Blender renders."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
out=Path(__file__).resolve().parent
page=Image.new('RGB',(1820,2010),'#14242c')
draw=ImageDraw.Draw(page)
def text(x,y,value,size,c='#e9f0f1'):
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf',size)
    draw.text((x,y),value,font=font,fill=c)
for i,suffix in enumerate(('before_','')):
    x=8+906*i
    text(x+24,21,('K10     /     ORIGINAL STUDIO BUILD','K10     /     REVISED BODY AND WHEELS')[i],27,('#c2d3db','#8ce6d7')[i])
    y=82
    for name in ['front','wheel','radio']:
        im=Image.open(out/(suffix+name+'.png')).convert('RGB')
        w=898
        h=round(w*im.height/im.width)
        page.paste(im.resize((w,h),Image.Resampling.LANCZOS),(x,y))
        y+=h+8
text(33,1941,'1985 K10     •     Fixed axle and ride-height datums      /      Matched Blender studio cameras',24)
page.save(out/'comparison.jpg',quality=94,subsampling=0)
