import sys,numpy as np
from PIL import Image,ImageFilter
ims=[]
for p in sys.argv[2:]:
    im=Image.open(p).convert('RGB')
    a=np.asarray(im).astype(np.int16)
    for r in (3,5):
        m=np.asarray(Image.fromarray(a.astype(np.uint8)).filter(ImageFilter.MedianFilter(r))).astype(np.int16)
        d=(a-m).max(2); bad=(d>22)&(m.max(2)<170)
        a[bad]=m[bad]
    ims.append(Image.fromarray(a.astype(np.uint8)))
w,h=ims[0].size; o=Image.new('RGB',(w*len(ims),h))
for i,x in enumerate(ims): o.paste(x,(i*w,0))
o.save(sys.argv[1],quality=93)
