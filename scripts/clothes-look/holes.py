import glob,sys,re
import numpy as np
from PIL import Image
from collections import defaultdict
from scipy import ndimage as nd
d=sys.argv[1]; by=defaultdict(int); yw=defaultdict(int); L=[]
for f in sorted(glob.glob(d+'/*.ppm')):
    i,y=f[:-4].split('_')[-2:]
    a=np.asarray(Image.open(f)).astype(int)
    blue=(a[...,2]>a[...,0]+25)&(a[...,1]<a[...,2]-8)
    org=(a[...,0]>a[...,2]+40)&(a[...,0]>=a[...,1])
    lab,n=nd.label(blue)
    for k,s in enumerate(nd.find_objects(lab),1):
        s=tuple(slice(max(0,q.start-4),q.stop+4) for q in s)
        m=lab[s]==k; c=m.sum()
        if c<=3 or c>1500: continue
        ring=nd.binary_dilation(m,iterations=3)&~nd.binary_dilation(m)&~blue[s]
        edge=s[0].start==0 or s[1].start==0 or s[0].stop>300 or s[1].stop>300
        if edge or ring.sum()==0 or org[s][ring].mean()<0.93: continue
        cy,cx=nd.center_of_mass(m); by[int(i)]+=c; yw[float(y)]+=c; L.append((int(i),y,int(c),int(cx+s[1].start),int(cy+s[0].start)))
print(sum(int(v) for v in by.values()),{k:int(v) for k,v in sorted(yw.items())}); print({k:int(v) for k,v in sorted(by.items())})
if len(sys.argv)>2: print(L)
