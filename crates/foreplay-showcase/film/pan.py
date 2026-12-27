"""How far a strip of the picture moves from frame to frame: pan.py FILM.mp4 0,0.22 for the upper 22 %.
Numbers that change evenly are a steady pan. For films of 1280 x 720."""
import subprocess,sys,numpy as np
f=sys.argv[1]; y0,y1=map(float,sys.argv[2].split(',')); W,H=1280,720
F=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f,'-pix_fmt','gray','-f','rawvideo','-'],capture_output=True).stdout,np.uint8).reshape(-1,H,W)[:,int(y0*H):int(y1*H)].astype(np.float32)
h=F.shape[1]; w=np.outer(np.hanning(h),np.hanning(W)); v=[]
def sp(x): return np.fft.rfft2((x-x.mean())*w)
s=[sp(x) for x in F]
for a,b in zip(s,s[1:]):
    c=b*np.conj(a); r=np.fft.irfft2(c/(np.abs(c)+1e2)); y,x=np.unravel_index(r.argmax(),r.shape); v.append((x-W if x>W/2 else x,y-h if y>h/2 else y,round(float(r.max()),2)))
for i in range(0,len(v),12): print(i,' '.join('%d,%d(%.2f)'%t for t in v[i:i+12]))
