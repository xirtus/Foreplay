#!/usr/bin/env python3
"""Fits the first rows of a bird's `Shape.line` (head and upper neck) so that
the outline of its loft runs through points clicked on a side photograph, and
its slices never cross in the bend of the throat. Needs numpy and scipy.

    bird_head_fit.py src/crane.rs points.json [--rows 12] [--under 2.0] [--write]

points.json: {"corner": [x, y], "scale": px_per_mm, "top": [[x, y], ...],
"bottom": [[x, y], ...]}. The bill points left; `corner` is the corner of its
mouth, the origin of the bird. `top` goes from the root of the bill over the
crown and down the nape, `bottom` from the chin down the throat. `--under` is
how many millimetres of feathers lie over the skin; the first points, naked or
in short feathers, get 0.4. It reads bill, bow and rows from the first
`stand` shape of the file and prints the new rows, or writes them.
"""
import argparse, json, re
import numpy as np
from scipy.optimize import least_squares

ap = argparse.ArgumentParser()
ap.add_argument("rust"); ap.add_argument("points")
ap.add_argument("--rows", type=int, default=12)
ap.add_argument("--under", type=float, default=2.0)
ap.add_argument("--into", type=int, help="put this many evenly spaced rows in the place of those first ones")
ap.add_argument("--fold", type=float, default=8.0, help="how hard folds are avoided")
ap.add_argument("--write", action="store_true")
arg = ap.parse_args()
said = json.load(open(arg.points))
(CX, CY), PX = said["corner"], said["scale"]
pt = lambda p: ((CY - p[1]) / PX, (CX - p[0]) / PX)
TOP, BOT = said["top"], said["bottom"]
IN, K = arg.under, arg.rows
T=np.array([pt(p) for p in TOP]);B=np.array([pt(p) for p in BOT])
def nums(name,s,n):
    a=s.index(name); a=s.index('[',a+len(name)); d=0
    for i in range(a,len(s)):
        d+=(s[i]=='[')-(s[i]==']')
        if d==0: break
    v=np.array([float(x) for x in re.findall(r'-?\d+\.\d+',s[a:i])]); return v.reshape(-1,n)
s=open(arg.rust).read()
line=nums('line: &',s,5); br=nums('ridge: &',s,2);bm=nums('mouth: &',s,2);bu=nums('under: &',s,2);bw=nums('wide: &',s,2)
bare=nums('bare: &',s,2)
bow=float(re.search(r' bow: ([\d.]+)',s)[1]); jaw=float(re.search(r' jaw: ([\d.]+)',s)[1])
OLD=K
if arg.into:
    # Rows nearer to each other than half the depth of a neck bend it sharply.
    far=np.r_[0,np.cumsum(np.linalg.norm(np.diff(line[:K+1,:2],axis=0),axis=1))]
    to=np.linspace(far[0],far[K],arg.into+1)[:-1]
    line=np.vstack([np.stack([np.interp(to,far,line[:K+1,i]) for i in range(5)],1),line[K:]]); K=arg.into
h=lambda a,z:np.interp(z,a[:,0],a[:,1])
lead=max(bare[:,0].max(),4)+4; back=br[0,0]
def root():
    o=[]
    for i in range(3):
        z=lead+(back-lead)*i/2; y=h(bm,z); c,q=np.cos(bow),np.sin(bow)
        o.append([y*c-z*q,y*q+z*c,h(br,z)-y,min(y-h(bu,z),jaw),h(bw,z)])
    return np.array(o)
R=root()
def loft(rows):
    L=np.vstack([R,rows,line[K:K+4]]); n=len(L); t=np.arange(16)/16
    W=np.stack([-.5*t+t*t-.5*t**3,1-2.5*t*t+1.5*t**3,.5*t+2*t*t-1.5*t**3,-.5*t*t+.5*t**3])
    P=np.stack([L[np.clip(np.arange(n-1)+k,0,n-1)] for k in(-1,0,1,2)])
    S=np.einsum('kt,knc->ntc',W,P).reshape(-1,5)
    # A slice every millimetre, drawn in at bends like `Loft::unfolded`.
    far=np.r_[0,np.cumsum(np.linalg.norm(np.diff(S[:,:2],axis=0),axis=1))]
    to=np.arange(0,far[-1],1.0); S=np.stack([np.interp(to,far,S[:,i]) for i in range(5)],1)
    d=np.gradient(S[:,:2],axis=0); d/=np.linalg.norm(d,axis=1)[:,None]+1e-9
    up=np.stack([-d[:,1],d[:,0]],1)   # (y,z): going back (z falls), up is +y
    m=len(S); lo=np.maximum(np.arange(m)-2,0); hi=np.minimum(np.arange(m)+2,m-1)
    k=(((d[hi]-d[lo])/(hi-lo)[:,None])*up).sum(1); raw=S.copy()
    for col,c in((2,k),(3,-k)):
        most=np.where(c>1e-4,.86/np.maximum(c,1e-4),1e6); got=raw[:,col].copy()
        for o in range(-12,13):
            q=np.clip(np.arange(m)+o,0,m-1); got=np.minimum(got,most[q]+.02*(q-np.arange(m))**2)
        S[:,col]=got
    return S,up,(k,raw)
def near(Q,P):
    # signed-free distance of points Q to polyline P
    a,b=P[:-1],P[1:]; ab=b-a; t=np.clip(((Q[:,None]-a)*ab).sum(2)/((ab**2).sum(1)+1e-9),0,1)
    v=Q[:,None]-(a+t[...,None]*ab); d=np.linalg.norm(v,axis=2); return d.min(1)
def along(P,Q,n=70):
    # The other way round: how far the loft's own outline strays.
    d=near(P,Q); a=int(np.argmin(np.linalg.norm(P-Q[0],axis=1))); b=int(np.argmin(np.linalg.norm(P-Q[-1],axis=1)))
    return np.interp(np.linspace(a,max(a+1,b),n),np.arange(len(d)),d)
def full(x):
    r=line[:K].copy(); r[:,:4]=x.reshape(K,4); return r
def cost(x):
    rows=full(x); S,up,k=loft(rows)
    t=S[:,:2]+up*S[:,2:3]; b=S[:,:2]-up*S[:,3:4]
    A=np.vstack([R,rows,line[K:K+2]])
    g=np.linalg.norm(np.diff(A[:,:2],axis=0),axis=1)
    kk,raw=k; fold=np.concatenate([np.maximum(0,kk*raw[:,2]-.5),np.maximum(0,-kk*raw[:,3]-.5)]); n=400; fold=np.interp(np.linspace(0,1,n),np.linspace(0,1,len(fold)),fold)*FOLD
    m=S[4:,:2]-S[:-4,:2]; m/=np.linalg.norm(m,axis=1)[:,None]+1e-9
    turned=np.concatenate([np.maximum(0,.3-((E[3:-1]-E[1:-3])*m).sum(1)) for E in(t,b)])
    turned=np.interp(np.linspace(0,1,n),np.linspace(0,1,len(turned)),turned)
    return np.concatenate([.05*(rows[:,2]-rows[:,3]),near(T,t)*.55,near(B,b)*.55,along(t,T)*.4,along(b,B)*.4,turned*FOLD,fold,.03*np.diff(A,2,axis=0)[:, :4].ravel(),.05*np.diff(g)[2:]])
T0,B0=T.copy(),B.copy()
def inward(P,s):
    d=np.gradient(P,axis=0); d/=np.linalg.norm(d,axis=1)[:,None]; w=np.where(np.arange(len(P))<(5 if s<0 else 3),.4,IN)[:,None]; return P+s*w*np.stack([-d[:,1],d[:,0]],1)
T,B=inward(T,-1),inward(B,1)
def dense(P,n=60):
    # Points all along, so that no notch hides between two clicked ones.
    far=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; to=np.linspace(0,far[-1],n)
    return np.stack([np.interp(to,far,P[:,i]) for i in(0,1)],1)
T,B=dense(np.vstack([R[-1,:2]+[R[-1,2]*np.cos(bow),R[-1,2]*np.sin(bow)],T])),dense(B)
x=line[:K,:4].ravel(); print('before',near(T,(lambda S,u,k:S[:,:2]+u*S[:,2:3])(*loft(full(x)))).max().round(1),near(B,(lambda S,u,k:S[:,:2]-u*S[:,3:4])(*loft(full(x)))).max().round(1))
for FOLD in(.5,2,arg.fold): x=least_squares(cost,x,max_nfev=60).x
rows=full(x); S,u,k=loft(rows)
print('after',near(T,S[:,:2]+u*S[:,2:3]).max().round(1),near(B,S[:,:2]-u*S[:,3:4]).max().round(1),'millimetres off at most;',end=' ')
m=(S[4:,:2]-S[:-4,:2]); m/=np.linalg.norm(m,axis=1)[:,None]; worst=[((E[3:-1]-E[1:-3])*m).sum(1).min().round(2) for E in(S[:,:2]+u*S[:,2:3],S[:,:2]-u*S[:,3:4])]
print('folds:',worst,'(must stay over -0.2)')
new='\n'.join('            [%.1f, %.1f, %.1f, %.1f, %.1f],'%tuple(q) for q in rows); print(new)
if arg.write:
    old=re.search(r'line: &\[\n((?:            \[.*\n){%d})'%OLD,s); s=s[:old.start(1)]+new+'\n'+s[old.end(1):]
    open(arg.rust,'w').write(s)
A=lambda r:np.linalg.norm(np.diff(loft(r)[0][:,:2],axis=0),axis=1).sum()
print('move `marks` by', round(A(rows)-A(line[:K]), 1))
