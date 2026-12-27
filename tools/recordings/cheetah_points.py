import json,csv,numpy as np,sys
D=sys.argv[1]+'/'
cal=json.load(open(D+'6_cam_scene_sba.json'))['cameras']
def und(p,c):
    K=np.array(c['k']);d=np.array(c['d']).ravel()
    x=(p[:,0]-K[0,2])/K[0,0];y=(p[:,1]-K[1,2])/K[1,1];r=np.hypot(x,y);t=r.copy()
    for _ in range(12):
        t2=t*t;f=t*(1+d[0]*t2+d[1]*t2**2+d[2]*t2**3+d[3]*t2**4)-r;g=1+3*d[0]*t2+5*d[1]*t2**2+7*d[2]*t2**3+9*d[3]*t2**4;t=t-f/g
    s=np.tan(t)/np.maximum(r,1e-9);ok=t<1.25
    return x*s,y*s,ok
cams=[]
for i in range(6):
    R=list(csv.reader(open(D+f'cam{i+1}_fte.csv')));names=R[0][1::3];kind=R[1][1:4]
    a=np.array([[float(v) if v else np.nan for v in r[1:]] for r in R[2:]]).reshape(len(R)-2,-1,3);cams.append(a)
n,m=cams[0].shape[:2];P=np.full((n,m,3),np.nan);err=np.full((n,m),np.nan)
U=[]
for a,c in zip(cams,cal):
    x,y,ok=und(a[...,:2].reshape(-1,2),c);ok&=np.isfinite(x);U.append((x.reshape(n,m),y.reshape(n,m),ok.reshape(n,m),np.hstack([np.array(c['r']),np.array(c['t'])])))
for f in range(n):
    for j in range(m):
        A=[]
        for x,y,ok,M in U:
            if ok[f,j]:A+=[x[f,j]*M[2]-M[0],y[f,j]*M[2]-M[1]]
        if len(A)<4:continue
        v=np.linalg.svd(np.array(A))[2][-1];X=v[:3]/v[3];P[f,j]=X
        e=[]
        for x,y,ok,M in U:
            if ok[f,j]:
                q=M@np.r_[X,1];e.append(np.hypot(q[0]/q[2]-x[f,j],q[1]/q[2]-y[f,j]))
        err[f,j]=np.max(e)
print(names,kind,n,'err median',np.nanmedian(err),'max',np.nanmax(err),'missing',np.isnan(P).any(2).mean())
np.save('cheetah.npy',P);json.dump(names,open('cheetah.json','w'))
ix={k:i for i,k in enumerate(names)}
z=P[...,2];print('z min per foot',[(k,round(np.nanpercentile(z[:,ix[k]],3),3)) for k in names if 'ankle' in k],'spine z',np.nanmedian(z[:,ix['spine']]))
s=P[:,ix['spine']];print('path',s[::19].round(2).tolist())
L=lambda a,b:np.nanmedian(np.linalg.norm(P[:,ix[a]]-P[:,ix[b]],axis=1))
print('lengths',{(a,b):round(L(a,b),3) for a,b in [('neck_base','spine'),('spine','tail_base'),('r_shoulder','r_front_knee'),('r_front_knee','r_front_ankle'),('r_hip','r_back_knee'),('r_back_knee','r_back_ankle'),('tail_base','tail1'),('tail1','tail2')]})
