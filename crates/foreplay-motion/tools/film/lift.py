"""One skeleton with fixed bones through a clip: lift.py IN.npz OUT.npz [from-to] . Metres on somebody of 1.78 m, x right, y up, z to the camera."""
import sys,numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix, coo_matrix
J=[5,6,7,8,9,10,11,12,13,14,15,16]   # shoulders elbows wrists hips knees ankles, left first
# toes: middle of big and small toe
BONES=[(0,1,.36),(6,7,.20),(0,2,.29),(1,3,.29),(2,4,.26),(3,5,.26),(6,8,.44),(7,9,.44),(8,10,.42),(9,11,.42),(0,6,.50),(1,7,.50),(0,7,.565),(1,6,.565),(10,12,.21),(11,13,.21)]
NJ=14
def load(f,a,b):
    d=np.load(f); k=d['k'][a:b]; q=np.zeros((len(k),NJ,4)); q[:,:12]=k[:,J]
    for i,(u,v) in enumerate([(17,18),(20,21)]): q[:,12+i]=(k[:,u]+k[:,v])/2
    return q,float(d['fps'])
def lift(q,fps):
    T=len(q); w=np.clip((q[...,3]-0.2)/0.4,0.0,1)  # trust
    ok=(q[:,:12,3].mean(1)>0.25); w[~ok]=0
    # start: scale from trunk and thigh length with the network's own depth
    y=-q[...,1]; x=q[...,0]
    z=-(q[...,2]-q[:,6:8,2].mean(1)[:,None])       # metres, towards the camera
    s=np.zeros(T)
    for t in range(T):
        num=[];
        for a,b,l in BONES[:14]:
            dz=np.clip(abs(z[t,a]-z[t,b]),0,l*0.95); d=np.hypot(x[t,a]-x[t,b],y[t,a]-y[t,b])
            num.append((d/np.sqrt(l*l-dz*dz+1e-6),l,w[t,a]*w[t,b]))
        num=np.array(num); s[t]=(num[:,0]*num[:,1]*num[:,2]).sum()/max((num[:,1]*num[:,2]).sum(),1e-6)
    good=s>1
    s=np.interp(np.arange(T),np.arange(T)[good],s[good])
    ker=np.hanning(9)[1:-1]; ker/=ker.sum(); s=np.convolve(np.pad(s,3,'edge'),ker,'valid')
    mid=np.stack([x[:,6:8].mean(1),y[:,6:8].mean(1)],1)
    for t in range(T):
        if not ok[t]:
            g=np.arange(T)[ok]; mid[t]=[np.interp(t,g,mid[ok,0]),np.interp(t,g,mid[ok,1])]
    P=np.stack([(x-mid[:,:1])/s[:,None],(y-mid[:,1:])/s[:,None],z],-1); O=P.copy()
    for j in range(NJ):
        g=w[:,j]>0.15
        if g.sum()>1:
            for c in range(3): P[:,j,c]=np.interp(np.arange(T),np.arange(T)[g],P[g,j,c])
    P=np.clip(P,-1.6,1.6)
    ls=np.zeros(T); n=T*NJ*3
    dt=1/fps; sm=np.array([.9,.9,.7,.7,.5,.5,1.1,1.1,.8,.8,.7,.7,.5,.5])*dt*dt*3.0/2.0*10  # how freely each part may jerk
    def f(v):
        p=v[:n].reshape(T,NJ,3); e=np.exp(v[n:])[:,None]
        r=[(w*(p[...,0]*e-O[...,0])/.035).ravel(),(w*(p[...,1]*e-O[...,1])/.035).ravel(),(w*(p[...,2]-O[...,2])/.16).ravel()]
        for a,b,l in BONES: r.append((np.linalg.norm(p[:,a]-p[:,b],axis=1)-l)/.012)
        acc=(p[2:]-2*p[1:-1]+p[:-2])/dt/dt
        r.append((acc/ACC[None,:,None]).ravel()); r.append((v[n:][1:]-v[n:][:-1])/.02); r.append(v[n:]/.25)
        # knees and elbows bend one way only
        L=((p[:,0]-p[:,1])+(p[:,6]-p[:,7])); U=(p[:,0]+p[:,1]-p[:,6]-p[:,7]); F=np.cross(L,U); F/=np.linalg.norm(F,axis=1)[:,None]+1e-6
        for h,k_,a in ((6,8,10),(7,9,11)):
            m=p[:,k_]-(p[:,h]+p[:,a])/2; r.append(np.minimum((m*F).sum(1),0)/.03)
        for h,k_,a in ((0,2,4),(1,3,5)):
            m=p[:,k_]-(p[:,h]+p[:,a])/2; r.append(np.maximum((m*F).sum(1)-.05,0)/.06)
        return np.concatenate(r)
    ACC=np.array([18,18,28,28,40,40,16,16,30,30,36,36,45,45.])
    # sparsity
    def spars():
        R=[];C=[];row=0
        idx=lambda t,j,c:(t*NJ+j)*3+c
        for c in (0,1,2):
            for t in range(T):
                for j in range(NJ):
                    R.append(row);C.append(idx(t,j,c))
                    if c<2: R.append(row);C.append(n+t)
                    row+=1
        for a,b,l in BONES:
            for t in range(T):
                for j in (a,b):
                    for c in range(3): R.append(row);C.append(idx(t,j,c))
                row+=1
        for t in range(T-2):
            for j in range(NJ):
                for c in range(3):
                    for u in range(3): R.append(row);C.append(idx(t+u,j,c))
                    row+=1
        for t in range(T-1): R+= [row,row];C+=[n+t,n+t+1];row+=1
        for t in range(T): R.append(row);C.append(n+t);row+=1
        for g in ((6,8,10),(7,9,11),(0,2,4),(1,3,5)):
            for t in range(T):
                for j in set(g)|{0,1,6,7}:
                    for c in range(3): R.append(row);C.append(idx(t,j,c))
                row+=1
        return coo_matrix((np.ones(len(R)),(R,C)),shape=(row,n+T)).tocsr()
    v=np.r_[P.ravel(),ls]
    S=spars()
    r=least_squares(f,v,jac_sparsity=S,method='trf',loss='soft_l1',f_scale=2.0,max_nfev=40,x_scale=1.0,tr_solver='lsmr')
    p=r.x[:n].reshape(T,NJ,3); e=np.exp(r.x[n:])
    err=np.hypot((p[...,0]*e[:,None]-O[...,0]),(p[...,1]*e[:,None]-O[...,1])); 
    return p,mid,s*e,ok,(err*w).sum()/w.sum()
if __name__=='__main__':
    a,b=(0,None)
    if len(sys.argv)>3: a,b=[int(i) for i in sys.argv[3].split('-')]
    q,fps=load(sys.argv[1],a,b)
    p,mid,s,ok,err=lift(q,fps)
    np.savez(sys.argv[2],p=p,mid=mid,s=s,ok=ok,fps=fps,first=a)
    print(sys.argv[1],'frames',len(p),'off by',round(err*100,1),'cm')
