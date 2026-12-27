from read_glb import *
import struct
v=np.fromfile(TAKES+'/reach.f32','<f4');J=28;N=int(v[0]);i=1;b=b'FPREACH1'+struct.pack('<H',N);HZ=15
ENDS=[7,12,17,22,27]
keep=[k for k in range(J) if k not in ENDS]
def slog(q):
    q=np.where(q[...,3:]<0,-q,q);n=np.linalg.norm(q[...,:3],axis=-1,keepdims=True);a=2*np.arctan2(n,q[...,3:]);return np.where(n>1e-9,q[...,:3]/np.maximum(n,1e-9)*a,0)
mx=0;tot=0
from scipy.ndimage import gaussian_filter1d
for _ in range(N):
    at=v[i:i+3];F=int(v[i+3]);t=int(v[i+4]);i+=5;x=v[i:i+F*(4*J+3)].reshape(F,-1).astype(float);i+=F*(4*J+3)
    q=x[:,:4*J].reshape(F,J,4)
    for f in range(1,F):
        s=np.sum(q[f]*q[f-1],1)<0;q[f][s]*=-1
    q=gaussian_filter1d(q,1.2,axis=0,mode='nearest');q/=np.linalg.norm(q,axis=2,keepdims=True)
    h=gaussian_filter1d(x[:,4*J:],1.2,axis=0,mode='nearest')
    M=int(np.ceil((F-1)/60*HZ))+1;ts=np.arange(M)*60/HZ
    ts=np.minimum(ts,F-1);a=ts.astype(int).clip(0,F-2);u=(ts-a)[:,None]
    H=h[a]*(1-u)+h[a+1]*u;Q=q[a]*(1-u[...,None])+q[a+1]*u[...,None];Q/=np.linalg.norm(Q,axis=2,keepdims=True)
    L=slog(Q)[:,keep];mx=max(mx,abs(L).max());tot+=M
    b+=struct.pack('<5fH',*at,t/60,(F-1)/60,M)+np.round(np.concatenate([L.reshape(M,-1)/np.pi*32767,H*10000],1)).astype('<i2').tobytes()
open(OUT+'/reach.bin','wb').write(b);print(len(b),mx,tot,N)
