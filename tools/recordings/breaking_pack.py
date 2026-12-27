from contacts import *
import struct
ENDS=[7,12,17,22,27]; keep=[k for k in range(28) if k not in ENDS]
def slog(q):
    q=np.where(q[...,3:]<0,-q,q);n=np.linalg.norm(q[...,:3],axis=-1,keepdims=True);a=2*np.arctan2(n,q[...,3:]);return np.where(n>1e-9,q[...,:3]/np.maximum(n,1e-9)*a,0)
CUT={'85_04':(3.2,20.0),'85_05':(3.0,12.2),'85_08':(2.0,8.4),'85_10':(0,5.6),'85_12':(4.0,35.5),'85_14':(1.8,22.8),'89_04':(5.5,31.5),'90_28':(1.8,6.4)}
b=b'FPBREAK1'+struct.pack('<H',len(CUT)); tot=0
for k,(a,z) in CUT.items():
    f=glob.glob(TAKES+f'/breaking/{k}*')[0]; c,p,C,f0=con(f); n,ix,P,G,h,ank,K=c; L=loc(G).transpose(1,0,2).copy()
    for i in range(1,len(L)):
        s=np.sum(L[i]*L[i-1],1)<0; L[i][s]*=-1
    L=gf(L,1.0,axis=0); L/=np.linalg.norm(L,axis=2,keepdims=True); h=gf(h,1.0,axis=0)
    i=np.arange(int(a*60),min(int(z*60),len(L)-1),2); h=h[i]-[*h[i[0],[0]],0,h[i[0],2]]
    bits=(C[:,i]*(1<<np.arange(16))[:,None]).sum(0).astype('<u2')
    assert abs(h).max()<6.5
    x=np.concatenate([(slog(L[i])[:,keep]/np.pi*32767).reshape(len(i),-1),h*5000],1).round().astype('<i2')
    b+=struct.pack('<H',len(i))+b''.join(x[m].tobytes()+bits[m].tobytes() for m in range(len(i))); tot+=len(i)
    print(k,len(i),h.min(0).round(2),h.max(0).round(2))
open(OUT+'/breaking.bin','wb').write(b); print(len(b),tot/30)
