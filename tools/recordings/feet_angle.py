from contacts import *
import re
o=own.index
for f in sorted(glob.glob(TAKES+'/breaking/*.glb')):
    c,p,C,f0=con(f); n,ix,P,G,h,ank,K=c
    r=[]
    for s,t,l in(('Left','l',(0,2)),('Right','r',(1,3))):
        G_=G[o(s+'Foot')]
        from scipy.spatial.transform import Rotation as R
        z=R.from_quat(G_).apply([0,0,1])[:,1]; m=C[l[0]]
        raw=P[ix[t+'toes']]-P[ix[t+'foot']]; raw/=np.linalg.norm(raw,axis=1)[:,None]
        r.append((s,np.percentile(z[m],[10,50,90]).round(2).tolist(),'raw foot-toe dir y',np.percentile(raw[m][:,1],[10,50,90]).round(2).tolist()))
    print(os.path.basename(f)[:-4],r)
print([k for k in ix if 'foot' in k or 'toe' in k or 'tib' in k])
