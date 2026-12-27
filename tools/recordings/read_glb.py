import json,struct,numpy as np,sys,glob,os,re
TAKES=os.environ.get("TAKES","takes"); OUT=os.environ.get("OUT",".")
T={5126:('f4',4),5123:('u2',2),5125:('u4',4),5122:('i2',2),5120:('i1',1),5121:('u1',1)};N={'SCALAR':1,'VEC3':3,'VEC4':4,'MAT4':16}
def load(f):
    b=open(f,'rb').read();n=struct.unpack('<I',b[12:16])[0];j=json.loads(b[20:20+n]);bn=b[28+n:]
    def acc(i):
        a=j['accessors'][i];v=j['bufferViews'][a['bufferView']];d,s=T[a['componentType']];k=N[a['type']]
        o=v.get('byteOffset',0)+a.get('byteOffset',0);x=np.frombuffer(bn,d,a['count']*k,o).reshape(-1,k).astype(float)
        if a.get('normalized'): x=np.maximum(x/{'i2':32767,'i1':127,'u2':65535,'u1':255}[d],-1)
        return x
    nd=j['nodes'];par=[-1]*len(nd)
    for i,x in enumerate(nd):
        for c in x.get('children',[]):par[c]=i
    an=j['animations'][0];end=max(acc(s['input'])[-1,0] for s in an['samplers']);F=int(round(end*60))+1;t=np.arange(F)/60
    q=np.array([np.tile(x.get('rotation',[0,0,0,1]),(F,1)) for x in nd],float);p=np.array([np.tile(x.get('translation',[0,0,0]),(F,1)) for x in nd],float)
    for c in an['channels']:
        s=an['samplers'][c['sampler']];ti=acc(s['input'])[:,0];v=acc(s['output']);k=c['target']['node']
        if c['target']['path']=='scale':continue
        if c['target']['path']=='rotation':
            for i in range(1,len(v)):
                if v[i]@v[i-1]<0:v[i]=-v[i]
            r=np.stack([np.interp(t,ti,v[:,m]) for m in range(4)],1);q[k]=r/np.linalg.norm(r,axis=1,keepdims=True)
        else:p[k]=np.stack([np.interp(t,ti,v[:,m]) for m in range(3)],1)
    order=[];st=[i for i in range(len(nd)) if par[i]<0]
    while st:
        i=st.pop();order.append(i);st+=nd[i].get('children',[])
    return [x.get('name') for x in nd],par,order,q,p
def qm(a,b):
    x,y,z,w=np.moveaxis(a,-1,0);X,Y,Z,W=np.moveaxis(b,-1,0)
    return np.stack([w*X+x*W+y*Z-z*Y,w*Y-x*Z+y*W+z*X,w*Z+x*Y-y*X+z*W,w*W-x*X-y*Y-z*Z],-1)
def rot(q,v):
    u=q[...,:3];c=np.cross(u,v)*2;return v+q[...,3:]*c+np.cross(u,c)
def fk(par,order,q,p):
    Q=np.zeros_like(q);P=np.zeros_like(p)
    for i in order:
        if par[i]<0:Q[i],P[i]=q[i],p[i]
        else:Q[i]=qm(Q[par[i]],q[i]);P[i]=P[par[i]]+rot(Q[par[i]],p[i])
    return Q,P
