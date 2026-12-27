import sys,glob,os,numpy as np
sys.argv=[sys.argv[0]]+sys.argv[1:]
from read_glb import load,fk,TAKES
def ix(n,*k):
    for i,x in enumerate(n):
        if x and x.split(':')[-1].lower() in [s.lower() for s in k]: return i
first=True
print('take                      speed stride(s) | stance% L R | single(s) L R | step(m) L R | kneeSt L R | kneeSw L R | heelup L R | lean L R(deg on that leg) | drop(mm) L R | fwd')
for f in sorted(glob.glob(TAKES+'/limps/*.glb')):
    n,par,o,q,p=load(f); Q,P=fk(par,o,q,p)
    if first: first=False
    g=lambda *k:P[ix(n,*k)]
    hip=g('root'); S={}
    J={s:[g(s[0].lower()+a) for a in ('femur','tibia','foot','toes')] for s in ('Left','Right')}
    neck=g('lowerneck'); 
    size=np.median(np.linalg.norm(J['Left'][1]-J['Left'][0],axis=1)); sc=.43/size
    v=np.gradient(hip,axis=0)*60*sc; v[:,1]=0
    k=np.ones(31)/31; vs=np.stack([np.convolve(v[:,i],k,'same') for i in range(3)],1); sp=np.linalg.norm(vs,axis=1)
    ok=sp>.6*np.median(sp); ok[:30]=False; ok[-30:]=False
    d=vs/np.maximum(sp[:,None],1e-6); side=np.stack([d[:,2],0*sp,-d[:,0]],1) # left of heading (y up)
    down={}
    for s in J:
        toe=J[s][3];an=J[s][2]; 
        vt=np.linalg.norm(np.gradient(toe,axis=0),axis=1)*60*sc; ht=toe[:,1]*sc; ht=ht-np.percentile(ht,3)
        va=np.linalg.norm(np.gradient(an,axis=0),axis=1)*60*sc
        x=(np.minimum(vt,va)<.45)&(ht<.06)
        for _ in range(2):  # close gaps/short
            e=np.flatnonzero(np.diff(np.r_[0,x.astype(int),0]));
            for a,b in zip(e[1:-1:2],e[2::2]):
                if b-a<8:x[a:b]=True
        e=np.flatnonzero(np.diff(np.r_[0,x.astype(int),0]))
        for a,b in zip(e[::2],e[1::2]):
            if b-a<9:x[a:b]=False
        down[s]=x
    def knee(s):
        a=J[s][0]-J[s][1];b=J[s][2]-J[s][1]
        c=(a*b).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1); return 180-np.degrees(np.arccos(np.clip(c,-1,1)))
    r={}
    tr=neck-hip; lean=np.degrees(np.arctan2((tr*side).sum(1),tr[:,1])); fwd=np.degrees(np.arctan2((tr*d).sum(1),tr[:,1]))
    st=[]
    for s,t in (('Left','Right'),('Right','Left')):
        x,y=down[s],down[t]; single=x&~y&ok
        e=np.flatnonzero(np.diff(x.astype(int))==1)+1
        L=[];SI=[];SW=[]
        for a,b in zip(e[:-1],e[1:]):
            if not ok[a:b].all() or not 25<b-a<150: continue
            st.append((b-a)/60)
            SI.append((x&~y)[a:b].sum()/60); SW.append((knee(s)[a:b][~x[a:b]]).max() if (~x[a:b]).any() else np.nan)
            c=min(a+3,len(x)-1); L.append(((J[s][2][c]-J[t][2][c])*d[c]).sum()*sc)
        r[s]=dict(st=100*x[ok].mean(),si=np.mean(SI) if SI else np.nan,L=np.mean(L) if L else np.nan,ks=np.median(knee(s)[single]) if single.any() else np.nan,sw=np.nanmean(SW) if SW else np.nan,le=np.median(lean[single])if single.any() else np.nan,h=np.median(hip[single,1])*sc if single.any() else np.nan, he=np.percentile((J[s][2][:,1]-J[s][3][:,1])[x&ok],95)*sc if (x&ok).any() else np.nan)
    a,b=r['Left'],r['Right']; m=np.nanmean([a['h'],b['h']])
    pr=lambda k,w='%5.2f':(w%a[k])+' '+(w%b[k])
    print('%-26s %4.2f %4.2f n%2d | %s | %s | %s | %s | %s | %s | %s | %4.0f %4.0f | %3.0f'%(os.path.basename(f)[:-4][:26],np.median(sp[ok]),np.mean(st) if st else 0,len(st),pr('st','%3.0f'),pr('si'),pr('L'),pr('ks','%3.0f'),pr('sw','%3.0f'),pr('he'),pr('le','%5.1f'),1e3*(a['h']-m),1e3*(b['h']-m),np.median(fwd[ok])))
