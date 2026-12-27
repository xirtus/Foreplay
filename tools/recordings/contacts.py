from floor_first import *
from scipy.ndimage import minimum_filter1d as mf
PARTS=[('ltoes',.025),('rtoes',.025),('lfoot',.06),('rfoot',.06),('lhand',.05),('rhand',.05),('head_end',.03),('lhumerus',.06),('rhumerus',.06),('thorax',.10),('lfemur',.10),('rfemur',.10),('ltibia',.05),('rtibia',.05),('lradius',.04),('rradius',.04)]
def con(f):
    c=convert(f); n,ix,P,G,h,ank,K=c
    fl=np.percentile(np.minimum(P[ix['ltoes']][:,1],P[ix['rtoes']][:,1]),20)
    p=np.array([(P[ix[a]]-[0,fl,0])*K for a,_ in PARTS]); r=np.array([r for _,r in PARTS])[:,None]
    H=p[...,1]-r; f0=gf(np.minimum(mf(H,121,axis=1),.045),12,axis=1)
    v=np.linalg.norm(np.gradient(gf(p,1.5,axis=1),axis=1),axis=-1)*60
    up=np.abs(np.gradient(gf(p[...,1],1.5,axis=1),axis=1))*60
    lim=np.array([.055]*4+[.06]*2+[.05]*10)[:,None]
    C=(H-f0<lim)&(np.where(np.arange(16)[:,None]<6,v,up*1.4)<np.array([1.0]*4+[.6]*2+[.8]*10)[:,None])
    for k in range(16):   # close short holes, drop flickers
        for val,mn in((False,6),(True,4)):
            x=C[k]; e=np.flatnonzero(np.diff(np.r_[2,x.astype(int),2])); 
            for a,b in zip(e[:-1],e[1:]):
                if x[a]==val and b-a<mn and a>0 and b<len(x): x[a:b]=not val
    # Nobody floats: who has nothing on the floor falls, 9.8 m/s2. Who doesn't fall stands on something: the lowest there is.
    cm=h[:,1]*.6+P[ix['thorax']][:,1]*K*.4; acc=np.gradient(np.gradient(gf(cm,3.0)))*3600
    held=~C.any(0)&(acc>-6.0); e=np.flatnonzero(np.diff(np.r_[0,held.astype(int),0])); D=H-f0
    for a,b in zip(e[::2],e[1::2]):
        if b-a<5: continue
        d=gf(D[:,a:b],2.0,axis=1); C[:,a:b]|=d<d.min(0)+.02
    for k in range(16):
        for val,mn in((False,6),(True,4)):
            x=C[k]; e=np.flatnonzero(np.diff(np.r_[2,x.astype(int),2]))
            for a,b in zip(e[:-1],e[1:]):
                if x[a]==val and b-a<mn and a>0 and b<len(x): x[a:b]=not val
    return c,p,C,f0
if __name__=='__main__':
    for f in sorted(glob.glob(TAKES+'/breaking/*.glb')):
        c,p,C,f0=con(f); print('\n',os.path.basename(f)[:-4],'floor',(100*f0[:,::60].min(1)).round().astype(int).tolist())
        print('nothing',(~C.any(0)).mean().round(2))
        s=''
        for i in range(0,C.shape[1],15):
            s+=''.join(ch for ch,b in zip('ABabLRHstCpqkmef',C[:,i]) if b).ljust(1,'-')+' '
            if i//15%4==3: s+='| '
        print(s)
