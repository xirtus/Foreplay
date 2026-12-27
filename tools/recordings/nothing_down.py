from contacts import *
for f in sorted(glob.glob(TAKES+'/breaking/*.glb')):
    c,p,C,f0=con(f); n,ix,P,G,h,ank,K=c
    cm=h[:,1]*.6+P[ix['thorax']][:,1]*K*.4   # rough middle of the body
    air=~C.any(0); e=np.flatnonzero(np.diff(np.r_[0,air.astype(int),0])); out=[]
    H=p[...,1]-np.array([r for _,r in PARTS])[:,None]
    for a,b in zip(e[::2],e[1::2]):
        if b-a<9: continue
        t=np.arange(b-a)/60; q=np.polyfit(t,cm[a:b],2); k=H[:,a:b].mean(1).argmin()
        out.append(f'{a/60:.2f}+{(b-a)/60:.2f} acc {2*q[0]:.1f} low {PARTS[k][0]} {100*H[k,a:b].min():.0f}..{100*H[k,a:b].max():.0f}')
    print(os.path.basename(f)[:5],air.mean().round(2),'; '.join(out))
