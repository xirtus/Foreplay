from own_skeleton import *
out=[];M=[]
for f in sorted(glob.glob(TAKES+'/reach/144_2[2-5]*')):
    n,ix,P,G,H,ank,K=convert(f);k='l' if '144_22' in f or '144_23' in f else 'r'
    r=P[ix['root']];h=P[ix[k+'hand']];d=np.hypot(*(h-r)[:,[0,2]].T)
    ev=[i for i in range(12,len(d)-12) if d[i]==d[max(0,i-25):i+26].max() and d[i]>0.52]
    for e,i in enumerate(ev):
        a0=ev[e-1] if e else 0;b0=ev[e+1] if e+1<len(ev) else len(d)-1
        a=a0+int(np.argmin(d[a0:i]));b=i+int(np.argmin(d[i:b0+1]))
        if i-a>90:a=i-60
        if b-i>90:b=i+60
        w=P[ix['lfemur']][a]-P[ix['rfemur']][a];y=np.arctan2(-w[2],w[0]);t=ry(-y)
        g=qm(np.broadcast_to(t,G[:,a:b+1].shape),G[:,a:b+1]);o=0.5*(ank[0][a]+ank[1][a])*[1,0,1]
        hp=rot(t,H[a:b+1]-o);A=[rot(t,x[a:b+1]-o) for x in ank]
        L=loc(g)
        if k=='r':
            L=L[MIR]*np.array([1,-1,-1,1.]);hp=hp*[-1,1,1];A=[A[1]*[-1,1,1],A[0]*[-1,1,1]]
        _,pp=ofk(L,hp);at=pp[own.index('LeftHand')][i-a]
        real=rot(t,(h[i]-[0,0,0])*1.0)
        M.append((os.path.basename(f)[:6],at.round(2),(i-a)/60,(b-i)/60,np.linalg.norm(pp[own.index('LeftFoot')]-A[0],axis=1).max().round(3),np.linalg.norm(pp[own.index('RightFoot')]-A[1],axis=1).max().round(3)))
        F=b-a+1;out.append(np.r_[at,F,i-a,np.concatenate([L.transpose(1,0,2).reshape(F,-1),hp],1).ravel()].astype('<f4'))
for m in M[::4]:print(*m)
print(len(out),K);np.concatenate([[len(out)]]+out).astype('<f4').tofile(TAKES+'/reach.f32')
