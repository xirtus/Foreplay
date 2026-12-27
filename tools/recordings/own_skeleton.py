from read_glb import *
own=["Hips","Spine1","Spine2","Chest","Neck1","Neck2","Head","HeadEnd"]
par_=[None,0,1,2,3,4,5,6];off=[(0,0,0),(0,.08,-.01),(0,.1,0),(0,.12,-.01),(0,.24,-.01),(0,.06,.01),(0,.06,.01),(0,.17,0)]
for s,x in(("Left",1),("Right",-1)):
    b=len(own);own+=[s+j for j in("Shoulder","Arm","ForeArm","Hand","HandEnd","Leg","Shin","Foot","ToeBase","ToeEnd")]
    par_+=[3,b,b+1,b+2,b+3,0,b+5,b+6,b+7,b+8]
    off+=[(.02*x,.2,.03),(.155*x,-.01,-.04),(.28*x,0,0),(.26*x,0,0),(.17*x,0,0),(.085*x,-.05,0),(0,-.43,0),(0,-.41,0),(0,-.055,.13),(0,-.025,.06)]
off=np.array(off,float)
src={"Hips":"root","Spine1":"lowerback","Spine2":"upperback","Chest":"thorax","Neck1":"lowerneck","Neck2":"upperneck","Head":"head","HeadEnd":"head"}
for s,a in(("Left","l"),("Right","r")):
    for x,y in(("Shoulder","clavicle"),("Arm","humerus"),("ForeArm","wrist"),("Hand","hand"),("HandEnd","hand"),("Leg","femur"),("Shin","tibia"),("Foot","foot"),("ToeBase","toes"),("ToeEnd","toes")): src[s+x]=a+y
def arc(a,b):
    a=a/np.linalg.norm(a);b=b/np.linalg.norm(b);q=np.r_[np.cross(a,b),1+a@b];return q/np.linalg.norm(q)
def ry(a):return np.array([0,np.sin(a/2),0,np.cos(a/2)])
inv=lambda q:q*np.array([-1,-1,-1,1.])
MIR=[own.index(x.replace("Left","@").replace("Right","Left").replace("@","Right")) for x in own]
def convert(f):
    n,par,o,q,p=load(f);Q,P=fk(par,o,q,p);ix={x.lower():i for i,x in enumerate(n)}
    q0=np.zeros_like(q);q0[...,3]=1;p0=p.copy();_,R=fk(par,o,q0[:,:1],p0[:,:1]);R=R[:,0]
    G=[]
    for i,x in enumerate(own):
        D=Q[ix[src[x]]]
        for k in"Left","Right":
            a=k[0].lower()
            for u,v,w,z in(("Shoulder","clavicle","humerus","Arm"),("Leg","femur","tibia","Shin"),("Shin","tibia","foot","Foot"),("Foot","foot","toes","ToeBase"),("ToeBase","toes","toes_end","ToeEnd")):
                if x==k+u: D=qm(D,np.broadcast_to(arc(off[own.index(k+z)],R[ix[a+w]]-R[ix[a+v]]),D.shape))
        G.append(D)
    G=np.array(G);fl=min(P[ix['lfoot']][:,1].min(),P[ix['rfoot']][:,1].min())
    leg=lambda P:sum(np.linalg.norm(R[ix['l'+a]]-R[ix['l'+b]]) for a,b in(('femur','tibia'),('tibia','foot')))
    K=.84/leg(P);hip=0.5*(P[ix['lfemur']]+P[ix['rfemur']])  # middle of the hip joints
    g=G[0];hips=(hip-[0,fl,0])*K+[0,.055,0]+rot(g,np.array([0,.05,0.]))
    ank=[(P[ix[a]]-[0,fl,0])*K+[0,.055,0] for a in('lfoot','rfoot')]
    return n,ix,P,G,hips,ank,K
def loc(G):
    return np.array([G[0] if par_[i] is None else qm(inv(G[par_[i]]),G[i]) for i in range(len(own))])
def ofk(L,h):
    Q=[];P=[]
    for i in range(len(own)):
        if i==0:Q.append(L[0]);P.append(h)
        else:Q.append(qm(Q[par_[i]],L[i]));P.append(P[par_[i]]+rot(Q[par_[i]],np.broadcast_to(off[i],h.shape)))
    return np.array(Q),np.array(P)
