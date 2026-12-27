import numpy as np,json
P=np.load('cheetah.npy');N=json.load(open('cheetah.json'));ix={k:i for i,k in enumerate(N)}
g=lambda k:P[:,ix[k]]
fps=120
sp=np.gradient(g('spine')[:,:2],axis=0)*fps;v=np.linalg.norm(sp,axis=1);print('speed',v[5::20].round(1))
way=sp/v[:,None]
def pitch(a,b):# + = a higher than b, along way
    d=g(a)-g(b);f=(d[:,:2]*way).sum(1);return np.degrees(np.arctan2(d[:,2],f))
chest=pitch('neck_base','spine');pel=pitch('spine','tail_base')
bend=pel-chest # + = arched (back rounded)
t1=(g('tail1')-g('tail_base'));t2=(g('tail2')-g('tail1'))
tp=lambda d:np.degrees(np.arctan2(d[:,2],-(d[:,:2]*way).sum(1)))
out=lambda k:((g(k)-g('spine'))[:,:2]*way).sum(1)
print('bend min max',np.percentile(bend,[2,50,98]).round(1),'chest',np.percentile(chest,[2,50,98]).round(1),'pelvis',np.percentile(pel,[2,50,98]).round(1))
print(' f bend chest pel | tail1 tail2 | fx RF LF RH LH | z RF LF RH LH | spine z')
for f in range(0,151,3):
    print('%3d %5.0f %5.0f %5.0f | %4.0f %4.0f |'%(f,bend[f],chest[f],pel[f],tp(t1)[f],tp(t2)[f]),*['%5.2f'%out(k)[f] for k in('r_front_ankle','l_front_ankle','r_back_ankle','l_back_ankle')],'|',*['%4.2f'%g(k)[f,2] for k in('r_front_ankle','l_front_ankle','r_back_ankle','l_back_ankle')],'| %4.2f'%g('spine')[f,2])
print('--- by stride, scaled to a puma with neck..tail length 0.78')
k=0.78/0.74
q=['r_front_ankle','l_front_ankle','r_back_ankle','l_back_ankle']
rel={a:(out(a)*k,(g(a)-g('spine'))[:,2]*k) for a in q}
S=[(12,45),(45,75),(75,107),(107,140)]
T=np.linspace(0,1,17)[:-1]
for t in T:
    r=[]
    for a,b in S:
        f=a+t*(b-a);I=lambda y:np.interp(f,np.arange(151),y)
        r.append([I(bend),I(chest),I(pel)]+[I(rel[x][0]) for x in q]+[I(rel[x][1]) for x in q])
    m=np.mean(r,0);print('%.2f bend %4.0f chest %4.0f pel %4.0f | %5.2f %5.2f %5.2f %5.2f | %5.2f %5.2f %5.2f %5.2f'%(t,*m))
