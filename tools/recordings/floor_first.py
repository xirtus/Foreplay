import sys
sys.argv=['x']
from own_skeleton import *
from scipy.ndimage import gaussian_filter1d as gf
def take(f):
    n,ix,P,G,h,ank,K=convert(f); L=loc(G)
    # height of the floor: feet flat in the calm parts of the take
    Q,X=ofk(L,h); low=np.minimum(X[own.index('LeftToeBase')][:,1],X[own.index('RightToeBase')][:,1])
    X[...,1]-=np.percentile(low,20)-.025
    return L,X,Q
if __name__=='__main__':
    for f in sorted(glob.glob(TAKES+'/breaking/*.glb')):
        L,X,Q=take(f); F=X.shape[1]; o=own.index
        print('\n',os.path.basename(f)[:-4],F/60)
        s=''
        for i in range(0,F,30):
            low=lambda *k:min(X[o(a),i,1] for a in k)
            t=[low('LeftToeBase','LeftFoot'),low('RightToeBase','RightFoot'),low('LeftHand','LeftHandEnd'),low('RightHand','RightHandEnd'),low('HeadEnd','Head'),low('LeftShoulder','RightShoulder','LeftArm','RightArm','Chest','Neck1'),low('Hips','LeftLeg','RightLeg'),low('LeftShin','RightShin')]
            s+='%4.1f '%(i/60)+''.join(c if v<lim else '.' for c,v,lim in zip('LRlrHBPK',t,(.07,.07,.08,.08,.12,.16,.16,.09)))+' '+'%3d '%(100*min(t))
            if i//30%8==7: s+='\n'
        print(s)
