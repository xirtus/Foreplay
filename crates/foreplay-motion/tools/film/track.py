"""A 3D skeleton of one skier in every frame of a clip.
track.py CLIP OUT.npz [seed frame, x, y (share of the picture)] ; FILM_MODELS is the folder of the two networks; everything in pixels, z away from the camera in the same scale."""
import os,sys,cv2,numpy as np,onnxruntime as ort
M=os.environ.get('FILM_MODELS','models')
o=ort.SessionOptions(); o.intra_op_num_threads=int(sys.argv[6]) if len(sys.argv)>6 else 4
det=ort.InferenceSession(f'{M}/yolox_m_humanart.onnx',o,providers=['CPUExecutionProvider'])
net=ort.InferenceSession(f'{M}/rtmw3d.onnx',o,providers=['CPUExecutionProvider'])
W,H=288,384
def people(im):
    k=640/max(im.shape[:2]); q=np.full((640,640,3),114,np.uint8); s=cv2.resize(im,None,fx=k,fy=k); q[:s.shape[0],:s.shape[1]]=s
    r=det.run(None,{det.get_inputs()[0].name:q.transpose(2,0,1)[None].astype(np.float32)})
    d=r[0].reshape(-1,r[0].shape[-1]); d=d[(d[:,4]>0.3)] if d.shape[1]>=5 else np.zeros((0,5))
    return np.c_[d[:,:4]/k,d[:,4]]
def look(im,c,size,a):
    """Skeleton in a crop `size` high round c, turned by a (radians) so that the body stands up."""
    s=H/size; co,si=np.cos(a),np.sin(a)
    M=np.array([[co*s,si*s,0],[-si*s,co*s,0]],np.float32); M[:,2]=[W/2,H/2]-M[:,:2]@c
    p=cv2.warpAffine(im,M,(W,H),flags=cv2.INTER_LINEAR if s>0.7 else cv2.INTER_AREA)
    x=(p[:,:,::-1].astype(np.float32)-[123.675,116.28,103.53])/[58.395,57.12,57.375]
    out=net.run(None,{net.get_inputs()[0].name:x.transpose(2,0,1)[None].astype(np.float32)})
    xs,ys,zs=[q[0] for q in out[:3]]
    score=np.minimum(xs.max(1),ys.max(1))
    xy=np.c_[xs.argmax(1),ys.argmax(1)]/2.0
    z=(zs.argmax(1)/2.0/(288/2)-1)*2.1744869
    R=np.array([[co,-si],[si,co]])
    full=(xy-[W/2,H/2])@R.T/s+c
    return np.c_[full,z,score]
def box(k):
    g=k[:23][k[:23,3]>0.3]
    if len(g)<8: return None
    lo,hi=g[:,:2].min(0),g[:,:2].max(0); return (lo+hi)/2,max(hi-lo)
def lean(k):
    s,h=(k[5]+k[6])/2,(k[11]+k[12])/2; d=(s-h)[:2]; return np.arctan2(d[0],-d[1])
if __name__=='__main__':
    cap=cv2.VideoCapture(sys.argv[1]); fps=cap.get(5); all=[]; last=None; seed=None
    if len(sys.argv)>5 and sys.argv[3]!='-': seed=[float(x) for x in sys.argv[3:6]]
    prev=None; f=0; frames=[]
    while True:
        ok,im=cap.read()
        if not ok: break
        frames.append(im)
    h,w=frames[0].shape[:2]; res=np.zeros((len(frames),133,4)); cuts=[0]
    small=[cv2.resize(cv2.cvtColor(x,cv2.COLOR_BGR2HSV),(64,36)).astype(np.float32) for x in frames]
    for i in range(1,len(frames)):
        a,b=[cv2.calcHist([s.astype(np.uint8)],[0,2],None,[16,16],[0,180,0,256]).ravel() for s in small[i-1:i+1]]
        if np.minimum(a,b).sum()/a.sum()<0.55: cuts.append(i)
    for i,im in enumerate(frames):
        if i in cuts: last=None
        cand=[]
        if last is not None:
            c,size=box(last); a=lean(last)
            v=(c-box(prev2)[0]) if prev2 is not None and box(prev2) else 0
            cand.append(look(im,c+v,size*1.3,a))
        if last is None or cand[0][5:17,3].mean()<0.45 or i%10==0:
            for b in sorted(people(im),key=lambda b:-(b[2]-b[0])*(b[3]-b[1]))[:6]:
                c=np.array([(b[0]+b[2])/2,(b[1]+b[3])/2]); size=max(b[3]-b[1],(b[2]-b[0])*H/W)*1.25
                if last is not None and np.linalg.norm(c-box(last)[0])>0.6*max(box(last)[1],size): continue
                if last is None and seed and i<=seed[0]+2 and np.linalg.norm(c/[w,h]-seed[1:])>0.15: continue
                turns=[0] if last is not None else [0]
                for a in turns: cand.append(look(im,c,size,a))
                if last is None and len(cand)>=2: break
        if cand:
            k=max(cand,key=lambda k:k[5:17,3].mean())
            # Once more, upright and tight.
            if box(k) and (last is None or k[5:17,3].mean()<0.42): 
                c,size=box(k); k2=look(im,c,size*1.25,lean(k)); k=k2 if k2[5:17,3].mean()>k[5:17,3].mean() else k
            res[i]=k
            prev2=last if last is not None else None
            last=k if box(k) and k[5:17,3].mean()>0.3 else None
        else: last=None; prev2=None
        if last is None: prev2=None
    np.savez(sys.argv[2],k=res,fps=fps,size=[w,h],cuts=cuts)
    print(sys.argv[1].split('/')[-1],len(frames),'cuts',cuts,'seen',round(float((res[:,5:17,3].mean(1)>0.5).mean()),2))
