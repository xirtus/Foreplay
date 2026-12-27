"""Lays the skeleton over the clip, to look at before a track is used: sheet.py CLIP TRACK.npz OUT.jpg PICTURES [from-to]."""
import sys,cv2,numpy as np
B=[(5,6),(11,12),(5,11),(6,12),(5,7),(7,9),(6,8),(8,10),(11,13),(13,15),(12,14),(14,16),(15,19),(16,22),(15,17),(16,20)]
clip,npz,out,n=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]); fr=[int(x) for x in sys.argv[5].split('-')] if len(sys.argv)>5 else None
d=np.load(npz); k=d['k']; cap=cv2.VideoCapture(clip); ims=[]
a,b=fr or (0,len(k)-1); want=np.linspace(a,b,n).astype(int); i=0; tiles=[]
while True:
    ok,im=cap.read()
    if not ok: break
    if i in want:
        q=k[i]; g=q[:23][q[:23,3]>0.3]
        if len(g)>5:
            lo,hi=g[:,:2].min(0),g[:,:2].max(0); c=(lo+hi)/2; s=max(hi-lo)*0.75+8
        else: c=np.array([im.shape[1],im.shape[0]])/2; s=im.shape[0]/2
        z=300/(2*s); M=np.float32([[z,0,150-c[0]*z],[0,z,150-c[1]*z]]); t=cv2.warpAffine(im,M,(300,300),flags=cv2.INTER_CUBIC)
        for (u,v) in B:
            if min(q[u,3],q[v,3])>0.3:
                P=[tuple(int(x) for x in q[j,:2]*z+M[:,2]) for j in (u,v)]
                left=u in(5,7,11,13,15) and v%2==1 or v in(17,19)
                cv2.line(t,*P,(60,60,255) if left else (255,120,0) if u not in(5,11) or v not in(6,12) else (0,255,255),2,cv2.LINE_AA)
        cv2.putText(t,f'{i} {q[5:17,3].mean():.2f}',(6,292),0,0.5,(0,200,0),1); tiles.append(t)
    i+=1
c=6 if n>5 else n
rows=[np.hstack(tiles[r:r+c]+[np.zeros((300,300,3),np.uint8)]*(c-len(tiles[r:r+c]))) for r in range(0,len(tiles),c)]
cv2.imwrite(out,np.vstack(rows))
