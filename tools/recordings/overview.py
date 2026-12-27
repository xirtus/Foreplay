import sys,glob,os,numpy as np
from read_glb import load,fk,TAKES
from PIL import Image,ImageDraw
fs=sorted(glob.glob(TAKES+'/breaking/*.glb')); N=16; S=120
im=Image.new('RGB',(N*S,len(fs)*(S+4)),'white'); D=ImageDraw.Draw(im)
for r,f in enumerate(fs):
    n,par,o,q,p=load(f); Q,P=fk(par,o,q,p); ix=n.index
    sc=.43/np.median(np.linalg.norm(P[ix('ltibia')]-P[ix('lfemur')],axis=1)); P=P*sc; P[...,1]-=np.percentile(P[...,1].min(0),2)
    F=P.shape[1]; h=lambda k:P[ix(k)][:,1]
    up=(h('head')<h('root')); print(os.path.basename(f)[:-4],'%.1fs'%(F/60),'head below hips %.0f%%'%(100*up.mean()),'low hips %.0f%%'%(100*(h('root')<.6).mean()),'airborne %.0f%%'%(100*(P[...,1].min(0)>.12).mean()))
    for c in range(N):
        i=int((c+.5)*F/N); ox,oy=c*S+S/2,(r+1)*(S+4)-6; k=S/2.1; m=P[ix('root'),i,0]
        pt=lambda j:(ox+(P[j,i,0]-m)*k,oy-P[j,i,1]*k)
        D.line([c*S,oy,(c+1)*S,oy],'#bbb')
        for j in range(len(n)):
            if par[j]>=0 and 'thumb' not in n[j] and 'finger' not in n[j]:
                col='red' if n[j][0]=='l' and 'lower' not in n[j] else ('blue' if n[j][0]=='r' and n[j]!='root' else 'black')
                D.line([pt(par[j]),pt(j)],col,2)
        x,y=pt(ix('head')); D.ellipse([x-4,y-4,x+4,y+4],'black'); D.text((c*S+2,r*(S+4)),'%.1f'%(i/60),'#555')
im.save('overview.png')
