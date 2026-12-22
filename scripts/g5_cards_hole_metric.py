#!/usr/bin/env python3
"""Round 70 G5-2: connected-hole / bald-strip metric over front + profile card views.
mask = |pixel - no-hair baseline| > 8 per channel; holes = background components not
connected to the image border (enclosed gaps inside the hair silhouette)."""
import subprocess, sys, os
from collections import deque
W = H = 512

def raw(p):
    return subprocess.run(['ffmpeg','-v','error','-i',p,'-f','rawvideo','-pix_fmt','rgba','-'],
                          capture_output=True, check=True).stdout

def mask_of(img, base):
    a = raw(img); b = raw(base)
    return [max(abs(a[i*4+c]-b[i*4+c]) for c in range(3)) > 8 for i in range(W*H)]

def holes(mask):
    # flood non-mask from image border; remaining non-mask = enclosed holes
    seen = [False]*(W*H); q = deque()
    for x in range(W):
        for y in (0, H-1):
            i = y*W+x
            if not mask[i] and not seen[i]: seen[i]=True; q.append(i)
    for y in range(H):
        for x in (0, W-1):
            i = y*W+x
            if not mask[i] and not seen[i]: seen[i]=True; q.append(i)
    while q:
        i = q.popleft(); x=i%W; y=i//W
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
            nx=x+dx; ny=y+dy
            if 0<=nx<W and 0<=ny<H:
                j=ny*W+nx
                if not mask[j] and not seen[j]: seen[j]=True; q.append(j)
    comps=[]; vis=[False]*(W*H)
    for i in range(W*H):
        if mask[i] or seen[i] or vis[i]: continue
        q=deque([i]); vis[i]=True; n=0; xs=0; ys=0
        while q:
            k=q.popleft(); n+=1; x=k%W; y=k//W; xs+=x; ys+=y
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
                nx=x+dx; ny=y+dy
                if 0<=nx<W and 0<=ny<H:
                    j=ny*W+nx
                    if not mask[j] and not seen[j] and not vis[j]:
                        vis[j]=True; q.append(j)
        if n>=20: comps.append((n, xs//n, ys//n))
    comps.sort(reverse=True)
    return comps

def main():
    views = {
      'front': (os.environ.get('G5_CARDS_FRONT','port_mounts/persona-tina-g5-2-cards/studio-cards-strandatlas-50mm-dil20-red10.png'),
                'port_mounts/persona-mc-tina-hair-round17/h06-fill30.png',
                'port_mounts/persona-mc-tina-hair-round10/pinned-face-front-0k-baseline.png'),
      'profile': (os.environ.get('G5_CARDS_PROFILE','port_mounts/persona-tina-g5-2-cards/studio-cards-front-profile.png'),
                  'port_mounts/persona-tina-g5-2-cards/studio-strands-front-profile.png',
                  'port_mounts/persona-mc-tina-hair-round48/wardrobe-profile-baseline.png'),
    }
    import json
    out={}
    for view,(cards,strands,base) in views.items():
        for label,path in (('cards',cards),('strands',strands)):
            m=mask_of(path,base); hc=holes(m)
            out[f'{view}_{label}']={'mask_px':sum(m),'holes_ge20px':len(hc),'hole_px':sum(c[0] for c in hc),
                                    'largest_hole_px':hc[0][0] if hc else 0,'largest_hole_centre':hc[0][1:] if hc else None,
                                    'top_holes':[list(c) for c in hc[:5]]}
            print(view,label,out[f'{view}_{label}'])
    json.dump(out,open(os.environ.get('G5_HOLE_OUT','port_mounts/persona-tina-g5-2-cards/g5_cards_hole_metric_r70.json'),'w'),indent=1)
main()
