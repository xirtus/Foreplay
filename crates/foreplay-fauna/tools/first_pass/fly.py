"""The flying shape of a bird from its fitted standing one: the head as it is
carried, the spine behind it drawn out straight."""
import re,math,sys
def fly(path,tail=4,drop=0.05,start=0.30):
    s=open(path).read()
    st=re.search(r"stand: Shape \{\n        line: &\[\n((?:            \[.*\n)+)        \],\n        marks: \[(.*?)\],\n        bow: ([\d.]+)",s)
    L=[[float(x) for x in re.findall(r'-?[\d.]+',l)] for l in st[1].splitlines()]
    neck=float(st[2].split(',')[0]); out=[L[0][:]]; arc=0; y,z=L[0][:2]; prev=0
    for i in range(1,len(L)):
        d=math.dist(L[i][:2],L[i-1][:2]); a=math.atan2(L[i][0]-L[i-1][0],-(L[i][1]-L[i-1][1])) # 0 = straight back
        mid=arc+d/2; k=min(1,max(0,(mid-start*neck)/(.75*neck))); k=k*k*(3-2*k)
        a=a*(1-k)-drop*k; y+=d*math.sin(a); z-=d*math.cos(a); arc+=d
        out.append([y,z]+L[i][2:4]+[L[i][4]*(1 if i<len(L)-tail else 1.4)])
    t="".join("            ["+", ".join(f"{v:.1f}" for v in r)+"],\n" for r in out)
    s=re.sub(r"fly: Shape \{\n        line: &\[\n(?:            \[.*\n)+        \],\n        marks: \[.*?\],\n        bow: [\d.]+",lambda m:f"fly: Shape {{\n        line: &[\n{t}        ],\n        marks: [{st[2]}],\n        bow: {st[3]}",s)
    open(path,'w').write(s)
if __name__=="__main__":
    for p in sys.argv[1:]: fly(p)
