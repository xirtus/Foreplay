#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Build the optional, local, engine-neutral directed lane acceptance fixture.

No game model or art assets. Source metadata remains in ignored local storage.
"""
import argparse
from collections import Counter
import json
import struct
from ue_city_retention import write,artifact,digest,inflate,report,require
from ue_city_retention_join import receipt,verified,accepts
from ue_city_retention_lanes import HEAD,ZONE,LANE,EDGE,POINT,LIMIT


def convert(data,policy):
    _,nz,nl,ne,np,_=HEAD.unpack_from(data)
    at=HEAD.size+nz*ZONE.size
    def table(fmt,n):
        nonlocal at
        buf=memoryview(data)[at:at+fmt.size*n]
        at+=len(buf)
        return list(fmt.iter_unpack(buf))
    lanes=table(LANE,nl)
    links=table(EDGE,ne)
    points=table(POINT,np)
    roles={}
    for i,(_,mask,*_) in enumerate(lanes):
        if accepts(mask,policy["traffic.TrafficLaneFilter"][0]):roles[i]=0
        elif mask&(1<<int(policy["crowd.CrowdTag"][0][0])):roles[i]=1
    out=bytearray(struct.pack("<8sI",b"FPRTD001",len(roles)))
    stats=Counter(unclassified_lanes=nl-len(roles))
    for i,role in roles.items():
        _,mask,p,q,a,b,*_=lanes[i]
        if role==0:
            stats["vehicles"]+=1
            speed=next(v[3] for v in policy["traffic.SpeedLimits"] if accepts(mask,v[:3]))*0.44704
            weight=next((v[3] for v in policy["traffic.LaneDensities"] if accepts(mask,v[:3])),1.)
        else:
            stats["walkers"]+=1
            speed=1.42
            weight=next((v[1] for v in policy["crowd.LaneDensities"] if mask&(1<<int(v[0]))),1.)
        destinations=[]
        for j,kind,flags in links[a:b]:
            if kind!=1:continue
            if roles.get(j)!=role:
                stats["excluded_links"]+=1
                continue
            destinations.append(j)
        stats["links"]+=len(destinations)
        stats["points"]+=q-p
        out.extend(struct.pack("<IBffII",i,role,speed,weight,q-p,len(destinations)))
        for x,y,z,*_ in points[p:q]:out.extend(struct.pack("<3f",y*.01,z*.01,-x*.01))
        for j in destinations:out.extend(struct.pack("<I",j))
    return out,stats


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    policy=json.loads(inflate(verified("policies.bin",receipt("rules")),8_000_000))["policy"]
    counts=Counter()
    files={}
    for i,meta in receipt("lanes")["files"].items():
        data=inflate(verified(f"lanes-{i}.bin",meta),LIMIT)
        out,stats=convert(data,policy)
        name=f"route-{i}.bin"
        if args.write:write(name,out,10_000_000)
        require(out==artifact(name).read_bytes(),"route fixture mismatch")
        counts.update(stats)
        counts["bytes"]+=len(out)
        files[i]=digest(out)
    report("motion",dict(schema="foreplay.city-route-fixture/1",counts=dict(counts),files=files),args.write)


if __name__=="__main__":
    main()
