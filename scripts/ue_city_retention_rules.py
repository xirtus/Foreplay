#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""BDF rule tokens and numeric traffic/partition policies. No execution or source text."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import zlib

from ue_city_retention import artifact,database,digest,inflate,report,require,source,write
from ue_city_retention_clouds import token

LIMIT=8_000_000
OPERATORS="|()-*[]"
FLOAT=r"-?[0-9]+(?:\.[0-9]+)?"


def grammar(s):
    terms=re.findall(r"[A-Z0-9_]+|[-|()*\[\]]",s)
    require("".join(terms)==s.replace(" ",""),"unsupported grammar symbol")
    stack=[]
    result=[]
    for term in terms:
        if term in ("(","["):stack.append(term)
        if term in (")","]"):
            require(stack and stack.pop()=={")":"(","]":"["}[term],"mispaired grammar")
        result.append(OPERATORS.index(term) if term in OPERATORS else token(term))
    require(not stack,"unbalanced grammar")
    return result


def numeric(row,fields):
    fields=fields.split()
    result={}
    for field in fields:
        if field not in row:continue
        v=row[field]
        if isinstance(v,str):v=float(v)
        require(all(type(x) in (int,float) and math.isfinite(x) for x in (v if isinstance(v,list) else [v])),"numeric field")
        result[field]=v
    return result


def building(obj):
    result=numeric(obj,"mirrorPivot minWallWidth minBldgHeight maxBldgHeight Roof_Inset Roof_Offset SubRoof_Inset SubRoof_Offset")
    result["type"]=token(obj["Type"])
    result["order"]=numeric(obj["LevelsGrammar"],"0 1 2")
    levels={}
    for key,row in obj["Levels"].items():
        require(int(key)==row["LevelNum"],"level identity")
        level=numeric(row,"Height Alignment_Level Topper Repeat")
        level["faces"]={k:[grammar(g) for g in row[k]] for k in ("F0","B0","S0") if k in row}
        level["modules"]=[]
        for m in obj["Modules"].get(key,{}).values():
            require(m["Level"]==int(key),"module level")
            mod=numeric(m,"Mod_Dim Rotation Offset HasWindow")
            mod.update(symbol=token(m["Grammar"]),prototype=token(m["AssetRef"]),groups=[])
            for v in m.get("Props",{}).values():
                g=numeric(v,"Probability MaxLimit")
                g.update(role=token(v["Group_Type"]),anchors=[])
                for a in v["Anchors"].values():
                    x=numeric(a,"Rotation Scale Offset")
                    x.update(prototype=token(a["AssetRef"]),kind=token(a["Type"]),variant=token(a["var"]))
                    g["anchors"].append(x)
                mod["groups"].append(g)
            level["modules"].append(mod)
        levels[key]=level
    result["levels"]=levels
    return result


def config(text):
    fields={}
    section=None
    for line in text.splitlines():
        if line.startswith("["):
            section=line.strip()
            continue
        key,_,v=line.partition("=")
        if key.startswith("wp.Runtime.RuntimeSpatialHash"):
            require(v in ("0","1"),"grid flag")
            fields[key]=int(v)
        if section not in ("[/Script/MassCrowd.MassCrowdSettings]","[/Script/MassTraffic.MassTrafficSettings]"):continue
        kind="traffic" if "Traffic" in section else "crowd"
        if not key or not v or key.endswith("Color") or key.startswith(";"):continue
        blocks=v.split(",RenderColor=")[0]
        nums=[float(s) for s in re.findall(FLOAT,blocks)]
        require(nums and all(math.isfinite(x) for x in nums),"numeric setting")
        fields.setdefault(kind+"."+key.lstrip("+"),[]).append(nums)
    return fields


def verify(data):
    rows=json.loads(inflate(data,LIMIT))
    c=Counter(buildings=len(rows["buildings"]))
    for b in rows["buildings"].values():
        levels=b["levels"]
        c["levels"]+=len(levels)
        for path in b["order"].values():
            require(all(str(k) in levels for k in path),"level rule destination")
            c.update(level_paths=1,level_references=len(path))
        for lv in levels.values():
            c["modules"]+=len(lv["modules"])
            for mod in lv["modules"]:
                require(len(mod["Mod_Dim"])==2,"module dimensions")
                c["window_flags"]+=int("HasWindow" in mod)
                for group in mod["groups"]:
                    c.update(prop_groups=1,anchors=len(group["anchors"]))
                    for a in group["anchors"]:
                        require(all(len(a[k])==3 for k in ("Scale","Rotation","Offset")),"anchor shape")
            for face in lv["faces"].values():
                for pattern in face:
                    c.update(patterns=1,terminals=sum(isinstance(v,str) for v in pattern),
                             repetitions=pattern.count(OPERATORS.index("*")))
    policy=rows["policy"]
    for k in ("traffic.TrafficLaneFilter","traffic.IntersectionLaneFilter","traffic.CrosswalkLaneFilter"):
        require(len(policy[k])==1 and len(policy[k][0])==3,"filter shape")
    for k in ("traffic.SpeedLimits","traffic.LaneDensities","crowd.LaneDensities"):
        c[k]=len(policy[k])
    c["partition_flags"]=sum(key.startswith("wp.") for key in policy)
    require((c["buildings"],c["levels"],c["modules"],c["anchors"],c["partition_flags"])==(28,216,2243,1923,4),"rule counts")
    return {"schema":"foreplay.city-grammar/1","counts":dict(c),"sha256":digest(data),"bytes":len(data)}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path)
    args=cli.parse_args()
    cache="policies.bin"
    if args.root:
        buildings={}
        policy={}
        with database() as db:
            for i,path in db.execute("SELECT id,path FROM files WHERE path LIKE '%.bdf' OR path IN ('Config/DefaultPlugins.ini','Config/DefaultEngine.ini') ORDER BY id"):
                data=source(db,args.root,i)
                if path.lower().endswith(".bdf"):
                    obj=json.loads(data)
                    if "Building" in obj:buildings[i]=building(obj["Building"])
                else:policy.update(config(data.decode("utf-8-sig")))
        block=zlib.compress(json.dumps({"buildings":buildings,"policy":policy},sort_keys=True,
                separators=(",",":"),allow_nan=False).encode())
        verify(block)
        write(cache,block,LIMIT)
    report("rules",verify(artifact(cache).read_bytes()),args.root)


if __name__=="__main__":
    main()
