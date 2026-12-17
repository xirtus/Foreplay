#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Recover localized, inherited and literal text from placed Hyper displays.

Mirrors FTextHistory_Base (TextHistory.cpp), UTextRenderComponent
(TextRenderComponent.cpp) and the transform chain in ue_hyper_world.py.
All text and placement data stay under the private mount. The supplemental
layer intentionally leaves the world and save identity unchanged.
"""
import argparse
from collections import Counter,defaultdict
import gzip
import hashlib
import json
import math
import re
import sqlite3
import ue_hyper_world as world
from ue_gameplay_rules import receipt, require
from ue_surface_nodes import EXCLUDED

DOC=world.REPORT.parent
STORE=world.ARCHIVE
PROPS={"Text","HorizontalAlignment","VerticalAlignment","WorldSize","LDMaxDrawDistance","CachedMaxDrawDistance"}
SCHEMA="foreplay.hyper_signs/1"
NON_DISPLAY=re.compile(r"\b(?:spear|shield|axe|mace|rounds?|dagger|punch|ranged|archer|bow|targeting|parry|equip and use)\b|\b\d+(?:\.\d+)?\s*(?:[x×]\s*\d+\s*)?mm\b",re.I)

def localized(value):
    if value is None or isinstance(value,str):
        return (value or "",False)
    require(isinstance(value,list) and len(value)==3 and all(isinstance(s,str) for s in value),
            "Unsupported display text history")
    # Archive stores [namespace, identity, source string]. The first two
    # fields may be empty or numeric-looking and are never public labels.
    return value[2],True

def component_chain(nodes,bound,actor,component):
    root=actor["fields"].get("RootComponent")
    steps=[]
    seen=set()
    while component!=root:
        require(component not in seen and len(seen)<128 and 0<component<=len(nodes),"Invalid sign parent")
        seen.add(component)
        node=nodes[component-1]
        require(node["id"]==component and node["outer"]==actor["id"],"Wrong sign owner")
        p={**world.attrs(node),**bound.get(component,{})}
        mask=sum(1<<i for i,k in enumerate(("bAbsoluteLocation","bAbsoluteRotation","bAbsoluteScale")) if p.get(k))
        steps.append(dict(trs=world.vectors(node,p),absolute=mask))
        component=p.get("AttachParent",0)
        if component==0:
            return list(reversed(steps))
    return actor["chain"]+list(reversed(steps))

def collect(package,owner,actors,templates,stats):
    nodes=package["objects"]
    grouped=defaultdict(list)
    for node in nodes:
        if (owner,node["outer"]) in actors and node["class"].endswith("Component"):
            grouped[node["outer"]].append(node)
    for ident,parts in grouped.items():
        components=[n for n in parts if n["class"]=="TextRenderComponent"]
        if not components:continue
        actor=actors[(owner,ident)]
        bound=templates.bind(package,nodes[ident-1],parts)
        signs=[]
        for n in components:
            stats["components"]+=1
            raw=world.attrs(n)
            props={**raw,**bound.get(n["id"],{})}
            text,translated=localized(props.get("Text"))
            stats["localized" if translated else "literal" if text else "empty"]+=1
            if not text.strip():continue
            if any(props.get(k) for k in ("bHiddenInGame","bIsEditorOnly")) or actor["hidden"] or not all(
                props.get(k,True) for k in ("bVisible","bRenderInMainPass")):
                stats["hidden"]+=1
                continue
            if (EXCLUDED.search(text) or NON_DISPLAY.search(text) or EXCLUDED.search(actor["class"])
                or actor["class"].startswith("BP_Pickup_AndEquip") or owner==179):
                stats["excluded"]+=1
                continue
            chain=component_chain(nodes,bound,actor,n["id"])
            size=float(props.get("WorldSize",30))
            h=props.get("HorizontalAlignment","EHTA_Left")
            v=props.get("VerticalAlignment","EVRTA_TextBottom")
            distance=float(props.get("LDMaxDrawDistance",props.get("CachedMaxDrawDistance",0.)))
            require(0<len(text.encode())<=2048 and 0.001<=size<=100000 and 0<=distance<=1.e8 and math.isfinite(size),
                "Invalid sign dimensions")
            require(h in ("EHTA_Left","EHTA_Center","EHTA_Right") and v in ("EVRTA_TextCenter","EVRTA_TextBottom","EVRTA_TextTop","EVRTA_QuadTop"),
                "Unsupported sign alignment")
            signs.append(dict(text=text,size=size,alignment=h,vertical=v,chain=chain,reach=distance/100.))
            stats["renderable"]+=1
            stats["localized_renderable"]+=translated
            stats["inherited"]+=bool(PROPS.intersection(set(props)-set(raw)))
            stats["distance_limited"]+=distance>0
        yield dict(owner=owner,actor=ident,signs=signs)

def compile_layer():
    data=(STORE/"scene/world.json").read_bytes()
    require(world.digest(data)==json.loads(world.REPORT.read_bytes())["world_sha256"],"Sign world changed")
    project=json.loads(data)
    actors={(a["owner"],a["id"]):a for m in project["maps"] for a in m["actors"]}
    database=(STORE/"reference/index.sqlite").resolve().as_uri()+"?mode=ro&immutable=1"
    with sqlite3.connect(database,uri=True) as db:
        files=dict(db.execute("select path,id from files"))
    path=STORE/"properties/properties.jsonl.gz"
    templates=world.Templates(Counter(),PROPS)
    rows=[]
    digest=hashlib.sha256()
    with gzip.open(path) as lines:
        for line in lines:
            digest.update(line)
            if b'"primary":"Blueprint"' in line[:500]:
                templates.index(json.loads(line))
            if b'"TextRenderComponent"' in line and (b'.umap"' in line[:500] or b"__ExternalActors__" in line[:500]):
                rows.append(json.loads(line))
    source=digest.hexdigest()
    require(source==project["property_sha256"]==json.loads((DOC/"property-index.json").read_bytes())["uncompressed_sha256"],"Sign lineage")
    stats=Counter()
    entries=[e for row in rows for e in collect(row,files[row["path"]],actors,templates,stats)]
    entries.sort(key=lambda e:(e["owner"],e["actor"]))
    bound={(e["owner"],e["actor"]) for e in entries}
    require(len(bound)==len(entries) and all(k in bound for k,a in actors.items() if "RenderedSigns" in a["fields"]),
        "Ambiguous sign actor")
    stats["actors"]=len(entries)
    require(stats["localized_renderable"]>0 and stats["components"]>=stats["renderable"]>0,"No localized signs")
    return world.data(dict(schema=SCHEMA,property_sha256=source,entries=entries)),dict(stats)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    data,counts=compile_layer()
    receipt(STORE/"scene",DOC/"signs.json",SCHEMA,{"signs.json":data},counts,args.write)
