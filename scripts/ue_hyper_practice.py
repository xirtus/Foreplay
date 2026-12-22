"""Validate six training XP component bindings and a periodic attribute pad."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import ue_city_properties as ue
from ue_hyper_interactions import read, load
from ue_hyper_items import STORE, DOC, atomic, check, data, key, digest
from ue_surface_nodes import EXCLUDED

OUT=STORE/"practice.json"
RECEIPT=DOC/OUT.name
SCHEMA="foreplay.hyper_practice/1"


def build(root):
    db=STORE/"reference/index.sqlite"
    check(digest(read(db))==json.loads(read(DOC/"port-archive.json"))["database"]["sha256"],"index")
    with closing(sqlite3.connect(db.as_uri()+"?mode=ro&immutable=1",uri=True)) as con:
        files={i:(Path(path),sha.hex()) for i,path,sha in con.execute("select id,path,sha256 from files")}
    def graph(i):
        rel,sha=files[i]
        p=root/rel
        check(p.resolve()==p.absolute() and not EXCLUDED.search(str(rel)) and digest(read(p))==sha,"package")
        r=ue.decode(p,rel)
        return {o["id"]:o for o in r["objects"]},{(x,y)for x,_,y,_ in r["pin_links"]}
    pads,edges=graph(120)
    check((19,17)in edges and (43,19)in edges and (22,15)in edges,"timer graph")
    def pin(i,name):
        v,=[p["default"] for p in pads[i]["pins"] if p["name"]==name]
        return v
    period=float(pin(15,"Time"))
    check(period==float(pin(19,"B")) and pin(15,"bLooping")=="true","timer defaults")
    cdo,=[data(o)for o in pads.values() if o["name"].startswith("Default__")]
    trigger,=[data(o)for o in graph(7176)[0].values()if o["class"]=="SphereComponent"]
    example,edges=graph(1912)
    check(data(example[21])["EventReference"]["MemberName"]=="ReceiveAnyDamage" and (21,26)in edges,"training callback")
    xp,=[data(o)["XP"]["Values"] for o in example.values()if o["class"]=="AC_XP_Provider_C"]
    reward,=xp
    target=key(reward["GameplayTag"]["tag"])
    level,_=graph(1921)
    actors=[]
    for n,o in level.items():
        if o["class"]=="BP_DestroyThisActor_C":
            provider=level[data(o)["AC_XP_Provider"]]
            check(provider["outer"]==n and provider["class"]=="AC_XP_Provider_C" and
                  "XP" not in data(provider),"unexpected XP override")
            actors.append(f"1921/{n}")
    return dict(schema=SCHEMA,inputs=[files[i][1]for i in (120,7176,1912,1921)],actors=actors,
                skill=target,xp=reward["Value"],period=period,change=-period*cdo["Damage per second"],
                radius=trigger["SphereRadius"]*.01,offset=trigger["RelativeLocation"][2]*.01)


def report(raw):
    v=json.loads(raw)
    _,_,world,_=load()
    actors=[a for m in world["maps"]for a in m["actors"]]
    check(v["schema"]==SCHEMA and v["period"]>0 and v["change"]<0 and v["xp"]>0 and
          v["skill"]in json.loads(read(STORE/"progress.json"))["skills"],"contract")
    check(set(v["actors"])=={f'{a["owner"]}/{a["id"]}' for a in actors if a["class"]=="BP_DestroyThisActor_C"},"actor set")
    return dict(schema=SCHEMA,private_sha256=digest(raw),sources=len(v["inputs"]),practice=len(v["actors"]),
                periodic_pads=sum(a["class"]=="BP_InteractionPad_Attributes_ContinuousDamage_C"for a in actors))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path)
    args=cli.parse_args()
    if args.root:
        check(not OUT.exists() and not RECEIPT.exists(),"new outputs required")
        payload=json.dumps(build(args.root),sort_keys=True,separators=(",",":")).encode()
        result=report(payload)
        atomic(OUT,payload,0o600)
        atomic(RECEIPT,(json.dumps(result,sort_keys=True,indent=2)+"\n").encode(),0o644)
    result=report(read(OUT))
    check(result==json.loads(read(RECEIPT)),"receipt")
    print(result)
