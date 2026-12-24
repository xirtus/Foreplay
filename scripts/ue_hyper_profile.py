"""Check K2 point accounting and private attribute cap curves from supplied packages."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import ue_city_properties as ue
from ue_hyper_scaling import Linear
from ue_hyper_interactions import read
from ue_hyper_items import STORE, DOC, atomic, check, data, key, digest
from ue_surface_nodes import EXCLUDED

OUT=STORE/"profile.json"
RECEIPT=DOC/OUT.name
SCHEMA="foreplay.hyper_profile/1"


def build(root):
    db=STORE/"reference/index.sqlite"
    check(digest(read(db))==json.loads(read(DOC/"port-archive.json"))["database"]["sha256"],"index")
    with closing(sqlite3.connect(db.as_uri()+"?mode=ro&immutable=1",uri=True)) as con:
        files={i:(Path(path),sha.hex()) for i,path,sha in con.execute("select id,path,sha256 from files")}
    def graph(i):
        rel,sha=files[i]
        p=root/rel
        check(p.resolve()==p.absolute() and not EXCLUDED.search(str(rel)) and digest(read(p))==sha,"package")
        old=ue.Decoder
        try:
            if i==237:
                ue.Decoder=Linear
            r=ue.decode(p,rel)
        finally:
            ue.Decoder=old
        return {o["id"]:o for o in r["objects"]},{(x,y) for x,_,y,_ in r["pin_links"]}
    def cdo(records):
        obj,=[data(o) for o in records.values() if o["name"].startswith("Default__")]
        return obj
    def op(nodes,i):
        return data(nodes[i])["FunctionReference"]["MemberName"]
    def pin(nodes,i,k):
        v,=[p["default"] for p in nodes[i]["pins"] if p["name"]==k]
        return int(v or 0)
    buttons,edges=graph(9187)
    check((199,113) in edges and op(buttons,113)=="Server_Try Spend Attribute Points" and
          pin(buttons,113,"Amount Of Points")==1,"single point")
    levels,wires=graph(1910)
    check({(1112,946),(1115,946),(946,1147),(1147,949),(949,650),(650,439),(948,439),(439,440),(440,438)}<=wires
          and pin(levels,948,"B")==-1 and pin(levels,949,"B")==0 and op(levels,949)=="GreaterEqual_IntInt"
          and op(levels,438)=="Server_Change Attribute Value By Attribute Points","balance")
    attributes,edges=graph(104)
    check({(2276,2054),(2276,2055),(2054,562),(2055,565),(562,2056),(565,2056),(2056,2787),(2274,563)}<=edges
          and op(attributes,2056)=="Subtract_DoubleDouble" and op(attributes,562)=="GetRuntimeFloatCurveValue"
          and op(attributes,565)=="GetRuntimeFloatCurveValue","delta curve")
    base=cdo(attributes)
    slots={a["tag"]:b["tag"] for a,b in base["Attribute Max Map"]}
    values,_=graph(237)
    obj,=[data(o) for o in values.values() if o["class"]=="PDA_Attribute_Point_Value_C"]
    curves={}
    for v in obj["Attribute Point Value"]:
        tag=v["Attribute"]["tag"]
        if tag in slots:
            curves[tag.split(".")[-1]]=v["CurveValue"]["Curve"]["EditorCurveData"]["Keys"]
    labels={key(t):t.removeprefix("Skill.").replace("."," ") for t in cdo(levels)["Skills"]["tags"] if not EXCLUDED.search(t)}
    return dict(schema=SCHEMA,inputs=[files[i][1]for i in (9187,1910,104,237)],curves=curves,
                labels=labels, available=len(obj["Attribute Point Value"]),limit=base["Max Amount Of Assigned Attribute Points"])


def report(raw):
    v=json.loads(raw)
    check(v["schema"]==SCHEMA and v["limit"]>0, "profile")
    p=json.loads(read(STORE/"progress.json"))
    s=json.loads(read(STORE/"survival.json"))
    check(v["curves"].keys()==set(s["meters"])|{"Weight"} and v["labels"].keys()<=set(p["skills"]), "joins")
    for curve in v["curves"].values():
        (x,a),(y,b)=curve
        check(x==a==0 and y==1 and b>0,"linear curve")
    return dict(schema=SCHEMA,private_sha256=digest(raw),sources=len(v["inputs"]),curves=v["available"],
                attributes=len(v["curves"]),display_tracks=len(v["labels"]),tracks=len(p["skills"]))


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
