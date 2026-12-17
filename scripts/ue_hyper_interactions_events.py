"""Join LI_Event_Manager overlap relays to typed door and bulb listeners."""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import ue_city_properties as ue
from ue_hyper_interactions import read, load
from ue_hyper_items import STORE, DOC, check, data, digest, atomic

OUT = STORE/"event-relays.json"
RECEIPT = DOC/OUT.name
SCHEMA = "foreplay.hyper_relays/1"


class Relay(ue.Decoder):
    def instance(self,c,depth):
        item = super().instance(c,depth)
        if item["script_struct"]==-142 and item["size"]==16:
            item["color"] = ue.Reader(c.data,c.pos-16,c.pos).unpack("4f")[:3]
        return item


def build(root):
    db = STORE/"reference/index.sqlite"
    check(digest(read(db))==json.loads(read(DOC/"port-archive.json"))["database"]["sha256"], "index")
    with closing(sqlite3.connect(db.as_uri()+"?mode=ro&immutable=1",uri=True)) as con:
        files = {i:(Path(p),sha.hex()) for i,p,sha in con.execute("select id,path,sha256 from files")}
    def package(i):
        rel, sha = files[i]
        path = root/rel
        check(path.resolve()==path.absolute() and digest(read(path))==sha, "source")
        return ue.decode(path,rel)
    door = package(1643)
    bulb = package(1647)
    volume = package(1642)
    for graph,pairs in ((door,[(21,12),(21,13)]),(bulb,[(20,11)]),(volume,[(16,21)])):
        check(set(pairs)<={(i,j)for i,_,j,_ in graph["pin_links"]}, "unexpected graph")
    extent, = [data(o)["BoxExtent"] for o in volume["objects"] if o["class"]=="BoxComponent"]
    old = ue.Decoder
    try:
        ue.Decoder = Relay
        level = package(1650)
    finally:
        ue.Decoder = old
    check(level["imports"][141][-1]=="LinearColor", "unsupported color")
    objects = {o["id"]:o for o in level["objects"]}
    fixtures = {}
    for i,o in objects.items():
        if o["class"]!="BP_World_Event_Relay_Overlap_C":
            continue
        v = data(o)
        event, = v["Game state Event triggers"]
        event = event["EventData"]
        check(event["EventToTrigger"]["tag"]=="Event Triggers.Environment.Set Time","event")
        actions = {}
        for j,trigger in v["Direct Event Triggers on actors"]:
            target = f"1650/{j}"
            value = trigger["EventData"]["Value"]
            if objects[j]["class"]=="BP_Door_EventListener_C":
                actions[target] = bool(value.get("Value",False))
                fixtures[target] = dict(role="Door", seconds=1.)
            else:
                check(objects[j]["class"]=="BP_Light_Bulb_EventListerner_C","unsupported target")
                actions[target] = value["color"]
                fixtures[target] = dict(role="Light",seconds=0.25)
        fixtures[f"1650/{i}"] = dict(role="Control",seconds=0.,pressure=True,actions=actions,
                                     request=event["Value"]["Value"],extent=extent)
    return dict(schema=SCHEMA, fixtures=fixtures, inputs=[files[i][1]for i in (1642,1643,1647,1650)])


def report(raw):
    d = json.loads(raw)
    check(d["schema"]==SCHEMA,"schema")
    _,_,world,_=load()
    records=d["fixtures"]
    check(records.keys()<={f'{a["owner"]}/{a["id"]}' for m in world["maps"] for a in m["actors"]}, "actors")
    actions = [(k,v) for row in records.values() for k,v in row.get("actions",{}).items()]
    check(all(records[k]["role"]==("Door" if isinstance(v,bool) else "Light") for k,v in actions),"type")
    return dict(schema=SCHEMA, private_sha256=digest(raw), actors=Counter(v["role"] for v in records.values()),
                links=len(actions), time_requests=sum("request"in v for v in records.values()))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path)
    args=cli.parse_args()
    if args.root:
        check(not OUT.exists() and not RECEIPT.exists(), "new outputs required")
        payload=json.dumps(build(args.root),sort_keys=True,separators=(",",":")).encode()
        result=report(payload)
        atomic(OUT,payload,0o600)
        atomic(RECEIPT,(json.dumps(result,sort_keys=True,indent=2)+"\n").encode(),0o644)
    result=report(read(OUT))
    check(result==json.loads(read(RECEIPT)), "receipt")
    print(result)
