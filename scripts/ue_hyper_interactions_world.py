"""Recover the placed interaction network and local gate timeline bindings."""
import argparse
from collections import Counter
from contextlib import closing
import json
import sqlite3
from pathlib import Path
import ue_city_properties as ue
from ue_hyper_items import STORE, DOC, atomic, check, data, digest, key
from ue_hyper_interactions import load, read

OUT = STORE/"fixtures.json"
RECEIPT = DOC/OUT.name
SCHEMA = "foreplay.hyper_fixtures/1"


class Timeline(ue.Decoder):
    def value(self, c, kind, args, depth):
        if kind == "StructProperty" and args and args[0][0] == "RichCurveKey":
            mode, _, weight, t, value, arrive, _, leave, _ = c.unpack("3B6f")
            check(mode in (0, 2) and weight == 0, "unsupported timeline")
            return t, value, arrive, leave
        return super().value(c, kind, args, depth)


def extract(root):
    w, _, world, _ = load()
    db = STORE/"reference/index.sqlite"
    check(digest(read(db)) == json.loads(read(DOC/"port-archive.json"))["database"]["sha256"], "index")
    with closing(sqlite3.connect(db.as_uri()+"?mode=ro&immutable=1", uri=True)) as con:
        src = {i:(Path(p),sha.hex()) for i,p,sha in con.execute("select id,path,sha256 from files")}
        names = {p:i for i,p in con.execute("select id,package from files where package is not null")}
    inputs = {}

    def decode(i):
        rel, sha = src[i]
        path = root/rel
        check(path.resolve()==path.absolute() and digest(read(path))==sha, "source")
        inputs[i] = sha
        _, pkg = ue.read_package(path, path.stat().st_size)
        with path.open("rb") as f:
            header = f.read(pkg["summary"]["header_bytes"])
            dec = Timeline(pkg)
            dec.header(header)
            objects = {n:ue.decode_export(f,header,dec,n) for n in range(1,pkg["summary"]["export_count"]+1)}
        return objects, pkg["imports"]

    def one(objects, cls):
        obj, = [data(o) for o in objects.values() if o["class"]==cls]
        return obj

    def pins(graph, i):
        return {p["name"]:p["default"] for p in graph[i]["pins"]}

    graph, _ = decode(1739)
    wires = {(i,j) for i,_,j,_ in ue.graph(list(graph.values()))["pin_links"]}
    check({(42,29),(29,39),(44,25),(51,22),(54,24),(43,35),(50,36),(45,41),(46,40),(52,23)} <= wires, "switch graph")
    check([pins(graph,n)["On/Off"] for n in (35,36,37,38,40,41)] == ["false","true"]*3, "toggle inversion")
    check(data(graph[39])["FunctionReference"]["MemberName"]=="Interact", "activation")
    button = one(decode(1740)[0], "BoxComponent")
    crank = one(decode(1760)[0], "BP_Valve_Crank_Base_C")
    light, _ = decode(1736)
    defaults = one(light,"BP_Light_Bulb_Base_C")
    flash = one(light, "CurveFloat")["FloatCurve"]["Keys"]
    check(len(flash)==6 and flash[-1][0]==one(light,"TimelineTemplate")["TimelineLength"], "flash")
    leaves = {}
    spans = {}
    for i in (1730,1731,1732):
        g, imports = decode(i)
        if i != 1732:
            frames = one(g,"CurveFloat")["FloatCurve"]["Keys"]
            check(len(frames)==2 and all(a==b==0 for _,_,a,b in frames) and frames[0][:2]==(0.,0.), "ease")
            duration, angle = frames[1][:2]
            check(duration==one(g,"TimelineTemplate")["TimelineLength"] and angle==90., "rotation")
            rate = 1 if i==1730 else one(g,"BP_Door_Double_Base_C")["Open Door Play Rate"]
            spans[i] = duration/rate
        for o in g.values():
            if o["class"]!="StaticMeshComponent" or not o["name"].startswith("SM_Door_"):
                continue
            ref = data(o)["StaticMesh"]
            mesh = names[imports[-1-imports[-1-ref][2]][3].lower()]
            # UE X-forward yaw maps to -Y rotation in Foreplay. The right
            # door uses a second negative multiplier in BP_Door_Double_Base.
            leaves[mesh] = angle if "_Right_" in o["name"] else -angle
    check(len(leaves)==5, "gate leaves")
    fixtures = {}
    groups = {(a["owner"],a["id"]):a for m in world["maps"] for a in m["actors"] if not a["hidden"]}
    for mid in (1767,5699):
        objects,_ = decode(mid)
        unlock = {o["outer"]:data(o)["Locked Interactable"] for o in objects.values()
                  if o["class"]=="AC_Unlock_ViaInteractable_C"}
        keys = {o["outer"]:[key(t) for t in data(o).get("Unlock With These Items",{}).get("tags",[])]
                for o in objects.values() if o["class"]=="AC_Lock_C"}
        for (owner,e),a in groups.items():
            if owner != mid:
                continue
            c = a["class_id"]
            d = data(objects[e])
            role, seconds = "Control", 0.
            if c in (1737,1738):
                role, seconds = "Light", flash[-1][0]
            elif c in (1733,1731,1732):
                role, seconds = "Door", spans[1730 if c==1733 else 1731]
            elif c == 1734:
                role = "Fire"
            elif e not in unlock and not any(k.startswith("Targets to ") for k in d):
                continue
            def edges(name):
                return [f"{mid}/{v}" for v in d.get(name,[])]
            fixtures[f"{mid}/{e}"] = dict(
                role=role, seconds=seconds, inverse=d.get("Inverse door",False),
                color=d.get("Color",defaults["Color"])[:3], level=d.get("Light_Intensity",defaults["Light_Intensity"]),
                active=d.get("Trigger Starts Down",False), pressure=c in (1749,1750,1751,1752),
                crank=c in (1761,1762), locked=e in keys, keys=keys.get(e,[]),
                unlock=[f"{mid}/{target}" for target in unlock.get(e,[])],
                fire=d.get("Activate target actors regardless of state",False),
                mirror=d.get("Turn off when switch is down",False), custom=d.get("Use Custom Toggle",False),
                toggle=edges("Targets to activate"), on=edges("Targets to toggle On"), off=edges("Targets to toggle Off"))
    return dict(schema=SCHEMA,property_sha256=w["property_sha256"],inputs=inputs,fixtures=fixtures,
                flash=flash, leaves=leaves, extent=button["BoxExtent"], offset=button["RelativeLocation"],
                rotation=crank["Minimum Rotation"], threshold=crank["Rotation Required before trigger"])


def report(raw):
    w,_,world,_ = load()
    obj = json.loads(raw)
    check(obj["schema"]==SCHEMA and obj["property_sha256"]==w["property_sha256"], "inputs")
    records = obj["fixtures"]
    check(records.keys()<={f'{a["owner"]}/{a["id"]}' for m in world["maps"] for a in m["actors"]}, "actor")
    totals = Counter()
    roles = Counter()
    for k,v in records.items():
        roles[v["role"]]+=1
        for group in ("toggle","on","off","unlock"):
            check(all(t in records and t!=k for t in v[group]), "link")
            totals[group]+=len(v[group])
        if v["role"]=="Control":
            check(v["unlock"] or v["fire"] or v["mirror"] or v["custom"], "unbound control")
    return dict(schema=SCHEMA,private_sha256=digest(raw),inputs=len(obj["inputs"]),actors=roles,
                links=totals, leaves=len(obj["leaves"]), flash_keys=len(obj["flash"]),
                pressure=sum(v["pressure"] for v in records.values()), cranks=sum(v["crank"] for v in records.values()))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path)
    args = cli.parse_args()
    if args.root:
        check(not OUT.exists() and not RECEIPT.exists(), "new outputs required")
        payload = json.dumps(extract(args.root),sort_keys=True,separators=(",",":")).encode()
        result = report(payload)
        atomic(OUT,payload,0o600)
        atomic(RECEIPT,(json.dumps(result,sort_keys=True,indent=2)+"\n").encode(),0o644)
    result = report(read(OUT))
    check(result==json.loads(read(RECEIPT)), "receipt")
    print(result)
