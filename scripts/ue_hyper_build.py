"""Map actual building rows to inventory costs and private mounted mesh IDs."""
import argparse
from contextlib import closing
import gzip
import hashlib
import json
import sqlite3
from ue_hyper_items import STORE, DOC, SUFFIX, atomic, check, data, digest, key, open_read
from ue_hyper_interactions import load, read
from ue_city_properties import values, schema_defaults

OUT = STORE/"building.json"
RECEIPT = DOC/"building.json"
SCHEMA = "foreplay.hyper_building/1"


def build():
    w, _, _, _ = load()
    table = gzip.decompress(read(STORE/"properties/tables.json.gz"))
    check(digest(table)==w["tables_sha256"], "wrong tables")
    buildable, = [t for t in json.loads(table) if t["schema"]=="F_Buildable_Info"]
    raw_defaults = None
    h = hashlib.sha256()
    with open_read(STORE/"properties/properties.jsonl.gz") as f, gzip.GzipFile(fileobj=f) as stream:
        for raw in stream:
            h.update(raw)
            if b"F_Buildable_Info.uasset" in raw:
                record = json.loads(raw)
                if record["path"].endswith("/F_Buildable_Info.uasset"):
                    raw_defaults, = [o for o in record["objects"] if "VariablesDescriptions" in values(o)]
    check(h.hexdigest()==w["property_sha256"] and raw_defaults, "missing structure")
    defaults = {SUFFIX.sub("",k):v for k,(_,v) in schema_defaults(raw_defaults).items() if type(v) in (int,bool,float)}
    path = STORE/"reference/index.sqlite"
    check(digest(read(path)) == json.loads(read(DOC/"port-archive.json"))["database"]["sha256"],"wrong index")
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        meshes = {k.casefold():i for k,i in db.execute("select package,id from files where class='StaticMesh'")}
    records = {}
    for name,row in buildable["rows"].items():
        v = {**defaults,**data(row)}
        handle = v.get("Mesh")
        records[key(name)] = dict(
            name=name,mesh=meshes[handle[0].casefold()] if handle else None,
            actor=v.get("Actor",["",""])[1],durability=v["MaximumDurability"],
            spline=v["IsaSplineBuilding"],align=v["AllignBuildabletonormal"],
            snap_only=v["CanonlybebuildatSnappingPoint"],minimum=v["Minimumacceptableangle"],
            maximum=v["Maximumacceptableangle"],foundation=v["Canbeplacedonfoundationsandceilings"],
            interactive=v["CanInteractAfterBuildisFinished"],repair=v["CanbeRepaired"],
            reclaim=v["FinishedbuildRefurbishRate"] if v["FinishedbuildcanbeRefurbished"] else None)
    return dict(schema=SCHEMA,property_sha256=w["property_sha256"],records=records)


def report(raw):
    w, _, _, _ = load()
    source = json.loads(raw)
    check(source["schema"]==SCHEMA and source["property_sha256"]==w["property_sha256"],"source identity")
    records = source["records"]
    check(records.keys()==w["building"].keys(), "incomplete costs")
    bounds = json.loads(read(STORE/"scene/mesh-bounds.json"))
    targets = [v for k,v in records.items() if w["building"][k]]
    for v in targets:
        check(v["mesh"] and str(v["mesh"]) in bounds and (STORE/"scene/meshes"/f'{v["mesh"]}.fpm').is_file(),
              "missing mesh or bounds")
    return dict(schema=SCHEMA,property_sha256=w["property_sha256"],private_sha256=digest(raw),
                rows=len(records),with_resource_cost=len(targets),distinct_meshes=len({v["mesh"] for v in targets}),
                spline=sum(v["spline"] for v in targets),steep_surface=sum(v["minimum"]>=60 for v in targets))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    if not args.verify:
        check(not OUT.exists() and not RECEIPT.exists(),"refusing replacement")
        payload = json.dumps(build(),sort_keys=True,separators=(",",":")).encode()
        aggregate = report(payload)
        atomic(OUT,payload,0o600)
        atomic(RECEIPT,(json.dumps(aggregate,sort_keys=True,indent=2)+"\n").encode(),0o644)
    aggregate = report(read(OUT))
    check(aggregate==json.loads(read(RECEIPT)),"report mismatch")
    print(aggregate)
