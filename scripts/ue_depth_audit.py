"""Cross-check local metadata against its public receipts, without project files.

python3 -B scripts/ue_depth_audit.py --derive city-sample
python3 -B scripts/ue_depth_audit.py --publish
python3 -B scripts/ue_depth_audit.py --verify

Derivation reads an existing private stream once and creates a private summary
of logical flow by file ID and aggregate export status. Publication and
verification require the local archive and no source placement.
"""
import argparse
from collections import Counter,defaultdict
from contextlib import closing
import gzip
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from ue_city_code_index import ROOT, check, atomic, open_read, safe_path
from ue_depth_audit_graphs import graph_summary

MAIN=("city-sample","hyper-gamedev-suite","lyra-starter-game","voyager-fps","moores-rpg")
DOC=ROOT/"docs/ports"
AUDIT=DOC/"rewrite-source-audit"
EXTRA=tuple(sorted(p.stem for p in (AUDIT/"indices").glob("*.json")))
STORE=ROOT/"port_mounts/port-archives"


def read(p):
    with open_read(p) as f:
        return json.load(f)


def sha(p):
    with open_read(p) as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def paths(key):
    check(key in MAIN+EXTRA,"Unknown project")
    folder=STORE/("city-sample-5.9" if key=="city-sample" else key)
    archive,props,behavior=[read(DOC/key/(name+".json") if key in MAIN else AUDIT/dirname/(key+".json"))
        for name,dirname in [("port-archive","indices"),("property-index","properties"),("behavior-index","behavior")]]
    return folder,archive,props,behavior


def connect(folder,archive):
    dbpath=folder/"reference/index.sqlite"
    check(sha(dbpath)==archive["database"]["sha256"],"Database digest mismatch")
    db=sqlite3.connect(dbpath.as_uri()+"?mode=ro&immutable=1",uri=True)
    db.execute("PRAGMA trusted_schema=OFF")
    return closing(db)


def supplemental(folder,props,key):
    with open_read(folder/"properties"/(key+".json.gz")) as f:
        raw=gzip.decompress(f.read())
    check(hashlib.sha256(raw).hexdigest()==props[key+"_sha256"],"Supplement hash mismatch")
    rows=json.loads(raw)
    result={row["path"]:row for row in rows}
    check(len(rows)==len(result),"Duplicate supplementary path")
    return result


def cache_path(folder,props):
    base=folder/"depth.json.gz"
    if base.exists():
        with open_read(base) as f:
            data=json.loads(gzip.decompress(f.read()))
        if any(data[k]!=props[field] for k,field in
                [("property","uncompressed_sha256"),("legacy","legacy_sha256"),("map_pins","map_pins_sha256")]):
            ident=hashlib.sha256((props["uncompressed_sha256"]+props["legacy_sha256"]+props["map_pins_sha256"]).encode())
            return folder/("depth-"+ident.hexdigest()[:16]+".json.gz")
    return base


def derive(key):
    folder,archive,props,_=paths(key)
    dest=cache_path(folder,props)
    check(not dest.exists(),"Existing depth cache")
    check(not props.get("skip"),"No property stream")
    with connect(folder,archive) as db:
        source={p:(i,n) for i,p,n in db.execute("SELECT id,path,exports FROM files WHERE status!='digest_only'")}
    pins=supplemental(folder,props,"map_pins")
    legacy=supplemental(folder,props,"legacy")
    statuses=defaultdict(Counter)
    outcomes=Counter()
    hashes=hashlib.sha256()
    graphs={}
    with open_read(folder/"properties/properties.jsonl.gz") as f,gzip.GzipFile(fileobj=f) as rows:
        for raw in rows:
            hashes.update(raw)
            row=json.loads(raw)
            path=row["path"]
            fid,exports=source.pop(path)
            row=legacy.pop(path,row)
            patch=pins.pop(path,None)
            if patch:
                for num,table in patch["tables"].items():
                    row["objects"][int(num)-1]["pins"]=table
                row["pin_links"]+=patch["additional_pin_links"]
            objects=row.get("objects",[])
            check(len(objects)==exports,"Unexpected export count")
            for obj in objects:
                label=obj["status"]
                statuses[label]["exports"]+=1
                if "serial_bytes" in obj:
                    statuses[label]["serial_bytes"]+=obj["serial_bytes"]
                else:
                    statuses[label]["size_not_decoded"]+=1
            outcomes["packages"]+=1
            outcomes["packages_with_tagged_export"]+=any(o["status"]=="tagged" for o in objects)
            outcomes["packages_with_unparsed_export"]+=any(o["status"] not in ("tagged","art_omitted","no_script") for o in objects)
            if row.get("pin_links") or row.get("pcg_edges") or any(x in raw for x in
                (b'K2Node',b'BehaviorTree',b'BTComposite_',b'PCGGraph',b'EnvQuery',b'StateTree')):
                result=graph_summary(row)
                if result:
                    graphs[str(fid)]=result
    check(not source and not pins and not legacy,"Unconsumed metadata")
    check(hashes.hexdigest()==props["uncompressed_sha256"],"Property stream mismatch")
    payload={"database":archive["database"]["sha256"],"property":hashes.hexdigest(),
             "legacy":props["legacy_sha256"],"map_pins":props["map_pins_sha256"],
             "outcomes":outcomes,"export_status":statuses,"graphs":graphs}
    atomic(dest,gzip.compress(json.dumps(payload,sort_keys=True,separators=(",",":")).encode(),mtime=0),0o600)
    print(key,outcomes,len(graphs),flush=True)


def census(db, archive):
    """Independent totals. Count package lengths once, irrespective of export overlap."""
    kinds,extensions=defaultdict(Counter),defaultdict(Counter)
    groups=Counter()
    for path,kind,size,status in db.execute("SELECT path,kind,size,status FROM files"):
        ext=Path(path).suffix.lower()
        if not re.fullmatch(r"\.[a-z0-9_-]{1,24}",ext):
            ext="other"
        check(size>=0 and status in ("tables_verified","digest_only"),"Unknown file status")
        for dest in (kinds[kind],extensions[ext]):
            dest["files"]+=1
            dest["bytes"]+=size
            dest[status]+=1
        groups[kind]+=1
    check(groups==archive["file_groups"],"Category mismatch")
    for metric in ("files","bytes"):
        check(sum(v[metric] for v in kinds.values())==archive["tree"][metric],"Tree totals differ")
    imports=db.execute("SELECT count(*) FROM edges WHERE kind='import'").fetchone()[0]
    check(imports==archive["package_imports"].get("local",0),"Import count mismatch")
    check(sum(v["tables_verified"] for v in kinds.values())==archive["mounted_packages"],"Package count mismatch")
    return {"by_group":kinds,"by_extension":extensions}


def structural(folder,archive,props):
    if props.get("skip"):
        check(archive["mounted_packages"]==0,"Missing package coverage")
        return {}
    cache=cache_path(folder,props)
    with open_read(cache) as f:
        payload=json.loads(gzip.decompress(f.read()))
    check(payload["database"]==archive["database"]["sha256"] and
          payload["property"]==props["uncompressed_sha256"] and
          payload["legacy"]==props["legacy_sha256"] and payload["map_pins"]==props["map_pins_sha256"],
          "Derived graph inputs changed")
    statuses=payload["export_status"]
    n=archive["counts"].get("exports",0)
    check(sum(s["exports"] for s in statuses.values())==n,"Export accounting mismatch")
    check(payload["outcomes"]["packages"]==archive["mounted_packages"],"Property denominator mismatch")
    graph=defaultdict(Counter)
    for summary in payload["graphs"].values():
        for key,metrics in summary.items():
            graph[key].update(metrics)
    observed=props["counts"]["total"]
    check(sum(graph["pcg_stages"].values())==observed.get("verified_pcg_edges",0),"PCG edge mismatch")
    graph["k2"]["base_counter"]=observed.get("k2_nodes",0)
    graph["k2"]["counter_difference"]=graph["k2"]["nodes"]-observed.get("k2_nodes",0)
    check(graph["k2"]["tables"]>=observed.get("k2_nodes_with_pin_table",0),"K2 table loss")
    tagged=statuses.get("tagged",{}).get("exports",0)
    skipped=sum(statuses.get(k,{}).get("exports",0) for k in ("art_omitted","no_script"))
    check(graph["k2"]["tables"]<=graph["k2"]["nodes"],"Invalid pin count")
    return {"sha256":sha(cache),"status_after_legacy_recovery":statuses,
            "exports":n,"tagged":tagged,"skipped":skipped,"unsupported":n-tagged-skipped,
            "packages":payload["outcomes"],"graph_packages":len(payload["graphs"]),
            "graph":graph,"registry_errors":props["counts"].get("registry_errors",{}),
            "descriptor_errors":props["counts"].get("descriptor_errors",{}),
            "base_pin_errors":props["counts"].get("pin_errors",{}),
            "map_pin_recovery":props["map_pin_recovery"],"legacy_recovery":props["legacy_recovery"],
            "table_coverage":props["table_counts"],
            "base_properties":{k:observed.get(k,0) for k in
                ("properties","decoded_properties","opaque_properties","tagged_bytes","other_export_bytes",
                 "pcg_edge_exports","verified_pcg_edges","typed_pins","reciprocal_pin_edges")}}


def project(key):
    folder,archive,props,behavior=paths(key)
    check(behavior["tree_sha256"]==archive["tree"]["sha256"],"Wrong behavior source")
    check(sha(folder/"behavior.json.gz")==behavior["private_gzip"]["sha256"],"Behavior digest")
    with connect(folder,archive) as db:
        result=census(db,archive)
    result.update(tree=archive["tree"],database=archive["database"],behavior=behavior["counts"],
        package_imports=archive["package_imports"],raw_asset_bytes=archive["raw_asset_bytes_retained"],
        structure=structural(folder,archive,props))
    if key in MAIN:
        code=read(DOC/key/"code-index.json")
        tools=read(DOC/key/"toolchain.json")
        check(sha(folder/"code/reference.sqlite3")==code["database_sha256"]==tools["source_index_sha256"],
              "Wrong source index")
        check(sha(folder/"toolchain.json.gz")==tools["private_sha256"],"Wrong toolchain")
        for metric in ("files","bytes"):
            check(code["placement"][metric]==archive["tree"][metric],"Placement mismatch")
        result.update(code_index={"inputs":code["indexed_files"],"lines":code["indexed_lines"]},
                      toolchain=tools["file_kinds"])
    for name,private in [("source-contracts","contracts"),("animation-contracts","animation-contracts")]:
        path=DOC/key/(name+".json")
        if key in ("ocean-animals","ocean-monster") and name=="animation-contracts":
            path=AUDIT/(key+"-animation.json")
        if path.is_file():
            info=read(path)
            check(info["tree_sha256"]==archive["tree"]["sha256"] and
                  info["sha256"]==sha(folder/(private+".json.gz")),"Contract digest")
            result[name]={k:info[k] for k in ("packages","skipped","counts") if k in info}
    for name in ("motion-tracks","surface-index"):
        path=DOC/key/(name+".json")
        if path.is_file():
            info=read(path)
            check(info["property_sha256"]==props["uncompressed_sha256"],"Wrong property version")
            if name=="surface-index":
                check(info["database_sha256"]==archive["database"]["sha256"],"Surface database")
                result[name]=info["summary"]["counts"]
            else:
                result[name]={"counts":info["counts"],"unsupported":info["unsupported"]}
    for path in [DOC/key/"native-archive.json",DOC/key/"native_inspection.json",AUDIT/(key+"-native.json")]:
        if path.is_file():
            info=read(path)
            if "tree_sha256" in info:
                check(info["tree_sha256"]==archive["tree"]["sha256"],"Wrong native source")
            check(info["files"]==archive["file_groups"].get("mach_o",0),"Native placements")
            result["mach_o"]={k:info[k] for k in ("files","slices")}
    return result


def assemble():
    reports={k:project(k) for k in MAIN+EXTRA}
    totals={m:sum(reports[k]["tree"][m] for k in MAIN) for m in ("files","bytes")}
    totals["packages"]=sum(reports[k]["structure"]["packages"]["packages"] for k in MAIN)
    for m in ("exports","tagged","skipped","unsupported"):
        totals[m]=sum(reports[k]["structure"][m] for k in MAIN)
    return {"schema":"foreplay.ue_depth/1","restored":MAIN,"additional":EXTRA,"restored_totals":totals,
            "projects":reports}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--derive",choices=MAIN+EXTRA)
    mode.add_argument("--publish",action="store_true")
    mode.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    if args.derive:
        derive(args.derive)
        return
    report=assemble()
    raw=(json.dumps(report,sort_keys=True,indent=2)+"\n").encode()
    path=AUDIT/"depth.json"
    if args.publish:
        atomic(path,raw,0o644)
    with open_read(path) as f:
        check(f.read()==raw,"Depth report mismatch")
    print(report["restored_totals"])


if __name__=="__main__":
    main()
