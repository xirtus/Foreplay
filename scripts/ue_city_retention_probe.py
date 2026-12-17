#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Exercise the unmodified Rust probe against sanitized fixtures and mounted cloud rows."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile
import zlib
from ue_city_retention import DOC,artifact,database,digest,inflate,report,require,source,write
from ue_city_retention_clouds import POINT,read,token

BASE="Px Py Pz orientx orienty orientz orientw scalex scaley scalez".split()
TABLES={"BuildingPointCloud":BASE+["point","Building_ID","FloorIndex"],
        "CitySubset":BASE+["asset_ID","Building_ID","lot_ID","unreal_instance"]}
LIMIT=3_000_000


def fixtures(db,root):
    out={}
    for name,fields in TABLES.items():
        path=f"Plugins/RuleProcessor/Content/TestingData/{name}.psv"
        owner,=db.execute("SELECT id FROM files WHERE path=?",(path,)).fetchone()
        text=source(db,root,owner).decode()
        require('"' not in text,"fixture quoting")
        header,*rows=text.splitlines()
        columns=header.split(",")
        require(len(columns)==len(set(columns)),"fixture header")
        out[name]=[]
        for row in rows:
            values=row.split(",")
            require(len(values)==len(columns),"fixture width")
            item=[]
            for field in fields:
                s=values[columns.index(field)]
                if field=="unreal_instance":item.append(token(s))
                else:
                    number=float(s)
                    require(math.isfinite(number),"fixture value")
                    item.append(number)
            out[name].append(item)
    return zlib.compress(json.dumps(out,separators=(",",":")).encode(),5)


def mounted(i):
    # Convert UE XYZ to Foreplay right-handed Y-up using (Y, Z, -X).
    # A reflection negates the vector part of the conjugated quaternion.
    name=f"cloud-{i}.bin"
    blob=artifact(name).read_bytes()
    checks=json.loads((DOC/"retention-clouds.json").read_bytes())
    require(digest(blob)==checks["files"][str(i)]["sha256"],"cloud digest")
    n,points,cols,vals=read(blob)
    def field(k,j):
        return vals[cols[k][j]-1]
    for j,m in enumerate(POINT.iter_unpack(points)):
        x,y,z,qx,qy,qz,qw,sx,sy,sz=m
        row=(y,z,-x,-qy,-qz,qx,qw,sy,sz,sx,j+1)
        if i==7681:
            # Lineup levels are one-based. Use floor zero for the first level.
            level=int(field("levelNum",j))
            require(level>=1,"lineup levels")
            yield (*row,field("Building_ID",j),level-1)
        else:
            # Parking points declare lot IDs, not an owning building.
            yield (*row,-1,field("lot_ID",j),field("unreal_instance",j))


def run(probe,rows):
    with tempfile.TemporaryDirectory(prefix="fp-rule-measurements-") as tmp:
        for name,cols in TABLES.items():
            with (Path(tmp)/(name+".psv")).open("w") as f:
                print(",".join(cols),file=f)
                for values in rows[name]:
                    require(len(values)==len(cols),"probe width")
                    print(",".join(map(str,values)),file=f)
        return json.loads(subprocess.check_output([probe,tmp]))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path)
    cli.add_argument("--probe",type=Path,required=True,help="local build of foreplay-core example city_point_probe")
    args=cli.parse_args()
    name="probe.bin"
    if args.root:
        with database() as db:write(name,fixtures(db,args.root),LIMIT)
    blob=artifact(name).read_bytes()
    rows=json.loads(inflate(blob,LIMIT))
    probe=args.probe.resolve()
    require(run(probe,rows)==json.loads((DOC/"point-probe.json").read_bytes()),"original probe mismatch")
    result=run(probe,{"BuildingPointCloud":mounted(7681),"CitySubset":mounted(21380)})
    counts={name:result[name] for name in TABLES}
    report("probe",dict(schema="foreplay.city-rule-acceptance/1",counts=counts,bytes=len(blob),sha256=digest(blob)),args.root)


if __name__=="__main__":
    main()
