#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Mount the authored island chart and resolve numbered external actor imports.

Mirrors FObjectImport (CoreUObject/Private/UObject/ObjectResource.cpp),
FName::GetNumber (Core/Public/UObject/NameTypes.h) and F_Map_Element_FastTravel
(F_Map_Element_FastTravel.uasset). Private input, images and labels stay local.
"""
import argparse
import gzip
import hashlib
import json
import math
import sqlite3
import struct
from contextlib import closing
from pathlib import Path

import ue_hyper_world as world
from ue_surface_mesh import Bundle,PROJECT,locations,payload,publish,require,values,decode


def imported(data, summary, imports, index):
    """The text of a FName omits its number in the surface index."""
    require(type(index) is int and -len(imports)<=index<0, "travel_import")
    start=summary["import_offset"]
    require(summary["import_count"]==len(imports)
            and summary["export_offset"]==start+40*len(imports)
            and 0<start<summary["export_offset"]<=len(data), "travel_table")
    _,kind,outer,stem=imports[-index-1]
    entry=start+40*(-index-1)
    stored_outer,_,number=struct.unpack_from("<iii",data,entry+16)
    require(kind=="BP_Teleport_Location_C" and outer==stored_outer and number>=0,"travel_name")
    return stem if number==0 else f"{stem}_{number-1}"


def one(items):
    (item,)=items
    return item


def image(bundle,idx,large=False):
    data,_,_,tags,tail=bundle.package(idx)
    src=values(values({"properties":tags})["Source"])
    require(src.get("NumSlices",1)==1,"map_image_slices")
    return bundle.unpack(payload(data,tail),("screen" if large else "icon",
        str(src["SizeX"]),str(src["SizeY"]),src["Format"],src.get("CompressionFormat","TSCF_None")))


def collect(bundle,dir):
    data=(dir/"scene/world.json").read_bytes()
    scene=json.loads(data)
    level=one([m for m in scene["maps"] if m["id"]==scene["startup"]["ServerDefaultMap"]])
    def actors(k):
        return [a for a in level["actors"] if a["class"]==k]
    def corner(name):
        a=one(actors("BP_Map_TextureGenerator_CornerPoint_"+name+"_C"))
        x,y,_=one(a["chain"])["trs"][0]
        return [y*.01,-x*.01]
    bounds=[corner("UpperLeft"),corner("LowerRight")]
    size=one(actors("BP_GDS_DeveloperWorldMap_C"))["fields"]["Map Size"]*.01
    require(size>0 and all(abs(hi-lo-size)<1e-5 for lo,hi in zip(*bounds)), "map_bounds")
    presets=actors("BP_FastTravel_Preset_C")
    ends=actors("BP_Teleport_Location_C")
    board=one([a for a in actors("StaticMeshActor") if a["name"]=="Core map face"])
    mat=one(one(board["parts"])["materials"])
    required={a["owner"] for a in presets+ends}|{mat}
    wanted={bundle.by_id[i][0]:i for i in required}
    records={}
    digest=hashlib.sha256()
    with gzip.open(dir/"properties/properties.jsonl.gz","rb") as stream:
        for line in stream:
            digest.update(line)
            prefix=line[:512]
            if b"__ExternalActors__" not in prefix and b"IntroductionMap" not in prefix:continue
            item=json.loads(line)
            if (i:=wanted.get(item["path"])) is not None:
                require(i not in records,"duplicate_actor_record")
                records[i]=item
    require(required==records.keys() and scene["property_sha256"]==digest.hexdigest(),"travel_sources")
    def target(a):
        return one([o["name"] for o in records[a["owner"]]["objects"] if o["class"]==a["class"]])
    destinations={target(a):a for a in ends}
    require(len(destinations)==len(ends),"ambiguous_destinations")
    m=records[mat]
    sample=one([world.attrs(o)["Texture"] for o in m["objects"] if o["class"]=="MaterialExpressionTextureSample"])
    chart=bundle.by_name[world.packname(m,sample)]
    items=[]
    for a in presets:
        i=a["owner"]
        row=records[i]
        component=one([o for o in row["objects"] if o["class"]=="AC_Map_Element_Passive_Discoverable_FastTravel_C"])
        p=world.simple(world.attrs(component))
        element=p["Map Element Info"]
        props=element["Generic"]
        index=one(element["FastTravel"]["SpawnPointsontravel"])
        pkg=decode(*bundle.db.execute("select metadata,digest from objects where id=?",(i,)).fetchone())
        raw=world.read_checked(bundle.root,{"path":bundle.by_id[i][0],"sha256":bundle.by_id[i][2],"id":i,"size":bundle.by_id[i][1]})
        dest=destinations[imported(raw,pkg["summary"],row["imports"],index)]
        loc=one(dest["chain"])["trs"][0]
        require(math.dist(props["WorldLocation"],loc)<1e-3,"travel_location_disagrees")
        icon=bundle.by_name[props["Icon"][0].casefold()]
        items.append(dict(id=p["Map Element ID"],name=props["Name"][-1],detail=props["Description"][-1],
                          discovery=element["Discovery"]["CurrentState"],icon=icon,preset=i,
                          owner=dest["owner"],export=dest["id"],guid=dest["guid"]))
    items.sort(key=lambda item:(item["name"]!="Foundations",item["name"]))
    images={i:image(bundle,i,i==chart) for i in sorted({chart}|{a["icon"] for a in items})}
    meta=dict(schema="foreplay.hyper_travel/1",map=level["id"],bounds=bounds,chart=chart,material=mat,
              world=world.digest(data),items=items,images={str(i):world.digest(raw) for i,raw in images.items()})
    return meta,images


def verify(meta,images,dir):
    require(meta["schema"]=="foreplay.hyper_travel/1" and meta["world"]==world.digest((dir/"scene/world.json").read_bytes()),"map_scene")
    require({str(i) for i in images}==meta["images"].keys() and meta["chart"] in images,"map_textures")
    for i,raw in images.items():
        magic,w,h=struct.unpack_from("<8sII",raw)
        require(magic==b"FPUETEX1" and 1<=w<=2048 and 1<=h<=2048 and len(raw)==16+w*h*4 and
                world.digest(raw)==meta["images"][str(i)],"map_brush")
    targets=meta["items"]
    require(targets and all(a["icon"] in images for a in targets),"travel_icons")
    for k in ("owner","id","guid","name","preset"):
        require(len(targets)==len({a[k] for a in targets}),"duplicate_"+k)
    return {"schema":meta["schema"],"destinations":len(targets),"resolved_imports":len(targets),
            "icons":len(images)-1,"bytes":sum(map(len,images.values())),
            "map_pixels":list(struct.unpack_from("<II",images[meta["chart"]],8)),
            "local_sha256":world.digest(world.data(meta))}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path)
    cli.add_argument("--codec",type=Path)
    args=cli.parse_args()
    private,_,archive,*_=locations(PROJECT)
    directory=private.parent
    folder=directory/"scene"/"travel"
    receipt=archive.with_name("fast-travel.json")
    require(not folder.is_symlink() and folder.resolve().is_relative_to(directory.resolve()),"travel_path")
    if args.root:
        require(args.codec and args.codec.is_file(),"map_codec")
        index=directory/"reference/index.sqlite"
        with index.open("rb") as source:
            require(hashlib.file_digest(source,"sha256").hexdigest()==json.loads(archive.read_bytes())["database"]["sha256"],"map_index")
        with closing(sqlite3.connect(index.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
            meta,images=collect(Bundle(PROJECT,args.root,args.codec,db),directory)
        report=verify(meta,images,directory)
        folder.mkdir(mode=0o700,exist_ok=True,parents=True)
        for i,raw in images.items():
            publish(folder/f"{i}.fpt",raw)
        publish(folder/"atlas.json",world.data(meta))
        publish(receipt,(json.dumps(report,indent=2,sort_keys=True)+"\n").encode())
    meta=json.loads((folder/"atlas.json").read_bytes())
    files={int(i):(folder/f"{int(i)}.fpt").read_bytes() for i in meta["images"]}
    result=verify(meta,files,directory)
    require(result==json.loads(receipt.read_bytes()),"travel_receipt")
    print(result)


if __name__=="__main__":
    main()
