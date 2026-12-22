#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Local mounted editor static mesh and texture conversion. Never store in tracked output."""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import struct
import subprocess
import tempfile

from ue_city_properties import Reader, Unsupported, nested, object_class, properties, values, require
from ue_port_archive import decode
from ue_surface_index import locations
from ue_surface_nodes import EXCLUDED, SurfaceDecoder, export_range

# FMeshDescription::Serialize (MeshDescription.cpp), FMeshElementContainer and
# FAttributesSetEntry (MeshElementContainer.h and MeshAttributeArray.cpp).
LIMIT=256<<20
SIZES=(16,12,8,4,4,1)
VERTEX=struct.Struct("<8f")
UCB=bytes.fromhex("b7756362")


def count(c,cap=10000000):
    n=c.i()
    require(0<=n<=cap,"array_count")
    return n


def name_channel(c):
    # Current TMeshAttributeArrayBase<FName> stores a dictionary of slot names.
    # Older editor revisions use a direct FString array.
    size=count(c)
    if not size:return []
    save=c.pos
    n=count(c)
    if n>size or (c.remaining()>=4 and abs(struct.unpack_from("<i",c.data,c.pos)[0])>65536):
        c.pos=save
        return [c.string() for _ in range(size)]
    require(n,"empty_slot_dictionary")
    names=[c.string() for _ in range(n)]
    if n==size:return names
    if n==1:return names*size
    kind=c.byte()
    require(kind<3,"slot_index_size")
    ix=c.unpack(str(size)+"BHI"[kind])
    require(all(i<n for i in ix),"slot_index")
    return [names[i] for i in ix]


def attributes(c):
    n=count(c)
    bits=c.sub(((n+31)//32)*4)
    holes=count(c,n)
    require(n-holes==sum(b.bit_count() for b in bits.data[bits.pos:bits.stop]),"sparse_bits")
    require(count(c)==n,"element_count")
    attrs={}
    for _ in range(count(c,256)):
        label=c.string().rstrip()
        kind=c.i()
        extent=count(c,256)
        require(kind in range(7) and extent>0 and label not in attrs,"attribute_type")
        require(count(c)==n,"attribute_count")
        channels=[]
        for _ in range(count(c,64)):
            require(count(c,256)==extent,"attribute_extent")
            if kind==6:
                items=name_channel(c)
                require(len(items)==n*extent,"name_count")
                channels.append(items)
            else:
                width=SIZES[kind]
                require(c.i()==width,"attribute_stride")
                length=count(c,30000000)
                require(length==n*extent,"attribute_length")
                start=c.take(length*width)
                channels.append(memoryview(c.data)[start:start+length*width])
        if kind==6:c.string()
        else:c.take(max(4,SIZES[kind]))
        c.take(4)
        attrs[label]=(kind,extent,channels)
    return n,holes,attrs


def description(raw):
    c=Reader(raw)
    elements={}
    for _ in range(count(c,64)):
        key=c.string().rstrip()
        require(key not in elements,"duplicate_element")
        elements[key]=[attributes(c) for _ in range(count(c,64))]
    # Resizing a serialized bulk buffer can retain a zero-filled suffix.
    # Only after a complete element table, never ignore unknown data.
    require(not any(memoryview(raw)[c.pos:]),"mesh_tail")
    return elements


def get(elements,owner,key,kind,extent=1,optional=False):
    require(owner in elements and len(elements[owner])==1,"missing_element")
    n,holes,attrs=elements[owner][0]
    require(not holes,"sparse_geometry")
    if optional and (key not in attrs or not attrs[key][2]):return None
    require(key in attrs,"missing_attribute")
    t,dim,channels=attrs[key]
    require((t,dim)==(kind,extent) and channels,"attribute_layout")
    return channels[0]


def geometry(raw,slots,scale):
    mesh=description(raw)
    points=get(mesh,"Vertices","Position",1)
    refs=get(mesh,"VertexInstances","VertexIndex",4).cast("i")
    normals=get(mesh,"VertexInstances","Normal",1)
    uv=get(mesh,"VertexInstances","TextureCoordinate",2,optional=True)
    tris=get(mesh,"Triangles","VertexInstanceIndex",4,3).cast("i")
    groups=get(mesh,"Triangles","PolygonGroupIndex",4).cast("i")
    names=get(mesh,"PolygonGroups","ImportedMaterialSlotName",6)
    require(len(refs)>0 and len(groups)>0 and len(tris)==3*len(groups),"empty_mesh")
    require(len(scale)==3 and all(math.isfinite(x) and abs(x)>1e-7 for x in scale),"build_scale")
    vertices=bytearray(len(refs)*VERTEX.size)
    for i,point in enumerate(refs):
        require(0<=point<len(points)//12,"point_reference")
        p=struct.unpack_from("<3f",points,point*12)
        normal=struct.unpack_from("<3f",normals,i*12)
        tex=struct.unpack_from("<2f",uv,i*8) if uv else (0.,0.)
        vals=(p[0]*scale[0],p[1]*scale[1],p[2]*scale[2],
              normal[0]/scale[0],normal[1]/scale[1],normal[2]/scale[2],*tex)
        require(all(map(math.isfinite,vals)),"nonfinite_vertex")
        VERTEX.pack_into(vertices,i*32,*vals)
    parts={}
    for j,group in enumerate(groups):
        require(0<=group<len(names),"group_reference")
        tri=tris[j*3:j*3+3]
        require(min(tri)>=0 and max(tri)<len(refs),"triangle_index")
        if group not in parts:parts[group]=bytearray()
        parts[group].extend(tri.cast("B"))
    out=bytearray(struct.pack("<8sIII",b"FPUE5MSH",len(refs),len(tris),len(parts)))
    for group,idx in sorted(parts.items()):
        name=names[group].casefold()
        slot=next((j for j,(_,labels) in enumerate(slots) if name in labels),group)
        target=slots[slot][0] if slot<len(slots) else 0
        out.extend(struct.pack("<III",slot,target,len(idx)//4))
    out.extend(vertices)
    for _,idx in sorted(parts.items()):out.extend(idx)
    return out,len(groups),len(refs),uv is not None


def payload(data,tail):
    # Verify the selected source object owns this payload via content ID,
    # never by taking the first block from a potentially multi-LOD package.
    at=0
    while (at:=data.find(UCB,at))!=-1:
        if at+64<=len(data):
            size=struct.unpack_from(">Q",data,at+24)[0]
            if 64<=size<=LIMIT and at+size<=len(data) and data[at+32:at+52] in tail:
                return data[at:at+size]
        at+=4
    raise Unsupported("missing_bulk")


class Bundle:
    def __init__(self,key,root,codec,db):
        self.root=root.resolve()
        self.codec=codec
        self.db=db
        self.by_id={i:(p,size,sha,k) for i,p,size,sha,k in db.execute(
            "SELECT id,path,size,sha256,class FROM files WHERE package IS NOT NULL")
            if not EXCLUDED.search(p)}
        self.by_name={s:i for i,s in db.execute("SELECT id,package FROM files WHERE package IS NOT NULL")
                      if i in self.by_id}
        self.folder=locations(key)[0].parent/"scene"/"meshes"

    def package(self,i):
        path,size,sha,k=self.by_id[i]
        p=self.root/path
        require(".fab-staging" not in p.parts and p.resolve().is_relative_to(self.root)
                and p.stat().st_size==size and size<=LIMIT,"source_file")
        data=p.read_bytes()
        require(hashlib.sha256(data).digest()==sha,"source_digest")
        pkg=decode(*self.db.execute("SELECT metadata,digest FROM objects WHERE id=?",(i,)).fetchone())
        pkg["file_size"]=size
        d=SurfaceDecoder(pkg)
        h=data[:pkg["summary"]["header_bytes"]]
        d.header(h)
        index=next((j for j,e in enumerate(pkg["exports"],1) if object_class(pkg,e[0])==k),0)
        require(index,"main_object")
        start,a,b,length=export_range(h,d,index)
        c=Reader(data,start+a,start+b)
        tags=properties(d,c,point_data=k=="StaticMesh")
        require(d.version<1010 or c.remaining()==0,"properties_tail")
        return data,d,h,tags,data[start+b:start+length]

    def ref(self,d,ref):
        if type(ref)!=int or ref>=0 or -ref>len(d.pkg["imports"]):return 0
        parent=d.pkg["imports"][-1-ref][2]
        if parent>=0:return 0
        return self.by_name.get(d.pkg["imports"][-1-parent][3].casefold(),0)

    def unpack(self,block,args=()):
        result=subprocess.run([self.codec,*args],input=block,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        require(result.returncode==0,"codec" if not args else "texture_codec")
        return result.stdout

    def mesh(self,i):
        data,d,h,tags,_=self.package(i)
        props=values({"properties":tags})
        models=props.get("SourceModels",[])
        require(models,"no_lod")
        index=values(models[0]).get("StaticMeshDescriptionBulkData")
        require(type(index)==int and 0<index<=len(d.pkg["exports"]) and
                object_class(d.pkg,d.pkg["exports"][index-1][0])=="StaticMeshDescriptionBulkData","no_lod_bulk")
        start,_,end,length=export_range(h,d,index)
        raw=self.unpack(payload(data,data[start+end:start+length]))
        slots=[]
        for mat in props.get("StaticMaterials",[]):
            m=values(mat)
            names={m[k].casefold() for k in ("ImportedMaterialSlotName","MaterialSlotName") if k in m}
            slots.append((self.ref(d,m.get("MaterialInterface")),names))
        scale=next((t.get("value") for t in nested(models[0]) if t["name"]=="BuildScale3D" and "value"in t),[1.]*3)
        return geometry(raw,slots,scale),slots


def publish(path,data):
    require(path.parent.is_dir() and not path.is_symlink(),"unsafe_output")
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as file:
        src=Path(file.name)
        try:
            file.write(data)
            file.close()
            os.replace(src,path)
        finally:
            src.unlink(missing_ok=True)


def write_meshes(bundle,resume=False):
    folder=bundle.folder
    folder.mkdir(parents=True,exist_ok=True,mode=0o700)
    stats=Counter()
    manifest=folder/"mesh-index.json"
    previous=json.loads(manifest.read_bytes()) if resume and manifest.exists() else {}
    records={}
    for i,(_,_,digest,k) in sorted(bundle.by_id.items()):
        if k!="StaticMesh":continue
        old=previous.get(str(i),{})
        path=folder/f"{i}.fpm"
        if old.get("source")==digest.hex() and old.get("sha256") and path.is_file() and not path.is_symlink():
            with path.open("rb") as stream:
                if hashlib.file_digest(stream,"sha256").hexdigest()==old["sha256"]:
                    records[i]=old
                    stats.update(meshes=1,vertices=old["vertices"],triangles=old["triangles"],uv=int(old["uv"]),bytes=path.stat().st_size)
                    continue
        try:
            (data,tris,n,uv),slots=bundle.mesh(i)
            publish(folder/f"{i}.fpm",data)
            records[i]=dict(source=digest.hex(),sha256=hashlib.sha256(data).hexdigest(),
                            triangles=tris,vertices=n,uv=uv,materials=[m for m,_ in slots])
            stats.update(meshes=1,vertices=n,triangles=tris,uv=int(uv),bytes=len(data))
            del data
        except Unsupported as exc:
            stats["failed_"+str(exc)]+=1
            records[i]=dict(source=digest.hex(),error=str(exc))
    publish(folder/"mesh-index.json",json.dumps(records,sort_keys=True).encode())
    print(stats,flush=True)

# The flattened preview is deliberately not an arbitrary material interpreter.
# Only local material references, parent overrides, color texture candidates and
# the small vocabulary below are eligible. Never execute custom shader code.
PROJECT="hyper-gamedev-suite"


def albedo_inputs(row,port="BaseColor"):
    deps={}
    stack=[]
    for src,_,dst,slot,*_ in row["inputs"]:
        if src:
            deps.setdefault(dst,[]).append(src)
            if slot==port:stack.append(src)
    for declaration,usage in row["reroutes"]:
        deps.setdefault(usage,[]).append(declaration)
    seen=set()
    while stack:
        n=stack.pop()
        if n in seen:continue
        seen.add(n)
        stack.extend(deps.get(n,[]))
    return seen


def key_name(label):
    return "".join(c for c in label.lower() if c.isalnum())


def material_record(bundle,i,row):
    data,d,h,tags,_=bundle.package(i)
    props=values({"properties":tags})
    parent=bundle.ref(d,props.get("Parent"))
    result={"source":bundle.by_id[i][2].hex(),"parent":parent,"refs":[]}
    choices={}
    for key in ["Texture","Vector","Scalar"]:
        for entry in props.get(key+"ParameterValues",[]):
            val=values(entry)
            name=key_name(values(val.get("ParameterInfo",{})).get("Name",""))
            x=val.get("ParameterValue")
            if key=="Texture":
                x=bundle.ref(d,x)
                if x:result["refs"].append(x)
            if name and x is not None:choices[name]=x
    if row:
        route=albedo_inputs(row)
        # Mirrors UMaterialEditorOnlyData::EmissiveColor (Material.h).
        # Direct RGB output from an unlit sample drives signboards and maps.
        # A mask channel or intervening graph needs a separate evaluator.
        if props.get("ShadingModel")=="MSM_Unlit":
            emit={src for src,out,_,slot,*_ in row["inputs"] if src and out==0 and slot=="EmissiveColor"}
            samples={node for node,kind,_ in row["nodes"] if kind=="MaterialExpressionTextureSample"}
            mapped={t for src,role,t in row["refs"] if src in emit & samples and role=="Texture"
                    and t in bundle.by_id and bundle.by_id[t][3]=="Texture2D"}
            if len(mapped)==1:
                result["texture"]=next(iter(mapped))
                result["unlit"]=True
        bump=albedo_inputs(row,"Normal")
        for j,k,_ in row["nodes"]:
            if k not in {"MaterialExpressionVectorParameter","MaterialExpressionScalarParameter"}:continue
            start,a,end,_=export_range(h,d,j)
            p=values({"properties":properties(d,Reader(data,start+a,start+end))})
            if "ParameterName" in p and "DefaultValue" in p:
                choices.setdefault(key_name(p["ParameterName"]),p["DefaultValue"])
        for node,field,tex in row["refs"]:
            if field!="Texture" or tex not in bundle.by_id:continue
            result["refs"].append(tex)
            if node in bump and bundle.by_id[tex][3]=="Texture2D":
                role=key_name(Path(bundle.by_id[tex][0]).stem.split("_")[-1])
                if role in {"n","normal","normals","normalmap"}:
                    result.setdefault("normal",tex)
            if node in route and bundle.by_id[tex][3]=="Texture2D":
                role=key_name(Path(bundle.by_id[tex][0]).stem.split("_")[-1])
                if role in {"d","bc","diffuse","basecolor","albedo","color"}:
                    result.setdefault("texture",tex)
        result["masked"]=any(k=="Material" and dict(t).get("BlendMode")=="BLEND_Masked"
                             for _,k,t in row["nodes"])
    for role in ("normal","normaltexture","normalmap","normaltex"):
        tex=choices.get(role)
        if type(tex)==int and tex in result["refs"] and bundle.by_id[tex][3]=="Texture2D":
            result["normal"]=tex
            break
    for role in ("basecolortexture","basecolor","albedo","diffuse","basetexture","diffusetexture","albedotexture"):
        tex=choices.get(role)
        if type(tex)==int and tex in result["refs"] and bundle.by_id[tex][3]=="Texture2D":
            result["texture"]=tex
            break
    for role in ("basecolor","surfacecolor","color","tint","colormultiplier","albedo","diffusecolor"):
        v=choices.get(role)
        if isinstance(v,(tuple,list)) and len(v)==4 and all(map(math.isfinite,v)):
            result["tint"]=[min(max(x,0),16) for x in v[:3]]
            break
    for role in ("roughness","metallic"):
        v=choices.get(role)
        if type(v)==float and math.isfinite(v):result[role]=max(0,min(1,v))
    return result


def resolve(records,i):
    route=set()
    value={}
    while i in records:
        require(i not in route,"material_parent_cycle")
        route.add(i)
        props=records[i]
        for k in ("texture","normal","tint","roughness","metallic","masked","unlit"):
            if k in props:value.setdefault(k,props[k])
        i=props["parent"]
    return value


def write_materials(bundle):
    import gzip
    _,_,_,receipt,vault=locations(PROJECT)
    material_ids={i for i,(_,_,_,k) in bundle.by_id.items() if k=="Material"}
    rows={}
    digest=hashlib.sha256()
    with gzip.open(vault,"rb") as source:
        for line in source:
            digest.update(line)
            row=json.loads(line)
            if row.get("id") in material_ids and "nodes" in row:rows[row["id"]]=row
    require(digest.hexdigest()==json.loads(receipt.read_bytes())["rows_sha256"],"surface_digest")
    records={}
    for i,(_,_,_,k) in sorted(bundle.by_id.items()):
        if k in {"MaterialInstanceConstant","Material"}:records[i]=material_record(bundle,i,rows.get(i))
    output={i:resolve(records,i) for i in records}
    textures={}
    counts=Counter(materials=len(records))
    normals={m["normal"] for m in output.values() if "normal" in m}
    for i in sorted(normals|{m["texture"] for m in output.values() if "texture" in m}):
        try:
            data,d,h,tags,tail=bundle.package(i)
            source=values(values({"properties":tags})["Source"])
            require(source.get("NumSlices",1)==1,"texture_slices")
            fmt=source.get("Format","TSF_BGRA8")
            kind=source.get("CompressionFormat","TSCF_None")
            tex=bundle.unpack(payload(data,tail),("tex-linear" if i in normals else "tex",str(source["SizeX"]),str(source["SizeY"]),fmt,kind))
            publish(bundle.folder/f"{i}.fpt",tex)
            textures[i]={"sha256":hashlib.sha256(tex).hexdigest(),"source":bundle.by_id[i][2].hex()}
            counts[kind]+=1
        except Unsupported as e:
            textures[i]={"error":str(e),"source":bundle.by_id[i][2].hex()}
            counts[str(e)]+=1
    for row in output.values():
        for key in ("texture","normal"):
            if key in row:require("error" not in textures[row[key]],"incomplete_texture_conversion")
        counts.update(row.keys())
    for file,content in [("material-index",records),("texture-index",textures),("materials",output)]:
        publish(bundle.folder/(file+".json"),json.dumps(content,sort_keys=True,allow_nan=False).encode())
    print(counts,flush=True)


def validate_mesh(data,row):
    require(len(data)>=20,"short_mesh")
    magic,v,n,sections=struct.unpack_from("<8sIII",data)
    require(magic==b"FPUE5MSH" and 0<v<=10000000 and 0<n<=30000000 and
            0<sections<=65536 and v==row["vertices"] and n==3*row["triangles"],"mesh_counts")
    start=20+sections*12
    end=start+v*32
    require(len(data)==end+n*4,"mesh_length")
    covered=0
    for slot,mat,length in struct.iter_unpack("<III",data[20:start]):
        require(length and not length%3,"empty_section")
        expected=row["materials"][slot] if slot<len(row["materials"]) else 0
        require(mat==expected,"slot_mismatch")
        covered+=length
    require(covered==n,"section_coverage")
    require(max(memoryview(data)[end:].cast("I"))<v,"triangle_index")
    require(all(map(math.isfinite,memoryview(data)[start:end].cast("f"))),"nonfinite_vertex")
    return sections


def bounds():
    out={}
    for i in range(1000001,1000006):
        d=0 if i==1000002 else 50
        out[i]=[[-50,-50,-d],[50,50,d]]
    return out


def verify(bundle,write_bounds=False):
    index={}
    digest=hashlib.sha256()
    for name in ("mesh-index","material-index","texture-index","materials"):
        raw=(bundle.folder/(name+".json")).read_bytes()
        digest.update(hashlib.sha256(raw).digest())
        index[name]={int(i):r for i,r in json.loads(raw).items()}
    mesh=index["mesh-index"]
    records=index["material-index"]
    textures=index["texture-index"]
    output=index["materials"]
    require(set(mesh)=={i for i,r in bundle.by_id.items() if r[3]=="StaticMesh"},"mesh_coverage")
    require(set(records)=={i for i,r in bundle.by_id.items() if r[3] in ("MaterialInstanceConstant","Material")},"material_coverage")
    require(output=={i:resolve(records,i) for i in records},"resolved_material")
    require({m[k] for m in output.values() for k in ("texture","normal") if k in m}==textures.keys(),"texture_coverage")
    for i,row in {**mesh,**records,**textures}.items():
        require(i in bundle.by_id and bundle.by_id[i][2].hex()==row["source"],"source_mismatch")
        require("error" not in row,"unconverted_source")
    counts=Counter(meshes=len(mesh),materials=len(records),textures=len(textures))
    limits=bounds()
    for i,row in mesh.items():
        path=bundle.folder/f"{i}.fpm"
        require(not path.is_symlink() and path.stat().st_size<=512<<20,"mesh_size")
        data=path.read_bytes()
        require(hashlib.sha256(data).hexdigest()==row["sha256"],"mesh_digest")
        sections=validate_mesh(data,row)
        start=20+12*sections
        points=memoryview(data)[start:start+32*row["vertices"]].cast("f")
        limits[i]=[[fn(points[axis::8]) for axis in range(3)] for fn in (min,max)]
        del points
        counts.update(triangles=row["triangles"],vertices=row["vertices"],sections=sections,
                      mesh_bytes=len(data),with_uv=int(row["uv"]),slots=len(row["materials"]))
        counts["resolved_slots"]+=sum(m in records for m in row["materials"])
        counts["meshes_with_color_map"]+=int(any("texture" in output.get(m,{}) for m in row["materials"]))
        del data
    for i,row in textures.items():
        path=bundle.folder/f"{i}.fpt"
        require(not path.is_symlink() and 16<=path.stat().st_size<=(1<<20)+16,"texture_size")
        data=path.read_bytes()
        require(hashlib.sha256(data).hexdigest()==row["sha256"],"texture_digest")
        magic,w,h=struct.unpack_from("<8sII",data)
        require(magic==b"FPUETEX1" and 0<w<=512 and 0<h<=512 and len(data)==16+w*h*4,"texture_length")
        counts["texture_bytes"]+=len(data)
    for v in output.values():
        for key in ("texture","normal","tint","roughness","metallic"):
            counts["with_"+key]+=int(key in v)
        counts["masked"]+=int(v.get("masked",False))
    bbox=json.dumps(limits,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
    bounds_path=bundle.folder.parent/"mesh-bounds.json"
    if write_bounds:
        # A sibling pass owns spline keys. Re-running base conversion must not
        # silently drop them. The spline verifier checks them against world.json.
        existing=json.loads(bounds_path.read_bytes()) if bounds_path.exists() else {}
        extra={int(k):v for k,v in existing.items() if int(k)>=2000000}
        publish(bounds_path,json.dumps(limits|extra,sort_keys=True,allow_nan=False,separators=(",",":")).encode())
    mounted={int(k):v for k,v in json.loads(bounds_path.read_bytes()).items() if int(k)<2000000}
    require(mounted==limits,"mesh_bounds_mismatch")
    digest.update(hashlib.sha256(bbox).digest())
    return {"schema":"foreplay.mounted_hyper_surface/1","source_index_sha256":json.loads(
        locations(PROJECT)[2].read_bytes())["database"]["sha256"],
        "private_indices_sha256":digest.hexdigest(),"counts":dict(counts)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,help="Assembled local project root. Omit for offline verification.")
    parser.add_argument("--codec",type=Path,help="Isolated foreplay-surface-codec binary.")
    parser.add_argument("--resume",action="store_true",help="Reuse digest-matched, previously converted meshes.")
    parser.add_argument("--write-receipt",action="store_true",help="Save aggregate counts only.")
    args=parser.parse_args()
    if bool(args.root)!=bool(args.codec) or args.resume and not args.root:
        parser.error("Conversion requires --root and --codec together")
    import sys
    require(sys.byteorder=="little","host_byteorder")
    vault,_,archive,_,_=locations(PROJECT)
    db_path=vault.parent/"reference/index.sqlite"
    receipt=archive.with_name("surface-mount.json")
    with db_path.open("rb") as file:
        require(hashlib.file_digest(file,"sha256").hexdigest()==json.loads(archive.read_bytes())["database"]["sha256"],"index_digest")
    with closing(sqlite3.connect(db_path.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        bundle=Bundle(PROJECT,args.root or Path(),args.codec,db)
        require(bundle.folder.resolve().is_relative_to(vault.parent.resolve()) and
                all(not p.is_symlink() for p in [bundle.folder,bundle.folder.parent]),"mount_escape")
        if args.root:
            require(args.codec.is_file() and args.root.is_dir(),"conversion_input")
            write_meshes(bundle,args.resume)
            write_materials(bundle)
        report=verify(bundle,bool(args.root or args.write_receipt))
    if args.write_receipt:
        receipt.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    else:
        require(report==json.loads(receipt.read_bytes()),"receipt_mismatch")
    print(json.dumps(report["counts"],sort_keys=True))


if __name__=="__main__":
    main()
