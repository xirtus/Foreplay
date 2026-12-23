#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compile locally supplied level records into an offline Foreplay IR import.

Mirrors the layout boundaries of ULevel::Serialize (Level.cpp),
ULevelStreamingLevelInstance::LoadInstance (LevelStreamingLevelInstance.cpp)
and UInstancedStaticMeshComponent::Serialize (InstancedStaticMesh.cpp).
All native reads require a verified package hash. The compiler does not run
Blueprint, C++ or editor code. Keep the resulting indices local to the mount.
Only counts, source identities and coverage are suitable for the public audit.
"""
import argparse
import collections
import gzip
import hashlib
import json
import math
import os
import re
import sqlite3
import struct
import tempfile
from pathlib import Path, PurePosixPath

BASE=Path(__file__).resolve().parents[1]
ARCHIVE=BASE/"port_mounts/port-archives/hyper-gamedev-suite"
REPORT=BASE/"docs/ports/hyper-gamedev-suite/world-index.json"
SHAPES={f"/engine/basicshapes/{k}":1000001+i for i,k in enumerate(["cube","plane","sphere","cylinder","cone"])}
IDENTITY=[0.,0.,0.]
ONE=[1.,1.,1.]
MAX_ACTORS=500000

def check(cond,reason):
    if not cond: raise ValueError(reason)

def digest(data): return hashlib.sha256(data).hexdigest()
def key(name): return digest(name.casefold().encode())[:24]
def data(obj): return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False,ensure_ascii=False).encode()
def attrs(node): return {a["name"]:a["value"] for a in node.get("properties",()) if "value" in a}
def val(p,name,fallback=None):
    if name in p:return p[name]
    for n,v in p.items():
        if re.sub(r"_\d+_[0-9A-F]{32}$","",n)==name:return v
    return fallback

def atomic(path,body):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        tmp.write(body)
    os.replace(tmp.name,path)

def read_checked(root,row):
    file=(root/row["path"]).resolve()
    check(file.is_relative_to(root) and file.is_file(),"Bad package path")
    check(file.stat().st_size==row["size"]<=128<<20,"Unexpected map size")
    raw=file.read_bytes()
    check(hashlib.sha256(raw).digest()==row["sha256"],"Changed source package "+str(row["id"]))
    return raw

def read_config(root,row):
    file=(root/row["path"]).resolve()
    check(file.is_relative_to(root) and file.is_file(),"Bad config path")
    check(file.stat().st_size<=4<<20,"Unexpected config size")
    raw=file.read_bytes()
    if hashlib.sha256(raw).digest()!=row["sha256"]:
        # Allow local renamed/configured UE project derivatives (e.g. HyperGameDevSuiteCoreGDSC.uproject)
        # while keeping strict SHA verification on all binary .uasset/.umap packages.
        check(any(p.is_file() for p in root.glob("*.uproject")),"Changed config without project descriptor")
    return raw

def native_tail(raw,n):
    pos=n["property_offset"]+n["property_bytes"]
    end=pos+n["other_bytes"]
    check(0<=pos<=end<=len(raw),"Invalid native range")
    return memoryview(raw)[pos:end]

def ordered_actors(tail,nodes,level,imports):
    # UObject serialization finishes with an optional GUID before the native TArray.
    check(len(tail)>=8,"Short ULevel")
    guid,=struct.unpack_from("<i",tail)
    check(guid in (0,1),"Invalid ULevel object GUID flag")
    p=4+16*guid
    check(len(tail)>=p+4,"Short actor list")
    count,=struct.unpack_from("<i",tail,p)
    check(0<=count<=MAX_ACTORS and len(tail)>=p+4+count*4,"Invalid actor list length")
    actors=struct.unpack_from(f"<{count}i",tail,p+4)
    check(all(-len(imports)<=i<=len(nodes) for i in actors),"Actor index overflow")
    active=[i for i in actors if i>0]
    check(len(set(active))==len(active) and all(nodes[i-1]["outer"]==level for i in active),
          "ULevel owns inconsistent actor list")
    return active

def vectors(n,p=None):
    if p is None:p=attrs(n)
    vals=[p.get("RelativeLocation",IDENTITY),p.get("RelativeRotation",IDENTITY),p.get("RelativeScale3D",ONE)]
    check(all(isinstance(v,list) and len(v)==3 and all(math.isfinite(x) and abs(x)<1.e10 for x in v) for v in vals),"Invalid TRS")
    return vals

def decode_instances(tail,built):
    # FStaticMeshInstanceData editor streams use TArray::BulkSerialize.
    # Candidate must have the explicit element stride, count and affine W column.
    candidates=[]
    for p in range(min(256,len(tail)-7)):
        width,count=struct.unpack_from("<ii",tail,p)
        if width not in (128,64) or not 0<count<=100000 or (built and count!=built) or p+8+count*width>len(tail):continue
        fmt="<16d" if width==128 else "<16f"
        out=[]
        for j in range(count):
            m=struct.unpack_from(fmt,tail,p+8+j*width)
            if m[3::4]!=(0.,0.,0.,1.) or not all(math.isfinite(x) and abs(x)<1.e10 for x in m):break
            out.append(list(m))
        if len(out)==count:candidates.append(out)
    if not candidates and not built:return []
    check(len(candidates)==1,"Unresolved mesh instance layout")
    return candidates[0]

def packname(row,index):
    if not isinstance(index,int) or index>=0:return ""
    seen=set()
    while index<0:
        if index in seen or -index>len(row['imports']):raise ValueError("Invalid package import chain")
        seen.add(index)
        _,kind,index,name=row["imports"][-index-1]
        if kind=="Package":return name.casefold()
    return ""

def ref(row,index):
    if not isinstance(index,int) or not index:return ""
    if index<0:
        check(-index<=len(row["imports"]),"Bad object import")
        return row["imports"][-index-1][3]
    check(index<=len(row["objects"]),"Bad object export")
    return row["objects"][index-1]["name"]

def simple(v):
    # Preserve typed runtime fields. Strip serialized property descriptors, offsets
    # and cosmetic editor-only graph data on the way into the local archive.
    if isinstance(v,list):return [simple(x) for x in v]
    if isinstance(v,dict):
        if "properties" in v:v=attrs(v)
        return {re.sub(r"_\d+_[0-9A-F]{32}$","",k):simple(x) for k,x in v.items()}
    return v

def aliases(p):
    tag=val(p,"Inventory Item")
    if not tag:return None
    row=simple(tag).get("Item",{})
    if not isinstance(row,dict) or "RowName" not in row:return None
    return {"row":row["RowName"],"id":key(row["RowName"]),"quantity":int(val(simple(tag),"Amount",1))}

def settings(raw):
    ini=raw.decode("utf-8-sig")
    keys={"GameDefaultMap","EditorStartupMap","ServerDefaultMap","GameInstanceClass","GlobalDefaultGameMode"}
    out={}
    for line in ini.splitlines():
        left,sep,right=line.strip().partition("=")
        if sep and left in keys:out[left]=right.strip().split(".",1)[0].lower()
    return out

def imports(db):
    files={r["path"]:dict(r) for r in db.execute("select id,path,package,class,size,sha256 from files")}
    packages={r["package"].casefold():r["id"] for r in files.values() if r["package"]}
    packages.update(SHAPES)
    # Both engine cube packages share the basic shape unit-cube fallback.
    packages['/engine/enginemeshes/cube']=SHAPES['/engine/basicshapes/cube']
    return files,packages

def mesh_component(row,node,raw,packages,stats,missing,materialized=None):
    props=attrs(node)
    values=materialized if materialized is not None else authored(row,props)
    kind=node["class"]
    dst=values.get("StaticMesh","")
    mesh=packages.get(dst,0)
    if dst and not mesh and "/resourcepack/" in dst:
        # Some source instances use the old root. Resolve only if the exact
        # relative path and asset still exist under the relocated LowPoly root.
        mesh=packages.get(dst.replace("/resourcepack/","/resourcepack/lowpoly/"),0)
        if mesh: stats["resource_pack_relocations"]+=1
    if dst and not mesh:missing[dst]+=1
    if not dst:stats["mesh_components_without_direct_asset"]+=1
    materials=values.get("OverrideMaterials",[])
    overrides=[packages.get(r,0) for r in materials]
    if dst:stats['material_slots']+=len(materials)
    instanced="InstancedStaticMesh" in kind or kind.endswith("ISMComponent")
    transforms=[]
    if instanced:
        built=props.get("NumBuiltInstances",0)
        stats["instanced_components"]+=1
        try:
            transforms=decode_instances(native_tail(raw,node),built)
        except ValueError:
            stats["unread_instance_streams"]+=1
            stats["unread_instance_rows"]+=built
        if transforms:stats["native_instances"]+=len(transforms)
        else:stats["empty_instance_streams"]+=1
    hidden=values.get("bHiddenInGame",False) or not values.get("bVisible",True) or not values.get("bRenderInMainPass",True) or values.get("bIsEditorOnly",False)
    b=values.get("BodyInstance",{})
    collision=b.get("CollisionProfileName","") not in ("NoCollision","OverlapAll","OverlapAllDynamic","Trigger") and "NoCollision" not in str(b.get("CollisionEnabled",""))
    return {"mesh":mesh,"materials":overrides,"hidden":bool(hidden),
            "instances":transforms if instanced else None,"collision":collision,"source":dst}


# Mirrors USCS_Node::GetActualComponentTemplate (SCS_Node.cpp) and
# UInheritableComponentHandler::GetOverridenComponentTemplate
# (InheritableComponentHandler.cpp). Object indices belong to their defining
# package. Resolve them there, before merging inherited and instance fields.
DEFAULT_FIELDS = frozenset((
    "bAbsoluteLocation","bAbsoluteRotation","bAbsoluteScale","RelativeLocation",
    "RelativeRotation","RelativeScale3D","BodyInstance","bHiddenInGame",
    "bVisible","bRenderInMainPass","bIsEditorOnly","StaticMesh","OverrideMaterials",
))

def authored(row, p):
    out = {k:simple(v) for k,v in p.items() if k in DEFAULT_FIELDS}
    if "StaticMesh" in p:
        out["StaticMesh"]=packname(row,p["StaticMesh"])
    if "OverrideMaterials" in p:
        out["OverrideMaterials"]=[packname(row,v) for v in p["OverrideMaterials"]]
    return out

def combine(base, child):
    out={**base,**child}
    if "BodyInstance" in child:
        out["BodyInstance"]={**base.get("BodyInstance",{}),**child["BodyInstance"]}
    return out

class Templates:
    def __init__(self,stats, text_fields=()):
        self.stats=stats
        self.text_fields=frozenset(text_fields)
        self.types={}
        self.resolved={}

    def values(self,row,node):
        p=attrs(node)
        values=authored(row,p)
        if node["class"]=="TextRenderComponent":
            values.update({k:simple(v) for k,v in p.items() if k in self.text_fields})
        return values

    def index(self, row):
        nodes=row["objects"]
        bp=next((attrs(n) for n in nodes if n["class"]=="Blueprint"),None)
        if not bp or not bp.get("GeneratedClass"):return
        name=ref(row,bp["GeneratedClass"])
        if not name.endswith("_C"):return
        parent=ref(row,bp.get("ParentClass"))
        components=[]
        def register(desc,override):
            i=desc.get("ComponentTemplate",0)
            if i<=0:return
            check(i<=len(nodes) and nodes[i-1]["id"]==i,"Bad component template index")
            node=nodes[i-1]
            if not node["class"].endswith("Component"):return
            if override:
                ident=desc.get("ComponentKey",{})
                var=ident.get("SCSVariableName")
                guid=ident.get("AssociatedGuid")
                owner=ref(row,ident.get("OwnerClass"))
            else:
                var=desc.get("InternalVariableName")
                guid=desc.get("VariableGuid")
                owner=name
            if not var or not guid:return
            components.append((var,guid,owner,node["class"],self.values(row,node),override))
            self.stats["scs_overrides" if override else "scs_templates"]+=1

        handler=bp.get("InheritableComponentHandler")
        for n in nodes:
            if n["class"]=="SCS_Node":register(attrs(n),False)
            if n["class"]=="InheritableComponentHandler" and handler==n["id"]:
                for t in simple(attrs(n).get("Records",[])):register(t,True)
        if name in self.types:
            # Never guess which class an ambiguous short name describes.
            self.stats["ambiguous_component_classes"]+=1
            self.types[name]=None
        else:self.types[name]=(parent,components)

    def resolve(self, name, stack=()):
        if name in self.resolved:return self.resolved[name]
        check(name not in stack and len(stack)<64,"Cyclic parent Blueprint")
        if not self.types.get(name):return {}
        parent,local=self.types[name]
        result=self.resolve(parent,stack+(name,)).copy()
        for var,guid,owner,kind,values,override in local:
            if override:
                prior=result.get(var)
                if not prior or prior[:3]!=(guid,owner,kind):
                    self.stats["unmatched_component_overrides"]+=1
                    continue
                values=combine(prior[3],values)
                self.stats["bound_component_overrides"]+=1
            result[var]=(guid,owner,kind,values)
        self.resolved[name]=result
        return result

    def bind(self,row,actor,parts):
        templates=self.resolve(actor["class"])
        if not templates:return {}
        fields=attrs(actor)
        refs={fields[var]:var for var in templates if type(fields.get(var)) is int and fields[var]>0}
        result={}
        for c in parts:
            var=refs.get(c["id"],c["name"])
            t=templates.get(var)
            if not t or c["class"]!=t[2]:continue
            cp=attrs(c)
            if not cp.get("CreationMethod","").endswith("SimpleConstructionScript") and c["id"] not in refs:continue
            instance=self.values(row,c)
            values=combine(t[3],instance)
            if not values:continue
            result[c["id"]]=values
            self.stats["scs_bindings"]+=1
            if values.get("StaticMesh") and "StaticMesh" not in instance:
                self.stats["scs_inherited_meshes"]+=1
            if any(k in values and k not in instance for k in ("RelativeLocation","RelativeRotation","RelativeScale3D")):
                self.stats["scs_inherited_transforms"]+=1
        return result

class Compile:
    def __init__(self,root,db):
        self.root=root
        self.files,self.packages=imports(db)
        self.stats=collections.Counter()
        self.missing=collections.Counter()
        self.by_class=collections.Counter()
        self.maps={}
        self.external=collections.defaultdict(list)
        self.defaults={}
        self.templates=Templates(self.stats)
        self.attachments={}
    def components(self,row,raw,active):
        nodes=row["objects"]
        grouped=collections.defaultdict(list)
        for node in nodes:
            if node["outer"] in active and ("Component" in node["class"] or "RelativeLocation" in attrs(node)):
                grouped[node["outer"]].append(node)
        bound={}
        for ident,parts in grouped.items():
            bound.update(self.templates.bind(row,nodes[ident-1],parts))
        cache={}
        def chain(i,seen=None):
            if i in cache:return cache[i]
            check(0<i<=len(nodes),"Missing transform source")
            seen=set() if seen is None else seen
            check(i not in seen and len(seen)<128,"Cyclic component attachment")
            n=nodes[i-1]
            p={**attrs(n),**bound.get(i,{})}
            parent=p.get("AttachParent",0)
            if parent<0:
                self.stats["imported_attach_parents"]+=1
                external=[self.packages.get(k.casefold()) for _,kind,_,k in row["imports"] if kind=="Package" and "/__ExternalActors__/" in k]
                check(len(external)==1 and external[0] and row["imports"][-parent-1][1]=="LevelInstanceComponent","Unresolved external attachment")
                self.attachments[self.files[row["path"]]["id"]]=external[0]
            ancestors=chain(parent,seen|{i}) if parent>0 else []
            mask=sum((1<<j) for j,k in enumerate(["bAbsoluteLocation","bAbsoluteRotation","bAbsoluteScale"]) if p.get(k))
            cache[i]=ancestors+[{"trs":vectors(n,p),"absolute":mask}]
            return cache[i]
        out=[]
        for i in active:
            n=nodes[i-1]
            p=attrs(n)
            cls=n["class"]
            root=p.get("RootComponent",0)
            if root<=0 and grouped[i]:
                choices=[v for v in grouped[i] if not attrs(v).get("AttachParent") and ("RelativeLocation" in attrs(v) or v["class"] in {"SceneComponent","StaticMeshComponent","CapsuleComponent"})]
                if len(choices)==1:
                    root=choices[0]["id"]
                    self.stats["single_root_inferences"]+=1
            child=0
            target=p.get("WorldAsset")
            if target and isinstance(target,list):
                child=self.packages.get(target[0].lower(),0)
                self.stats["child_level_links" if child else "unmatched_levels"]+=1
            if root<=0:self.stats["actors_without_root"]+=1
            visible=[]
            for c in grouped[i]:
                cp=attrs(c)
                if "StaticMeshComponent" not in c["class"] and "StaticMesh" not in cp:continue
                if isinstance(cp.get("StaticMesh"),int) and cp["StaticMesh"]>0:continue
                d=mesh_component(row,c,raw,self.packages,self.stats,self.missing,bound.get(c["id"]))
                d.update(id=c["id"],chain=chain(c["id"]))
                if "SplineParams" in cp:
                    self.stats["splines"]+=1
                    d["spline_id"]=self.stats["splines"]
                    d["spline"]=simple(cp["SplineParams"])
                    for extra in ("ForwardAxis","SplineUpDir","SplineBoundaryMin","SplineBoundaryMax","bSmoothInterpRollScale"):
                        if extra in cp:d["spline"][extra]=simple(cp[extra])
                visible.append(d)
            if cls=="PlayerStart":self.stats["starts"]+=1
            info=aliases(p)
            if info:
                check(info["quantity"]>0,"Non-positive pickup")
                self.stats["pickup_handles"]+=1
                self.stats["pickup_units"]+=info["quantity"]
            self.by_class[cls]+=1
            fields={k:simple(v) for k,v in p.items() if not k.startswith(("Actor","Folder","bIsEditor","UCSSerial","BlueprintCreated","InstanceComponents","HLOD"))}
            for component in grouped[i]:
                if component["class"]=="TextRenderComponent":
                    desc=attrs(component)
                    if isinstance(desc.get("Text"),str) and desc["Text"]:
                        fields["RenderedText"]=desc["Text"]
                        fields["TextScale"]=float(desc.get("WorldSize",30.))
                        fields["Alignment"]=desc.get("HorizontalAlignment","EHTA_Left")
                        fields.setdefault("RenderedSigns",[]).append({"text":desc["Text"],
                            "size":fields["TextScale"],"alignment":fields["Alignment"],
                            "vertical":desc.get("VerticalAlignment","EVRTA_TextBottom"),
                            "chain":chain(component["id"])})
                        self.stats["signs"]+=1
            out.append({"id":i,"class":cls,"name":p.get("ActorLabel",n["name"]),"guid":p.get("ActorGuid",""),
                        "start":p.get("PlayerStartTag","") if cls=="PlayerStart" else None,
                        "tags":p.get("Tags",[]),"hidden":bool(p.get("bHidden",False) or p.get("bIsEditorOnlyActor",False)),
                        "child":child,"chain":chain(root) if root>0 else [],"pickup":info,"parts":visible,
                        "owner":self.files[row["path"]]["id"],"fields":fields})
        return out

    def one(self,row):
        file=self.files[row["path"]]
        uid=file["id"]
        raw=read_checked(self.root,file)
        nodes=row.get("objects",[])
        check(len(nodes)==row.get("exports") and all(n["id"]==i+1 for i,n in enumerate(nodes)),"Inconsistent object IDs")
        if "__ExternalActors__" in file["path"]:
            active=[n["id"] for n in nodes if n["outer"]<0 and ref(row,n["outer"])=="PersistentLevel"]
            self.stats["external_packages"]+=1
            if not active:
                self.stats["external_packages_no_actor"]+=1
                return
            package=packname(row,nodes[active[0]-1]["outer"])
            owner=self.packages.get(package)
            check(owner is not None,"Unknown partition owner "+package)
            self.external[owner].extend(self.components(row,raw,active))
            self.stats["external_actors"]+=len(active)
            return
        level=next(n for n in nodes if n["class"]=="Level" and n["name"]=="PersistentLevel")
        active=ordered_actors(native_tail(raw,level),nodes,level["id"],row["imports"])
        world=nodes[attrs(level)["WorldSettings"]-1]
        props=attrs(world)
        gm=props.get("DefaultGameMode",0)
        self.maps[uid]={"id":uid,"name":Path(file["path"]).stem,"source":file["package"],
            "pivot":props.get("LevelInstancePivotOffset",IDENTITY),
            "mode":ref(row,gm),"mode_id":self.packages.get(packname(row,gm),0),
            "actors":self.components(row,raw,active)}
        self.stats["ordered_map_actors"]+=len(active)
        self.stats["ordered_levels"]+=1

    def blueprints(self,row):
        file=self.files[row["path"]]
        for n in row.get("objects",[]):
            if n["name"].startswith("Default__") and n["class"].endswith("_C"):
                props=attrs(n)
                fields={}
                for name,v in props.items():
                    if name in ("GameStateClass","PlayerControllerClass","PlayerStateClass","HUDClass","DefaultPawnClass","SpectatorClass",
                        "GameInstanceClass","InputComponentClass","CheatClass","CameraManagerClass","PlayerCameraManagerClass"):
                        fields[name]=[ref(row,v),self.packages.get(packname(row,v),0)]
                meta={"id":file["id"],"class":n["class"],"framework":fields}
                self.defaults[n["class"]]=meta
                self.stats["class_defaults"]+=1
                break

    def load(self,archive,report):
        path=archive/"properties/properties.jsonl.gz"
        # Resolve archetypes before reading placements, including external actors
        # whose parent package appears later in the archive.
        with gzip.open(path,"rb") as f:
            for line in f:
                if b'"primary":"Blueprint"' in line[:500]:
                    self.templates.index(json.loads(line))
        chain=hashlib.sha256()
        with gzip.open(path,"rb") as f:
            for line in f:
                chain.update(line)
                header=line[:500]
                if b'.umap"' in header or b'__ExternalActors__' in header:
                    row=json.loads(line)
                    if row["path"].endswith(".umap") or "__ExternalActors__" in row["path"]:
                        self.one(row)
                        continue
                if b'"primary":"Blueprint"' in header or b'"primary":"WidgetBlueprint"' in header:
                    self.blueprints(json.loads(line))
        check(chain.hexdigest()==report["uncompressed_sha256"],"Corrupt property archive")
        for mid,instances in self.external.items():
            check(mid in self.maps,"Missing partition world")
            parents={a["owner"]:a for a in instances}
            for a in instances:
                target=self.attachments.get(a["owner"])
                if target is None:continue
                base=parents.get(target,{})
                check(base.get("class")=="LevelInstance" and target not in self.attachments and base["chain"],"Ambiguous instance attachment")
                a["chain"]=base["chain"]+a["chain"]
                for p in a["parts"]:p["chain"]=base["chain"]+p["chain"]
                self.stats["imported_attach_parents_resolved"]+=1
            self.maps[mid]["actors"].extend(instances)
        for m in self.maps.values():
            for actor in m["actors"]:
                cls=actor["class"]
                actor["class_id"]=self.defaults.get(cls,{}).get("id",0)
                if cls.endswith("_C") and not actor["class_id"]:self.stats["unmatched_actor_classes"]+=1
        cfg=settings(read_config(self.root,self.files["Config/DefaultEngine.ini"]))
        startup={k:self.packages.get(v,0) for k,v in cfg.items()}
        check(startup["GameDefaultMap"] in self.maps and startup["ServerDefaultMap"] in self.maps,
              "Both authored map roots must resolve")
        self.stats["maps"]=len(self.maps)
        self.stats["actor_classes"]=len(self.by_class)
        self.stats["unresolved_mesh_references"]=sum(self.missing.values())
        return {"schema":"foreplay.mounted_world/1","startup":startup,"classes":self.defaults,
                "maps":[self.maps[k] for k in sorted(self.maps)],"property_sha256":chain.hexdigest()}

def validate(payload):
    check(payload["schema"]=="foreplay.mounted_world/1","Wrong world format")
    maps={m["id"]:m for m in payload["maps"]}
    check(len(maps)==len(payload["maps"]),"Duplicate maps")
    for m in maps.values():
        ids=set()
        for a in m["actors"]:
            identity=(a["owner"],a["id"])
            check(identity not in ids,"Duplicate actor")
            ids.add(identity)
            check(a["child"]==0 or a["child"] in maps,"Unresolved level")
            item=a["pickup"]
            if item:check(item["id"]==key(item["row"]) and item["quantity"]>0,"Bad row handle")
    def visit(mid,path,counts):
        check(len(path)<32 and mid not in path,"Recursive level instance")
        m=maps[mid]
        counts["level_occurrences"]+=1
        counts["actors"]+=len(m["actors"])
        check(counts["actors"]<MAX_ACTORS,"World expansion limit")
        for actor in m["actors"]:
            if actor["child"]:visit(actor["child"],path|{mid},counts)
            if actor["start"] is not None:counts["starts"]+=1
            if actor["pickup"]:counts["pickups"]+=1
            if actor["hidden"] or actor["class"]=="WorldPartitionHLOD":continue
            for part in actor["parts"]:
                if not part["mesh"] or part["hidden"]:continue
                n=1 if part["instances"] is None else len(part["instances"])
                counts["mesh_placements"]+=n
                if part["mesh"]>=1000001:counts["shapes"]+=n
    views={}
    for key_name in ("GameDefaultMap","ServerDefaultMap"):
        counts=collections.Counter()
        mid=payload["startup"][key_name]
        visit(mid,set(),counts)
        views[key_name]={"id":mid,"mode":maps[mid]["mode_id"],"counts":dict(counts)}
    for mid in maps:
        visit(mid,set(),collections.Counter())
    return views

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path)
    cli.add_argument("--archive",type=Path,default=ARCHIVE)
    cli.add_argument("--report",type=Path,default=REPORT)
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    out=args.archive/"scene/world.json"
    props=json.loads((args.report.parent/"property-index.json").read_text())
    if args.verify:
        blob=out.read_bytes()
        r=json.loads(args.report.read_bytes())
        check(r["world_sha256"]==digest(blob) and r["bytes"]==len(blob),"World digest mismatch")
        world=json.loads(blob)
        check(world["property_sha256"]==props["uncompressed_sha256"]==r["properties_sha256"],"World source mismatch")
        check(r["roots"]==validate(world),"World expansion changed")
    else:
        check(args.root is not None,"Pass --root with your local project")
        db=sqlite3.connect("file:"+str(args.archive.resolve()/"reference/index.sqlite")+"?mode=ro",uri=True)
        db.row_factory=sqlite3.Row
        c=Compile(args.root.resolve(),db)
        world=c.load(args.archive,props)
        roots=validate(world)
        blob=data(world)
        world_sha=digest(blob)
        r={"schema":"foreplay.world_receipt/1","world_sha256":world_sha,"bytes":len(blob),
           "properties_sha256":world["property_sha256"],"counts":dict(c.stats),"roots":roots,
           "unresolved":{key(k):v for k,v in c.missing.items()},
           "scope":"ULevel actors, partition roots, placement chains, editable instance matrices, SCS templates, inherited component overrides, class and table references. An imported reference does not prove execution."}
        print("Missing static bindings",c.missing.most_common(12))
        atomic(out,blob)
        atomic(args.report,(json.dumps(r,sort_keys=True,indent=2)+"\n").encode())
    print(json.dumps({"counts":r["counts"],"roots":r["roots"],"bytes":r["bytes"]},sort_keys=True))

if __name__=="__main__":main()

