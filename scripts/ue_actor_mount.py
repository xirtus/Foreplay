#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Assemble one private skinned editor mesh for the licensed local viewer.

Mirrors FSkeletalMeshAttributes (SkeletalMeshAttributes.h), FBoneWeight
(BoneWeights.h), TMeshUnboundedAttributeArray (MeshAttributeArray.h).
"""
import argparse
import gzip
import hashlib
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
import struct

from ue_surface_mesh import Bundle, Reader, attributes, count, export_range, get, name_channel, payload, require, values
from ue_motion_mount import destinations, guard_outputs, write
from ue_mounted_input import resolve


def weights(c,n):
    result=[]
    blocks=count(c)
    require(blocks==(n+255)//256,'weight_blocks')
    for i in range(blocks):
        length=count(c,256*128)
        packed=c.unpack(f'{length}I')
        m=count(c,256)
        require(m==min(n-i*256,256),'weight_chunk_size')
        starts=c.unpack(f'{m}i')
        sizes=c.unpack(f'{m}i')
        capacity=c.unpack(f'{m}i')
        for off,size,limit in zip(starts,sizes,capacity):
            require(0<=size<=12 and size<=limit and 0<=off<=length-limit,'weight_offsets')
            items=packed[off:off+size]
            require(not size or sum(x&65535 for x in items)==65535,'weight_sum')
            result.append(items)
    require(c.i()==n and c.i()==0,'weight_extent')
    return result


def get_attr(elements,owner,key,kind,extent=1,optional=False,allow_holes=False):
    require(owner in elements and len(elements[owner])==1,'missing_element')
    _,holes,attrs=elements[owner][0]
    if not allow_holes:
        require(not holes,'sparse_geometry')
    if optional and (key not in attrs or not attrs[key][2]):return None
    require(key in attrs,'missing_attribute')
    t,dim,channels=attrs[key]
    require((t,dim)==(kind,extent) and channels,'attribute_layout')
    return channels[0]


def skeletal_section(c):
    n=count(c)
    require(n<=1000000,'element_limit')
    c.take(((n+31)//32)*4)
    require(c.i()==0 and c.i()==n,'sparse_skin')
    attrs={}
    for _ in range(count(c,512)):
        name=c.string().rstrip()
        kind,extent,amount,nc=c.unpack('4i')
        require(amount==n and nc==1 and name not in attrs,'skin_attribute')
        if (kind,extent,name)==(4,0,'SkinWeights'):
            data=weights(c,n)
            c.take(4)
        else:
            require(extent==c.i()==1,'skin_extent')
            if kind==6:
                data=name_channel(c)
                c.string()
            elif kind==7:
                require(c.i()==n,'bind_count')
                data=[c.unpack('10d') for _ in range(n)]
                c.take(80)
            else:
                width=c.i()
                require((kind,width) in ((0,16),(1,12),(4,4)) and c.i()==n,'skin_width')
                at=c.take(width*n)
                data=memoryview(c.data)[at:at+width*n]
                c.take(width)
        c.take(4)
        attrs[name]=(kind,extent,[data])
    return n,0,attrs


def parse(raw):
    c=Reader(raw)
    elements={}
    for _ in range(count(c,64)):
        key=c.string().rstrip()
        require(key not in elements,'dup_section')
        parser=skeletal_section if key in ('Vertices','BonesElementName') else attributes
        elements[key]=[parser(c) for _ in range(count(c,64))]
    require(not any(memoryview(raw)[c.pos:]),'mesh_tail')
    return elements


def actor(bundle,mesh_id,rigid=False):
    data,d,h,tags,tail=bundle.package(mesh_id)
    cfg=values(dict(properties=tags))
    source=values(cfg['SourceModels'][0])
    j=source['MeshDescriptionBulkData']
    require(d.version>=1010 and 1<=j<=len(d.pkg['exports']),'editor_layout')
    start,_,end,length=export_range(h,d,j)
    mesh=parse(bundle.unpack(payload(data,data[start+end:start+length])))
    joints=get(mesh,'BonesElementName','Name',6)
    parents=get(mesh,'BonesElementName','ParentIndex',4).cast('i')
    rest=get(mesh,'BonesElementName','Pose',7)
    require(len(joints)==len(parents)==len(rest)<=4096,'hierarchy')
    pos=get(mesh,'Vertices','Position',1)
    skin=get(mesh,'Vertices','SkinWeights',4,0)
    influences=12 if max(map(len,skin))>8 else 8
    layout=struct.Struct(f'<8f{influences}I')
    refs=get(mesh,'VertexInstances','VertexIndex',4).cast('i')
    norm=get(mesh,'VertexInstances','Normal',1)
    uv=get(mesh,'VertexInstances','TextureCoordinate',2)
    tris=get(mesh,'Triangles','VertexInstanceIndex',4,3).cast('i')
    groups=get(mesh,'Triangles','PolygonGroupIndex',4).cast('i')
    slots=get_attr(mesh,'PolygonGroups','ImportedMaterialSlotName',6,allow_holes=True)
    require(len(groups)==source['TriangleCount'] and len(skin)==source['VertexCount'],'lod_count')
    # Current editor layout has object GUID flag, strip flags, then FBoxSphereBounds.
    c=Reader(tail)
    require(not c.flag() and c.unpack('H')[0]==0,'strip_flags')
    c.take(56)
    mats={}
    mat_refs=[]
    for _ in range(count(c,128)):
        ref=bundle.ref(d,c.i())
        name=d.name(c)
        if c.flag():
            name=d.name(c)
        c.take(28)
        mats[name.casefold()]=ref
        mat_refs.append(ref)
    if not joints:
        # Mirrors FReferenceSkeleton::Serialize. Older MeshDescriptions may
        # retain weights yet omit the bone attributes. Use the mesh's own
        # order after Materials, never the animation skeleton's joint order.
        n=count(c,4096)
        require(n>0,'empty_reference_skeleton')
        joints,parents=[],[]
        for i in range(n):
            name,parent=d.name(c),c.i()
            c.string()
            require(name and name not in joints and (-1 if i==0 else 0)<=parent<i,'native_joint')
            joints.append(name)
            parents.append(parent)
        require(c.i()==n,'native_bind_count')
        rest=[c.unpack('10d') for _ in joints]
        require(all(abs(sum(a*a for a in t[:4])-1)<0.001 for t in rest),'native_rotation')
    # The doe's editor section labels were stripped. Resolve by the original
    # material array order only for this pair of verified section IDs.
    if mesh_id == 6058 and slots == ['None', 'None'] and list(mats.values()) == [6053, 6055]:
        slots = list(mats)
    def resolve_slot(group):
        require(0<=group<len(slots),'group')
        k=slots[group].casefold()
        if k in mats:
            return mats[k]
        if group<len(mat_refs):
            return mat_refs[group]
        require(False,'material_slots')
    records=bytearray()
    for i,(name,parent,trs) in enumerate(zip(joints,parents,rest)):
        require((-1 if not i else 0)<=parent<i and all(map(math.isfinite,trs)),'bind')
        name=name.encode()
        records.extend(struct.pack('<i10fH',parent,*trs,len(name)))
        records.extend(name)
    vertices=bytearray()
    unique={}
    parts={}
    for t,group in enumerate(groups):
        part=parts.setdefault(resolve_slot(group),bytearray())
        for idx in tris[t*3:t*3+3]:
            require(0<=idx<len(refs) and 0<=refs[idx]<len(skin),'point')
            p=refs[idx]
            v=struct.unpack_from('<3f',pos,12*p)+struct.unpack_from('<3f',norm,12*idx)+struct.unpack_from('<2f',uv,8*idx)
            weights_p=(65535,) if rigid else (skin[p] or (65535,))
            require(all(map(math.isfinite,v)) and weights_p and max(weights_p)>>16<len(joints),'vertex')
            record=layout.pack(*v,*weights_p,*(0,)*(influences-len(weights_p)))
            k=unique.setdefault(record,len(unique))
            if k==len(vertices)//layout.size:
                vertices.extend(record)
            part.extend(struct.pack('<I',k))
    out=bytearray(struct.pack('<8s4I',b'FPSKIN02' if influences==12 else b'FPSKIN01',len(joints),len(unique),len(tris),len(parts)))
    out.extend(records)
    for material,indices in parts.items():
        out.extend(struct.pack('<II',material,len(indices)//4))
    out.extend(vertices)
    for indices in parts.values():
        out.extend(indices)
    return out,bundle.ref(d,cfg['Skeleton']),dict(joints=len(joints),vertices=len(unique),triangles=len(groups),materials=list(parts))


def socket_accessory(vault,receipt,owner,bundle):
    # Follow the source MakeTransform -> Skeletal Mesh Relative Location wire.
    digest=hashlib.sha256()
    found=[]
    with gzip.open(vault/'properties.jsonl.gz') as stream:
        for line in stream:
            digest.update(line)
            if (owner+'.uasset').encode() not in line:
                continue
            row=json.loads(line)
            if Path(row['path']).stem!=owner:
                continue
            nodes={o['id']:o for o in row['objects']}
            for node in nodes.values():
                pins={p['name']:p for p in node.get('pins',[])}
                if not pins.get('Skeletal Mesh',{}).get('default_object'):
                    continue
                mesh=resolve(row,pins['Skeletal Mesh']['default_object'],bundle.by_name)
                to=pins['Skeletal Mesh Relative Location']
                source,port=to['links'][0]
                direct=nodes[source]['pins']
                require(any(p['id']==port and [node['id'],to['id']] in p['links'] for p in direct),'accessory_pin')
                def triplet(key):
                    pin=next(p for p in direct if p['name']==key)
                    vals=list(map(float,pin['default'].split(',')))
                    require(not pin['links'] and len(vals)==3 and all(map(math.isfinite,vals)),'accessory_trs')
                    return vals
                found.append(dict(mesh=mesh,socket=pins['Target Socket Name']['default'],
                                  position=triplet('Location'),rotation=triplet('Rotation'),scale=triplet('Scale')))
    require(digest.hexdigest()==json.loads(receipt.read_text())['uncompressed_sha256'] and len(found)==1,'accessory_source')
    return found[0]


def append_accessory(hero,attached):
    def header(data):
        magic,n,nv,ni,np=struct.unpack_from('<8s4I',data)
        require(magic==b'FPSKIN01','accessory_stride')
        p=24
        for _ in range(n):
            p+=46+struct.unpack_from('<H',data,p+44)[0]
        a=p+np*8
        return n,nv,ni,np,data[24:p],data[p:a],data[a:a+64*nv],data[a+64*nv:]
    n,nv,ni,np,bones,mats,vertices,indices=header(hero)
    _,extra,ne,parts,_,added,v,i=header(attached)
    require(n<256,'joint_limit')
    for at in range(32,len(v),64):
        struct.pack_into('<I',v,at,(n<<16)|65535)
    for at in range(0,len(i),4):
        struct.pack_into('<I',i,at,struct.unpack_from('<I',i,at)[0]+nv)
    return struct.pack('<8s4I',b'FPSKIN01',n,nv+extra,ni+ne,np+parts)+bones+mats+added+vertices+v+indices+i


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--key',required=True)
    cli.add_argument('--codec',required=True)
    cli.add_argument('--pose',nargs=2,action='append',default=[],metavar=('ROLE','ID'))
    cli.add_argument('--accessory-context')
    for label in ('mesh','idle','walk','run'):
        cli.add_argument('--'+label,type=int,required=True)
    args=cli.parse_args()
    vault,receipt=destinations(args.key)
    out=vault.parent/'motion'
    guard_outputs(args.root,out,receipt)
    with closing(sqlite3.connect((vault.parent/'reference/index.sqlite').as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        bundle=Bundle(args.key,args.root,args.codec,db)
        raw,skeleton,stats=actor(bundle,args.mesh)
        if args.accessory_context:
            extra=socket_accessory(vault,receipt,args.accessory_context,bundle)
            body,_,dims=actor(bundle,extra['mesh'],rigid=True)
            extra.update(first_part=len(stats['materials']),**dims)
            raw=append_accessory(raw,body)
            stats['accessory']=extra
    catalog=json.loads((out/'catalog.json').read_bytes())
    clips={row['file_id']:row for row in catalog['clips']}
    selected=[clips[i] for i in (args.idle,args.walk,args.run)]
    poses={name:clips[int(i)] for name,i in args.pose}
    require(len(poses)==len(args.pose),'duplicate_role')
    require(all(c['skeleton_id']==skeleton and c['additive']=='AAT_None'
                for c in selected+list(poses.values())),'actors')
    write(out/'actor.fpa',raw)
    write(out/'actor.json',json.dumps(dict(mesh_id=args.mesh,clips=selected,poses=poses,**stats)).encode())
    print(stats)
