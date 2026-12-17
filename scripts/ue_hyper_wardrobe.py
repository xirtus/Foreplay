#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Build a private, joint-compatible equipment cache for the local Hyper mount.

Mirrors the leader-pose setting in F_Equipment and
USkinnedMeshComponent::SetLeaderPoseComponent (SkinnedMeshComponent.h).
No gear geometry is synthesized. Colors share vertex buffers only when all
attributes, weight arrays and ordered section indices are byte-identical.
"""
import argparse
from contextlib import closing
import gzip
import json
from pathlib import Path
import sqlite3
import struct

from ue_actor_mount import actor
from ue_hyper_items import KEY, STORE, data, digest, key
from ue_motion_mount import guard_outputs, require, write, destinations
from ue_surface_mesh import Bundle

SLOTS=('Body','Feet','Hands','Head','Legs')
PROFILES=('Masculine','Feminine')
COLORS=('Gray','DarkBlack','DarkRed')


def outfits(bundle):
    items=json.loads((STORE/'items.json').read_bytes())
    raw=gzip.decompress((STORE/'properties/tables.json.gz').read_bytes())
    require(digest(raw)==items['tables_sha256'],'equipment_tables')
    table,=[t for t in json.loads(raw) if t['schema']=='F_Equipment']
    records={}
    for name,fields in table['rows'].items():
        row=data(fields)
        g=row['Generic']
        tag=g['EquipmentType'].get('tag','')
        if not tag.startswith('Items.Equipment.Wearable.Example.'):
            continue
        region,tone,profile=name.split('_')
        e=row['Equip']
        uid=key(name)
        require(tag.split('.')[-1]==name and g['LinkedInventoryItem']['RowName']==name
                and items['items'][uid]['equipment'] and e['UsesSkeletalMesh']
                and e['EquipasMasterPosedSkeletalMesh'] and e['Donotuseequiporunequipanimation']
                and e['AcceptedEquipmentProfiles']['tags']==['EquipmentProfile.Lyra.'+profile],
                'unsupported_wearable')
        # Bundle's allowlist excludes unrelated classes and excluded meshes.
        mesh=bundle.by_name[e['SkeletalMesh'][0].casefold()]
        require(bundle.by_id[mesh][3]=='SkeletalMesh','mesh_type')
        index=(PROFILES.index(profile),SLOTS.index(region),COLORS.index(tone))
        require(index not in records,'duplicate_outfit')
        records[index]=uid,mesh
    require(len(records)==len(SLOTS)*len(PROFILES)*len(COLORS),'incomplete_wardrobe')
    return records


def split(blob):
    magic,n,nv,ni,np=struct.unpack_from('<8s4I',blob)
    stride={b'FPSKIN01':64,b'FPSKIN02':80}[magic]
    pos=24
    for _ in range(n):
        pos+=46+struct.unpack_from('<H',blob,pos+44)[0]
    bones=blob[24:pos]
    sections=[struct.unpack_from('<II',blob,pos+8*i) for i in range(np)]
    pos+=np*8
    vertices=blob[pos:pos+stride*nv]
    indices=blob[pos+stride*nv:]
    require(sum(c for _,c in sections)==ni and len(indices)==4*ni and len(vertices)==nv*stride,'geometry')
    if stride==64:
        vertices=b''.join(vertices[i:i+64]+bytes(16) for i in range(0,len(vertices),64))
    return n,bones,sections,vertices,indices


def compatible(reference,current):
    if reference==current:
        return True
    if len(reference)!=len(current):
        return False
    p=0
    while p<len(reference):
        a=struct.unpack_from('<i10fH',reference,p)
        b=struct.unpack_from('<i10fH',current,p)
        p+=46
        if a[0]!=b[0] or a[-1]!=b[-1] or reference[p:p+a[-1]]!=current[p:p+b[-1]]:
            return False
        # FBX reimport can change the last few float bits. Bound the local
        # translation tolerance in centimetres separately from unitless values.
        if any(abs(x-y)>(0.00005 if 5<=i<=7 else 0.000002)
               for i,(x,y) in enumerate(zip(a,b))):
            return False
        p+=a[-1]
    return True


def build(bundle,records,profile,pack,accessory):
    palette=[]
    sections=[]
    vertices=bytearray()
    indices=bytearray()
    joints=None
    sources=[]
    for slot in range(len(SLOTS)):
        rows=[]
        for finish in range(len(COLORS)):
            _,mesh=records[profile,slot,finish]
            blob,skeleton,_=actor(bundle,mesh)
            n,bones,parts,v,i=split(blob)
            if joints is None:
                joints=n,bones,skeleton
            require(joints[0]==n and joints[2]==skeleton and compatible(joints[1],bones),'leader_pose')
            if not rows:
                reference=v,i,[c for _,c in parts]
                base=len(vertices)//80
                vertices.extend(v)
                for (index,) in struct.iter_unpack('<I',i):
                    indices.extend(struct.pack('<I',base+index))
                sections.extend(parts)
            require(reference==(v,i,[c for _,c in parts]),'finish_geometry_differs')
            sources.append(mesh)
            rows.append([m for m,_ in parts])
        for materials in zip(*rows):
            palette.append(dict(slot=slot,materials=materials))
    n,bones,skeleton=joints
    require(n<256,'palette_capacity')
    count=len(sections)
    # Preserve the socket and rebase the rigid jetpack joint following the
    # wearable bind palette. This also handles mixed 8 and 12 weight assets.
    if pack:
        _,_,parts,v,i=split(pack)
        base=len(vertices)//80
        for offset in range(0,len(v),80):
            vertices.extend(v[offset:offset+32])
            vertices.extend(struct.pack('<12I',n<<16|65535,*([0]*11)))
        for (index,) in struct.iter_unpack('<I',i):
            indices.extend(struct.pack('<I',base+index))
        sections.extend(parts)
    raw=bytearray(struct.pack('<8s4I',b'FPSKIN02',n,len(vertices)//80,len(indices)//4,len(sections)))
    raw.extend(bones)
    for m,c in sections:
        raw.extend(struct.pack('<II',m,c))
    raw.extend(vertices)
    raw.extend(indices)
    info=dict(variants=palette,sources=sources,profile=profile)
    if pack:
        info['accessory']=dict(accessory,first_part=count)
    return raw,skeleton,info


def run(root,codec):
    vault,receipt=destinations(KEY)
    out=vault.parent/'motion'
    guard_outputs(root,out,receipt)
    hero=json.loads((out/'actor.json').read_bytes())
    catalog={row['file_id']:row for row in json.loads((out/'catalog.json').read_bytes())['clips']}
    with closing(sqlite3.connect((vault.parent/'reference/index.sqlite').as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        bundle=Bundle(KEY,root,codec,db)
        records=outfits(bundle)
        accessory=hero.get('accessory')
        pack=actor(bundle,accessory['mesh'],rigid=True)[0] if accessory else None
        cache=[]
        for profile in range(2):
            raw,skeleton,info=build(bundle,records,profile,pack,accessory)
            clips=hero['clips'] if profile==0 else [catalog[n] for n in (2120,2122,2121)]
            require(all(c['skeleton_id']==skeleton and c['additive']=='AAT_None'
                        for c in clips+list(hero['poses'].values())),'pose_binding')
            # Closed list of non-additive source actions, including a
            # cross-skeleton traversal whose linear travel belongs to the controller.
            from ue_surface_nodes import EXCLUDED
            turns=(2744,2745) if profile==0 else (2682,2683)
            actions=dict(turn_l=turns[0],turn_r=turns[1],low_l=2701,low_r=2702,
                         kneel=2698,rise=2699,breath=2564,
                         bow=2238,spin=2237,scan=2720,stretch=2664,fidget=2719)
            extra={k:catalog[i] for k,i in actions.items()}
            vault_clip=catalog[4912]
            require(all(c['skeleton_id']==skeleton for c in extra.values())
                    and vault_clip['skeleton_id']==5245
                    and all(c['additive']=='AAT_None' and not EXCLUDED.search(c['path'])
                            for c in [*extra.values(),vault_clip]),'action_binding')
            info.update(clips=clips,poses={**hero['poses'],**extra},vault=vault_clip)
            cache.append((raw,info))
        for profile,(raw,info) in enumerate(cache):
            write(out/f'outfit{profile}.fpa',raw)
            write(out/f'outfit{profile}.json',json.dumps(info).encode())
            print('body',profile,'bytes',len(raw),'sections',len(info['variants']))
        lookup={uid:[p,s,t] for (p,s,t),(uid,_) in records.items()}
        write(out/'wearable-slots.json',json.dumps({uid:v[1] for uid,v in lookup.items()},sort_keys=True).encode())
        write(out/'wardrobe.json',json.dumps(lookup,sort_keys=True).encode())
        print(len(records),'leader-pose variants from',len(set(m for _,m in records.values())),'meshes')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--codec',required=True)
    args=parser.parse_args()
    run(args.root,args.codec)
