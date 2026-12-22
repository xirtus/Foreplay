#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Index the supplied project's character instances, without baking world transforms.

Mirrors ACharacter::Mesh and USceneComponent::RelativeLocation (Character.h
and SceneComponent.h). CDO templates are applied from base class to instance.
Explicit source LOD-compatible variants and idle clips are host selections.
"""
import argparse
from collections import Counter
from contextlib import closing
import gzip
import hashlib
import json
import math
from pathlib import Path
import sqlite3

from ue_actor_mount import actor
from ue_motion_mount import fields,write,destinations,guard_outputs,require
from ue_mounted_input import path_id,resolve
from ue_surface_mesh import Bundle
from ue_surface_nodes import EXCLUDED


def mesh_fields(o,row,ids):
    values=fields(o)
    result={}
    for name in ('SkeletalMesh','SkinnedAsset'):
        if name in values:
            result['mesh']=resolve(row,values[name],ids)
    for prop in ('RelativeLocation','RelativeRotation','RelativeScale3D','bHiddenInGame'):
        if prop in values:
            result[prop]=values[prop]
    # Mirror USkeletalMeshComponent::AnimationData (SkeletalMeshComponent.h).
    # Only use explicit, unmodified single-node playback. Its default clock
    # starts at zero and loops at unit rate.
    if values.get('AnimationMode')=='EAnimationMode::AnimationSingleNode':
        node=fields(values.get('AnimationData',{}))
        require(set(node)=={'AnimToPlay'},'unsupported_single_node')
        result['single']=resolve(row,node['AnimToPlay'],ids)
        require(result['single'],'unresolved_single_node')
    return result


def behavior(o,row,ids):
    # AI settings can come from the placed actor, the generated class or
    # the inherited capsule's movement component. Keep only numeric facts.
    f=fields(o)
    props=('Flee Distance','Wait At Flee Target (Seconds)','Radius','Wait At Target (Seconds)','Max Follow Distance','Distance To Maintain',
           'Should Roam','Should Respond On Sight','Should Respond To Sound',
           'Should Disable When No Player Near','In Sphere Radius','AutoPossessAI',
           'MaxStepHeight','MaxWalkSpeed','MinAnalogWalkSpeed','RotationRate',
           'BrakingDecelerationWalking')
    values={k:f[k] for k in props if k in f}
    nav=fields(f.get('NavAgentProps',{}))
    if 'AgentRadius' in nav:
        values['AgentRadius']=nav['AgentRadius']
    if 'AIControllerClass' in f:
        values['controller']=resolve(row,f['AIControllerClass'],ids)
    return values


def graph_parameters(row):
    """Pin-backed AI move radii and conditional retreat. Refuse incompatible graphs."""
    from ue_hyper_items import data
    name=Path(row['path']).stem
    if name not in ('CH_AI_Light_Base','CH_AI_Flee'):
        return {}
    objects={o['id']:o for o in row['objects']}
    def one(seq):
        a,=seq
        return a
    def pin(o,k):
        return one(p for p in o['pins'] if p['name']==k)
    def linked(o,k):
        return objects[one(pin(o,k)['links'])[0]]
    def function(o):
        return data(o)['FunctionReference']['MemberName']
    if name=='CH_AI_Flee':
        start=one(o for o in objects.values() if o['class']=='K2Node_CustomEvent'
                  and data(o)['CustomFunctionName']=='OnTargetPerceptionUpdated_Event')
        gate=linked(start,'then')
        cond=linked(gate,'Condition')
        require(function(cond)=='BooleanOR' and
                function(linked(linked(gate,'then'),'Is Valid'))=='Flee Behavior','flee_event')
        flags=set()
        for k in ('A','B'):
            pair=linked(cond,k)
            require(function(pair)=='BooleanAND' and
                    function(linked(pair,'A'))=='Is Stimulus Of Type','flee_senses')
            flags.add(data(linked(pair,'B'))['VariableReference']['MemberName'])
        require(flags=={'Should Respond On Sight','Should Respond To Sound'},'flee_flags')
        return {'response':'retreat'}
    moves={objects[o['outer']]['name']:o for o in objects.values() if o['class']=='K2Node_AIMoveTo'}
    def radius(graph):
        p=pin(moves[graph],'AcceptanceRadius')
        require(not p['links'] and pin(moves[graph],'bStopOnOverlap')['default']=='false','move_radius')
        return float(p['default'])*0.01
    random=one(o for o in objects.values() if o['class']=='K2Node_CallFunction'
               and objects[o['outer']]['name']=='Fleeing' and function(o)=='K2_GetRandomLocationInNavigableRadius')
    scale=linked(random,'Radius')
    away=linked(linked(random,'Origin'),'A')
    require(function(scale)=='Divide_DoubleDouble' and float(pin(scale,'B')['default'])==2
            and function(away)=='Multiply_VectorVector' and float(pin(away,'B')['default'])==-1
            and all(data(linked(o,k))['VariableReference']['MemberName']=='Flee Distance'
                    for o,k in [(scale,'A'),(away,'C')]),'retreat_target')
    return dict(arrive=radius('Roaming'),home=radius('Move To Origin'),escape=radius('Fleeing'))


def ai_parameters(config,senses):
    if 'Wait At Target (Seconds)' not in config or config.get('AutoPossessAI','').endswith('::Disabled'):
        return None
    sensor=senses.get(config.get('controller'),{})
    def meters(k):
        return config[k]*0.01
    ai=dict(radius=meters('Radius') if config['Should Roam'] else 0.,
            wait=config['Wait At Target (Seconds)'], follow=meters('Max Follow Distance'),
            hold=meters('Distance To Maintain'), turn=math.radians(config['RotationRate'][1]),
            brake=meters('BrakingDecelerationWalking'),agent=meters('AgentRadius'),
            step=meters('MaxStepHeight'), walk=meters('MinAnalogWalkSpeed'),run=meters('MaxWalkSpeed'),
            enable=meters('In Sphere Radius') if config['Should Disable When No Player Near'] else 0.,
            sight=sensor.get('SightRadius',0.)*0.01 if config.get('Should Respond On Sight') else 0.,
            lose=sensor.get('LoseSightRadius',0.)*0.01 if config.get('Should Respond On Sight') else 0.,
            hearing=sensor.get('HearingRange',0.)*0.01 if config.get('Should Respond To Sound') else 0.,
            fov=math.radians(sensor.get('PeripheralVisionAngleDegrees',0.)))
    require(all(math.isfinite(v) and 0<=v<=250 for v in ai.values()),'ai_settings')
    if 'arrive' in config:
        ai.update(arrive=config['arrive'], home=config['home'],escape=config['escape'],
                  flee=meters('Flee Distance'),pause=config['Wait At Flee Target (Seconds)'],
                  response=config.get('response','wander' if config.get('base_only') else 'follow'))
    return ai


def dialogue_track(row,ids):
    from ue_hyper_items import data
    montage,=[data(o) for o in row['objects'] if o['class']=='AnimMontage']
    section,=montage['CompositeSections']
    track,=montage['SlotAnimTracks']
    segment,=track['AnimTrack']['AnimSegments']
    require(section['NextSectionName']==section['SectionName'] and segment['AnimStartTime']==0 and
            segment['AnimEndTime']==segment['CachedPlayLength'] and segment['AnimPlayRate']==1. and
            segment['AnimReference']==section['LinkedSequence'],'unsupported_dialogue_loop')
    return resolve(row,segment['AnimReference'],ids)


def gather(vault,receipt,ids,files,montage=None):
    senses={}
    loop=None
    chain,placed={},{}
    digest=hashlib.sha256()
    with gzip.open(vault/'properties.jsonl.gz') as stream:
        for line in stream:
            digest.update(line)
            if (b'"primary":"Blueprint"' not in line and b'"class":"SkeletalMeshComponent"' not in line
                    and (montage is None or b'"primary":"AnimMontage"' not in line)):
                continue
            row=json.loads(line)
            i=files[row['path']]
            objects={o['id']:o for o in row['objects']}
            if i==montage:
                loop=dialogue_track(row,ids)
            if row['primary']=='Blueprint':
                meta=dict(row['assets'][0]['tags'])
                parent=path_id(meta.get('ParentClass',''),ids)
                cdo=next((o for o in objects.values() if o['name'].startswith('Default__') and o['class']==Path(row['path']).stem+'_C'),{})
                m=objects.get(fields(cdo).get('Mesh'),{})
                if not m:
                    m=next((o for o in objects.values() if o['class']=='SkeletalMeshComponent'
                            and o['name']=='SkeletalMesh_GEN_VARIABLE'),{})
                move=objects.get(fields(cdo).get('CharacterMovement'),{})
                motion=behavior(cdo,row,ids)|behavior(move,row,ids)|graph_parameters(row)
                for obj in objects.values():
                    if obj['class'] in ('AISenseConfig_Sight','AISenseConfig_Hearing'):
                        senses.setdefault(i,{}).update(fields(obj))
                chain[i]=parent,mesh_fields(m,row,ids),motion
            else:
                for o in objects.values():
                    if o['class']!='SkeletalMeshComponent' or o['outer'] not in objects:
                        continue
                    parent=objects[o['outer']]
                    attrs=fields(parent)
                    if o['id'] in (attrs.get('Mesh'),attrs.get('SkeletalMeshComponent'),attrs.get('SkeletalMesh')):
                        placed[i,parent['id']]=mesh_fields(o,row,ids),o['id']==attrs.get('RootComponent'),behavior(parent,row,ids)
    require(digest.hexdigest()==json.loads(receipt.read_text())['uncompressed_sha256'],'source')
    return chain,placed,senses,loop


def resolve_instances(world,chain,placed,aliases,senses):
    for level in world['maps']:
        for a in level['actors']:
            key=a['owner'],a['id']
            if a['hidden'] or key not in placed:
                continue
            config,root,motion=placed[key]
            base=a['class_id']
            motion=motion|{'base_only':a['class']=='CH_AI_Light_Base_C'}
            seen=set()
            while base in chain:
                require(base not in seen,'class_cycle')
                seen.add(base)
                base,parent,defaults=chain[base]
                motion=defaults|motion
                config=parent|config
            mesh=config.get('mesh')
            if mesh not in aliases or config.get('bHiddenInGame'):
                continue
            single=config.get("single")
            if root:
                # The actor IR already contains the root component's transform.
                config={}
            display=root or ('SkeletalMesh' in a['fields'] and not a['class'].startswith('BP_Vendor_'))
            yield dict(single=single,aligned=single is not None,package=key[0],export=key[1],mesh=mesh,body=aliases[mesh],display=display,ai=None if display else ai_parameters(motion,senses),
                       position=config.get('RelativeLocation',[0.,0.,0.]),
                       rotation=config.get('RelativeRotation',[0.,0.,0.]),
                       scale=config.get('RelativeScale3D',[1.,1.,1.]))


def run(args):
    vault,receipt=destinations(args.key)
    out=vault.parent/'motion'
    guard_outputs(args.root,out,receipt)
    catalog=json.loads((out/'catalog.json').read_bytes())
    clips={c['file_id']:c for c in catalog['clips']}
    aliases={}
    with closing(sqlite3.connect((vault.parent/'reference/index.sqlite').as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        bundle=Bundle(args.key,args.root,args.codec,db)
        # An ancestor class may live outside the surface decoder's mesh
        # allowlist. Resolve inheritance against metadata only. Body bytes
        # are still restricted to the explicitly supplied variants above.
        classes={pkg.casefold():i for i,pkg in db.execute("select id,package from files where package is not null")}
        chain,placed,senses,loop=gather(vault,receipt,classes,{p:i for i,p in db.execute("select id,path from files")},args.montage)
        require(not args.montage or loop,'missing_loop')
        pairs={i:(w,r) for i,w,r in args.stride}
        for full,simple,_ in args.body:
            aliases[full]=aliases[simple]=simple
        world=json.loads((vault.parent/'scene/world.json').read_bytes())
        rows=list(resolve_instances(world,chain,placed,aliases,senses))
        if args.policy_only:
            old=json.loads((out/'residents.json').read_bytes())
            require(len(rows)==len(old),'resident_count')
            for prev,new in zip(old,rows):
                for k,v in new.items():
                    if k not in ('single','ai'):
                        require(v==prev[k],'resident_binding')
                require(all(v==new['ai'][k] for k,v in (prev['ai'] or {}).items()),'changed_policy')
                prev['ai']=new['ai']
            print('Responses',Counter(r['ai']['response'] for r in old if r['ai']))
            write(out/'residents.json',json.dumps(old,separators=(',',':')).encode())
            return
        for full,simple,idle in args.body:
            data,skeleton,details=actor(bundle,simple)
            clip=clips[idle]
            require(clip['skeleton_id']==skeleton and clip['additive']=='AAT_None','resident_clip')
            poses={}
            for single in sorted({r['single'] for r in rows if r['body']==simple and r['single']}):
                anim=clips[single]
                require(not EXCLUDED.search(anim['path']) and not anim['root_motion'],'resident_playback')
                if single!=idle:
                    poses[f'single_{single}']=anim
            for r in rows:
                if r['body']==simple and r['single']==idle:
                    r['single']=None
            if idle in pairs:
                walk,run=pairs[idle]
                poses.update(walk=clips[walk],run=clips[run])
            for n,file_id in enumerate(file_id for base,file_id in args.idle_break if base==idle):
                poses[f'break_{n}']=clips[file_id]
            if loop:
                poses[f'montage_{args.montage}']=clips[loop]
            require(all(c['skeleton_id']==skeleton and c['additive']=='AAT_None' for c in poses.values()),'pose')
            write(out/f'{simple}.fpa',data)
            write(out/f'{simple}.json',json.dumps(dict(clips=[clip]*3,poses=poses,**details)).encode())
    print("Placed animation overrides",Counter(r["single"] for r in rows if r["single"]))
    write(out/'residents.json',json.dumps(rows,separators=(',',':')).encode())
    print('AI',Counter((r['ai']['radius'],r['ai']['sight'],r['ai']['hearing']) for r in rows if r['ai']),'dialogue loop',loop)
    print(len(placed),'skeletal instances',len(rows),'mounted',Counter((r['mesh'],r['body'],r['display'])for r in rows))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--policy-only',action='store_true')
    cli.add_argument('root',type=Path)
    cli.add_argument('--key',required=True)
    cli.add_argument('--codec',required=True)
    cli.add_argument('--body',type=int,nargs=3,action='append',required=True,metavar=('FULL','SIMPLE','IDLE'))
    cli.add_argument('--stride',type=int,nargs=3,action='append',default=[],metavar=('IDLE','WALK','RUN'))
    cli.add_argument('--idle-break',type=int,nargs=2,action='append',default=[],metavar=('IDLE','BREAK'))
    cli.add_argument('--montage',type=int)
    run(cli.parse_args())
