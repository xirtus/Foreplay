#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Bind Enhanced Input contexts to editor action records, graph pins and CDOs.

Mirrors FEnhancedActionKeyMapping (EnhancedActionKeyMapping.h), UInputAction
(InputAction.h) and UK2Node_EnhancedInputAction (K2Node_EnhancedInputAction.h).
Input is the private verified property vault. No bytecode is read or executed.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3

from ue_city_properties import destinations, nested, require
from ue_motion_mount import fields, write


def path_id(name, by_name):
    return by_name.get(name.split("'")[-2 if "'" in name else 0].split('.')[0].casefold())


def resolve(row, ref, ids):
    if not ref or ref>=0:
        return None
    imports=row['imports']
    package=imports[-1-ref][2]
    if package>=0:
        return None
    return path_id(imports[-1-package][3],ids)


def policy(node):
    data=fields(node)
    cls=node['class']
    if cls.startswith('InputModifier'):
        kind=cls[len('InputModifier'):]
        args=dict(kind=kind)
        if kind=='Negate':
            args['vector']=[-1. if data.get('b'+ax,True) else 1. for ax in 'XYZ']
        elif kind=='Scalar':
            args['vector']=data['Scalar']
        elif kind=='SwizzleAxis':
            args['order']=data.get('Order','YXZ').split('::')[-1]
        elif kind=='ResponseCurveExponential':
            args['vector']=data['CurveExponent']
        elif kind=='DeadZone':
            args.update(mode=data.get('Type','Radial').split('::')[-1],
                        lower=data.get('LowerThreshold',.2),upper=data.get('UpperThreshold',1.))
        else:
            require(kind=='Smooth','modifier')
        return args
    require(cls.startswith('InputTrigger'),'trigger')
    return dict(kind=cls[len('InputTrigger'):],threshold=data.get('ActuationThreshold',.5),
                time=data.get('HoldTimeThreshold',data.get('TapReleaseTimeThreshold',.2)),
                one_shot=data.get('bIsOneShot',False))


def controls(cfg, objects):
    return {k.lower():[policy(objects[v]) for v in cfg.get(k,[]) if v] for k in ('Modifiers','Triggers')}


def mappings(row,objects,ids):
    obj=next(o for o in objects.values() if o['class']==row['primary'])
    cfg=fields(obj)
    if row['primary']=='InputAction':
        return dict(dimensions={'Boolean':0,'Axis1D':1,'Axis2D':2,'Axis3D':3}[cfg.get('ValueType','Boolean').split('::')[-1]],
                    consume=cfg.get('bConsumeInput',True), **controls(cfg,objects))
    result=[]
    for item in fields(cfg['DefaultKeyMappings'])['Mappings']:
        props=fields(item)
        action=resolve(row,props['Action'],ids)
        require(action,'action_ref')
        result.append(dict(key=fields(props['Key'])['KeyName'],action_id=action,
                           action=row['imports'][-1-props['Action']][3],**controls(props,objects)))
    return dict(mappings=result)


def handler(objects, node):
    seen=set()
    while node['class']=='K2Node_Knot' and node['id'] not in seen:
        seen.add(node['id'])
        targets=[v for p in node.get('pins',[]) if p['direction']==1 for v,_ in p['links']]
        if len(targets)!=1:
            break
        node=objects[targets[0]]
    member=next((p.get('value') for p in nested(node) if p['name']=='MemberName'),None)
    graph=objects.get(fields(node).get('BoundGraph'),{})
    return node['id'],node['class'],member or graph.get('name') or node['class']


def bindings(row,objects,ids,owner):
    for node in objects.values():
        if node['class']!='K2Node_EnhancedInputAction':
            continue
        ref=fields(node).get('InputAction')
        target=resolve(row,ref,ids)
        require(target,'binding_action')
        for pin in node['pins']:
            if pin['category']!='exec' or not pin['direction']:
                continue
            for peer,port in pin['links']:
                other=objects[peer]
                require(any(q['id']==port and [node['id'],pin['id']] in q['links'] for q in other['pins']),'binding_link')
                nid,kind,name=handler(objects,other)
                yield dict(owner_id=owner,owner=Path(row['path']).stem,action_id=target,
                           action=row['imports'][-1-ref][3],phase=pin['name'],
                           handler=name,handler_class=kind,entry_id=node['id'],handler_id=nid)


def scalar_fields(obj,prefix=''):
    for p in obj.get('properties',[]):
        value=p.get('value')
        key=prefix+p['name']
        if p['type']=='StructProperty' and isinstance(value,dict):
            yield from scalar_fields(value,key+'.')
        elif p['type'] in ('ByteProperty','EnumProperty','BoolProperty','FloatProperty','DoubleProperty',
                           'IntProperty','Int64Property','UInt32Property') and isinstance(value,(int,float,bool,str)):
            yield key,value
        elif p['type']=='StructProperty' and isinstance(value,list) and len(value)<=4 and all(type(x) in (float,int) for x in value):
            for ax,v in zip('XYZW',value):
                yield key+'.'+ax,v


def defaults(row,objects,ids,i):
    meta=dict(row['assets'][0]['tags'])
    parent=path_id(meta.get('ParentClass',''),ids)
    owner=Path(row['path']).stem
    cdo=next((o for o in objects.values() if o['name'].startswith('Default__') and o['class']==owner+'_C'),None)
    if not cdo:
        return None
    result=dict(scalar_fields(cdo))
    components={}
    for obj in objects.values():
        if obj['class'] in ('CharacterMovementComponent','SpringArmComponent','CameraComponent','CapsuleComponent'):
            values=dict(scalar_fields(obj))
            if values:
                components[obj['name']]=values
    return dict(owner_id=i,owner=owner,class_name=cdo['class'],super_id=parent,values=result,components=components)


def run(key):
    vault,receipt=destinations(key)
    out=vault.parent/'gameplay'
    out.mkdir(mode=0o700,exist_ok=True)
    db=sqlite3.connect((vault.parent/'reference/index.sqlite').as_uri()+'?mode=ro&immutable=1',uri=True)
    rows=list(db.execute("SELECT id,path,package FROM files WHERE package IS NOT NULL"))
    db.close()
    by_path={path:i for i,path,_ in rows}
    ids={pkg.casefold():i for i,_,pkg in rows}
    result=dict(contexts=[],actions=[],defaults=[],bindings=[])
    digest=hashlib.sha256()
    with gzip.open(vault/'properties.jsonl.gz') as stream:
        for line in stream:
            digest.update(line)
            if not any(b'"primary":"'+cls+b'"' in line for cls in (b'InputAction',b'InputMappingContext',b'Blueprint')):
                continue
            row=json.loads(line)
            objects={o['id']:o for o in row['objects']}
            i=by_path[row['path']]
            if row['primary']=='Blueprint':
                result['bindings'].extend(bindings(row,objects,ids,i))
                d=defaults(row,objects,ids,i)
                if d:
                    result['defaults'].append(d)
            else:
                group='contexts' if row['primary']=='InputMappingContext' else 'actions'
                result[group].append(dict(file_id=i,name=Path(row['path']).stem,**mappings(row,objects,ids)))
    require(digest.hexdigest()==json.loads(receipt.read_text())['uncompressed_sha256'],'source')
    print({k:len(v)for k,v in result.items()},sum(len(c['mappings'])for c in result['contexts']),Counter(b['phase']for b in result['bindings']))
    result.update(schema='foreplay.mounted-input/1',source=digest.hexdigest())
    write(out/'input.json',json.dumps(result,separators=(',',':'),allow_nan=False).encode())


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--key',required=True)
    run(cli.parse_args().key)
