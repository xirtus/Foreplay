#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Mount editor animation curves in place. No bulk keys or asset files are copied.

Mirrors FReferenceSkeleton::Serialize (ReferenceSkeleton.cpp), FMeshBoneInfo
(SkeletalMeshTypes.h), FTransformParameterNameAndCurves (MovieSceneParameterSection.h).
Only for locally licensed editor packages. Outputs belong in the ignored vault.
"""
import argparse
from fractions import Fraction
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import struct
import tempfile
import zlib
from collections import Counter

from ue_city_properties import (Reader, Decoder, Unsupported, decode, destinations, export_stride,
                                guard_outputs, object_class, properties, read_package, require)
from ue_motion_conditions import transitions
from ue_motion_tracks import AXES, MODEL, RIG, describe


def write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as fp:
        fp.write(data)
    os.replace(fp.name, path)


def checked(root, path, digest):
    file = (root / path).resolve()
    require(file.is_relative_to(root), "outside")
    data = file.read_bytes()
    require(hashlib.sha256(data).digest() == digest, "source_changed")
    return file, data


def skeleton(path, data):
    pkg = read_package(path, len(data))[1]
    require(pkg and pkg['ue5'] >= 1000, 'skeleton_version')
    d = Decoder(pkg)
    d.header(data[:pkg['total_header_size']])
    indices = [j for j, item in enumerate(pkg['exports']) if object_class(pkg, item[0]) == 'Skeleton']
    require(len(indices) == 1, 'skeleton_export')
    pos = pkg['summary']['export_offset'] + indices[0] * export_stride(d.version)
    size, start = struct.unpack_from('<qq', data, pos+28)
    if d.version >= 1010:
        tail = struct.unpack_from('<q', data, pos+104)[0]
    else:
        fields_reader = Reader(data, start, start+size)
        properties(d, fields_reader)
        tail = fields_reader.pos-start
    require(0 < tail < size and start >= pkg['total_header_size'] and start+size <= len(data), 'skeleton_size')
    c = Reader(data, start+tail, start+size)
    if c.flag():
        c.take(16)  # object GUID
    n = c.i()
    require(0 < n <= 4096, 'bone_count')
    bones = {}
    for j in range(n):
        name, parent = d.name(c), c.i()
        c.string()  # editor import name
        require(name.lower() not in bones and (-1 if not j else 0) <= parent < j, 'bone_parent')
        bones[name.lower()] = (name, parent, j)
    require(c.i() == n, 'rest_count')
    result = []
    for name, parent, j in bones.values():
        transform = c.unpack('10d' if d.version >= 1004 else '10f')
        require(all(map(math.isfinite, transform)) and
                abs(sum(x*x for x in transform[:4])-1) < .001, 'bind')
        result.append((name, parent, transform))
    return result


def fields(o):
    return {p['name']: p.get('value') for p in o.get('properties', [])}


class RawIndex(Decoder):
    """Index raw tracks by offset only, independent of curve length."""
    def tag(self, c):
        tag = super().tag(c)
        if tag and tag["type"]=="ArrayProperty" and tag["name"] in ("PosKeys","RotKeys","ScaleKeys"):
            tag["type"] = "Raw"+tag["name"]
        return tag

    def value(self, c, kind, args, depth):
        if kind in ("RawPosKeys","RawRotKeys","RawScaleKeys"):
            n = c.i()
            if self.version < 1012:
                inner = self.tag(c)
                require(inner and inner['type']=='StructProperty', 'raw_inner')
                name = inner['params'][0][0]
            else:
                name = args[0][1][0][0]
            require(name==("Quat4f" if kind=="RawRotKeys" else "Vector3f"),'raw_type')
            require(n>=0 and c.remaining()==n*(16 if kind=="RawRotKeys" else 12),'raw_size')
            c.take(c.remaining())
            return n
        return super().value(c,kind,args,depth)


def refresh_legacy(file, data, export):
    pkg = read_package(file, len(data))[1]
    d = RawIndex(pkg)
    d.header(data[:pkg['total_header_size']])
    pos = pkg['summary']['export_offset'] + (export['id']-1)*export_stride(d.version)
    size, start = struct.unpack_from('<qq', data, pos+28)
    require(0<size<=len(data)-start and start>=pkg['total_header_size'], 'raw_extent')
    if d.version>=1010:
        begin,end = struct.unpack_from('<qq',data,pos+96)
        require(0<=begin<end<=size,'raw_body')
        size,start = end-begin,start+begin
    c = Reader(data,start,start+size)
    return dict(properties=properties(d,c,point_data=True),property_offset=0)


def bulk_keys(c, num, den):
    offsets=[]
    for width in (12,16,12):
        stride,n=c.unpack('ii')
        require(stride==width and 0<=n<=1000000,'raw_bulk')
        offsets.extend((c.take(stride*n), n))
    return offsets+[num,den,0]


def legacy4(file, data, row):
    # Mirrors UAnimSequence::Serialize (AnimSequence.cpp), raw editor data
    # following the object and asset GUIDs, with strip flags checked first.
    pkg=read_package(file,len(data))[1]
    d=Decoder(pkg)
    d.header(data[:pkg['total_header_size']])
    export=next(o for o in row['objects'] if o['class']=='AnimSequence')
    pos=pkg['summary']['export_offset']+(export['id']-1)*export_stride(d.version)
    size,start=struct.unpack_from('<qq',data,pos+28)
    require(0<size<=len(data)-start and start>=pkg['total_header_size'],'raw_extent')
    c=Reader(data,start,start+size)
    cfg=fields(dict(properties=properties(d,c)))
    if c.flag():
        c.take(16)
    c.take(16)
    require(c.unpack('H')[0]==0,'stripped')
    names=cfg['AnimationTrackNames']
    require(c.i()==len(names)>0,'legacy_names')
    duration=cfg['SequenceLength']
    frames=cfg['NumFrames']
    require(0<duration<=36000 and 0<frames<=1000000,'legacy_duration')
    rate=Fraction((frames-1)/duration if frames>1 else 1).limit_denominator(10000)
    result={}
    for name in names:
        require(name.lower() not in result,'duplicate_raw_track')
        keys=bulk_keys(c,rate.numerator,rate.denominator)
        require(all(k in (0,1,frames) for k in keys[1:6:2]),'legacy_count')
        result[name.lower()]=keys
    return duration,result


def legacy_tracks(model, data, tags):
    # FRawAnimSequenceTrack (AnimTypes.h), native UE5.0 editor vector arrays.
    meta = fields(model)
    num, den = (fields(meta['FrameRate']).get(x, 1) for x in ('Numerator','Denominator'))
    require(0 < num and 0 < den and tags.get('Interpolation') == 'Linear', 'raw_rate')
    result = {}
    for track in meta['BoneAnimationTracks']:
        entry = fields(track)
        name = entry['Name'].lower()
        require(name not in result, 'duplicate_raw_track')
        if not entry.get('InternalTrackData'):
            p = next(p for p in track['properties'] if p['name']=='InternalTrackData')
            c = Reader(data,p['offset'],p['offset']+p['size'])
            result[name]=bulk_keys(c,num,den)
            require(not c.remaining(),'bulk_tail')
            continue
        channels = {p['name']:p for p in entry['InternalTrackData']['properties']}
        fields_out = []
        for key, width in (('PosKeys',12),('RotKeys',16),('ScaleKeys',12)):
            if key not in channels:
                fields_out.extend((0,0))
                continue
            p = channels[key]
            off = model['property_offset']+p['offset']
            count = struct.unpack_from('<i', data, off)[0]
            require(0 <= count <= 1000000 and p['size']-width*count in (4,53), 'raw_width')
            require(p.get('value') == count, p.get('opaque','raw_opaque'))
            fields_out.extend((off+p['size']-width*count,count))
        result[name] = fields_out + [num,den,0]
    require(result,'empty_raw')
    return result


def scalar_index(file, data, row):
    # FMovieSceneFloatChannel or FRichCurveKey. Only record source offsets.
    records=[]
    for o in row['objects']:
        if o['class'] in (RIG,MODEL) and not o.get('properties'):
            o.update(refresh_legacy(file,data,o))
        if o['class']==RIG:
            for item in fields(o).get('ScalarParameterNamesAndCurves',[]) or []:
                name=fields(item)['ParameterName']
                p=next(p for p in item['properties'] if p['name']=='ParameterCurve')
                a=o['property_offset']+p['offset']
                n=struct.unpack_from('<i',data,a+6)[0]
                if n>0 and p['size']==38+32*n and describe(p)=='MovieSceneFloatChannel':
                    records.append((name,a,n,0))
        if o['class']=='AnimDataModel' and not fields(o).get('BoneAnimationTracks'):
            model=refresh_legacy(file,data,o)
            curves=fields(fields(model).get('CurveData',{})).get('FloatCurves',[])
            if not curves:
                continue
            d=Decoder(read_package(file,len(data))[1])
            for item in curves:
                prop=next(p for p in item['properties'] if p['name']=='Name')
                name=d.name(Reader(data, prop['offset'],prop['offset']+prop['size']))
                track=fields(item)['FloatCurve']
                for p in track['properties']:
                    if p['name']=='Keys':
                        n=struct.unpack_from('<i',data,p['offset'])[0]
                        if n>0 and p['size']==53+27*n:
                            records.append((name,p['offset']+53,n,1))
    if not records:
        return None
    buf=bytearray(struct.pack('<8sIII',b'FPCURVE1',len(data),zlib.crc32(data),len(records)))
    for name,offset,count,kind in records:
        label=name.encode()
        buf.extend(struct.pack('<IIBH',offset,count,kind,len(label)))
        buf.extend(label)
    return buf,len(records)


def extract(row, bones, data, file):
    legacy = [o for o in row['objects'] if o['class']=='AnimDataModel']
    tags = dict(row['assets'][0]['tags'])
    if row['version']==0:
        duration,matches=legacy4(file,data,row)
        magic=b'FPMOUNT2'
    elif len(legacy)==1:
        legacy[0] = refresh_legacy(file,data,legacy[0])
        duration = float(fields(legacy[0])['PlayLength'])
        matches = legacy_tracks(legacy[0], data, tags)
        magic = b'FPMOUNT2'
    else:
        duration = float(tags['SequenceLength'])
        matches = movie_tracks(row, data)
        magic = b'FPMOUNT1'
    require(0 < duration <= 36000, "length")
    return encode(bones, data, tags, matches, duration, magic)


def movie_tracks(row, data):
    models = [o for o in row['objects'] if o['class'] == MODEL]
    rigs = [o for o in row['objects'] if o['class'] == RIG]
    require(len(models) == len(rigs) == 1, 'model')
    rig = rigs[0]
    objects = {o["id"]: o for o in row['objects']}
    require(objects[rig['outer']]['outer'] == fields(models[0])['MovieScene'], 'rig_source')
    matches = {}
    for item in fields(rig)['TransformParameterNamesAndCurves']:
        name = fields(item)['ParameterName'].lower().removesuffix('_control')
        require(name not in matches, 'duplicate_track')
        offsets = [0]*9
        for p in item['properties']:
            if p['name'] not in AXES:
                continue
            index = p.get('index', 0)
            require(0 <= index < 3 and describe(p) == 'MovieSceneFloatChannel', 'channel')
            i = AXES.index(p['name'])*3 + index
            a, b = rig['property_offset'] + p['offset'], p['size']
            require(0 < a <= len(data)-b and offsets[i] == 0 and b >= 38, 'range')
            n = struct.unpack_from('<i', data, a+6)[0]
            require(n >= 0 and b == 38+32*n, 'layout')
            require(n or struct.unpack_from('<i',data,a+22)[0]==1, 'no_transform_data')
            offsets[i] = a
        require(all(offsets), 'missing_axis')
        matches[name] = offsets
    return matches


def encode(bones, data, tags, matches, duration, magic):
    buf = bytearray(struct.pack('<8sIIId', magic, len(data), zlib.crc32(data), len(bones), duration))
    for name, parent, trs in bones:
        encoded = name.encode('utf8')
        offsets = matches.pop(name.lower(), [0]*9)
        buf.extend(struct.pack('<i10f9IH', parent, *trs, *offsets, len(encoded)))
        buf.extend(encoded)
    require(all(name.startswith('vb ') for name in matches), 'unmatched_control')
    return bytes(buf), dict(duration=duration, joints=len(bones), layout=magic.decode(), virtual_omitted=len(matches), root_motion=tags.get('bEnableRootMotion')=='True',
                            additive=tags['AdditiveAnimType'])


def run(root, key, aliases=None):
    root = root.resolve()
    vault, receipt = destinations(key)
    out = vault.parent / 'motion'
    guard_outputs(root, out, receipt)
    out.mkdir(mode=0o700, exist_ok=True)
    db = sqlite3.connect((vault.parent/'reference/index.sqlite').as_uri()+'?mode=ro&immutable=1', uri=True)
    sources = {path: (i, sha) for path, i, sha in db.execute("SELECT path,id,sha256 FROM files")}
    db.close()
    digest = hashlib.sha256()
    cache, clips, errors, rules, curves = {}, [], [], [], []
    with gzip.open(vault/'properties.jsonl.gz') as stream:
        for line in stream:
            digest.update(line)
            if b'"primary":"AnimBlueprint"' in line:
                row = json.loads(line)
                if any(o['class']=='AnimStateTransitionNode' and 'pins' not in o
                       for o in row.get('objects',[])):
                    file, _ = checked(root,row['path'],sources[row['path']][1])
                    row = decode(file, Path(row['path']))
                rules.extend(transitions(row, sources[row['path']][0]))
                continue
            if b'"primary":"AnimSequence"' not in line:
                continue
            row = json.loads(line)
            src = row['path']
            i, sha = sources[src]
            try:
                target = dict(row['assets'][0]['tags'])['Skeleton'].split("'")[1].split('.')[0]
                alias = (aliases or {}).get(target)
                if alias:
                    require(Path(alias).name == Path(target).name, 'alias_basename')
                    target = alias
                require(target.startswith('/Game/'), 'mount')
                sk = 'Content/'+target[6:]+'.uasset'
                require(sk in sources, 'skeleton')
                if sk not in cache:
                    cache[sk] = skeleton(*checked(root, sk, sources[sk][1]))
                file, data = checked(root, src, sha)
                scalar = scalar_index(file,data,row)
                if scalar:
                    packed,channels = scalar
                    index=str(i)+'.fpcurves'
                    write(out/index,packed)
                    curves.append(dict(path=src,file_id=i,index=index,channels=channels))
                packed, info = extract(row, cache[sk], data, file)
                if alias:
                    info['skeleton_alias'] = True
                index = str(i)+'.fpclip'
                write(out/index, packed)
                clips.append(dict(path=src, file_id=i, index=index, skeleton_id=sources[sk][0], **info))
            except (Unsupported, KeyError, IndexError, struct.error) as exc:
                errors.append(dict(file_id=i, reason=str(exc)))
    require(digest.hexdigest() == json.loads(receipt.read_text())['uncompressed_sha256'], 'properties')
    result = dict(schema='foreplay.motion-mount/1', clips=clips, errors=errors,curves=curves)
    print(len(curves),'scalar banks',sum(c['channels'] for c in curves),'curves')
    write(out/'transitions.json', json.dumps(rules, separators=(',', ':')).encode())
    print(sum(rule['condition'] is not None for rule in rules), 'compiled transitions of', len(rules))
    write(out/'catalog.json', json.dumps(result, separators=(',', ':')).encode())
    print(len(clips), 'clips', len(cache), 'skeletons', Counter(x['reason'] for x in errors))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--key', required=True)
    cli.add_argument('--skeleton-alias', nargs=2, action='append', default=[],
                     metavar=('ORIGINAL','LOCAL'), help='Explicitly substitute a project skeleton for an unavailable plug-in path')
    args = cli.parse_args()
    run(args.root, args.key, dict(args.skeleton_alias))
