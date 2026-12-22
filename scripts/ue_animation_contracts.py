#!/usr/bin/env python3
"""Measure animation playback, contacts, blend layouts, IK and pose search.

Complements ue_motion_tracks.py. Only anonymous statistics and digests survive.
No per-frame values, skeleton layouts, performers, source filenames, import paths,
authored notifies, individual clip curves or serialized property buffers are saved.
Includes editor-data projects with no cooked compressed stream. The metadata
archive is required for input selection and independent identity verification.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import struct
from typing import NamedTuple

import ue_city_properties as ue
from ue_city_code_index import atomic
from ue_port_archive import require

ROOT = Path(__file__).resolve().parents[1]
CLASSES = {
    'AnimSequence', 'AnimComposite', 'AnimMontage', 'AnimBlueprint', 'BlendSpace',
    'BlendSpace1D', 'AimOffsetBlendSpace', 'AimOffsetBlendSpace1D', 'IKRigDefinition',
    'IKRetargeter', 'PoseSearchDatabase', 'PoseSearchSchema', 'PoseSearchNormalizationSet',
    'ControlRigBlueprint', 'PoseAsset', 'Skeleton', 'AnimBoneCompressionSettings',
    'AnimCurveCompressionSettings', 'AnimStreamable', 'MirrorDataTable', 'CameraRigAsset',
    'MotionTrajectory', 'HyperFPSRigProfile', 'PoseSearchInteractionAsset',
}
AUX = {'AnimationSequencerDataModel', 'AnimDataModel', 'AnimStateNode',
       'AnimStateTransitionNode', 'AnimStateConduitNode', 'AnimStateAliasNode'}
ALLOWED_PREFIXES = ('PoseSearchFeatureChannel_', 'IKRig_', 'AnimGraphNode_')
ANIM_TYPES = {'Vector3f': 3, 'Quat4f': 4}
MAX_KEYS = 2_000_000
SCHEMA = 'foreplay.ue_animation_contracts/1'


class Track(NamedTuple):
    keys: int
    changing: bool
    nonunit: int


def vector_track(c, n, width):
    """Inspect packed keys in place without constructing a Python pose array."""
    ue.require(0 <= n <= MAX_KEYS and width in (3, 4), 'track_size')
    size = n * width * 4
    start = c.take(size)
    view = memoryview(c.data)[start:start+size]
    first, changing, nonunit = None, False, 0
    for v in struct.iter_unpack('<'+str(width)+'f', view):
        ue.require(all(map(math.isfinite, v)), 'nonfinite_key')
        if first is None:
            first = v
        elif v != first:
            changing = True
        if width == 4:
            nonunit += int(abs(sum(x*x for x in v)-1) > .002)
    return Track(n, changing, nonunit)


class MotionDecoder(ue.Decoder):
    # Property names below are only resolved in selected motion exports.
    # Versions before the complete FPropertyTypeName tree have main types
    # but no UScriptStruct name on TMap keys or values.
    def tag(self, c):
        t=super().tag(c)
        if t and t["type"]=="MapProperty" and self.version<1012:
            # UAnimSequence (AnimSequence.h), UAnimGraphNodeBinding_Base
            # (AnimGraphNodeBinding_Base.h), UIKRetargeter (IKRetargeter.h)
            # and UAnimSequencerDataModel (AnimSequencerDataModel.h).
            roles={
                "AttributeCurves": ("AnimationAttributeIdentifier","AttributeCurve"),
                "PropertyBindings": (None,"AnimGraphNodePropertyBinding"),
                "TargetRetargetPoses": (None,"IKRetargetPose"),
                "SourceRetargetPoses": (None,"IKRetargetPose"),
                "CurveIdentifierToMetaData": ("AnimationCurveIdentifier","AnimationCurveMetaData"),
            }.get(t["name"])
            if roles and t.get("params")==[["StructProperty" if s else "NameProperty",[]] for s in roles]:
                t["params"]=[["StructProperty",[[s,[]]]] if s else ["NameProperty",[]] for s in roles]
        return t

    def platform_rate(self,c):
        # TPerPlatformProperty::operator<< (PerPlatformPropertiesImpl.inl).
        def read():
            n,d=c.unpack("ii")
            ue.require(n>=0 and d>0,"frame_rate")
            return n,d
        stripped=c.flag()
        default=read()
        other={}
        for _ in range(0 if stripped else c.count(16)):
            name=self.name(c)
            ue.require(name not in other,"platform_collision")
            other[name]=read()
        return {"default":default,"overrides":other}

    def parameters(self,c,depth):
        # FInstancedPropertyBag::Serialize, FPropertyBagPropertyDesc and
        # FPropertyBagContainerTypes::Serialize (PropertyBag.cpp).
        version=self.versions.get("134A157ED5E249A38D4E843C98FE9E31",-1)
        ue.require(1<=version<=5,"bag_version")
        if not c.flag():return {"declarations":0}
        size=c.count(30)
        declared=set()
        for _ in range(size):
            self.ref(c)
            c.guid()
            field=self.name(c)
            ue.require(field not in declared,"bag_duplicate")
            declared.add(field)
            c.byte()
            n=c.byte() if version>=2 else 1
            ue.require(n<=8,"bag_container_limit")
            c.take(n)
            if c.flag():
                for _ in range(c.count(12)):
                    self.name(c)
                    c.string()
                if version>=3:self.ref(c)
            if version>=4:c.take(8)
            if version>=5:
                c.byte()
                self.ref(c)
        nested=c.sub(c.i())
        data=self.properties(nested,depth)
        ue.require(not nested.remaining() and all(t["name"] in declared for t in data),"bag_fields")
        return {"declarations":size,"properties":data}

    def remap(self,c,depth):
        # FAnimNode_RemapCurvesBase::SerializeNode and FExpressionObject::Load
        # (AnimNode_RemapCurvesBase.cpp and ExpressionEvaluator.cpp).
        # Measure record boundaries, never evaluate or persist a program.
        data=self.properties(c,depth)
        assignments=0
        if c.remaining():
            assignments=c.count(12)
            for _ in range(assignments):
                self.name(c)
                for _ in range(c.count(8)):
                    role=c.i()
                    ue.require(0<=role<=3,"remap_operand")
                    if role==1:self.name(c)
                    elif role==3:c.floats("f")
                    else:c.i()
            if c.flag():c.i()
        return {"properties":data,"assignment_count":assignments}

    def value(self, c, kind, args, depth):
        ue.require(depth<16,"nesting")
        if self.version==1007 and kind in ("SoftObjectProperty","SoftClassProperty"):
            # FSoftObjectPath::SerializePath, after FTopLevelAssetPath and
            # before package-local path tables (SoftObjectPath.cpp).
            return [self.name(c),self.name(c),c.string()]
        if kind=="StructProperty" and args:
            role=args[0][0]
            if role=="PerPlatformFrameRate":return self.platform_rate(c)
            if role=="InstancedPropertyBag":return self.parameters(c,depth)
            if role=="AnimNode_RemapCurves":return self.remap(c,depth)
            # FAnimationAttributeIdentifier::Serialize (AttributeIdentifier.h).
            if role=="AnimationAttributeIdentifier":
                name,bone,index=self.name(c),self.name(c),c.i()
                return {"name":name,"bone":bone,"index":index,
                        "path":self.value(c,"SoftObjectProperty",[],depth+1)}
            # FAttributeCurve::Serialize and FAttributeKey::operator<<
            # (AttributeCurve.cpp, AttributeCurve.h). Check typed keys and
            # retire the values immediately after their containing export.
            if role=="AttributeCurve":
                n=c.count(4)
                ue.require(n<=self.budget,"budget")
                self.budget-=n
                times=c.floats(f"{n}f")
                ue.require(all(x<=y for x,y in zip(times,times[1:])),"attribute_key_order")
                path=self.value(c,"SoftObjectProperty",[],depth+1)
                ue.require(any(path[:2]),"attribute_type")
                for _ in range(n):
                    tags=self.properties(c,depth)
                    ue.require(not any("opaque" in t for t in tags),"attribute_value")
                return {"keys":n,"path":path}
        # FRawAnimSequenceTrack, bulk TRS typed arrays in legacy data models.
        # Re-use the exact property reader for everything else. The per-track
        # bound is in bytes, independent of the tagged-property budget.
        if kind == 'ArrayProperty' and args and args[0][0] == 'StructProperty':
            probe = ue.Reader(c.data, c.pos, c.stop)
            n = probe.i()
            params = args[0][1]
            if self.version < 1012:
                tag = self.tag(probe)
                ue.require(tag and tag['type'] == 'StructProperty', 'struct_array')
                params = tag['params']
            if params and params[0][0] in ANIM_TYPES:
                track = vector_track(probe, n, ANIM_TYPES[params[0][0]])
                c.pos = probe.pos
                return track
        return super().value(c, kind, args, depth)


def fields(obj):
    return {p['name']: p['value'] for p in obj.get('properties', []) if 'value' in p} if isinstance(obj, dict) else {}


def items(obj):
    return obj if isinstance(obj, list) else []


def metric(out, label, n=1):
    if n:
        out[label] += n


def track_stats(out, label, data):
    if not isinstance(data, Track):
        metric(out, 'unavailable_track_members')
        return
    metric(out, label+'_keys', data.keys)
    metric(out, label+'_'+('empty' if not data.keys else 'changing' if data.changing else 'constant'))
    metric(out, 'nonunit_quaternion_keys', data.nonunit)


def read_legacy(c, out):
    # Mirrors FRawAnimSequenceTrack bulk arrays (AnimTypes.h).
    count = c.count(24)
    result = Counter()
    for _ in range(count):
        for name, width in [('translation',3), ('rotation',4), ('scale',3)]:
            ue.require(c.i() == width*4, 'raw_stride')
            track_stats(result, name, vector_track(c, c.i(), width))
    result['raw_bone_tracks'] += count
    out.update(result)


def native_tail(tail, version, out):
    # Mirrors UObject::Serialize followed by UAnimSequence::Serialize
    # (Engine/Private/Animation/AnimSequence.cpp). Only recognized complete
    # layouts are counted. Cooked bytes are classified, never retained.
    c = ue.Reader(tail)
    if c.flag():
        c.guid()
    c.guid()  # UAnimationAsset::Serialize, SkeletonGuid
    strip_global, _strip_class = c.byte(), c.byte()
    if not (strip_global & 1):
        read_legacy(c, out)
        if not version and c.remaining() > 4:
            read_legacy(c, out)
    if c.remaining() == 4:
        if not c.flag():
            metric(out, 'editor_without_compressed_stream')
        else:
            metric(out, 'unexpected_compression_flag')
    else:
        metric(out, 'other_native_layouts')
        metric(out, 'uninterpreted_tail_bytes', c.remaining())


def contact_type(name):
    text = str(name).casefold().replace('_', '')
    if any(s in text for s in ('foot','step','stride','heel','plant')):
        if 'left' in text or text.endswith('l'):
            return 'left'
        if 'right' in text or text.endswith('r'):
            return 'right'
        return 'unsided'
    return None


def events(value, duration, out):
    """Count contact events by normalized phase bin. Never serialize timelines."""
    for row in items(value.get('Notifies')):
        f = fields(row)
        metric(out, 'notify_events')
        metric(out, 'notify_intervals', int(f.get('Duration', 0)>0))
        contact = contact_type(f.get('NotifyName'))
        if contact:
            metric(out, 'contacts_'+contact)
            start = f.get('LinkValue')
            mode = str(f.get('LinkMethod', 'Absolute')).split('::')[-1]
            if duration > 0 and isinstance(start, (int,float)) and mode in ('Absolute','AbsoluteTime'):
                if 0 <= start <= duration:
                    metric(out, f'phase_{contact}_{min(7,int(8*start/duration))}')
                else:
                    metric(out, 'out_of_range_contact_times')
            else:
                metric(out, 'unphased_contacts')
    markers = items(value.get('AuthoredSyncMarkers'))
    metric(out, 'sync_markers', len(markers))
    metric(out, 'contact_markers', sum(contact_type(fields(m).get('MarkerName')) is not None for m in markers))


def actor_stats(out, kind, props, registry):
    v = fields({'properties':props})
    if kind == 'AnimSequence':
        metric(out, 'sequences')
        length = v.get('SequenceLength', float(registry.get('SequenceLength','0') or 0))
        ue.require(math.isfinite(length) and 0 <= length < 1000000, 'duration')
        metric(out, 'duration_us', round(length*1e6))
        metric(out, 'with_duration', int(length > 0))
        metric(out, 'root_motion', int(v.get('bEnableRootMotion',registry.get('bEnableRootMotion')=='True')))
        metric(out, 'root_locked', int(v.get('bForceRootLock',False)))
        metric(out, 'additive', int(registry.get('AdditiveAnimType','AAT_None') != 'AAT_None'))
        metric(out, 'step_interpolation', int('step' in registry.get('Interpolation','').lower()))
        rate = fields(v.get('SamplingFrameRate') or v.get('TargetFrameRate'))
        numerator, denominator = rate.get('Numerator',0),rate.get('Denominator',1)
        if numerator > 0 and denominator > 0:
            metric(out, 'native_rate')
            metric(out, 'native_fractional_rate', int(numerator % denominator != 0))
            fps = numerator/denominator
        else:
            fps = float(registry.get('Source Frame Rate',0) or 0)
            metric(out,'registry_rate',int(fps>0))
        count = v.get('NumberOfKeys') or registry.get('Number of Keys') or v.get('NumFrames')
        if not fps and str(count).isdigit() and int(count)>1 and length>0:
            fps=(int(count)-1)/length
            metric(out,'inferred_rate')
        ue.require(math.isfinite(fps),'framerate')
        rate_label = next((str(n) for n in [15,24,25,30,48,50,60,90,120] if abs(n-fps)<0.001),
                          'other' if fps > 0 else 'unknown')
        metric(out,'hz_'+rate_label)
        if count is not None and str(count).isdigit():
            metric(out,'sampled_key_count',int(count))
            metric(out,'with_sample_count')
            if fps > 0 and length > 0:
                metric(out,'rate_duration_consistent' if abs(length*fps+1-int(count)) < 0.51
                       else 'rate_duration_differs')
        metric(out,'retarget_bind_entries',len(items(v.get('RetargetSourceAssetReferencePose'))))
        events(v, length, out)
    elif kind == 'AnimDataModel':
        for b in items(v.get('BoneAnimationTracks')):
            vals = fields(fields(b).get('InternalTrackData'))
            metric(out,'model_bone_tracks')
            for k, component in [('translation','PosKeys'),('rotation','RotKeys'),('scale','ScaleKeys')]:
                track_stats(out,k,vals.get(component))
    elif kind in ('AnimMontage','AnimComposite'):
        metric(out, 'composite_sections',len(items(v.get('CompositeSections'))))
        for slot in items(v.get('SlotAnimTracks')):
            track = fields(fields(slot).get('AnimTrack'))
            metric(out,'montage_slots')
            for segment in items(track.get('AnimSegments')):
                f = fields(segment)
                metric(out,'segments')
                metric(out,'loop_segments',int(f.get('LoopingCount',1)>1))
                metric(out,'reverse_segments',int(f.get('AnimPlayRate',1)<0))
        metric(out, 'custom_play_rates',int(v.get('RateScale',1)!=1))
        events(v,v.get('SequenceLength',0),out)
    elif 'BlendSpace' in kind:
        axes = [fields(t.get('value')) for t in props if t['name']=='BlendParameters']
        metric(out,'blend_axes',len(axes))
        metric(out,'wrapping_axes',sum(bool(a.get('bWrapInput')) for a in axes))
        samples = items(v.get('SampleData'))
        metric(out,'blend_samples',len(samples))
        metric(out,'mirrored_samples',sum(bool(fields(s).get('bMirror')) for s in samples))
        metric(out,'single_frame_samples',sum(bool(fields(s).get('bUseSingleFrameForBlending')) for s in samples))
    elif kind == 'Skeleton':
        metric(out,'reference_bones',len(items(v.get('BoneTree'))))
        metric(out,'virtual_bones',len(items(v.get('VirtualBones'))))
        metric(out,'socket_links',len(items(v.get('Sockets'))))
        metric(out,'blend_profiles',len(items(v.get('BlendProfiles'))))
        metric(out,'slot_groups',len(items(v.get('SlotGroups'))))
        for b in items(v.get('BoneTree')):
            mode = str(fields(b).get('TranslationRetargetingMode', 'Default')).split('::')[-1]
            if mode not in ('Animation','Skeleton','AnimationScaled','AnimationRelative',
                            'OrientAndScale','Default'):
                mode = 'Other'
            metric(out,'translation_mode_'+mode)
    elif kind == 'IKRetargeter':
        metric(out,'retarget_operations',len(items(v.get('RetargetOps'))))
        metric(out,'retarget_pose_count',len(items(v.get('TargetRetargetPoses'))))
        metric(out,'retarget_source_rig',int(bool(v.get('SourceIKRigAsset'))))
        metric(out,'retarget_target_rig',int(bool(v.get('TargetIKRigAsset'))))
    elif kind == 'IKRigDefinition':
        rig=fields(v.get('Skeleton'))
        metric(out,'ik_bones',len(items(rig.get('BoneNames'))))
        metric(out,'ik_goals',len(items(v.get('Goals'))))
        metric(out,'ik_solvers',len(items(v.get('SolverStack'))))
        metric(out,'ik_retarget_chains',len(items(fields(v.get('RetargetDefinition')).get('BoneChains'))))
    elif kind == 'PoseSearchSchema':
        metric(out,'pose_schema_channels',len(items(v.get('Channels'))))
    elif kind == 'PoseSearchDatabase':
        metric(out,'pose_sources',sum(len(items(v.get(name))) for name in ('DatabaseAnimationAssets','AnimationAssets','Sequences','BlendSpaces')))
        for source in items(v.get('DatabaseAnimationAssets')):
            config=fields(source)
            for k in ('bUseSingleSample','bUseGridForSampling','bDisableReselection','bEnabled','bBranchIn'):
                if k in config:
                    metric(out, 'pose_'+k[1:]+'_'+str(bool(config[k])).lower())
    elif kind.startswith('PoseSearchFeatureChannel_'):
        metric(out,'feature_'+kind.removeprefix('PoseSearchFeatureChannel_'))
    elif kind.startswith('AnimGraphNode_'):
        metric(out,'graph_'+kind.removeprefix('AnimGraphNode_'))


def motion_package(path, expected):
    status, pkg = ue.read_package(path, expected)
    ue.require(pkg and status=='tables_verified','missing_tables')
    summary = pkg['summary']
    dec = MotionDecoder(pkg)
    version = dec.version
    counts, skipped = Counter(), Counter()
    with path.open('rb') as f:
        header = f.read(summary['header_bytes'])
        dec.header(header)
        try:
            assets = ue.registry(header, summary['name_offset'], version, pkg['ue4'])
        except ue.Unsupported:
            assets = []
            skipped['registry'] += 1
        for j,(cls,_,_,name) in enumerate(pkg['exports']):
            kind = ue.object_class(pkg,cls)
            if kind not in CLASSES|AUX and not kind.startswith(ALLOWED_PREFIXES):
                continue
            counts['selected_exports'] += 1
            stride = ue.export_stride(version)
            p = summary['export_offset']+j*stride
            try:
                name=dec.name(ue.Reader(header,p+16,p+24))
                size, start = struct.unpack_from('<qq',header,p+28)
                ue.require(0<=size<=128<<20 and len(header)<=start<=expected-size,'range')
                begin,end = struct.unpack_from('<qq',header,p+96) if version>=1010 else (0,size)
                ue.require(0<=begin<=end<=size,'offset')
                f.seek(start+begin)
                body=f.read(size-begin if kind=='AnimSequence' else end-begin)
                c=ue.Reader(body,0,end-begin)
                dec.budget=ue.CAP*(32 if kind=='PoseAsset' else 8)
                if version>=1011 and c.remaining():
                    flags=c.byte()
                    ue.require(flags in (0,2),'class_extensions')
                    if flags:
                        c.byte()
                props=dec.properties(c) if c.remaining() else []
                ue.require(version<1010 or not c.remaining(),'property_tail')
                counts['property_fields']+=len(props)
                for attr in props:
                    if attr['name']=='AttributeCurves' and 'value' in attr:
                        entries=attr['value']
                        ue.require(all(isinstance(k,dict) and 'path' in k and k['path']==v.get('path') for k,v in entries),'attribute_curve_pair')
                        metric(counts,'attribute_curves',len(entries))
                        metric(counts,'attribute_keys',sum(v['keys'] for _,v in entries))
                    if attr['name']=='PlatformTargetFrameRate' and 'value' in attr:
                        metric(counts,'platform_rates')
                        metric(counts,'platform_rate_overrides',len(attr['value']['overrides']))
                    if 'opaque' in attr:
                        skipped['field_'+str(attr['opaque'])]+=1
                        param=attr.get('params') or []
                        detail=param[0][0] if param else attr['type']
                        if re.fullmatch(r'[A-Za-z0-9_]{1,70}', detail):
                            counts['opaque_type_'+detail]+=1
                matches=[a for a in assets if a['object'].split('.')[-1]==name]
                if not matches and len(assets)==1 and assets[0]['class'].split('.')[-1]==kind:
                    matches=assets
                registry=dict(matches[0]['tags']) if len(matches)==1 else {}
                actor_stats(counts,kind,props,registry)
                counts['tagged_exports']+=1
                if kind=='AnimSequence':
                    counts['registry_matches']+=bool(registry)
                    try:
                        native_tail(body[c.pos:],version,counts)
                    except ue.Unsupported as exc:
                        skipped['native_'+str(exc)]+=1
            except ue.Unsupported as exc:
                skipped['export_'+str(exc)]+=1
    return dict(version=version,counts=dict(counts),skipped=dict(skipped))


def catalog(db_path,meta):
    with db_path.open('rb') as f:
        require(hashlib.file_digest(f,'sha256').hexdigest()==meta['database']['sha256'],
                'Reference SQLite checksum mismatch')
    db=sqlite3.connect(db_path.as_uri()+'?mode=ro&immutable=1',uri=True)
    try:
        return {str(i):(path,kind,size,sha.hex()) for i,path,kind,size,sha in db.execute(
            'SELECT id,path,class,size,sha256 FROM files WHERE class IS NOT NULL ORDER BY id')
            if kind in CLASSES}
    finally:
        db.close()


def scan(root, files):
    root=root.resolve(strict=True)
    data={}
    for index,(key,(path,kind,size,sha)) in enumerate(files.items(),1):
        file=(root/path).resolve(strict=True)
        require(file.is_relative_to(root) and file.stat().st_size==size,'Package location mismatch')
        with file.open('rb') as f:
            require(hashlib.file_digest(f,'sha256').hexdigest()==sha,'Package digest mismatch')
        try:
            data[key]=dict(sha256=sha,**motion_package(file,size))
        except Exception as exc:
            raise ValueError(f'Package {key} ({kind}) could not be measured') from exc
        if index%1000==0:
            print(f'Animation packages {index}/{len(files)}',flush=True)
    return data


def summary(records,files,tree):
    require(records.keys()==files.keys(),'Selection mismatch')
    classes,versions,totals,skipped=Counter(),Counter(),Counter(),Counter()
    for k,record in records.items():
        _,kind,_,digest=files[k]
        require(record['sha256']==digest,'Package has changed')
        classes[kind]+=1
        versions[str(record['version'])]+=1
        for key,counter in [('counts',totals),('skipped',skipped)]:
            require(all(isinstance(n,int) and n>=0 for n in record[key].values()),'Invalid counter')
            counter.update(record[key])
    require(totals['selected_exports']==totals['tagged_exports']+
            sum(n for k,n in skipped.items() if k.startswith('export_')), 'Missing exports')
    require(totals['sequences'] >= classes['AnimSequence'] and totals['sequences'] <= totals['tagged_exports'],
            'Missing primary sequences')
    require(totals['with_duration'] <= totals['sequences'], 'Inconsistent duration count')
    return dict(schema=SCHEMA,tree_sha256=tree,classes=dict(classes),packages=len(files),
                versions=dict(versions),counts=dict(totals),skipped=dict(skipped),
                scope='Primary playback, graph, IK, skeleton and pose packages. Curve channels are measured separately. Counts describe stored fields and omit missing defaults. No performance timelines retained.')


def locations(key):
    require(re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*',key),'Bad key')
    archive='city-sample-5.9' if key=='city-sample' else key
    folder=ROOT/'port_mounts/port-archives'/archive
    docs=ROOT/'docs/ports'/key
    meta=docs/'port-archive.json'
    report=docs/'animation-contracts.json'
    if not meta.exists():
        docs=ROOT/'docs/ports/rewrite-source-audit'
        meta=docs/'indices'/(key+'.json')
        report=docs/(key+'-animation.json')
    return folder,json.loads(meta.read_text()),report


def run(key,root,write=False):
    vault,meta,report=locations(key)
    files=catalog(vault/'reference/index.sqlite',meta)
    private=vault/'animation-contracts.json.gz'
    if root is not None:
        entries=scan(root,files)
        blob=gzip.compress(json.dumps(entries,sort_keys=True,separators=(',',':')).encode(),mtime=0)
    else:
        blob=private.read_bytes()
        require(private.stat().st_mode & 0o077==0,'Private file permissions required')
        require(hashlib.sha256(blob).hexdigest()==json.loads(report.read_text())['sha256'],
                'Animation statistics checksum mismatch')
    info=summary(json.loads(gzip.decompress(blob)),files,meta['tree']['sha256'])
    info['sha256']=hashlib.sha256(blob).hexdigest()
    if write:
        require(not report.exists() and not private.exists(),'Existing report, use --verify')
        atomic(private,blob,0o600)
        atomic(report,(json.dumps(info,indent=2,sort_keys=True)+'\n').encode(),0o644)
    if root is None or write:
        require(info==json.loads(report.read_text()),'Aggregate mismatch')
    return info


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--key',required=True)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--root',type=Path)
    group.add_argument('--verify',action='store_true')
    ap.add_argument('--write',action='store_true')
    args=ap.parse_args()
    require(not args.write or args.root,'--write needs --root')
    print(json.dumps(run(args.key,args.root,args.write),sort_keys=True))
