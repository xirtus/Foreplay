#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Local Hyper menu, interaction and movement audio. Only the aggregate receipt is public."""
from contextlib import closing
from collections import Counter
import argparse
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import struct
import sys
import wave

from ue_surface_mesh import Bundle,PROJECT,locations,payload,publish,require,values

# Reference-index IDs in the mounted GDS-C project. Wave bindings come from
# SoundCue imports. Walk/jump/land select consecutive concrete variants.
CUES={"music":(5793,5792),"hover":(7933,7938),"click":(7936,7942),
      "pickup":(7937,7943),"grab":(7932,7931),"chest":(0,5857)}
for kind,start,count in (("step",3195,6),("land",3018,3),("jump",3001,3)):
    CUES.update({kind+str(i):(0,start+i) for i in range(count)})


def unshuffle(raw,channels):
    # USoundWave::FEditorAudioBulkData::GetPayload (SoundWave.cpp), editor
    # format 0xffff. Rejoin the split byte planes and recover each channel's
    # PCM sequence with modular prefix sums. The first frame is absolute.
    require(channels in (1,2) and len(raw)>=channels*2 and len(raw)%(channels*2)==0,"pcm_alignment")
    n=len(raw)//2
    result=bytearray(len(raw))
    result[::2]=raw[:n]
    result[1::2]=raw[n:]
    samples=memoryview(result).cast('H')
    for ch in range(channels):
        accum=samples[ch]
        for i in range(ch+channels,n,channels):
            accum=(accum+samples[i]-128)&65535
            samples[i]=accum
    return result


def pcm(raw):
    require(len(raw)>=44 and raw[:4]==b"RIFF" and raw[8:12]==b"WAVE","riff")
    require(struct.unpack_from("<I",raw,4)[0]+8==len(raw),"riff_length")
    sections={}
    offset=12
    while offset<len(raw):
        require(offset+8<=len(raw),"short_chunk")
        kind,length=struct.unpack_from("<4sI",raw,offset)
        offset+=8
        require(offset+length<=len(raw),"chunk_boundary")
        if kind in (b'fmt ',b'data'):
            require(kind not in sections,"duplicate_chunk")
            sections[kind]=raw[offset:offset+length]
        offset+=length+(length&1)
    require(offset==len(raw) and len(sections.get(b'fmt ',b''))>=16 and sections.get(b'data'),"missing_chunk")
    tag,ch,rate,bandwidth,block,bits=struct.unpack_from("<HHIIHH",sections[b'fmt '])
    require(tag in (1,65535) and bits==16 and ch in (1,2) and 8000<=rate<=96000
            and block==2*ch and rate*block==bandwidth,"audio_format")
    samples=sections[b'data']
    require(len(samples)%block==0 and len(samples)<=rate*block*180,"audio_extent")
    if tag==65535:samples=unshuffle(samples,ch)
    return tag,rate,ch,samples


def rip(bundle,folder):
    index={}
    for key,(cue,i) in CUES.items():
        require(i in bundle.by_id and bundle.by_id[i][3]=="SoundWave","wave_source")
        if cue:
            require(bundle.db.execute("select 1 from edges where src=? and dst=? and kind='import'",(cue,i)).fetchone(),"cue_binding")
        data,d,h,tags,tail=bundle.package(i)
        source=values({"properties":tags})
        raw=bundle.unpack(payload(data,tail))
        tag,rate,ch,samples=pcm(raw)
        require(rate==source["SampleRate"] and ch==source["NumChannels"] and
                abs(len(samples)/(2*ch)-rate*source["Duration"])<=1,"declared_audio_length")
        out=io.BytesIO()
        with wave.open(out,'wb') as file:
            file.setparams((ch,2,rate,0,'NONE',''))
            file.writeframes(samples)
        publish(folder/(key+".wav"),out.getvalue())
        index[key]=dict(source=bundle.by_id[i][2].hex(),sha256=hashlib.sha256(out.getvalue()).hexdigest(),
                        rate=rate,channels=ch,frames=len(samples)//(ch*2),tag=tag,cue=cue,id=i)
    publish(folder/"index.json",json.dumps(index,sort_keys=True).encode())


def verify(folder):
    raw=(folder/"index.json").read_bytes()
    index=json.loads(raw)
    require(set(index)==set(CUES),"audio_coverage")
    stats=Counter()
    for key,item in index.items():
        data=(folder/(key+".wav")).read_bytes()
        require(hashlib.sha256(data).hexdigest()==item["sha256"],"audio_digest")
        tag,rate,ch,samples=pcm(data)
        require(tag==1 and rate==item["rate"] and ch==item["channels"] and
                len(samples)==item["frames"]*ch*2 and CUES[key]==(item["cue"],item["id"]),"audio_header")
        signed=memoryview(samples).cast("h")
        require(max(signed)>128 and min(signed)<-128,"silent_wave")
        stats.update(clips=1,frames=item["frames"],bytes=len(data),stereo=int(ch==2),
                     transformed=int(item["tag"]==65535),cue_links=int(item["cue"]!=0))
    return {"schema":"foreplay.hyper_audio/1","private_sha256":hashlib.sha256(raw).hexdigest(),"counts":dict(stats)}


def main():
    require(sys.byteorder=="little","host_order")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path)
    parser.add_argument("--codec",type=Path)
    args=parser.parse_args()
    private,_,archive,*_=locations(PROJECT)
    folder=private.parent/"scene"/"audio"
    receipt=archive.with_name("surface-audio.json")
    require(folder.resolve().is_relative_to(private.parent.resolve()) and not folder.is_symlink(),"mount_escape")
    if args.root:
        folder.mkdir(parents=True,mode=0o700,exist_ok=True)
        db_path=private.parent/"reference/index.sqlite"
        with db_path.open("rb") as file:
            require(hashlib.file_digest(file,"sha256").hexdigest()==json.loads(archive.read_bytes())["database"]["sha256"],"index_digest")
        with closing(sqlite3.connect(db_path.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
            rip(Bundle(PROJECT,args.root,args.codec,db),folder)
        receipt.write_text(json.dumps(verify(folder),sort_keys=True,indent=2)+"\n")
    data=verify(folder)
    require(data==json.loads(receipt.read_bytes()),"audio_receipt")
    print(data["counts"])


if __name__=="__main__":
    main()
