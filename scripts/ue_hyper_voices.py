#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Bind local captions to their supplied takes and selected environmental sounds.

Mirrors DT_Dialogues (sentences), PDA_Predefined_Sentences (WorldSentences)
and USoundNodeWavePlayer, USoundNodeRandom, USoundNodeModulator (SoundNode*.cpp).
Follow the active child links. An arbitrary wave import is not a cue.
No text, model, waveform or source filename enters the aggregate receipt.
"""
import argparse
from collections import Counter,defaultdict
from contextlib import closing
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import sys
import wave
import ue_hyper_narrative as story
from ue_surface_audio import pcm
from ue_surface_mesh import Bundle,PROJECT,payload,publish,require,values

FOLDER=story.STORE/"scene/audio/voices"
RECEIPT=story.DOC/"voices.json"
SCHEMA="foreplay.hyper_voices/1"
# Content keys, not a new sector of the audio bank. Keep the underwater
# loop separate from the one-shot splash and seven stroke variations.
AMBIENT={"underwater":7815,"birds":7843,"splash":7908,"thunder":7955,
         **{f"stroke{i}":7922+i for i in range(7)}}

def read_row(bundle,i):
    path,size,sha,_=bundle.by_id[i]
    src=(bundle.root/path).resolve()
    require(src.is_relative_to(bundle.root) and src.is_file() and src.stat().st_size==size<=32<<20,"voice_size")
    require(hashlib.sha256(src.read_bytes()).digest()==sha,"voice_identity")
    return src,Path(path)

def package(b,i):
    return story.ue.decode(*read_row(b,i))

def resolve(b,ref):
    if not ref or not ref[0]:return None
    return b.by_name.get(ref[0].lower())

def cue(b,i):
    if b.by_id[i][3]=="SoundWave":
        return {"waves":[i],"modulate":False}
    require(b.by_id[i][3]=="SoundCue","unexpected_sentence_audio")
    nodes={o["id"]:o for o in package(b,i)["objects"]}
    roots=[story.data(o)["FirstNode"] for o in nodes.values() if o["class"]=="SoundCue"]
    require(len(roots)==1,"voice_cue_root")
    visited=set()
    def visit(node,depth=0):
        require(node in nodes and node not in visited and depth<=2,"bad_cue_tree")
        visited.add(node)
        o=nodes[node]
        kind=o["class"]
        v=story.data(o)
        children=v.get("ChildNodes",[])
        if kind=="SoundNodeWavePlayer":
            wave_id=resolve(b,v["SoundWaveAssetPtr"])
            require(not children and wave_id in b.by_id and b.by_id[wave_id][3]=="SoundWave","invalid_wave_player")
            return [wave_id]
        if kind=="SoundNodeRandom":
            require(0<len(children)<=16 and v.get("Weights")==[1.]*len(children),"unsupported_cue_weights")
        elif kind=="SoundNodeModulator":
            require(not depth and len(children)==1 and not set(v)-{"ChildNodes","GraphNode"},"unsupported_voice_pitch")
        else:
            raise ValueError("unsupported_cue_shape")
        return [j for child in children for j in visit(child,depth+1)]
    waves=visit(roots[0])
    return {"waves":waves,"modulate":nodes[roots[0]]["class"]=="SoundNodeModulator"}

def index(b,narrative):
    groups=defaultdict(lambda:defaultdict(list))
    def include(sentences,line):
        caption=story.text(line.get("SpokenText"))
        sound=resolve(b,line.get("Audio"))
        if caption and sound and sound not in sentences[caption]:
            sentences[caption].append(sound)

    for i, in b.db.execute("select id from files where class='PDA_Predefined_Sentences_C' order by id"):
        for o in package(b,i)["objects"]:
            for key,phrases in story.data(o).get("Sentence Tag To Sentence",[]):
                for entry in phrases.get("WorldSentences",[]):
                    include(groups[story.tag(key)],entry.get("Sentence",{}))
    src,_=read_row(b,361)
    for group in story.dialogue_table(src):
        head=story.tag(group["DialogueIdentifier"])
        for s in group["Sentences"]:
            name=story.key(head+story.tag(s["SentenceIdentifier"]))
            local=groups[name]
            has_caption=False
            for row in s.get("CustomSentence",[]):
                for _,v in row["CustomSentence"]:
                    has_caption|=bool(story.text(v.get("SpokenText")))
                    include(local,v)
            if not has_caption:
                groups[name]=groups[story.tag(s.get("PredefinedSentence"))]
    pages={}
    clips={}
    for key,page in sorted(narrative["pages"].items()):
        if page["title"] not in ("World dialogue","Conversation"):continue
        require(key in groups,"unresolved_caption_page")
        slots=[groups[key].get(text,[]) for text in page["lines"]]
        for slot in slots:
            for i in slot:
                if i not in clips:clips[i]=cue(b,i)
        pages[key]=slots
    return dict(pages=pages,cues=clips)

def export_wave(b,i):
    data,_,_,tags,tail=b.package(i)
    source=values({"properties":tags})
    src=b.unpack(payload(data,tail))
    _,rate,ch,samples=pcm(src)
    require(rate==source["SampleRate"] and ch==source["NumChannels"] and
            abs(len(samples)/(2*ch)-rate*source["Duration"])<=1 and len(samples)<8<<20,"wave_duration")
    out=io.BytesIO()
    with wave.open(out,'wb') as file:
        file.setparams((ch,2,rate,0,'NONE',''))
        file.writeframes(samples)
    blob=out.getvalue()
    publish(FOLDER/f"{i}.wav",blob)
    return {"sha256":hashlib.sha256(blob).hexdigest(),"frames":len(samples)//(2*ch),"channels":ch,"rate":rate}

def wave_ids(cues):
    return set(AMBIENT.values())|{i for c in cues.values() for i in c["waves"]}

def create(root,codec,narrative,sha):
    dbfile=story.STORE/"reference/index.sqlite"
    with dbfile.open("rb") as fp:
        require(hashlib.file_digest(fp,"sha256").hexdigest()==json.loads((story.DOC/"port-archive.json").read_bytes())["database"]["sha256"],"index_sha")
    with closing(sqlite3.connect(dbfile.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        b=Bundle(PROJECT,root,codec,db)
        book=index(b,narrative)
        waves={i:export_wave(b,i) for i in sorted(wave_ids(book["cues"]))}
    raw=json.dumps(dict(schema=SCHEMA,narrative_sha256=sha,waves=waves,environment=AMBIENT,**book),
                   sort_keys=True,separators=(",",":")).encode()
    publish(FOLDER/"index.json",raw)

def verify(narrative,sha):
    blob=(FOLDER/"index.json").read_bytes()
    book=json.loads(blob)
    require(book["narrative_sha256"]==sha and book["schema"]==SCHEMA and book["environment"]==AMBIENT,"voice_mount_identity")
    counts=Counter()
    required={k for k,p in narrative["pages"].items() if p["title"] in ("World dialogue","Conversation")}
    require(book["pages"].keys()==required,"voice_pages")
    used=set()
    for k,slots in book["pages"].items():
        page=narrative["pages"][k]
        require(len(slots)==len(page["lines"]),"voice_caption_count")
        kind="world" if page["title"]=="World dialogue" else "conversation"
        counts["pages"]+=1
        counts[kind+"_lines"]+=len(slots)
        counts[kind+"_voiced"]+=sum(map(bool,slots))
        for ids in slots:
            used.update(ids)
    cues=book["cues"]
    require(set(map(str,used))==cues.keys() and set(map(str,wave_ids(cues)))==book["waves"].keys(),"voice_closure")
    counts["multi_take"]=sum(len(c["waves"])>1 for c in cues.values())
    counts["modulators"]=sum(c["modulate"] for c in cues.values())
    counts["environment"]=len(AMBIENT)
    for key,spec in book["waves"].items():
        require(key.isdecimal() and 0<int(key)<100000,"voice_filename")
        file=FOLDER/f"{key}.wav"
        require(not file.is_symlink() and file.stat().st_size<=8<<20,"invalid_local_voice")
        raw=file.read_bytes()
        require(hashlib.sha256(raw).hexdigest()==spec["sha256"],"voice_digest")
        tag,rate,ch,samples=pcm(raw)
        require(tag==1 and rate==spec["rate"] and ch==spec["channels"] and len(samples)==spec["frames"]*2*ch,"voice_audio")
        require(any(abs(s)>64 for s in memoryview(samples).cast("h")),"empty_voice")
        counts.update(waves=1,frames=spec["frames"],bytes=len(raw))
    return dict(schema=SCHEMA,private_sha256=hashlib.sha256(blob).hexdigest(),narrative_sha256=sha,counts=dict(counts))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path)
    p.add_argument("--codec",type=Path)
    args=p.parse_args()
    if bool(args.root)!=bool(args.codec):p.error("Supply both root and codec for regeneration")
    require(sys.byteorder=="little" and FOLDER.resolve().is_relative_to(story.STORE.resolve()) and not FOLDER.is_symlink(),"voice_destination")
    data=story.OUT.read_bytes()
    sha=hashlib.sha256(data).hexdigest()
    require(sha==json.loads(story.RECEIPT.read_bytes())["private_sha256"],"narrative_sha")
    narrative=json.loads(data)
    if args.root:
        FOLDER.mkdir(parents=True,mode=0o700,exist_ok=True)
        create(args.root,args.codec,narrative,sha)
    receipt=verify(narrative,sha)
    if args.root:
        publish(RECEIPT,(json.dumps(receipt,sort_keys=True,indent=2)+"\n").encode())
    require(receipt==json.loads(RECEIPT.read_bytes()),"voice_receipt")
    print(receipt["counts"])
if __name__=="__main__":main()
