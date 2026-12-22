"""Resolve local display text and typed narrative links. Never publish dialogue or art."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import gzip
import json
from pathlib import Path
import sqlite3

import ue_city_properties as ue
from ue_hyper_items import STORE, DOC, atomic, check, digest, data, key
from ue_hyper_interactions import read, load

OUT = STORE/"narrative.json"
RECEIPT = DOC/OUT.name
SCHEMA = "foreplay.hyper_narrative/1"


def text(value):
    if isinstance(value, list) and len(value) == 3:
        value = value[2]
    return value.strip() if isinstance(value, str) else ""


def tag(v):
    return key(v["tag"]) if v and v.get("tag") else None


def ids(d, field):
    return [key(t) for t in d.get(field, {}).get("tags", [])]


def gate(obj):
    q = obj.get("QuestsRequirement", obj.get("QuestRequirements", {}))
    m = obj.get("PlayerMemoryRequirement", obj.get("PlayerMemoryRequirements", {}))
    n = obj.get("SpeakingNPCMemoryRequirement", {})
    g = dict(active=ids(q, "RequiredActiveQuests"), stages=q.get("RequiredStagesInRequiredActiveQuests", []),
             complete=ids(q, "RequiredCompletedQuests"), absent=ids(q, "CannotHaveTheseActiveQuests"),
             remember=ids(m, "HasTheseMemories"), forget=ids(m, "CannotHaveTheseMemories"),
             exclude=ids(n, "CannotHaveTheseMemories"), need=[], levels=[])
    for condition in obj.get("Requirements", []):
        v = condition["Value"]
        if "GameplayTag" in v:
            g["levels"].append((tag(v["GameplayTag"]), v["Value"]))
        else:
            g["need"].append((tag(v["Tag"]), int(v["Value"]["FloatValue"])))
    return g


def events(entries):
    out = []
    for e in entries:
        if "EventData" not in e:
            out.append(("sequence", "", 0))
            continue
        ev = e["EventData"]
        op = ev["EventToTrigger"]["tag"].split(".")[-1]
        v = ev.get("Value", {})
        target = tag(ev.get("Target"))
        if op in ("Add Memory", "Remove Memory"):
            for t in v["memories"]:
                out.append((op, key(t), int(ev.get("Target", {}).get("tag") != "Dialogue.Speakers.Player")))
        elif op in ("Add Item", "Remove Item"):
            out.append((op, key(v["Item"]["RowName"]), v["Amount"]))
        else:
            out.append((op, target or "", 1))
    return out


class DialogueDecoder(ue.Decoder):
    # FInstancedStruct carrying FGameplayTagContainer. Table only.
    def instance(self, c, depth):
        entry = super().instance(c, depth)
        if entry["script_struct"] == -14:
            sub = ue.Reader(c.data, c.pos-entry["size"], c.pos)
            entry["memories"] = [self.name(sub) for _ in range(sub.count(8))]
            check(not sub.remaining(), "memory payload")
        return entry


def dialogue_table(path):
    package = ue.decode(path, Path(path.name))
    check(package["imports"][13][-1] == "GameplayTagContainer", "dialogue memory type")
    obj, = [o for o in package["objects"] if o["class"] == "DataTable"]
    old = ue.Decoder
    try:
        ue.Decoder = DialogueDecoder
        return [data(r) for r in ue.table_rows(path, obj).values()]
    finally:
        ue.Decoder = old


def page(body, title="", background=None):
    return dict(lines=[body], title=title, background=background, choices=[], effects=[])


def build(root):
    w, play, world, _ = load()
    actors = {(a["owner"], a["id"]):a for m in world["maps"] for a in m["actors"]}
    index = STORE/"reference/index.sqlite"
    check(digest(read(index)) == json.loads(read(DOC/"port-archive.json"))["database"]["sha256"], "index")
    with closing(sqlite3.connect(index.as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
        files = {i:(Path(p), sha.hex()) for i,p,sha in db.execute("select id,path,sha256 from files")}
        names = {k:i for i,k in db.execute("select id,package from files where package is not null")}
        voices = [i for i, in db.execute("select id from files where class='PDA_Predefined_Sentences_C' order by id")]
    def package(i):
        path, sha = files[i]
        p = root/path
        check(p.resolve() == p.absolute() and digest(read(p)) == sha, "source mismatch")
        return p
    def decode(i):
        return ue.decode(package(i), files[i][0])
    def asset(ref):
        return names.get(ref[0].lower()) if ref else None
    clips = defaultdict(list)
    for i in voices:
        for o in decode(i)["objects"]:
            for k, sentences in data(o).get("Sentence Tag To Sentence", []):
                for line in sentences.get("WorldSentences", []):
                    body = text(line.get("Sentence", {}).get("SpokenText"))
                    if body and body not in clips[tag(k)]:
                        clips[tag(k)].append(body)
    pages, sources, bindings = {}, {}, defaultdict(list)
    unsupported = Counter()
    dialogues = dialogue_table(package(361))
    for dialogue in dialogues:
        start = tag(dialogue["DialogueIdentifier"])
        def sentence(v):
            return key(start + tag(v)) if tag(v) else None
        for idx, s in enumerate(dialogue["Sentences"]):
            sid = sentence(s["SentenceIdentifier"])
            check(sid and sid not in pages, "sentence collision")
            if idx == 0:
                sources[start] = sid
            lines = []
            montage = None
            for group in s.get("CustomSentence", []):
                for _, v in group["CustomSentence"]:
                    body = text(v.get("SpokenText"))
                    if body:
                        lines.append(body)
                    if v.get("ShouldPlayAnimationWhileSayingSentence"):
                        montage = asset(v.get("MontageToPlayOnSentenceStart"))
            lines = lines or clips.get(tag(s.get("PredefinedSentence")), [])
            options = s.get("Options", {})
            choices = []
            if options.get("HasOptions"):
                for choice in options["Options"]:
                    cond = choice.get("Condition", {})
                    branches = [sentence(v) for v in choice.get("SentenceResolver", {}).get("ResolverNextSentences", [])]
                    if not branches and choice.get("NextSentence"):
                        branches = [sentence(choice["NextSentence"])]
                    choices.append(dict(label=text(choice.get("Text")), gate=gate(cond),
                                        consume=bool(cond.get("ConsumeRequirements")), targets=branches,
                                        effects=events(choice.get("TriggerEventsOnSelect", []))))
            pages[sid] = dict(title="Conversation", lines=lines, choices=choices, montage=montage,
                              effects=events(s.get("TriggerEventsAfterSentence", [])),
                              next=sentence(s.get("NextSentenceIdentifier")), seconds=options.get("OptionTimer"),
                              fallback=options.get("DefaultFallbackOptionIndex", 0))
    raw = gzip.decompress(read(STORE/"properties/tables.json.gz"))
    check(digest(raw)==w["tables_sha256"], "tables")
    guide, guide_tags = {}, {}
    for t in json.loads(raw):
        if t["schema"] != "F_Guide":
            continue
        for name, row in t["rows"].items():
            v = data(row)
            gid = tag(v["ID"])
            guide_tags[gid] = name
            guide[name] = gid
            pages[gid] = page(text(v["Body"]), text(v["Title"]))
    def bind(pair, role, first, conditions=None, met=None):
        if not first:
            unsupported[role] += 1
            return
        bindings[f"{pair[0]}/{pair[1]}"].append(dict(role=role, start=first, gate=gate(conditions or {}), met=met))
    records = {}
    for pair,a in actors.items():
        fields, cls = a["fields"], a["class"]
        if cls in ("CH_AI_Static_Dialogue_C", "BP_InformationPoint_C", "BP_Overlap_StartVisualNovel_C"):
            if pair[0] not in records:
                obj = decode(pair[0])
                records[pair[0]] = ({o["id"]:o for o in obj["objects"]}, obj["imports"])
            objects, imports = records[pair[0]]
        if cls == "CH_AI_Static_Dialogue_C":
            manager = data(objects[fields["AC_DialogueManager_NPC"]])
            links = manager.get("Dialogues To Start", [])
            if not links:
                unsupported["participant_only"] += 1
            for d in links:
                met = gate(d)["forget"]
                bind(pair, "dialogue", sources[tag(d["DialogueToStart"])], d, met[0] if len(met)==1 else None)
        elif cls == "BP_InformationPoint_C":
            record = data(objects[fields["Information"]]).get("Content", {})
            title = text(record.get("Title"))
            entries = [page("\n".join(filter(None,[text(record.get("Summary")), text(record.get("Action"))])),title)]
            for item in record.get("Pages", []):
                if text(item.get("Body")):
                    entries.append(page(text(item["Body"]),text(item.get("Heading")) or title))
            entries = [p for p in entries if p["lines"][0]]
            previous = None
            for j,p in enumerate(entries):
                pid = key(f"info/{pair}/{j}")
                pages[pid] = p
                if previous:
                    pages[previous]["next"] = pid
                else:
                    bind(pair, "information", pid)
                previous = pid
            if not previous:
                unsupported["information"] += 1
        elif cls == "BP_Overlap_StartVisualNovel_C":
            imp = imports[-1-fields["Visual Novel To Start"]]
            novel = decode(names[imports[-1-imp[2]][3].lower()])
            track, = [data(o)["Struct Visual Novel"] for o in novel["objects"] if o["class"]=="DA_VisualNovel_C"]
            check(track["WaitForPlayerInput"], "novel playback")
            prev = None
            for j, scene in enumerate(track["Timeline"]):
                image = asset(scene["BackgroundImage"])
                check(image in (9437,9438), "novel image")
                for n,line in enumerate(scene["Sentences"]):
                    pid = key(f"novel/{j}/{n}")
                    pages[pid] = page(text(line["SpokenText"]), "Introduction", image)
                    if prev:
                        pages[prev]["next"] = pid
                    else:
                        bind(pair, "novel", pid)
                    prev = pid
        elif cls in ("BP_Example_GuideButton_C","BP_TriggerOverlap_Guide_C"):
            ident = guide.get(fields.get("GuideToTrigger",{}).get("RowName")) or tag(fields.get("Guide Tag"))
            bind(pair, "guide", ident if ident in guide_tags else None)
        elif cls in ("BP_Pad_Play_PreDefined_WorldDialogue_C","BP_Initialize_WorldDialogue_Overlap_C"):
            ident = tag(fields.get("Predefined Dialogue to play"))
            if ident in clips:
                pages[ident] = dict(page("", "World dialogue"),lines=clips[ident])
                bind(pair, "world", ident)
            else:
                unsupported["world"] += 1
    return dict(schema=SCHEMA, property_sha256=w["property_sha256"], bindings=bindings,
                pages=pages, unsupported=unsupported, dialogues=len(sources), guide_rows=len(guide))


def report(raw):
    payload = json.loads(raw)
    w,_,world,_ = load()
    check(payload["schema"]==SCHEMA and payload["property_sha256"]==w["property_sha256"], "source")
    pages = payload["pages"]
    actors = {f'{a["owner"]}/{a["id"]}' for m in world["maps"] for a in m["actors"]}
    check(payload["bindings"].keys()<=actors, "actor")
    counts = Counter()
    for group in payload["bindings"].values():
        counts[group[0]["role"]] += 1
        check(all(d["start"] in pages for d in group), "start")
    for p in pages.values():
        check(p["lines"] and all(p["lines"]), "empty line")
        check(not p.get("next") or p["next"] in pages, "next")
        for c in p["choices"]:
            check(c["label"] and all(t in pages for t in c["targets"]), "choice")
    return dict(schema=SCHEMA, private_sha256=digest(raw), pages=len(pages),
                choices=sum(len(p["choices"]) for p in pages.values()), actors=counts,
                timed=sum(bool(p.get("seconds")) for p in pages.values()),
                backgrounds=sum(bool(p.get("background")) for p in pages.values()),
                dialogues=payload["dialogues"], guide_rows=payload["guide_rows"], unsupported=payload["unsupported"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path)
    args = cli.parse_args()
    if args.root:
        check(not OUT.exists() and not RECEIPT.exists(), "new outputs required")
        payload = json.dumps(build(args.root),sort_keys=True,separators=(",",":")).encode()
        result = report(payload)
        atomic(OUT,payload,0o600)
        atomic(RECEIPT,(json.dumps(result,sort_keys=True,indent=2)+"\n").encode(),0o644)
    result = report(read(OUT))
    check(result==json.loads(read(RECEIPT)), "receipt")
    print(result)
