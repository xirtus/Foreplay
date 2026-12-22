"""Validate skill defaults and local arithmetic contracts, without running graph code."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from ue_hyper_items import STORE, DOC, SUFFIX, atomic, check, data, digest, key, open_read
from ue_hyper_interactions import load, read
from ue_city_properties import schema_defaults, values

OUT = STORE/"progress.json"
RECEIPT = DOC/"progress.json"
SCHEMA = "foreplay.hyper_progress/1"


def evidence(manager):
    nodes = {obj["id"]:obj for obj in manager["objects"]}
    wires = {(a,b) for a,_,b,_ in manager["pin_links"]}
    names = {323:"FCeil", 322:"Subtract_DoubleDouble", 462:"Multiply_DoubleDouble",
             461:"Add_DoubleDouble", 460:"Multiply_DoubleDouble", 459:"Multiply_DoubleDouble",
             319:"Subtract_IntInt", 317:"Conv_IntToDouble", 318:"Conv_IntToDouble",
             321:"Set Current Max XP In Level", 413:"Subtract_DoubleDouble",
             416:"Calculate and set maximum XP for next level", 423:"Set Current XP",
             412:"Set Transition Target XP", 920:"Multiply_DoubleDouble",
             922:"Divide_DoubleDouble", 307:"Round"}
    for i,name in names.items():
        check(data(nodes[i])["FunctionReference"]["MemberName"] == name, "unexpected calculation node")
    for chain in ((244,319,317,459,460,461,462,322,323,318,321), (244,682,683,462),
                  (244,684,685,461), (685,686,322), (271,413,1145,416,423,412),
                  (920,307,310,922)):
        check(all((i,j) in wires for i,j in zip(chain,chain[1:])), "disconnected level evidence")
    def pin(node, field):
        match, = [p for p in nodes[node]["pins"] if p["name"] == field]
        check(not any(b == node and y == match["id"] for _,_,b,y in manager["pin_links"]),
              "numeric override is connected")
        return float(match["default"])
    check(pin(423,"Current XP")==0 and pin(922,"B")==pin(920,"B")==10, "unknown progress reset")

    def connected(source, field, target):
        links, = (p["links"] for p in nodes[source]["pins"] if p["name"] == field)
        return target in {index for index, _ in links}

    def default(node, field, value):
        entry, = (p for p in nodes[node]["pins"] if p["name"] == field)
        return not entry["links"] and entry["default"] == value

    check(all(connected(*edge) for edge in (
        (886, "Authority", 1136), (886, "Remote", 1138), (883, "Is Valid", 1136),
        (1055, "Should peform tick calculations", 955),
        (1059, "Should Perform Tick Calculations Override", 955),
        (955, "ReturnValue", 636), (636, "then", 372), (636, "else", 732),
        (899, "LoopBody", 429), (445, "ReturnValue", 443),
        (443, "ReturnValue", 451), (451, "ReturnValue", 452),
        (452, "ReturnValue", 449), (449, "ReturnValue", 958),
        (953, "ReturnValue", 958), (958, "ReturnValue", 956),
    )), "level authority, interpolation or timer branch changed")
    check(all(default(*setting) for setting in (
        (1138, "Should peform tick calculations", "false"),
        (372, "Time", "0.000100"), (372, "bLooping", "true"),
        (372, "bMaxOncePerFrame", "true"),
        (373, "Perform Tick Update", "false"), (429, "Perform Tick Update", "true"),
        (443, "InterpSpeed", "1.000000"), (953, "B", "2.0"),
    )), "level clock defaults changed")
    return pin(459,"B") * pin(460,"B")


def build():
    w, _, world, _ = load()
    wanted = {"AC_PS_LevelManager_Abstract","AC_PS_LevelManager","F_SkillLevel_State","BP_Pickup_Experience"}
    markers = [(k+".uasset").encode() for k in wanted]
    h = hashlib.sha256()
    packages = {}
    with open_read(STORE/"properties/properties.jsonl.gz") as f, gzip.GzipFile(fileobj=f) as stream:
        for raw in stream:
            h.update(raw)
            if any(t in raw for t in markers):
                obj = json.loads(raw)
                name = Path(obj["path"]).stem
                if name in wanted:
                    check(name not in packages, "ambiguous skill reference")
                    packages[name] = obj
    check(set(packages)==wanted and h.hexdigest()==w["property_sha256"], "wrong properties")
    def cdo(name):
        obj, = [o for o in packages[name]["objects"] if o["name"].startswith("Default__")]
        return data(obj)
    meta, = [o for o in packages["F_SkillLevel_State"]["objects"] if "VariablesDescriptions" in values(o)]
    base = {SUFFIX.sub("",k):v for k,(_,v) in schema_defaults(meta).items()}
    manager = cdo("AC_PS_LevelManager")
    parent = cdo("AC_PS_LevelManager_Abstract")
    points = [parent["On Level up: Amount of "+label+" Points to add"] for label in ("Attribute","Skill","Tech Tree")]
    skills = {tag:key(tag) for tag in manager["Skills"]["tags"]}
    amount = cdo("BP_Pickup_Experience")["XP To Add"]
    # Project the settled per-level threshold. No transient interpolation or external attribute bonus.
    step = evidence(packages["AC_PS_LevelManager"])
    need = base["CurrentMaximumXPInLevel"]
    thresholds = [need]
    for level in range(base["Level"]+1,base["MaximumAchievableLevel"]):
        need = math.ceil((step*level+need)*base["GrowthFactor"]-need)
        check(need>0, "invalid level curve")
        thresholds.append(need)
    pickups = {}
    for m in world["maps"]:
        for a in m["actors"]:
            if a["class"]=="BP_Pickup_Experience_C":
                fields = a["fields"]
                pickups[f'{a["owner"]}/{a["id"]}'] = [skills[fields["Skill"]["tag"]],fields.get("XP To Add",amount)]
    return dict(schema=SCHEMA, property_sha256=w["property_sha256"], start=base["Level"],
                skills=sorted(skills.values()), thresholds=thresholds, points=points, pickups=pickups,
                character=skills["Skill.Character Level"])


def report(raw):
    w, _, world, _ = load()
    value = json.loads(raw)
    check(value["schema"]==SCHEMA and value["property_sha256"]==w["property_sha256"],"identity")
    count = sum(a["class"]=="BP_Pickup_Experience_C" for m in world["maps"] for a in m["actors"])
    check(len(value["pickups"])==count and all(k in value["skills"] and v>0
          for k,v in value["pickups"].values()), "pickup mismatch")
    return dict(schema=SCHEMA, property_sha256=w["property_sha256"], private_sha256=digest(raw),
                skill_tracks=len(value["skills"]), thresholds=len(value["thresholds"]),
                point_pools=len(value["points"]), placed_pickups=count)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    cli.add_argument("--verify-graph", action="store_true", help="recheck original graph links without writing")
    args = cli.parse_args()
    if not (args.verify or args.verify_graph):
        check(not OUT.exists() and not RECEIPT.exists(),"refusing replacement")
        payload = json.dumps(build(),sort_keys=True,separators=(",",":")).encode()
        aggregate = report(payload)
        atomic(OUT,payload,0o600)
        atomic(RECEIPT,(json.dumps(aggregate,sort_keys=True,indent=2)+"\n").encode(),0o644)
    mounted = read(OUT)
    aggregate = report(mounted)
    check(aggregate==json.loads(read(RECEIPT)),"report mismatch")
    if args.verify_graph:
        check(build() == json.loads(mounted), "original graph and runtime table disagree")
    print(aggregate)
