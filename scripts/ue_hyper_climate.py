#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Extract light, weather and clock parameters from the supplied Hyper archive.

Mirrors BP_Sun (BP_Sun.uasset), AC_Biome_WeatherManager and
DA_GeneralWeatherAttributes (AC_Biome_WeatherManager.uasset and
DA_GeneralWeatherAttributes.uasset), AC_GS_Time (LI_Locomotion.umap),
Update Light Rot (BP_EventListener_Light_Setting.uasset). No execution.
"""
import argparse
from contextlib import closing
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
from ue_hyper_world import ARCHIVE, REPORT, atomic, check, data, digest, imports, packname, simple

def unique(rows):
    rows=list(rows)
    check(len(rows)==1,"Climate object missing or ambiguous")
    return rows[0]

def cdo(row):
    return simple(unique(o for o in row["objects"] if o["name"].startswith("Default__")))

def by_name(row,name):
    return simple(unique(o for o in row["objects"] if o["name"]==name))

def extraction(archive,sha):
    with closing(sqlite3.connect((archive/"reference/index.sqlite").resolve().as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        db.row_factory=sqlite3.Row
        files,packages=imports(db)
    # Stable keys in this revision of the closed local inventory. Validate the
    # package names, identities, parent edges and stream hash before use.
    requested=set(range(960,975))|{9431,8938,5434,999,1000,1416,13307,1644}
    paths={p:r["id"] for p,r in files.items() if r["id"] in requested}
    h=hashlib.sha256()
    rows={}
    with gzip.open(archive/"properties/properties.jsonl.gz","rb") as f:
        for line in f:
            h.update(line)
            match=re.search(rb'"path":"([^"]+)"',line[:1024])
            if match and (key:=paths.pop(match[1].decode(),None)) is not None:
                rows[key]=json.loads(line)
    check(not paths and rows.keys()==requested and h.hexdigest()==sha,"Weather input mismatch")
    return rows,packages

def weather(rows,packages):
    manager=rows[9431]
    config=cdo(manager)
    ids=[packages[packname(manager,k)] for k in config["General Weather Attributes"]]
    check(len(ids)==14 and set(ids)==set(range(960,975))-{964},"Unexpected weather catalogue")
    initial=ids.index(packages[packname(manager,config["CurrentActiveWeatherAttributes"])])
    base=cdo(rows[964])
    profiles=[]
    for key in ids:
        row=rows[key]
        o=unique(n for n in row["objects"] if n["class"]=="DA_GeneralWeatherAttributes_C")
        name=o["name"].removeprefix("DA_")
        check(Path(row["path"]).stem==o["name"],"Weather export name mismatch")
        fields=simple(o)
        temperature=base["Temperature_Range_Offset"]|fields.get("Temperature_Range_Offset",{})
        v=base|fields
        profiles.append(dict(name=name,fade=v["ApplyRemoveDuration"],duration=v["WeatherDuration"],
            fog=v["FogCoverage"],clouds=v.get("CloudCoverage",0),brightness=v["Light Intensity Multiplier"],
            color=v["LightColor"][:3],direction=v["WindDirection"],wind=v.get("WindIntensity",0),
            wet=v.get("Wetness",0),puddles=v.get("PuddlesIntensity(0-1)",0),
            rain=v.get("RainIntensityForPlayer(0-1)",0),snow=v.get("SnowAccumulation",0),
            dust=v.get("DustAccumulation",0),offset=[temperature["Min"],temperature["Max"]]))
    return profiles,initial

def clock(rows):
    dt=cdo(rows[8938])
    placed=simple(unique(n for n in rows[5434]["objects"] if n["class"]=="AC_GS_Time_C"))
    start=dt["SimpleTime"]|placed["SimpleTime"]
    values=dt|placed
    day=values["DayDuration"]*60
    night=values["NightDuration"]*60
    dawn=values["DawnTime"]["Hours"]
    dusk=values["DuskTime"]["Hours"]
    elapsed=values["ElapsedTime(Seconds)"]
    manager=cdo(rows[1000])
    angle=dict(manager["SeasonToSunAngle"])[values["Current Season"]]
    light=cdo(rows[999])
    check(day+night==values["TotalCycleTime"],"Unexpected total duration")
    check(math.isclose(dawn+(elapsed-night)/day*(dusk-dawn),start["Hours"]+start["Minutes"]/60),"Clock epoch mismatch")
    return dict(day=day,night=night,dawn=dawn,dusk=dusk,elapsed=elapsed,angle=angle,
        epoch=[values["Simple Year"],values["Simple Month"],values["Simple Day"]],
        update=manager["UpdateRate"],moon=light["MoonLightIntensity"],moon_rgb=light["MoonLightColor"][:3],
        aurora=light["Use Aurora"],dawn_fade=light["DaySkylightTransitionLength"]/60,
        dusk_fade=light["NightSkylightTransitionLength"]/60)

def sunlight(rows):
    main=rows[13307]
    bp=rows[1416]
    actor=simple(unique(n for n in main["objects"] if n["class"]=="BP_Sun_C"))
    def component(name):
        node=main["objects"][actor[name]-1]
        check(node["name"]==name and node["id"]==actor[name],"Broken sunlight binding")
        return by_name(bp,name+"_GEN_VARIABLE")|simple(node)
    sun=component("Sun")
    az=component("AzimuthOffset")
    check(sun["AttachParent"]==actor["AzimuthOffset"] and az["AttachParent"]==actor["RootComponent"],"Changed sun parent")
    check(az["RelativeRotation"]==[-90,0,0] and "RelativeRotation" not in by_name(main,"DefaultSceneRoot"),"Changed azimuth rotation")
    pitch,yaw,_=map(math.radians,sun["RelativeRotation"])
    # Apply parent pitch -90 to light +X, negate to get direction *to*
    # the light, then map Unreal xyz into Foreplay y,z,-x.
    return dict(direction=[-math.cos(pitch)*math.sin(yaw),math.cos(pitch)*math.cos(yaw),math.sin(pitch)],
                intensity=sun["Intensity"],color=[v/255 for v in sun["LightColor"][:3]])

def relay(row):
    nodes={o["id"]:o for o in row["objects"]}
    def pin(i,k):
        return unique(p for p in nodes[i]["pins"] if p["name"]==k)
    edges={(i,j) for i,_,j,_ in row["pin_links"]}
    for a,b in [(14,46),(46,23),(17,16),(22,18),(18,17),(34,42),(39,17),(36,17),(25,42),(42,29),(29,16),(33,29)]:
        check((a,b) in edges or (b,a) in edges,"Changed daylight event graph")
    for i,fn in [(16,"K2_SetActorRotation"),(17,"FInterpEaseInOut"),(21,"K2_SetTimerDelegate"),(22,"K2_GetActorRotation"),(34,"Add_DoubleDouble")]:
        check(simple(nodes[i])["FunctionReference"]["MemberName"]==fn,"Changed light function")
    check(pin(21,"bLooping")["default"]=="true" and pin(16,"NewRotation_Pitch")["links"]==[[17,pin(17,"ReturnValue")["id"]]],"Changed light target")
    check(pin(17,"Exponent")["default"]=="1.000000" and pin(33,"B")["default"]=="1.000000","Changed light easing")
    return dict(period=float(pin(21,"Time")["default"]),increment=float(pin(34,"B")["default"]))

def compile_climate(rows,packages):
    profiles,initial=weather(rows,packages)
    return dict(schema="foreplay.hyper_climate/1",profiles=profiles,initial=initial,clock=clock(rows),
                sun=sunlight(rows),relay=relay(rows[1644]))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,default=ARCHIVE)
    p.add_argument("--report",type=Path,default=REPORT.with_name("climate.json"))
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    sha=json.loads(args.report.with_name("property-index.json").read_bytes())["uncompressed_sha256"]
    rows,packages=extraction(args.archive,sha)
    result=compile_climate(rows,packages)
    raw=data(result)
    clock=result["clock"]
    receipt={"schema":"foreplay.hyper_climate_receipt/1","properties_sha256":sha,"local_sha256":digest(raw),"bytes":len(raw),
             "packages":len(rows),"profiles":len(result["profiles"]),"day_s":clock["day"],"night_s":clock["night"],
             "relay_period_s":result["relay"]["period"]}
    path=args.archive/"scene/climate.json"
    if args.write:
        atomic(path,raw)
        atomic(args.report,(json.dumps(receipt,sort_keys=True,indent=2)+"\n").encode())
    else:
        check(raw==path.read_bytes() and receipt==json.loads(args.report.read_bytes()),"Changed climate")
    print(json.dumps(receipt,sort_keys=True))

if __name__=="__main__":main()
