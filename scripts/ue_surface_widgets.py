#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Mount serialized UMG designer trees, project menu overrides and local brush textures."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
import re
import sqlite3
from pathlib import Path
import struct

from ue_surface_mesh import (Bundle, EXCLUDED, PROJECT, Reader, Unsupported,
    export_range, locations, object_class, payload, properties, publish, require, values)


def clean(value):
    if isinstance(value,dict) and 'properties' in value:
        return {k:clean(v) for k,v in values(value).items()}
    if isinstance(value,list):return [clean(x) for x in value]
    return value


def label(value):
    if isinstance(value,list):value=value[-1]
    require(isinstance(value,str) and len(value)<=65536,"label")
    return value.strip()


def objects(bundle,index):
    data,d,h,tags,tail=bundle.package(index)
    records={}
    for j,e in enumerate(d.pkg["exports"],1):
        kind=object_class(d.pkg,e[0])
        if EXCLUDED.search(kind) or EXCLUDED.search(e[3]):continue
        # Skip behavior objects. Only inspect designer data and class defaults.
        if kind.startswith(("K2Node","MovieScene","EdGraph")) or kind.endswith("Property"):continue
        start,a,z,_=export_range(h,d,j)
        try:p=values({"properties":properties(d,Reader(data,start+a,start+z))})
        except Unsupported:continue
        records[j]=(kind,e[3],e[2],p)
    return records,d


FIELDS={"WidthOverride","HeightOverride","MaxDesiredWidth","MaxDesiredHeight","Size",
    "MinDesiredWidth","MinDesiredHeight","VerticalAlignment","HorizontalAlignment","Padding",
    "bAutoSize","ZOrder","LayoutData","Alignment","Visibility","RenderOpacity","Row","Column",
    "ColumnSpan","RowSpan","Stretch","ColorAndOpacity","Justification","TextTransformPolicy"}


def tree(bundle,index,counts=None):
    # Mirrors UWidgetTree::RootWidget and UPanelWidget::Slots (UMG), choosing
    # the designer tree by owner rather than flattening it with its baked copy.
    entries,d=objects(bundle,index)
    roots=[p["RootWidget"] for k,_,o,p in entries.values() if k=="WidgetTree" and
           o in entries and entries[o][0]=="WidgetBlueprint" and "RootWidget" in p]
    if not roots:return []
    require(len(roots)==1,"multiple_designer_roots")
    seen=set()
    out=[]
    def visit(j,parent,slot):
        if j not in entries and type(j)==int and 0<j<=len(d.pkg["exports"]):
            e=d.pkg["exports"][j-1]
            if EXCLUDED.search(e[3]) or EXCLUDED.search(object_class(d.pkg,e[0])):
                if counts is not None:counts["filtered_subtrees"]+=1
                return
        require(j in entries and j not in seen,"widget_cycle_or_missing")
        seen.add(j)
        k,n,_,p=entries[j]
        row=dict(id=j,parent=parent,name=n,kind=k,
                 attrs={field:clean(t) for field,t in p.items() if field in FIELDS},
                 slot={field:clean(t) for field,t in slot.items() if field in FIELDS})
        for field in ("Brush","Background","Image Brush","Icon"):
            if isinstance(p.get(field),dict):
                br=clean(p[field])
                ref=bundle.ref(d,br.get("ResourceObject"))
                if ref:row["brush"]=ref
        if "Font" in p:
            font=clean(p["Font"])
            if "Size" in font:row["font"]=font["Size"]
        if k in ("TextBlock","CommonTextBlock","CommonRichTextBlock"):
            text=p.get("Text")
            if isinstance(text,(list,str)):row["text"]=label(text)
            if isinstance(text,dict) and "key" in text:row["key"]=text["key"]
        out.append(row)
        for child in p.get("Slots",[]):
            if not child:continue
            require(child in entries,"missing_slot")
            s=entries[child][3]
            require(s.get("Parent",j)==j,"wrong_parent")
            if s.get("Content"):visit(s["Content"],j,s)
    visit(roots[0],0,{})
    return out


def control(bundle,records):
    def component(index,kind):
        items,d=objects(bundle,index)
        return next((p,d) for k,n,o,p in items.values() if k==kind)
    def named(index,name):
        return next(x for x in records[index] if x["name"]==name)
    menu,d=component(9451,"AC_PC_MainMenu_SaveSystem_C")
    base,bd=component(5436,"AC_PC_MainMenu_C")
    require(bundle.ref(bd,base["MainMenu Widget"])==5493 and
            bundle.ref(bd,base["Startup Widget"])==5492,"menu_chain")
    def entries(name,text):
        out=[]
        for row in clean(menu[name]):
            val={k.split("_")[0].lower():v for k,v in row.items()}
            out.append({"label":label(val[text]),"image":bundle.ref(d,val.get("imagebrush")),
                        "target":bundle.ref(d,val.get("custombutton") or val.get("overrideplaybuttontocreate") or val.get("linkedwidget") or val.get("linkedactivateablewidget"))})
        return out
    buttons=entries("MainMenuButtons","text")
    choices=entries("PlaySwitcherButtons","headertext")
    require([v["target"] for v in buttons]==[5465,5489,5461,5466],"unexpected_home_actions")
    require([v["target"] for v in choices]==[5479,5480,5476,5612,5599],"unexpected_play_actions")
    style,sd=component(9023,"BP_ButtonStyle_MainMenuHome_C")
    inks={k:bundle.ref(sd,clean(style[k])["ResourceObject"]) for k in
          ("NormalBase","SelectedBase","NormalHovered","NormalPressed","Disabled")}
    title=named(5467,"MainTitleText")
    font,_=component(bundle.ref(sd,style["NormalTextStyle"]),"BP_Text_Style_Regular_XL_C")
    credits=next(r["text"] for r in records[5461] if r["kind"]=="CommonRichTextBlock")
    bg=bundle.ref(d,menu["Background Image"])
    require(menu["Should add Background Image"] and bg,"missing_background")
    logo=bundle.ref(d,menu["Main menu Logo Override"]) or named(5467,"Logo_Image")["brush"]
    play_card=named(9123,"SizeBox_Master")["attrs"]
    left=named(5467,"HomeMenu_SizeBox")
    inner=next(r for r in records[5467] if r["parent"]==left["id"])
    stats=named(9230,"AttributeGroup")["slot"]["LayoutData"]
    slot=named(9336,"SizeBox")["attrs"]
    # WBP_PlayerStats_Stacked, resolved by displayed meter name. The internal
    # "Energy" progressbar is labelled STAMINA and "Fatigue" is labelled REST.
    gauges={}
    entries,source=objects(bundle,9190)
    for kind,_,_,p in entries.values():
        if kind!="WBP_Progressbar_Icon_C":continue
        meter=label(p["Meter Label"])
        row=dict(icon=bundle.ref(source,p["Icon"]),
                 tint=clean(p["Meter Style"])["FillImage"]["TintColor"]["SpecifiedColor"])
        require(row["icon"] and gauges.setdefault(meter,row)==row,"ambiguous_gauge")
    require(set(gauges)==set("STAMINA REST FOOD HEALTH WATER MANA OXYGEN ARMOR LOAD".split()),"gauge_coverage")
    return dict(title=label(menu["Main Menu Text Override"]),buttons=buttons,choices=choices,
        title_color=title["attrs"]["ColorAndOpacity"]["SpecifiedColor"],title_size=title["font"],
        font_size=clean(font["Font"])["Size"],background=bg,logo=logo,
        strip=named(5493,"Gradient_Left")["slot"]["LayoutData"]["Offsets"]["Right"],
        width=left["attrs"]["WidthOverride"],top=inner["slot"]["Padding"]["Top"],
        inks=inks,card=[play_card["WidthOverride"],play_card["HeightOverride"]],
        brush=clean(style["NormalBase"])["ImageSize"],slot_size=slot["WidthOverride"],
        gauges=gauges,stats=[stats["Offsets"]["Left"],stats["Offsets"]["Top"]],
        prompt=named(5492,"AnyKeyText")["text"],
        credits=[v.strip() for v in re.sub(r"<[^>]*>","",credits).splitlines() if v.strip()],
        settings=[r["name"].removeprefix("UI_Setting_") for r in records[5489] if r["name"].startswith("UI_Setting_")])


def collect(bundle,folder):
    seen=Counter()
    records={}
    for i,(_,_,_,kind) in sorted(bundle.by_id.items()):
        if kind!="WidgetBlueprint":continue
        try:rows=tree(bundle,i,seen)
        except Unsupported as e:
            seen[str(e)]+=1
            continue
        if rows:records[i]=rows
        else:seen["no_local_root"]+=1
    print(len(records),seen,flush=True)
    ui=control(bundle,records)
    needed={ui["background"],ui["logo"],7680,8404,8366,8407,8408,8413,8414}
    needed.update(ui["inks"].values())
    needed.update(g["icon"] for g in ui["gauges"].values())
    needed.update(v["image"] for v in ui["choices"])
    source=folder.parent.parent/"survival.json"
    icons=set(json.loads(source.read_bytes())["icons"].values())
    images={}
    for i in sorted(needed|icons):
        if i not in bundle.by_id or bundle.by_id[i][3]!="Texture2D":
            require(i not in needed,"missing_brush")
            seen["icon_unavailable"]+=1
            continue
        data,_,_,tags,tail=bundle.package(i)
        src=values(values({"properties":tags})["Source"])
        op="screen" if i==ui["background"] else "tex" if i in needed else "icon"
        raw=bundle.unpack(payload(data,tail),(op,str(src["SizeX"]),str(src["SizeY"]),
                          src["Format"],src.get("CompressionFormat","TSCF_None")))
        publish(folder/f"{i}.fpt",raw)
        images[i]=hashlib.sha256(raw).hexdigest()
    return {"schema":"foreplay.hyper_widgets/1","trees":records,"ui":ui,"images":images,"limits":dict(seen)}


def verify(folder):
    data=(folder/"layout.json").read_bytes()
    rows=json.loads(data)
    ui=rows["ui"]
    require(len(ui["buttons"])==4 and len(ui["choices"])==5 and len(ui["settings"])==5,"menu_shape")
    counts=Counter(trees=len(rows["trees"]),images=len(rows["images"]))
    counts["gauges"]=len(ui["gauges"])
    require(all(str(g["icon"]) in rows["images"] for g in ui["gauges"].values()),"missing_gauge_icon")
    for tree_rows in rows["trees"].values():
        ids=set()
        for row in tree_rows:
            require(row["id"] not in ids and (row["parent"] in ids if ids else row["parent"]==0),"widget_order")
            ids.add(row["id"])
            counts["nodes"]+=1
            if row["slot"]:counts["layout_slots"]+=1
            if row.get("brush"):counts["brush_refs"]+=1
    for i,sha in rows["images"].items():
        image=(folder/f"{int(i)}.fpt").read_bytes()
        require(hashlib.sha256(image).hexdigest()==sha,"corrupt_brush")
        magic,w,h=struct.unpack_from("<8sII",image)
        require(magic==b"FPUETEX1" and 0<w<=2048 and 0<h<=2048 and len(image)==16+4*w*h,"brush_size")
        counts["image_bytes"]+=len(image)
    return {"schema":rows["schema"],"counts":dict(counts),"limits":rows["limits"],
            "private_sha256":hashlib.sha256(data).hexdigest()}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path)
    cli.add_argument("--codec",type=Path)
    args=cli.parse_args()
    private,_,archive,*_=locations(PROJECT)
    folder=private.parent/"scene"/"widgets"
    receipt=archive.with_name("surface-widgets.json")
    require(folder.resolve().is_relative_to(private.parent.resolve()) and not folder.is_symlink(),"mount_escape")
    if args.root:
        require(args.codec and args.codec.is_file(),"codec")
        folder.mkdir(parents=True,mode=0o700,exist_ok=True)
        db_path=private.parent/"reference/index.sqlite"
        with db_path.open("rb") as source:
            require(hashlib.file_digest(source,"sha256").hexdigest()==json.loads(archive.read_bytes())["database"]["sha256"],"database_digest")
        with closing(sqlite3.connect(db_path.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
            mounted=collect(Bundle(PROJECT,args.root,args.codec,db),folder)
            publish(folder/"layout.json",json.dumps(mounted,allow_nan=False,sort_keys=True,separators=(",",":")).encode())
        receipt.write_text(json.dumps(verify(folder),sort_keys=True,indent=2)+"\n")
    report=verify(folder)
    require(report==json.loads(receipt.read_bytes()),"layout_receipt")
    print(report["counts"])


if __name__=="__main__":
    main()
