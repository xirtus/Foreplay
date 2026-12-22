#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Validate the two LI_Distance displays and the closed interpolated path."""
import argparse
import json
import math
from ue_gameplay_rules import nodes,one,require,linked,literal,enum_names,pin,function,receipt
from ue_hyper_exhibit import verified_packages,objects
from ue_hyper_items import DOC,STORE

def derive():
    _,source,packages=verified_packages({
        "LI_Distance","AC_CH_PlayerDistance_Checker","BP_PlayerProximity_Example",
        "AC_PlayerProximity","E_Distance_Checker_Triggermode"})
    parts=objects(packages["LI_Distance"])
    def obj(i,kind,owner):
        o,v=parts[i]
        require(o["class"]==kind and o["outer"]==owner,"Different proximity owner")
        return v
    specs=[]
    for export in [25,26]:
        owner,d=parts[export]
        require(owner["class"]=="BP_PlayerProximity_Example_C","Unexpected distance control")
        clock=obj(d["AC_CH_PlayerDistance_Checker"],"AC_CH_PlayerDistance_Checker_C",export)
        timer=clock["PrimaryComponentTick"]["TickInterval"]
        require(abs(timer-.1)<1.e-6,"Different sampling clock")
        sensor=obj(d["AC_PlayerProximity"],"AC_PlayerProximity_C",export)
        event=one(sensor["Proximity Update"])
        require(event["object"]==export and "Proximity Update" in event["function"],"Wrong display binding")
        labels=[d["TextRender"+s] for s in ("","1","2","3")]
        for i in labels:
            require(obj(i,"TextRenderComponent",export)["AttachParent"]==d["StaticMesh"],"Detached label")
        require(math.isclose(sensor["Sphere Radius"],900. if export==25 else 425.),"Different detection radius")
        specs.append(dict(actor=export,radius=sensor["Sphere Radius"]*.01))
    clock=packages["AC_CH_PlayerDistance_Checker"]
    graph=nodes(clock,"EventGraph")
    require(linked(graph,graph[193],"then")==graph[125] and function(graph[125])=="Tick Update","Checker scheduling")
    check=nodes(clock,"Get Distance Changes")
    require(function(check[342])=="Greater_DoubleDouble" and linked(check,check[342],"A")==check[377]
            and linked(check,check[342],"B")==check[86],"Distance comparison")
    graph=nodes(packages["AC_PlayerProximity"],"EventGraph")
    mode=enum_names(packages["E_Distance_Checker_Triggermode"])
    require(function(graph[26])=="Register At Distance" and mode[literal(graph[26],"Trigger Mode")]=="Only First Enter / Last Leave"
            and linked(graph,graph[26],"Distance")==graph[42],"Distance mode")
    label=nodes(packages["BP_PlayerProximity_Example"],"EventGraph")
    require(function(label[11])=="K2_SetText" and function(label[14])=="SetTextRenderColor"
            and linked(label,label[11],"then")==label[14] and linked(label,label[11],"Value")==label[24]
            and linked(label,label[14],"Value")==label[25]
            and all(len(pin(label[k],"self")["links"])==4 for k in [11,14]),"Unexpected display wiring")
    messages=[]
    for index,color in enumerate(["Green","Red"]):
        option="Option "+str(index)
        msg=linked(label,label[24],option)
        channel=linked(label,linked(label,label[25],option),"InLinearColor")
        require(function(msg)=="MakeLiteralText" and function(channel)=="LinearColor_"+color,"Unexpected status")
        messages.append(pin(msg,"Value")["default_text"][-1].replace("\r",""))
    # Mirrors UInterpToMovementComponent::UpdateControlPoints
    # (Engine/Private/Components/InterpToMovementComponent.cpp).
    path=obj(85,"InterpToMovementComponent",26)
    require(path["Duration"]==24.0 and not path["bSweep"] and
            path["BehaviourType"]=="EInterpToBehaviourType::Loop_Reset","Unknown motion mode")
    keys=path["ControlPoints"]
    require(len(keys)==33 and all(k["bPositionIsRelative"] for k in keys),"Invalid motion space")
    points=[k["PositionControlPoint"] for k in keys]
    require(points[0]==points[-1]==[0,0,0] and
        all(math.isclose(math.dist(p,[-700,0,0]),700,abs_tol=.001) for p in points),"Unclosed orbit")
    require(obj(84,"InstancedStaticMeshComponent",26)["AttachParent"]==parts[26][1]["RootComponent"],"Unexpected component parent")
    return dict(property_sha256=source,targets=specs,period=round(timer*120),
        duration=round(path["Duration"]*120),points=points,labels=messages)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    result=derive()
    stats=dict(displays=len(result["targets"]),faces=8,tick_interval=result["period"],duration=result["duration"],control_points=len(result["points"]))
    receipt(STORE/"scene",DOC/"distance.json","foreplay.hyper_distance/1",
            {"distance.json":json.dumps(result,separators=(",",":"),sort_keys=True).encode()},stats,args.write)
