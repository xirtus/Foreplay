#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Read-only checks for the supplied swimming pool, oxygen graph and rates."""
import json
from ue_gameplay_rules import linked, literal, load_selected, nodes, one, require
from ue_hyper_items import DOC, STORE, data


def verify():
    _, packages = load_selected(DOC, STORE, {"AC_CH_Swimming", "IM_Swimming"})
    graph = nodes(packages["AC_CH_Swimming"], "In And Underwater Binds")
    event = one(o for o in graph.values() if data(o).get("CustomFunctionName") == "On Is Underwater")
    branch = linked(graph, event, "then")
    require(branch["class"] == "K2Node_IfThenElse" and
            linked(graph, event, "Is Underwater") is branch and
            linked(graph, branch, "Condition") is event, "underwater branch changed")
    for port, value in (("then", "true"), ("else", "false")):
        gate = linked(graph, branch, port)
        if gate["class"] == "K2Node_Knot":
            gate = linked(graph, gate, "OutputPin")
        target = linked(graph, gate, "then")
        require(gate["class"] == "K2Node_IfThenElse" and
                target["class"] == "K2Node_VariableSet" and
                data(target)["VariableReference"]["MemberName"] == "ConsumeOxygen" and
                literal(target, "ConsumeOxygen") == value, "underwater consumption changed")
    context = one(o for o in packages["IM_Swimming"]["objects"] if o["name"] == "IM_Swimming")
    keys = {row["Key"]["KeyName"] for row in data(context)["DefaultKeyMappings"]["Mappings"]}
    require({"W", "S", "X", "Z", "SpaceBar", "LeftShift"} <= keys, "controls changed")
    world = json.loads((STORE / "scene/world.json").read_bytes())
    pool = one(m for m in world["maps"] if m["name"] == "LI_Swimming")
    actors = pool["actors"]
    volume = one(a for a in actors if a["class"] == "PhysicsVolume" and "Water" in a["tags"])
    fluid = one(a for a in actors if a["class"] == "BP_HyperWater_C" and not a["hidden"])
    alt = one(a for a in actors if a["class"] == "BP_TranslucentWater_C" and a["hidden"])
    require(alt["chain"] == fluid["chain"], "secondary plane no longer agrees")
    pos, rot, scale = one(volume["chain"])["trs"]
    top, heading, size = one(fluid["chain"])["trs"]
    require(pos[:2] == top[:2] and top[2] == pos[2] + scale[2]*100 and rot == heading and
            [k*2 for k in scale[:2]] == size[:2], "volume / plane mismatch")
    survival = json.loads((STORE / "survival.json").read_bytes())
    meter = survival["meters"]["Oxygen"]
    require(world["property_sha256"] == survival["property_sha256"] and
            [meter[k] for k in ("maximum","drain","regen","threshold")] == [100,4,30,10] and
            survival["effects"][meter["zero"]]["pulses"] == [[1,-4]] and
            survival["effects"][meter["low"]]["rates"]["Energy"] == [0.05,-1],
            "inspect mounted survival values")
    print("Verified both underwater branches, six keyboard inputs, pool / volume pairing,"
          " oxygen rates and low / empty consequences.")


if __name__ == "__main__":
    verify()
