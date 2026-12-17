#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Reduce selected mounted spell data and verified UE pin links to numeric game rules."""
import argparse
import json
import math
import re
import struct

from ue_gameplay_rules import (ROOT, values, require, one, nodes, function, pin, literal,
                               linked, check_field, enum_names, defaults, receipt, load_selected)

DOC = ROOT / "docs/ports/moores-rpg"
VAULT = ROOT / "port_mounts/port-archives/moores-rpg"
GAME = VAULT / "gameplay"
CONTROLLER = "BP_InGamePlayerController"
MANAGER = "BP_CombatManager"
INSTANCE = "BP_MRPGT_GameInstance"
INPUT = "IMC_General_Game"
SCHOOL = "SpellSchoolEnum"
RECORD = struct.Struct("<HBBHHHH")


def load():
    wanted = {CONTROLLER, MANAGER, INSTANCE, INPUT, SCHOOL, "TirednessEnum", "ThirstEnum"}
    return load_selected(DOC, VAULT, wanted)


def check_gates(controller):
    dual = nodes(controller, "CanSpellBeDualCasted")
    result = one(o for o in dual.values() if o["class"] == "K2Node_FunctionResult")
    check_field(dual, result, "Result", "CanBeDualCasted")
    power = nodes(controller, "HasEnoughPowerForSpell")
    result = one(o for o in power.values() if o["class"] == "K2Node_FunctionResult")
    compare = linked(power, result, "Result")
    require(function(compare) == "LessEqual_IntInt", "power comparison")
    check_field(power, compare, "A", "Cost")
    check_field(power, compare, "B", "Power")


def charge_policy(package):
    graph = nodes(package, "DoesSpellRequireCharging")
    switch = one(o for o in graph.values() if o["class"] == "K2Node_SwitchEnum")
    result = {}
    for p in switch["pins"]:
        if p["name"].startswith("NewEnumerator"):
            out = linked(graph, switch, p["name"])
            flag = literal(out, "Result")
            require(out["class"] == "K2Node_FunctionResult" and flag in ("true", "false"), "case")
            result[p["name"]] = flag == "true"
    return result


def power_rates(package, params, moods):
    # Read just the finite, acyclic select chains of GetPowerRegenRate.
    graph = nodes(package, "GetPowerRegenRate")
    final = one(o for o in graph.values() if o["class"] == "K2Node_FunctionResult")
    rounding = linked(graph, final, "PowerPoints")
    product = linked(graph, rounding, "A")
    require(function(rounding) == "Round" and function(product) == "Multiply_DoubleDouble",
            "power operators")
    def var(node):
        return values(values(node)["VariableReference"])["MemberName"]

    def select(node, state, depth=0):
        require(depth < 10 and node["class"] == "K2Node_Select", "select chain")
        cond = linked(graph, node, "Index")
        require(cond["class"] == "K2Node_EnumEquality", "condition")
        test = state[var(linked(graph, cond, "A"))] == literal(cond, "B")
        key = "Option " + str(int(test))
        if not pin(node, key)["links"]:
            return float(literal(node, key))
        other = linked(graph, node, key)
        if other["class"] == "K2Node_VariableGet":
            return params[var(other)]
        return select(other, state, depth+1)

    factors = []
    for name in ("B", "C"):
        local = var(linked(graph, product, name))
        setter = one(o for o in graph.values()
                     if o["class"] == "K2Node_VariableSet" and var(o) == local)
        factors.append(linked(graph, setter, local))
    base = params[var(linked(graph, product, "A"))]
    rates = []
    for mood in moods:
        for i in range(5):
            state = {"Tiredness": mood, "Thirst": f"NewEnumerator{i}"}
            rates.append(math.floor(base * math.prod(select(o, state) for o in factors) + .5))
    return rates


def training(package, moods):
    gain = nodes(package, "GainSkillForCastingSpell")
    call = one(o for o in gain.values() if function(o) == "Increase Non Crafting Skill Progress")
    amount = float(literal(call, "AmountOfProgressToAdd"))
    convert = linked(gain, call, "NonCraftingSkillIn")
    require(convert["class"] == "K2Node_GetEnumeratorNameAsString", "skill routing")
    check_field(gain, convert, "Enumerator", "School")
    graph = nodes(package, function(call))
    test = one(o for o in graph.values() if function(o) == "Greater_DoubleDouble")
    add = linked(graph, test, "A")
    mul = linked(graph, add, "B")
    select = linked(graph, mul, "B")
    require(float(literal(test, "B")) == 1.0 and function(add) == "Add_DoubleDouble"
            and function(mul) == "Multiply_DoubleDouble" and select["class"] == "K2Node_Select",
            "skill threshold")
    require(any(function(o) == "AddXPToPlayer" for o in graph.values()), "xp")
    require(any(p["name"].startswith("ProgressToNextLevel_") and not p["links"]
                and float(p["default"]) == 0 for o in graph.values()
                if o["class"] == "K2Node_SetFieldsInStruct" for p in o["pins"]), "reset")
    return [round(100 * amount * float(literal(select, mood))) for mood in moods]


def controls(package):
    context = one(o for o in package["objects"] if o["class"] == "InputMappingContext")
    mapping = {"IA_Use_Left_Hand": "left", "IA_Use_Right_Hand": "right",
               "IA_Open_Spells_Menu": "book", "IA_Toggle_Favourites_Menu": "favorites"}
    result = {}
    for m in values(values(context)["DefaultKeyMappings"])["Mappings"]:
        v = values(m)
        action = package["imports"][-v["Action"] - 1][3]
        if action in mapping:
            require(v["Action"] < 0 and not v["Triggers"] and not v["Modifiers"], "mapping")
            result.setdefault(mapping[action], []).append(values(v["Key"])["KeyName"])
    require(result.keys() == set(mapping.values()), "missing controls")
    return result


def fields(row):
    attrs = {k.split("_")[0]: v for k, v in values(row).items()}
    attrs.update({k.split("_")[0]: v for k, v in row.get("fields", {}).items()})
    return attrs


def convert(tables, packages):
    def rows(name):
        table = one(t for t in tables if t["path"].endswith("/"+name+"DataTable.uasset"))
        return {k:fields(v) for k,v in table["rows"].items()}
    controller = packages[CONTROLLER]
    check_gates(controller)
    parameters = defaults(controller, CONTROLLER)
    xp = defaults(packages[INSTANCE], INSTANCE)["AmountOfXPGainedWhenSkillLevelIncreases"]
    thresholds = [parameters[k+"SkillMin"] for k in ["Adept", "Expert", "Master"]]
    moods = [f"NewEnumerator{i}" for i in range(7)]
    require([enum_names(packages["TirednessEnum"])[m] for m in moods] ==
            ["Refreshed","Drained","Tired","Weary","Debilitated","WellRested","Rested"],
            "fatigue ordering")
    require([enum_names(packages["ThirstEnum"])[m] for m in moods[:5]] ==
            ["Quenched","SlightlyThirsty","Thirsty","VeryThirsty","Dehydrated"], "hydration ordering")
    gains = training(controller, moods)
    rates = power_rates(controller, parameters, moods)
    spells = rows("WorldSpells")
    known = {r["ID"] for r in rows("StartingSpells").values()}
    require(known <= spells.keys() and len(known) == len(rows("StartingSpells")), "starting links")
    skills = {v["Name"]:v["Level"] for v in rows("WorldSkills").values()}
    schools = enum_names(packages[SCHOOL])
    charge = charge_policy(packages[MANAGER])
    data = bytearray(struct.pack("<8sHH3B7B35B", b"FPMGC001", len(spells), xp,
                                 *thresholds, *gains, *rates))
    counts = dict(spells=len(spells), known=len(known), charged=0, dual=0)
    tags = set()
    for k, r in sorted(spells.items()):
        require(k == r["ID"] and re.fullmatch("spell[0-9]{4}", k), "spell key")
        school = r["School"].split("::")[1]
        require(skills.get(schools[school]) == 1, "skill link")
        tag = int(school.removeprefix("NewEnumerator"))
        tags.add(tag)
        charged = charge[r["Mechanism"].split("::")[1]]
        dual = r["CanBeDualCasted"]
        require(not r["IsSpellEquipped"] and not r["IsFavourite"] and r["IsVisibleInSpellList"],
                "unsupported initial state")
        flags = int(k in known) | (dual << 1) | (charged << 2)
        counts["charged"] += charged
        counts["dual"] += dual
        require(float(r["Duration"]).is_integer() and (60*r["CastTime"]).is_integer(), "rounding")
        data.extend(RECORD.pack(int(k[5:]), tag, flags, int(r["CastTime"]*60),
                                int(r["Duration"]), r["Cost"], r["Magnitude"]))
    keys = controls(packages[INPUT])
    counts.update(schools=len(tags), mapped_inputs=sum(map(len, keys.values())),
                  charging_cases=len(charge), condition_pairs=len(rates))
    return {"magic.bin":bytes(data), "controls.json":json.dumps(keys,sort_keys=True).encode()}, counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    files, counts = convert(*load())
    receipt(GAME, DOC / "magic.json", "foreplay.magic/1", files, counts, args.write)


if __name__ == "__main__":
    main()
