#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Build a movement-only, two-team objective fixture from the local Lyra property archive."""
import argparse
import math
import struct

from ue_gameplay_rules import (ROOT, defaults, function, linked, literal, load_selected,
                               nodes, one, pin, receipt, require, values)

DOC = ROOT / "docs/ports/lyra-starter-game"
VAULT = ROOT / "port_mounts/port-archives/lyra-starter-game"
PLAYLIST = "DA_Convolution_ControlPoint"
MODE = "B_LyraShooterGame_ControlPoints"
PAWN = "HeroData_ShooterGame"
AWARDS = "AbilitySet_ShooterHero"
CAMERA = "CM_ThirdPerson"
INPUT = "InputData_Hero"
VOLUME = "B_ControlPointVolume"
SCORE = "B_ControlPointScoring"
TEAMS = "B_TeamSetup_TwoTeams"
JUMP = "GA_Hero_Jump"
DASH = "GA_Hero_Dash"
COOLDOWN = "GE_HeroDash_Cooldown"
PACKAGES = {PLAYLIST, MODE, PAWN, AWARDS, CAMERA, INPUT, VOLUME, SCORE, TEAMS,
            JUMP, DASH, COOLDOWN}
MAPPINGS = {"Move":"Move", "Look.Mouse":"Look_Mouse", "Look.Stick":"Look_Stick",
            "Crouch":"Crouch", "AutoRun":"AutoRun", "Jump":"Jump", "Ability.Dash":"Ability_Dash"}


def load():
    return load_selected(DOC, VAULT, PACKAGES)[1]


def imported(package, index):
    require(-len(package["imports"]) <= index < 0, "bad import")
    return package["imports"][-index-1][3]


def primary(package):
    return values(one(o for o in package["objects"] if o["class"] == package["primary"]))


def ticks(seconds):
    count = round(60*seconds)
    require(count > 0 and math.isclose(count, 60*seconds, abs_tol=.0001), "subframe duration")
    return count


def roster(g):
    playlist = primary(g[PLAYLIST])
    require(values(playlist["ExperienceID"])["PrimaryAssetName"] == MODE, "playlist link")
    mode = defaults(g[MODE], MODE)
    require(imported(g[MODE], mode["DefaultPawnData"]) == PAWN, "pawn link")
    action = one(o for o in g[MODE]["objects"] if o["class"] == "GameFeatureAction_AddComponents")
    require(action["id"] in mode["Actions"], "component action")
    components = {values(c)["ComponentClass"][0].split(".")[-1] for c in
                  values(action)["ComponentList"] if values(c)["bServerComponent"]}
    require({TEAMS+"_C", SCORE+"_C"} <= components, "objective components")
    teams = defaults(g[TEAMS], TEAMS)["TeamsToCreate"]
    require([i for i, _ in teams] == [1,2], "team ids")
    pawn = primary(g[PAWN])
    require(imported(g[PAWN], pawn["DefaultCameraMode"]) == CAMERA+"_C"
            and imported(g[PAWN], pawn["InputConfig"]) == INPUT
            and [imported(g[PAWN], x) for x in pawn["AbilitySets"]] == [AWARDS], "pawn profile")
    return len(teams)


def inputs(g):
    config = primary(g[INPUT])
    enabled = 0
    for key in ("NativeInputActions","AbilityInputActions"):
        for binding in config[key]:
            b = values(binding)
            tag = b["InputTag"]["tag"].removeprefix("InputTag.")
            if tag not in MAPPINGS:
                continue
            require(imported(g[INPUT], b["InputAction"]) == "IA_"+MAPPINGS[tag]
                    and (key == "AbilityInputActions") == (tag in ("Jump", "Ability.Dash")),
                    "binding role")
            bit = 1 << list(MAPPINGS).index(tag)
            require(not enabled & bit, "duplicate binding")
            enabled |= bit
    levels = []
    for tag, ability in [("InputTag.Jump", JUMP), ("InputTag.Ability.Dash", DASH)]:
        row = one(values(v) for v in primary(g[AWARDS])["GrantedGameplayAbilities"]
                  if values(v).get("InputTag",{}).get("tag") == tag)
        require(imported(g[AWARDS], row["Ability"]) == ability+"_C", "grant link")
        levels.append(row["AbilityLevel"])
    require(enabled == (1 << len(MAPPINGS))-1, "missing controls")
    return enabled, levels


def score_rules(package):
    graph = nodes(package, "EventGraph")
    var = lambda n: values(values(n).get("VariableReference", {})).get("MemberName")
    setter = one(o for o in graph.values() if o["class"]=="K2Node_VariableSet" and var(o)=="TargetScore")
    select = linked(graph, setter, "TargetScore")
    compare = linked(graph, select, "bPickA")
    count = linked(graph, compare, "A")
    actors = linked(graph, count, "TargetArray")
    require([function(o) for o in [select, compare, count, actors]] ==
            ["SelectInt","Greater_IntInt","Array_Length","GetAllActorsOfClass"] and
            imported(package, pin(actors, "ActorClass")["default_object"])=="LyraCharacter",
            "population comparison")
    timer = one(o for o in graph.values() if function(o)=="K2_SetTimer"
                and literal(o, "FunctionName")=="Scoring")
    require(var(linked(graph, timer, "Time")) == "DelayBetweenScoring" and
            literal(timer,"bLooping")=="true", "score cadence")
    add = one(o for o in graph.values() if function(o)=="AddTeamTagStack")
    check = nodes(package,"GetTeamScoreCP")
    win = one(o for o in check.values() if function(o)=="GreaterEqual_IntInt")
    require(var(linked(check, win, "B"))=="TargetScore" and
            function(linked(check, win, "A"))=="GetTeamTagStackCount", "victory")
    return [ticks(defaults(package, SCORE)["DelayBetweenScoring"]), int(literal(add,"StackCount")),
            int(literal(compare,"B")), int(literal(select,"B")), int(literal(select,"A"))]


def convert(g):
    teams = roster(g)
    mask, levels = inputs(g)
    goal = score_rules(g[SCORE])
    capture = ticks(defaults(g[VOLUME],VOLUME)["TimeRequiredForCapture"])
    dash = defaults(g[DASH],DASH)
    require(imported(g[DASH],dash["CooldownGameplayEffectClass"]) == COOLDOWN+"_C", "cooldown")
    effect = defaults(g[COOLDOWN],COOLDOWN)
    require(effect["DurationPolicy"].endswith("::HasDuration"), "duration policy")
    cooldown = ticks(values(values(effect["DurationMagnitude"])["ScalableFloatMagnitude"])["Value"])
    fan = defaults(g[CAMERA],CAMERA)["PenetrationAvoidanceFeelers"]
    data = bytearray(struct.pack("<8s5B9Hf", b"FPOBJ001",teams,mask,*levels,len(fan),capture,*goal,
                                ticks(dash["RootMotionDuration"]),ticks(dash["AbilityDuration"]),
                                cooldown, dash["Strength"]*.01))
    for item in fan:
        p = values(item)
        pitch, yaw, roll = p["AdjustmentRot"]
        require(roll == 0 and p["FramesUntilNextTrace"] == 0, "probe rotation")
        data.extend(struct.pack("<5fH", pitch, yaw, p["Extent"]*.01, p["WorldWeight"],
                                p["PawnWeight"], p["TraceInterval"]))
    counts = dict(verified_packages=len(g),teams=teams, movement_inputs=mask.bit_count(),
                  linked_grants=len(levels),camera_probes=len(fan),capture_ticks=capture,
                  score_ticks=goal[0],target_branches=2)
    return {"objectives.bin":bytes(data)}, counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    receipt(VAULT/"gameplay",DOC/"objectives.json","foreplay.objectives/1",
            *convert(load()),args.write)
