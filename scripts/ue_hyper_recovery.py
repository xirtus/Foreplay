#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Check BP_State_Effect timer branches and mount the active recovery policy."""
import argparse
import gzip
import hashlib
import json

from ue_city_properties import require
from ue_hyper_exhibit import verified_packages
from ue_hyper_items import data
from ue_hyper_ping import member, pin
from ue_motion_mount import write


def cook():
    root, sha, packages = verified_packages(("BP_State_Effect", "AC_CH_Farming_Abstract",
                                            "AC_CH_Fishing_Abstract", "BP_Equipment_Fishing"))
    graph = {o["id"]: o for o in packages["BP_State_Effect"]["objects"]}
    for i, member_name in [(131, "K2_ClearAndInvalidateTimerHandle"),
                           (133, "Start Auto Recover Timer"),
                           (220, "Event server: Add or Remove State Effect"), (143, "Start Auto Recover Timer"), (201, "Less_DoubleDouble"),
                           (206, "RandomFloatInRange"), (202, "K2_SetTimerDelegate"),
                           (204, "Initialize Remove Effect"), (546, "Saved Recover Timer"),
                           (552, "Spawned From Save")]:
        require(member(graph[i]) == member_name, member_name)
    for i, name, target in [
            (105, "Hasaautorecoverchance", 304), (304, "then", 143),
            (115, "Chanceforautorecover", 407), (201, "A", 206), (201, "B", 407),
            (115, "Timetoautorecover", 468), (468, "Index", 201),
            (115, "Recoversautomaticlyafterthistimeifautorecoverwasnotsuceeded", 408),
            (468, "Option 0", 408), (468, "Option 1", 115), (468, "ReturnValue", 409),
            (469, "Option 0", 409), (469, "Option 1", 546), (469, "Index", 552),
            (202, "Time", 469), (202, "Delegate", 255), (255, "then", 204),
            (131, "then", 133), (123, "Onremovedactivatetheseeffects", 455),
            (455, "LoopBody", 220), (455, "Array Element", 415), (415, "OutputPin", 416),
            (220, "State Effect", 416)]:
        p, = [p for p in graph[i]["pins"] if p["name"].split("_")[0] == name]
        require(target in [t for t, _ in p["links"]], f"timer {i}/{name}")
    for i, name, expected in [(206, "Min", "0.0"), (206, "Max", "1.000000"),
                              (202, "bLooping", "false")]:
        p = pin(graph[i], name)
        require(not p["links"] and p["default"] == expected, name)
    raw = gzip.decompress((root / "properties/tables.json.gz").read_bytes())
    book = json.loads((root / "items.json").read_bytes())
    require(hashlib.sha256(raw).hexdigest() == book["tables_sha256"]
            and book["property_sha256"] == sha, "item revision")
    tables = json.loads(raw)
    def count(blueprint, kind):
        return sum(o["class"] == kind for o in packages[blueprint]["objects"])
    require(count("AC_CH_Farming_Abstract", "K2Node_CustomEvent") == 5
            and count("AC_CH_Farming_Abstract", "K2Node_CallFunction") == 0
            and count("AC_CH_Fishing_Abstract", "K2Node_CallFunction") == 2
            and count("BP_Equipment_Fishing", "K2Node_CallFunction") == 3
            and [len(t["rows"]) for t in tables if t["schema"] == "F_Plant"] == [0]
            and not any(t["schema"] == "F_Fish" for t in tables), "recheck extension scope")
    effects = [data(r) for t in tables if t["schema"] == "F_State_Effects"
               for r in t["rows"].values()]
    row, = [r for r in effects if r.get("Hasaautorecoverchance")]
    require(len(effects) == 32 and row["EffectState"]["tag"] == "State Effect.Bleeding"
            and (row["IntervalDamage"], row["IntervalDamageInterval"]) == (2, 5)
            and (row["Chanceforautorecover"], row["Timetoautorecover"],
                 row["Recoversautomaticlyafterthistimeifautorecoverwasnotsuceeded"]) == (0.75, 10, 120),
            "recheck recovery clock")
    return root, dict(version=1, property_sha256=sha, tag=row["EffectState"]["tag"],
                      chance=row["Chanceforautorecover"], early=row["Timetoautorecover"] * 120,
                      late=row["Recoversautomaticlyafterthistimeifautorecoverwasnotsuceeded"] * 120)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    root, policy = cook()
    for k in ("early", "late"):
        require(policy[k] == int(policy[k]), "fractional tick")
        policy[k] = int(policy[k])
    output = root / "recovery.json"
    payload = json.dumps(policy, separators=(",", ":")).encode()
    if not args.verify:
        write(output, payload)
    require(output.read_bytes() == payload, "stale recovery data")
    print("One enabled recovery timer", policy["chance"], policy["early"], policy["late"])
