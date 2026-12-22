# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Read-only Unreal Editor 5.9 probe: list the MetaHuman parametric body
# constraint names, targets, ranges and active flags for the MC Tina character.
# Run with UnrealEditor-Cmd <project>.uproject -run=pythonscript -script=this -nullrhi -unattended.

import unreal, json, traceback

OUT = "/tmp/body_constraints_probe.json"

def main():
    character = unreal.load_asset("/Game/Tina/MC_Tina.MC_Tina")
    if character is None:
        raise RuntimeError("MC Tina asset not loaded")
    subsystem = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)
    opened_here = not subsystem.is_object_added_for_editing(character)
    if opened_here and not subsystem.try_add_object_to_edit(character):
        raise RuntimeError("could not add MC Tina for editing")
    try:
        rows = []
        for scale in (False, True):
            constraints = subsystem.get_body_constraints(character, scale)
            for c in constraints:
                rows.append({
                    "scaled": scale,
                    "name": str(c.get_editor_property("name")),
                    "is_active": bool(c.get_editor_property("is_active")),
                    "target": float(c.get_editor_property("target_measurement")),
                    "min": float(c.get_editor_property("min_measurement")),
                    "max": float(c.get_editor_property("max_measurement")),
                })
        with open(OUT, "w") as f:
            json.dump(rows, f, indent=1)
        unreal.log("BODY_CONSTRAINTS_PROBE count=%d" % len(rows))
    finally:
        if opened_here:
            subsystem.remove_object_to_edit(character)

try:
    main()
except Exception:
    unreal.log_error("BODY_CONSTRAINTS_PROBE failed:\n" + traceback.format_exc())
    with open(OUT, "w") as f:
        f.write("[]")
