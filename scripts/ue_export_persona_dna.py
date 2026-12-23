# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Run inside Unreal Editor with the MetaHuman Character plugin enabled.

Set PERSONA_UE_CHARACTER to a MetaHumanCharacter asset object path and
PERSONA_UE_DNA_OUTPUT to a new folder before starting Unreal.
"""

from pathlib import Path
from shutil import copyfile
import os

import unreal


def main():
    character_path = os.environ["PERSONA_UE_CHARACTER"]
    output = Path(os.environ["PERSONA_UE_DNA_OUTPUT"]).expanduser().resolve()
    character = unreal.load_asset(character_path)
    if not isinstance(character, unreal.MetaHumanCharacter):
        raise ValueError(f"Choose a MetaHuman Character asset: {character_path}")
    output.mkdir()
    subsystem = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)
    opened_here = not subsystem.is_object_added_for_editing(character)
    if opened_here and not subsystem.try_add_object_to_edit(character):
        raise RuntimeError("Unreal could not prepare the character's editable body state")
    try:
        params = unreal.MetaHumanDNAExportParams()
        params.external_path = str(output)
        params.dna_head = True
        params.dna_body = True
        unreal.MetaHumanCharacterExportBlueprintLibrary.export_dna(character, params)
        name = character.get_name()
        sources = [output / f"{name}_{part}.dna" for part in ("Head", "Body")]
        if not all(path.is_file() and path.stat().st_size for path in sources):
            raise RuntimeError("Unreal did not export both DNA parts. Check its MetaHuman message log.")
        for part, source in zip(("head", "body"), sources, strict=True):
            copyfile(source, output / f"{part}.dna")
        unreal.log(f"Persona DNA export saved to {output}")
    finally:
        if opened_here:
            subsystem.remove_object_to_edit(character)


main()
