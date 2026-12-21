// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

using UnrealBuildTool;

public class PersonaEyeBake : ModuleRules
{
    public PersonaEyeBake(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.NoPCHs;
        PrivateDependencyModuleNames.AddRange(new string[] {
            "Core", "CoreUObject", "Engine", "UnrealEd", "ImageCore",
            "MetaHumanCharacter", "MetaHumanCharacterEditor", "MetaHumanCharacterPaletteEditor",
            "TextureGraph", "TextureGraphEngine", "RenderCore"
        });
    }
}
