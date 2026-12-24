using UnrealBuildTool;

public class PersonaGroomAttachment : ModuleRules
{
    public PersonaGroomAttachment(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.NoPCHs;
        PrivateDependencyModuleNames.AddRange(new string[] {
            "Core", "CoreUObject", "Engine", "UnrealEd", "HairStrandsCore",
            "MetaHumanCharacter", "MetaHumanCharacterEditor", "RenderCore"
        });
    }
}
