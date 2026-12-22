using UnrealBuildTool;
public class WardrobeProbe : ModuleRules
{
    public WardrobeProbe(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PrivateDependencyModuleNames.AddRange(new[] {
            "Core", "CoreUObject", "Engine", "UnrealEd", "MetaHumanCharacter",
            "MetaHumanCharacterEditor", "MetaHumanCharacterPalette", "MetaHumanDefaultPipeline",
            "ChaosClothAssetEngine", "ChaosClothAsset", "ChaosOutfitAssetEngine"
        });
    }
}
