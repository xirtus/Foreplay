using UnrealBuildTool;

public class ClothCppProbe : ModuleRules
{
    public ClothCppProbe(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PrivateDependencyModuleNames.AddRange(new string[] {
            "Core",
            "CoreUObject",
            "Engine",
            "ChaosClothAssetEngine",
            "ChaosClothAsset",
            "ChaosOutfitAssetEngine"
        });
    }
}
