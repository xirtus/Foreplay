using UnrealBuildTool;

public class GroomCppProbe : ModuleRules
{
    public GroomCppProbe(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PrivateDependencyModuleNames.AddRange(new string[] {
            "Core",
            "CoreUObject",
            "Engine",
            "HairStrandsCore",
            "RHI",
            "RenderCore",
            "ImageCore"
        });
    }
}
