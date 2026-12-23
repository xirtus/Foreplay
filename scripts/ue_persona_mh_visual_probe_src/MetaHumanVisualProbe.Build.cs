using UnrealBuildTool;

public class MetaHumanVisualProbe : ModuleRules
{
    public MetaHumanVisualProbe(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PrivateDependencyModuleNames.AddRange(new string[] {
            "Core",
            "CoreUObject",
            "Engine",
            "UnrealEd",
            "MetaHumanCharacter",
            "MetaHumanCharacterEditor",
            "MetaHumanCharacterPaletteEditor",
            "MetaHumanDefaultEditorPipeline",
            "HairStrandsCore",
            "RenderCore",
            "Renderer",
            "RHI",
            "ImageCore"
        });
    }
}
