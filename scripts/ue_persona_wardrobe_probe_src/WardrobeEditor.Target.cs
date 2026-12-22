using UnrealBuildTool;
public class WardrobeEditorTarget : TargetRules
{
    public WardrobeEditorTarget(TargetInfo Target) : base(Target)
    {
        Type = TargetType.Editor;
        DefaultBuildSettings = BuildSettingsVersion.Latest;
        IncludeOrderVersion = EngineIncludeOrderVersion.Latest;
        ExtraModuleNames.Add("WardrobeProbe");
    }
}
