using UnrealBuildTool;
using System.Collections.Generic;

public class mc_tinaEditorTarget : TargetRules
{
    public mc_tinaEditorTarget(TargetInfo Target) : base(Target)
    {
        Type = TargetType.Editor;
        DefaultBuildSettings = BuildSettingsVersion.V8;
        IncludeOrderVersion = EngineIncludeOrderVersion.Unreal5_9;
        ExtraModuleNames.Add("GroomCppProbe");
        ExtraModuleNames.Add("ClothCppProbe");
        ExtraModuleNames.Add("MetaHumanVisualProbe");
    }
}
