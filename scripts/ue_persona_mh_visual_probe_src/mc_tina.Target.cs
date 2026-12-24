using UnrealBuildTool;
using System.Collections.Generic;

public class mc_tinaTarget : TargetRules
{
    public mc_tinaTarget(TargetInfo Target) : base(Target)
    {
        Type = TargetType.Game;
        DefaultBuildSettings = BuildSettingsVersion.V8;
        IncludeOrderVersion = EngineIncludeOrderVersion.Unreal5_9;
        ExtraModuleNames.Add("GroomCppProbe");
        ExtraModuleNames.Add("ClothCppProbe");
        ExtraModuleNames.Add("MetaHumanVisualProbe");
    }
}
