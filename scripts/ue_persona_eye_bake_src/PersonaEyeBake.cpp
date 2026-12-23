// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "PersonaEyeBake.h"

#include "Algo/Find.h"
#include "Blueprint/TG_AsyncExportTask.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/Texture2D.h"
#include "TG_Material.h"
#include "ImageUtils.h"
#include "ImageCore.h"
#include "HAL/FileManager.h"
#include "HAL/IConsoleManager.h"
#include "Materials/MaterialInstance.h"
#include "Materials/MaterialInstanceConstant.h"
#include "MetaHumanCharacter.h"
#include "MetaHumanCharacterEditorSubsystem.h"
#include "MetaHumanCharacterPaletteUnpackHelpers.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Modules/ModuleManager.h"
#include "TextureGraph.h"
#include "TextureGraphEngine.h"
#include "TG_Graph.h"

IMPLEMENT_MODULE(FDefaultModuleImpl, PersonaEyeBake)

namespace
{
bool BakeEye(const FSkeletalMaterial& Slot, const FString& SavePath, const int32 Side)
{
    auto* SourceMaterial = Cast<UMaterialInstance>(Slot.MaterialInterface);
    auto* SourceGraph = LoadObject<UTextureGraphInstance>(
        nullptr, TEXT("/MetaHumanCharacter/TextureGraphs/TGI_Eye_Sclera_sRGB.TGI_Eye_Sclera_sRGB"));
    if (!SourceMaterial || !SourceGraph || IFileManager::Get().FileExists(*SavePath))
    {
        return false;
    }
    auto* Graph = DuplicateObject<UTextureGraphInstance>(SourceGraph, GetTransientPackage());
    auto* Material = UE::MetaHuman::PaletteUnpackHelpers::CreateMaterialInstanceCopy(SourceMaterial, Graph);
    auto* MaterialInput = Graph->InputParams.VarArguments.Find(TEXT("Material"));
    auto* ScleraOnly = Graph->InputParams.VarArguments.Find(TEXT("BakeSclera"));
    if (!MaterialInput || !ScleraOnly)
    {
        return false;
    }

    FTG_Material MaterialValue;
    MaterialValue.SetMaterial(Material);
    MaterialInput->Var.SetAs(MaterialValue);
    ScleraOnly->Var.SetAs(false);

    for (auto& Entry : Graph->OutputSettingsMap)
    {
        const auto Pin = FTG_Id(Entry.Key.NodeIdx(), 3);
        FName Label = Graph->Graph()->GetParamName(Pin);
        if (Label.IsNone())
        {
            Label = Entry.Value.OutputName;
        }
        Entry.Value.FolderPath = TEXT("/Temp/PersonaAuthoredEyes");
        Entry.Value.BaseName = *FString::Printf(TEXT("T_Persona_Eye_%d_%s"), Side, *Label.ToString());
        if (Label == TEXT("Out_BaseColor"))
        {
            const FString TextureName = Entry.Value.BaseName.ToString();
            const FString AssetPath = FString::Printf(
                TEXT("/Temp/PersonaAuthoredEyes/%s.%s"), *TextureName, *TextureName);
            UTG_AsyncExportTask::TG_AsyncExportTask(Graph, true, false, false, true)->ActivateBlocking(nullptr);
            UTexture2D* Texture = LoadObject<UTexture2D>(nullptr, *AssetPath);
            FImage Image;
            if (!Texture || !FImageUtils::GetTexture2DSourceImage(Texture, Image))
            {
                return false;
            }
            UE_LOG(LogTemp, Display, TEXT("Persona authored eye %d from %s -> %dx%d"),
                Side, *SourceMaterial->GetPathName(), Image.SizeX, Image.SizeY);
            return FImageUtils::SaveImageAutoFormat(*SavePath, Image);
        }
    }
    return false;
}
}

int32 UPersonaEyeBakeCommandlet::Main(const FString& Params)
{
    IConsoleVariable* TextureGraphPermission = IConsoleManager::Get().FindConsoleVariable(TEXT("TextureGraph.AllowCommandlets"));
    if (!TextureGraphPermission || !TextureGraphEngine::GetInstance() || !FApp::CanEverRender())
    {
        UE_LOG(LogTemp, Error, TEXT("Texture Graph requires its editor module and a rendering RHI"));
        return 1;
    }
    TextureGraphPermission->Set(1, ECVF_SetByCode);
    TextureGraphEngine::Update(0);
    TextureGraphEngine::SetRunEngine();
    if (!TextureGraphEngine::GetBlobber())
    {
        UE_LOG(LogTemp, Error, TEXT("Official Texture Graph commandlet mode did not initialise"));
        return 1;
    }
    UE_LOG(LogTemp, Display, TEXT("Official Texture Graph commandlet mode is ready"));
    FString CharacterPath, Folder;
    FParse::Value(*Params, TEXT("Character="), CharacterPath);
    FParse::Value(*Params, TEXT("Out="), Folder);
    auto* Character = LoadObject<UMetaHumanCharacter>(nullptr, *CharacterPath);
    auto* Editor = UMetaHumanCharacterEditorSubsystem::Get();
    FMetaHumanCharacterPreviewAssets Preview;
    if (!FPaths::DirectoryExists(Folder) || !Character || !Editor ||
        !Editor->TryAddObjectToEdit(Character) ||
        !Editor->TryGetCharacterPreviewAssets(Character, Preview) || !Preview.FaceMesh)
    {
        UE_LOG(LogTemp, Error, TEXT("Authored preview face is unavailable"));
        return 1;
    }
    const auto& Materials = Preview.FaceMesh->GetMaterials();
    auto* Left = Algo::FindBy(Materials, FName(TEXT("eyeLeft_shader_shader")), &FSkeletalMaterial::MaterialSlotName);
    auto* Right = Algo::FindBy(Materials, FName(TEXT("eyeRight_shader_shader")), &FSkeletalMaterial::MaterialSlotName);
    if (!Left || !Right || !BakeEye(*Left, Folder / TEXT("Eye Left - Authored Base Color.png"), 0) ||
        !BakeEye(*Right, Folder / TEXT("Eye Right - Authored Base Color.png"), 1))
    {
        UE_LOG(LogTemp, Error, TEXT("Failed to bake the authored eye Texture Graph"));
        return 1;
    }
    return 0;
}
