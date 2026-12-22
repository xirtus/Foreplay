#include "WardrobeProbe.h"

#include "ReferenceSkeleton.h"
#include "ChaosClothAsset/CollectionClothFacade.h"
#include "ChaosClothAsset/CollectionClothRenderPatternFacade.h"
#include "ChaosOutfitAsset/OutfitAsset.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/Texture2D.h"
#include "Materials/MaterialInterface.h"
#include "MetaHumanCharacter.h"
#include "MetaHumanCharacterEditorSubsystem.h"
#include "MetaHumanCollection.h"
#include "MetaHumanDefaultPipelineBase.h"
#include "MetaHumanInstance.h"
#include "MetaHumanGeometryRemoval.h"
#include "Rendering/SkeletalMeshLODModel.h"
#include "Rendering/SkeletalMeshModel.h"
#include "Misc/FileHelper.h"
#include "Misc/Parse.h"
#include "Modules/ModuleManager.h"

IMPLEMENT_MODULE(FDefaultModuleImpl, WardrobeProbe)

static bool WriteMaskDecision(
    const USkeletalMesh& Mesh, 
    const UE::MetaHuman::GeometryRemoval::FHiddenFaceMapTexture& Mask,
    const FString& OutputPath)
{
    using namespace UE::MetaHuman::GeometryRemoval;
    const FSkeletalMeshModel* Imported = Mesh.GetImportedModel();
    if (!Imported || Imported->LODModels.IsEmpty() || !Mask.Texture)
    {
        return false;
    }
    TArray<FHiddenFaceMapImage> Images;
    FText Error;
    if (!TryConvertHiddenFaceMapTexturesToImages(MakeArrayView(&Mask, 1), Images, Error) ||
        Images.Num() != 1)
    {
        return false;
    }
    const auto& Image = Images[0].Image;
    const auto& LOD = Imported->LODModels[0];
    TArray<FSoftSkinVertex> Vertices;
    LOD.GetVertices(Vertices);
    FString Output = FString::Printf(TEXT("mesh\t%s\t%d\t%d\n"), *Mesh.GetPathName(), Vertices.Num(), LOD.IndexBuffer.Num()/3);
    for (const FSoftSkinVertex& Vertex : Vertices)
    {
        const FVector2f UV = Vertex.UVs[0];
        const FIntVector2 Pixel = GetHiddenFaceMapPixelForUV(UV, Image.SizeX, Image.SizeY);
        const float Weight = ComputeShrinkWeight(SampleHiddenFaceMap(Image, Pixel.X, Pixel.Y),
            Mask.Settings.MaxCullValue, Mask.Settings.MinKeepValue);
        const FVector3f P = Vertex.Position;
        Output += FString::Printf(TEXT("point\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\n"), P.X, P.Y, P.Z, UV.X, UV.Y, Weight);
    }
    for (int32 Begin = 0; Begin < LOD.IndexBuffer.Num(); Begin += 3)
    {
        const uint32 A = LOD.IndexBuffer[Begin];
        const uint32 B = LOD.IndexBuffer[Begin+1];
        const uint32 C = LOD.IndexBuffer[Begin+2];
        const bool Hidden = ShouldHideTriangle(Vertices[A].UVs[0], Vertices[B].UVs[0], Vertices[C].UVs[0],
            Image, Mask.Settings.MaxCullValue);
        Output += FString::Printf(TEXT("triangle\t%u\t%u\t%u\t%d\n"), A, B, C, Hidden ? 1 : 0);
    }
    return FFileHelper::SaveStringToFile(Output, *OutputPath, FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
}

int32 UWardrobeProbeCommandlet::Main(const FString& Params)
{
    FString OutputPath;
    FString MaskOutput;
    FParse::Value(*Params, TEXT("MaskOutput="), MaskOutput);
    FParse::Value(*Params, TEXT("WardrobeOutput="), OutputPath);
    UMetaHumanCharacter* Character = LoadObject<UMetaHumanCharacter>(nullptr, TEXT("/Game/Tina/MC_Tina.MC_Tina"));
    UMetaHumanCharacterEditorSubsystem* Editor = UMetaHumanCharacterEditorSubsystem::Get();
    if (OutputPath.IsEmpty() || !Character || !Editor || !Editor->TryAddObjectToEdit(Character))
    {
        UE_LOG(LogTemp, Error, TEXT("Wardrobe probe could not register Creator character"));
        return 1;
    }
    UE_LOG(LogTemp, Display, TEXT("Wardrobe probe running native Creator preview assembly"));
    Editor->RunCharacterEditorPipelineForPreview(Character);
    UMetaHumanCollection* Collection = Editor->GetPreviewCollection(Character);
    UMetaHumanInstance* Instance = Collection ? static_cast<UMetaHumanInstance*>(Collection->GetMutableDefaultInstance()) : nullptr;
    const FInstancedStruct* Struct = Instance ? &Instance->GetExistingAssemblyOutput() : nullptr;
    const FMetaHumanDefaultAssemblyOutput* Assembly = Struct ? Struct->GetPtr<FMetaHumanDefaultAssemblyOutput>() : nullptr;
    if (!Assembly)
    {
        UE_LOG(LogTemp, Error, TEXT("Wardrobe probe found no default preview assembly"));
        return 2;
    }
    if (!MaskOutput.IsEmpty())
    {
        const auto* Top = Assembly->ClothData.FindByPredicate([](const FMetaHumanOutfitPipelineAssemblyOutput& Item)
        {
            return Item.BodyHiddenFaceMap.Texture && Item.HeadHiddenFaceMap.Texture;
        });
        if (!Top || !Assembly->BodyMesh || !Assembly->FaceMesh || 
            !WriteMaskDecision(*Assembly->BodyMesh, Top->BodyHiddenFaceMap, MaskOutput + TEXT(".body.tsv")) ||
            !WriteMaskDecision(*Assembly->FaceMesh, Top->HeadHiddenFaceMap, MaskOutput + TEXT(".head.tsv")))
        {
            return 5;
        }
    }
    FString Output = FString::Printf(TEXT("character\t%s\nbody\t%s\ncloth-count\t%d\n"), *Character->GetPathName(),
        *GetPathNameSafe(Assembly->BodyMesh), Assembly->ClothData.Num());
    int32 ClothIndex = 0;
    for (const FMetaHumanOutfitPipelineAssemblyOutput& OutfitData : Assembly->ClothData)
    {
        UChaosClothAssetBase* Cloth = OutfitData.Outfit;
        Output += FString::Printf(TEXT("outfit\t%d\t%s\t%s\n"), ClothIndex++,
            *GetPathNameSafe(OutfitData.Outfit), *GetPathNameSafe(OutfitData.OutfitMesh));
        for (const auto& Override : OutfitData.OverrideMaterials)
        {
            Output += FString::Printf(TEXT("override\t%s\t%s\n"), *Override.Key.ToString(), *GetPathNameSafe(Override.Value));
        }
        for (const auto* Mask : { &OutfitData.BodyHiddenFaceMap, &OutfitData.HeadHiddenFaceMap })
        {
            Output += FString::Printf(TEXT("hidden-mask\t%s\t%s\t%.9g\t%.9g\t%.9g\n"),
                Mask == &OutfitData.BodyHiddenFaceMap ? TEXT("body") : TEXT("head"),
                *GetPathNameSafe(Mask->Texture.Get()), Mask->Settings.MaxCullValue, Mask->Settings.MinKeepValue, Mask->Settings.MaxShrinkDistance);
        }
        if (!Cloth)
        {
            continue;
        }
        const FReferenceSkeleton& Skeleton = Cloth->GetRefSkeleton();
        TArray<FTransform> WorldJoints;
        WorldJoints.Reserve(Skeleton.GetNum());
        for (int32 Bone = 0; Bone < Skeleton.GetNum(); ++Bone)
        {
            const int32 Parent = Skeleton.GetParentIndex(Bone);
            const FTransform Local = Skeleton.GetRefBonePose()[Bone];
            WorldJoints.Add(Parent < 0 ? Local : Local * WorldJoints[Parent]);
            const FVector Position = WorldJoints.Last().GetLocation();
            Output += FString::Printf(TEXT("joint\t%d\t%s\t%.9g\t%.9g\t%.9g\n"), Bone, *Skeleton.GetBoneName(Bone).ToString(), Position.X, Position.Y, Position.Z);
        }
        for (int32 Model = 0; Model < Cloth->GetNumClothSimulationModels(); ++Model)
        {
            const auto& Collections = Cloth->GetCollections(Model);
            if (Collections.IsEmpty())
            {
                continue;
            }
            const UE::Chaos::ClothAsset::FCollectionClothConstFacade Facade(Collections[0]);
            const auto Positions = Facade.GetRenderPosition();
            const auto Normals = Facade.GetRenderNormal();
            const auto Uvs = Facade.GetRenderUVs();
            const auto Bones = Facade.GetRenderBoneIndices();
            const auto Weights = Facade.GetRenderBoneWeights();
            const auto Triangles = Facade.GetRenderIndices();
            Output += FString::Printf(TEXT("model\t%d\t%s\t%d\t%d\n"), Model, *Cloth->GetClothSimulationModelName(Model).ToString(), Positions.Num(), Triangles.Num());
            for (int32 Pattern = 0; Pattern < Facade.GetNumRenderPatterns(); ++Pattern)
            {
                const auto Entry = Facade.GetRenderPattern(Pattern);
                Output += FString::Printf(TEXT("pattern\t%d\t%s\n"), Pattern, *Entry.GetRenderMaterialPathName());
            }
            for (int32 Index = 0; Index < Positions.Num(); ++Index)
            {
                const FVector3f P = Positions[Index];
                const FVector3f N = Normals[Index];
                Output += FString::Printf(TEXT("point\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%d"), P.X,P.Y,P.Z,N.X,N.Y,N.Z,Uvs[Index].Num());
                for (const FVector2f& UV : Uvs[Index])
                {
                    Output += FString::Printf(TEXT("\t%.9g\t%.9g"), UV.X, UV.Y);
                }
                for (int32 Influence = 0; Influence < Bones[Index].Num(); ++Influence)
                {
                    Output += FString::Printf(TEXT("\t%d\t%.9g"), Bones[Index][Influence], Weights[Index][Influence]);
                }
                Output += TEXT("\n");
            }
            for (const FIntVector3& Triangle : Triangles)
            {
                Output += FString::Printf(TEXT("triangle\t%d\t%d\t%d\n"), Triangle.X, Triangle.Y, Triangle.Z);
            }
        }
    }
    if (!FFileHelper::SaveStringToFile(Output, *OutputPath, FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM))
    {
        return 3;
    }
    const int32 Count = Assembly->ClothData.Num();
    Editor->RemoveObjectToEdit(Character);
    return Count == 2 ? 0 : 4;
}
