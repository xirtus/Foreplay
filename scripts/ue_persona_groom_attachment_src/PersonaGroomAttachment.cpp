// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "PersonaGroomAttachment.h"

#include "Engine/SkeletalMesh.h"
#include "GroomAsset.h"
#include "GroomBindingAsset.h"
#include "GroomBindingBuilder.h"
#include "GroomBindingCompiler.h"
#include "HairAttributes.h"
#include "HairDescription.h"
#include "HairStrandsDatas.h"
#include "HAL/FileManager.h"
#include "MetaHumanCharacter.h"
#include "MetaHumanCharacterEditorSubsystem.h"
#include "Misc/EngineVersion.h"
#include "Misc/FileHelper.h"
#include "Misc/Parse.h"
#include "Modules/ModuleManager.h"
#include "Rendering/SkeletalMeshRenderData.h"
#include "Serialization/MemoryWriter.h"
#include "SkinnedAssetCompiler.h"

IMPLEMENT_MODULE(FDefaultModuleImpl, PersonaGroomAttachment);
DEFINE_LOG_CATEGORY_STATIC(LogPersonaGroomAttachment, Display, All);

namespace
{
struct FSourceRoot
{
    uint32 Strand;
    FVector3f Position;
};

struct FSourceRoots
{
    TArray<FSourceRoot> Render;
    TArray<FSourceRoot> Guides;
};

bool ReadRoots(UGroomAsset& Groom, FSourceRoots& Out)
{
    const FHairDescription Description = Groom.LoadHairDescription(EHairDescriptionType::Source);
    if (!Description.IsValid())
    {
        return false;
    }
    const auto Vertices = Description.VertexAttributes().GetAttributesRef<FVector3f>(HairAttribute::Vertex::Position);
    const auto Counts = Description.StrandAttributes().GetAttributesRef<int32>(HairAttribute::Strand::VertexCount);
    const auto Guides = Description.StrandAttributes().GetAttributesRef<int32>(HairAttribute::Strand::Guide);
    if (!Vertices.IsValid() || !Counts.IsValid() || !Guides.IsValid()
        || Groom.GetHairGroupsInfo().Num() != 1)
    {
        return false;
    }
    int32 Cursor = 0;
    for (int32 Strand = 0; Strand < Description.GetNumStrands(); ++Strand)
    {
        const int32 Count = Counts[FStrandID(Strand)];
        if (Count < 2 || Cursor + Count > Description.GetNumVertices())
        {
            return false;
        }
        TArray<FSourceRoot>& Sequence = Guides[FStrandID(Strand)] == 1 ? Out.Guides : Out.Render;
        Sequence.Add({static_cast<uint32>(Strand), Vertices[FVertexID(Cursor)]});
        Cursor += Count;
    }
    return Cursor == Description.GetNumVertices();
}

void WriteVec(FArchive& Output, FVector3f Value)
{
    Output << Value.X << Value.Y << Value.Z;
}

bool WriteGroup(
    FArchive& Output, const FHairStrandsRootBulkData& Bulk, TArray<FSourceRoot> SourceRoots,
    const FSkeletalMeshLODRenderData& Mesh, bool bRender)
{
    if (!Bulk.Data.RootToUniqueTriangleIndexBuffer.IsBulkDataLoaded()
        || !Bulk.Data.RootBarycentricBuffer.IsBulkDataLoaded()
        || !Bulk.Data.RestUniqueTrianglePositionBuffer.IsBulkDataLoaded()
        || !Bulk.Data.UniqueTriangleIndexBuffer.IsBulkDataLoaded())
    {
        return false;
    }
    FHairStrandsRootData Roots;
    FGroomBindingBuilder::GetRootData(Roots, Bulk);
    uint32 RootCount = Roots.RootToUniqueTriangleIndexBuffer.Num();
    uint32 TriangleCount = Roots.UniqueTriangleIndexBuffer.Num();
    if (RootCount == 0 || RootCount != static_cast<uint32>(SourceRoots.Num())
        || RootCount != static_cast<uint32>(Roots.RootBarycentricBuffer.Num())
        || TriangleCount == 0 || 3 * TriangleCount != static_cast<uint32>(Roots.RestUniqueTrianglePositionBuffer.Num()))
    {
        return false;
    }
    constexpr uint32 ShuffledCurves = 0x80;
    if (bRender && (Bulk.Header.Flags & ShuffledCurves) != 0)
    {
        FRandomStream Random(0xdeedbeed);
        for (int32 Index = 0; Index < SourceRoots.Num(); ++Index)
        {
            SourceRoots.Swap(Index, Random.RandRange(0, SourceRoots.Num() - 1));
        }
    }
    Output << RootCount << TriangleCount;
    const auto* Indices = Mesh.MultiSizeIndexContainer.GetIndexBuffer();
    if (!Indices)
    {
        return false;
    }
    for (uint32 Encoded : Roots.UniqueTriangleIndexBuffer)
    {
        const uint32 Section = Encoded >> 24;
        const uint32 Triangle = Encoded & 0xFFFFFF;
        if (!Mesh.RenderSections.IsValidIndex(Section) || Triangle >= Mesh.RenderSections[Section].NumTriangles)
        {
            return false;
        }
        Output << Encoded;
        for (uint32 Corner = 0; Corner < 3; ++Corner)
        {
            const uint32 Offset = Mesh.RenderSections[Section].BaseIndex + 3 * Triangle + Corner;
            if (Offset >= static_cast<uint32>(Indices->Num()))
            {
                return false;
            }
            uint32 Vertex = Indices->Get(Offset);
            if (Vertex >= Mesh.GetNumVertices())
            {
                return false;
            }
            Output << Vertex;
            WriteVec(Output, Mesh.StaticVertexBuffers.PositionVertexBuffer.VertexPosition(Vertex));
            FVector2f UV = Mesh.StaticVertexBuffers.StaticMeshVertexBuffer.GetVertexUV(Vertex, 0);
            Output << UV.X << UV.Y;
        }
    }
    for (const FVector4f& Corner : Roots.RestUniqueTrianglePositionBuffer)
    {
        WriteVec(Output, FVector3f(Corner.X, Corner.Y, Corner.Z));
    }
    for (uint32 Index = 0; Index < RootCount; ++Index)
    {
        uint32 Triangle = Roots.RootToUniqueTriangleIndexBuffer[Index];
        uint32 Packed = Roots.RootBarycentricBuffer[Index];
        if (Triangle >= TriangleCount)
        {
            return false;
        }
        FFloat16 U;
        FFloat16 V;
        U.Encoded = Packed & 0xFFFF;
        V.Encoded = Packed >> 16;
        const FVector3f Barycentric(float(U), float(V), 1.0f - float(U) - float(V));
        const auto& Rest = Roots.RestUniqueTrianglePositionBuffer;
        const FVector3f A(Rest[3 * Triangle]);
        const FVector3f B(Rest[3 * Triangle + 1]);
        const FVector3f C(Rest[3 * Triangle + 2]);
        const FVector3f Bound = A * Barycentric.X + B * Barycentric.Y + C * Barycentric.Z;
        const FVector3f Root = SourceRoots[Index].Position;
        uint32 OriginalStrand = SourceRoots[Index].Strand;
        Output << OriginalStrand << Triangle << Packed;
        WriteVec(Output, Root);
        WriteVec(Output, Root - Bound);
    }
    return !Output.IsError();
}
}

int32 UPersonaGroomAttachmentCommandlet::Main(const FString& Params)
{
    FString BindingPath;
    FString CharacterPath;
    FString OutputPath;
    FParse::Value(*Params, TEXT("Binding="), BindingPath);
    FParse::Value(*Params, TEXT("Character="), CharacterPath);
    FParse::Value(*Params, TEXT("Out="), OutputPath);
    if (BindingPath.IsEmpty() || OutputPath.IsEmpty() || IFileManager::Get().FileExists(*OutputPath))
    {
        UE_LOG(LogPersonaGroomAttachment, Error, TEXT("Specify an existing -Binding asset and a new -Out file"));
        return 1;
    }
    UGroomBindingAsset* Binding = LoadObject<UGroomBindingAsset>(nullptr, *BindingPath);
    if (!Binding || !Binding->GetGroom() || !Binding->GetTargetSkeletalMesh())
    {
        UE_LOG(LogPersonaGroomAttachment, Error, TEXT("Could not read the groom binding, groom, and source mesh"));
        return 1;
    }
    if (!CharacterPath.IsEmpty())
    {
        UMetaHumanCharacter* Character = LoadObject<UMetaHumanCharacter>(nullptr, *CharacterPath);
        UMetaHumanCharacterEditorSubsystem* Subsystem = UMetaHumanCharacterEditorSubsystem::Get();
        FMetaHumanCharacterPreviewAssets Preview;
        if (!Character || !Subsystem || !Subsystem->TryAddObjectToEdit(Character)
            || !Subsystem->TryGetCharacterPreviewAssets(Character, Preview) || !Preview.FaceMesh)
        {
            UE_LOG(LogPersonaGroomAttachment, Error, TEXT("Could not prepare the authored FaceMesh"));
            return 1;
        }
        UGroomBindingAsset* Transfer = NewObject<UGroomBindingAsset>(GetTransientPackage(), NAME_None, RF_Transient);
        Transfer->SetGroomBindingType(EGroomBindingMeshType::SkeletalMesh);
        Transfer->SetGroom(Binding->GetGroom());
        Transfer->SetSourceSkeletalMesh(Binding->GetTargetSkeletalMesh());
        Transfer->SetTargetSkeletalMesh(Preview.FaceMesh);
        Transfer->SetNumInterpolationPoints(Binding->GetNumInterpolationPoints());
        Transfer->SetMatchingSection(Binding->GetMatchingSection());
        Transfer->SetTargetBindingAttribute(Binding->GetTargetBindingAttribute());
        Binding = Transfer;
        Binding->Build();
    }
    FGroomBindingCompilingManager::Get().FinishCompilation({ Binding });
    Binding->StreamInForCPUAccess(true);
    auto* Target = Binding->GetTargetSkeletalMesh();
    FSkinnedAssetCompilingManager::Get().FinishCompilation({ Target });
    const auto* Mesh = Target->GetResourceForRendering();
    const auto& Groups = Binding->GetHairGroupsPlatformData();
    FSourceRoots Roots;
    if (!Binding->IsValid() || Groups.Num() != 1 || Groups[0].RenRootBulkDatas.IsEmpty()
        || Groups[0].SimRootBulkDatas.IsEmpty() || !Mesh || Mesh->LODRenderData.IsEmpty()
        || !ReadRoots(*Binding->GetGroom(), Roots))
    {
        UE_LOG(LogPersonaGroomAttachment, Error, TEXT("Expected a complete one-group skeletal attachment binding"));
        return 1;
    }
    TArray<uint8> Bytes;
    FMemoryWriter Writer(Bytes);
    ANSICHAR Magic[8] = {'P','G','R','O','O','T','0','1'};
    Writer.Serialize(Magic, sizeof(Magic));
    const auto& Group = Groups[0];
    if (!WriteGroup(Writer, Group.RenRootBulkDatas[0], MoveTemp(Roots.Render), Mesh->LODRenderData[0], true)
        || !WriteGroup(Writer, Group.SimRootBulkDatas[0], MoveTemp(Roots.Guides), Mesh->LODRenderData[0], false)
        || !FFileHelper::SaveArrayToFile(Bytes, *OutputPath))
    {
        UE_LOG(LogPersonaGroomAttachment, Error, TEXT("Could not write complete LOD0 attachment rows"));
        return 1;
    }
    UE_LOG(LogPersonaGroomAttachment, Display, TEXT("Attachment bytes=%d Target=%s Groom=%s Version=%s"),
        Bytes.Num(), *Target->GetPathName(), *Binding->GetGroom()->GetPathName(), *FEngineVersion::Current().ToString());
    return 0;
}
