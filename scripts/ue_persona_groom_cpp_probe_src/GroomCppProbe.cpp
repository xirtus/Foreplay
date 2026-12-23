#include "GroomCppProbe.h"

#include "Modules/ModuleManager.h"
#include "GroomAsset.h"
#include "GroomAssetCards.h"
#include "Engine/StaticMesh.h"
#include "StaticMeshResources.h"
#include "GroomBuilder.h"
#include "GroomBindingAsset.h"
#include "GroomBindingBuilder.h"
#include "GroomBindingCompiler.h"
#include "Math/RandomStream.h"
#include "Engine/Texture2D.h"
#include "Engine/Texture.h"
#include "TextureResource.h"
#include "PixelFormat.h"
#include "TextureCompiler.h"
#include "ImageCore.h"
#include "HairDescription.h"
#include "HairAttributes.h"
#include "HairStrandsDatas.h"
#include "Misc/FileHelper.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Misc/EngineVersion.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformFileManager.h"
#include "HAL/PlatformProcess.h"
#include "Misc/PackageName.h"
#include "Misc/PackagePath.h"
#include "UObject/Package.h"
#include "UObject/UObjectIterator.h"

DEFINE_LOG_CATEGORY_STATIC(LogGroomCppProbe, Display, All);

IMPLEMENT_MODULE(FDefaultModuleImpl, GroomCppProbe);

namespace
{
	struct FGroupCounts
	{
		int32 Strands = 0;
		int32 Guides = 0;
		int64 Vertices = 0;
		int64 GuideVertices = 0;
	};

	static uint64 Fnv1aUpdate(uint64 Hash, const void* Data, int32 NumBytes)
	{
		const uint8* Bytes = static_cast<const uint8*>(Data);
		for (int32 Index = 0; Index < NumBytes; ++Index)
		{
			Hash ^= static_cast<uint64>(Bytes[Index]);
			Hash *= 1099511628211ULL;
		}
		return Hash;
	}

	static FString Hex64(uint64 Value)
	{
		return FString::Printf(TEXT("%016llx"), static_cast<unsigned long long>(Value));
	}

	// Mirror of FHairStrandsRootUtils::UnpackBarycentrics. That helper is not
	// exported from the HairStrandsCore DLL on macOS (linker error if called),
	// so reproduce its two-FFloat16 decode locally.
	static FVector2f UnpackHairBarycentricsLocal(uint32 B)
	{
		FFloat16 BX;
		BX.Encoded = (B & 0xFFFF);
		FFloat16 BY;
		BY.Encoded = (B >> 16) & 0xFFFF;
		return FVector2f(BX, BY);
	}
}

int32 UGroomCppProbeCommandlet::Main(const FString& Params)
{
	FString OutPath;
	FString AssetListPath;
	FString GuideBinPath;
	FString FullVertexBinPath;
	FString StrandMetaBinPath;
	FString BindingListPath;
	FString AttrOutDir;
	FString TextureListPath;
	FParse::Value(*Params, TEXT("Out="), OutPath);
	FParse::Value(*Params, TEXT("AssetList="), AssetListPath);
	FParse::Value(*Params, TEXT("GuideBin="), GuideBinPath);
	FParse::Value(*Params, TEXT("FullVertexBin="), FullVertexBinPath);
	FParse::Value(*Params, TEXT("StrandMetaBin="), StrandMetaBinPath);
	FParse::Value(*Params, TEXT("BindingList="), BindingListPath);
	FParse::Value(*Params, TEXT("AttrOutDir="), AttrOutDir);
	FParse::Value(*Params, TEXT("TextureList="), TextureListPath);
	if (!AttrOutDir.IsEmpty())
	{
		IFileManager::Get().MakeDirectory(*AttrOutDir, true);
	}
	TArray<FString> BindingPaths;
	if (!BindingListPath.IsEmpty())
	{
		const bool bLoadedBindings = FFileHelper::LoadFileToStringArray(BindingPaths, *BindingListPath);
		UE_LOG(LogGroomCppProbe, Display, TEXT("Binding list %s loaded=%d count=%d"), *BindingListPath, bLoadedBindings ? 1 : 0, BindingPaths.Num());
	}

	UE_LOG(LogGroomCppProbe, Display, TEXT("GroomCppProbe start: Out=%s AssetList=%s"), *OutPath, *AssetListPath);

	TArray<FString> AssetPaths;
	if (AssetListPath.IsEmpty() || !FFileHelper::LoadFileToStringArray(AssetPaths, *AssetListPath))
	{
		UE_LOG(LogGroomCppProbe, Error, TEXT("Could not read asset list %s"), *AssetListPath);
		return 1;
	}

	FString Output;
	Output.Reserve(1 << 20);
	Output += TEXT("#MC_TINA_GROOM_CPP_PROBE_V1\n");
	Output += FString::Printf(TEXT("ENGINE\t%s\n"), *FEngineVersion::Current().ToString());
	Output += FString::Printf(TEXT("ASSET_COUNT\t%d\n"), AssetPaths.Num());

	TArray<uint8> GuideDump;
	GuideDump.Reserve(2 * 1024 * 1024);
	uint32 DumpedGuideVertices = 0;
	uint32 DumpedGuideStrands = 0;

	// Full source geometry dump (all FHairDescription vertices, not just guides).
	TArray<uint8> FullVertexDump;
	TArray<uint8> StrandMetaDump;
	if (!FullVertexBinPath.IsEmpty())
	{
		FullVertexDump.Reserve(140000000);
	}
	if (!StrandMetaBinPath.IsEmpty())
	{
		StrandMetaDump.Reserve(4000000);
	}

	for (int32 AssetIndex = 0; AssetIndex < AssetPaths.Num(); ++AssetIndex)
	{
		const FString& PackagePath = AssetPaths[AssetIndex];
		FString ObjectPath = PackagePath;
		if (!ObjectPath.Contains(TEXT(".")))
		{
			ObjectPath += TEXT(".") + FPaths::GetBaseFilename(PackagePath);
		}

		Output += FString::Printf(TEXT("ASSET\t%s\n"), *PackagePath);
		UE_LOG(LogGroomCppProbe, Display, TEXT("Loading %s"), *ObjectPath);

		UGroomAsset* Groom = LoadObject<UGroomAsset>(nullptr, *ObjectPath);
		if (Groom == nullptr)
		{
			Output += TEXT("LOADOBJECT_RESULT\t0\n");
			const FString PackageName = FPackageName::ObjectPathToPackageName(ObjectPath);
			Output += FString::Printf(TEXT("OBJECT_PATH_TO_PACKAGE\t%s\n"), *PackageName);
			Output += FString::Printf(TEXT("PACKAGE_EXISTS\t%d\n"), FPackageName::DoesPackageExist(PackageName) ? 1 : 0);
			FString ConvertedFilename;
			const bool bConverted = FPackageName::TryConvertLongPackageNameToFilename(PackageName, ConvertedFilename, TEXT(".uasset"));
			Output += FString::Printf(TEXT("CONVERT_OK\t%d\t%s\n"), bConverted ? 1 : 0, *ConvertedFilename);
			Output += FString::Printf(TEXT("CONVERTED_IFILE_EXISTS\t%d\n"), IFileManager::Get().FileExists(*ConvertedFilename) ? 1 : 0);
			Output += FString::Printf(TEXT("CONVERTED_PLATFORMFILE_EXISTS\t%d\n"), FPlatformFileManager::Get().GetPlatformFile().FileExists(*ConvertedFilename) ? 1 : 0);
			const FString Cwd = FPlatformProcess::GetCurrentWorkingDirectory();
			const FString AbsConverted = FPaths::ConvertRelativePathToFull(ConvertedFilename);
			Output += FString::Printf(TEXT("PROCESS_CWD\t%s\n"), *Cwd);
			Output += FString::Printf(TEXT("CONVERTED_ABS\t%s\texists=%d\n"), *AbsConverted, IFileManager::Get().FileExists(*AbsConverted) ? 1 : 0);
			FString OutFilename;
			const bool bExistsOut = FPackageName::DoesPackageExist(PackageName, &OutFilename);
			Output += FString::Printf(TEXT("PACKAGE_EXISTS_WITH_FILENAME\t%d\t%s\n"), bExistsOut ? 1 : 0, *OutFilename);
			FPackagePath LocalPackagePath = FPackagePath::FromLocalPath(ConvertedFilename);
			Output += FString::Printf(TEXT("FPACKAGEPATH\t%s\temptypkg=%d\n"), *LocalPackagePath.GetPackageName(), LocalPackagePath.IsEmpty() ? 1 : 0);
			UPackage* LocalPackage = LoadPackage(nullptr, LocalPackagePath, LOAD_None);
			Output += FString::Printf(TEXT("LOAD_PACKAGE_LOCALPATH\t%d\n"), LocalPackage ? 1 : 0);
			if (LocalPackage != nullptr)
			{
				Output += FString::Printf(TEXT("LOCALPACKAGE_LOADEDPATH\t%s\n"), *LocalPackage->GetLoadedPath().GetPackageName());
				Groom = FindObject<UGroomAsset>(LocalPackage, *FPaths::GetBaseFilename(PackageName));
				Output += FString::Printf(TEXT("FIND_OBJECT_LOCALPATH\t%d\n"), Groom ? 1 : 0);
				int32 PackageObjectCount = 0;
				for (TObjectIterator<UObject> It; It; ++It)
				{
					if (It->IsIn(LocalPackage))
					{
						if (PackageObjectCount < 12)
						{
							Output += FString::Printf(TEXT("LOCALPACKAGE_OBJECT\t%s\t%s\n"), *It->GetClass()->GetName(), *It->GetPathName());
						}
						++PackageObjectCount;
					}
				}
				Output += FString::Printf(TEXT("LOCALPACKAGE_OBJECT_COUNT\t%d\n"), PackageObjectCount);
			}
			UPackage* Package = (Groom != nullptr) ? LocalPackage : LoadPackage(nullptr, *PackageName, LOAD_None);
			Output += FString::Printf(TEXT("LOAD_PACKAGE\t%d\n"), Package ? 1 : 0);
			if (Package != nullptr)
			{
				Groom = FindObject<UGroomAsset>(Package, *FPaths::GetBaseFilename(PackageName));
				Output += FString::Printf(TEXT("FIND_OBJECT_IN_PACKAGE\t%d\n"), Groom ? 1 : 0);
			}
			if (Groom == nullptr)
			{
				Output += TEXT("LOAD\t0\n");
				continue;
			}
		}

		Output += TEXT("LOAD\t1\n");
		Output += FString::Printf(TEXT("OBJECT\t%s\n"), *Groom->GetPathName());
		const int32 FullVertexStartIndex = FullVertexDump.Num() / 12;
		const int64 FullVertexStartByte = FullVertexDump.Num();
		const int32 StrandMetaStartIndex = StrandMetaDump.Num() / 12;
		const int64 StrandMetaStartByte = StrandMetaDump.Num();
		// GetHairDescriptionType() is private in 5.9; LoadHairDescription(Source) is called explicitly below.

		const TArray<FHairGroupInfoWithVisibility>& Infos = Groom->GetHairGroupsInfo();
		Output += FString::Printf(TEXT("HGINFO_COUNT\t%d\n"), Infos.Num());
		for (int32 GroupIndex = 0; GroupIndex < Infos.Num(); ++GroupIndex)
		{
			const FHairGroupInfoWithVisibility& Info = Infos[GroupIndex];
			Output += FString::Printf(
				TEXT("HGINFO\t%d\t%d\t%d\t%s\t%d\t%d\t%d\t%d\t%.9g\t%d\t%d\n"),
				GroupIndex,
				Info.GroupIndex,
				Info.GroupID,
				*Info.GroupName.ToString(),
				Info.NumCurves,
				Info.NumGuides,
				Info.NumCurveVertices,
				Info.NumGuideVertices,
				Info.MaxCurveLength,
				static_cast<int32>(Info.Flags),
				Info.LODInfos.Num());
			for (int32 LodIndex = 0; LodIndex < Info.LODInfos.Num(); ++LodIndex)
			{
				const FHairGroupLODInfo& Lod = Info.LODInfos[LodIndex];
				Output += FString::Printf(TEXT("HLODINFO\t%d\t%d\t%d\t%d\n"), GroupIndex, LodIndex, Lod.NumCurves, Lod.NumPoints);
			}
		}

		// ---- Round-49 G5-2 card source probe (no fake: reads UGroomAsset card source data) ----
		{
			const TArray<FHairGroupsCardsSourceDescription>& CardDescs = Groom->GetHairGroupsCards();
			Output += FString::Printf(TEXT("CARDS_COUNT\t%d\n"), CardDescs.Num());
			for (int32 CardIdx = 0; CardIdx < CardDescs.Num(); ++CardIdx)
			{
				const FHairGroupsCardsSourceDescription& Card = CardDescs[CardIdx];
				UStaticMesh* CardMesh = Card.ImportedMesh;
				Output += FString::Printf(TEXT("CARD_ENTRY\t%d\tgroup=%d\tlod=%d\tguideType=%d\tinvertUV=%d\tnumCards=%d\tnumCardVertices=%d\tmesh=%s\n"),
					CardIdx, Card.GroupIndex, Card.LODIndex, static_cast<int32>(Card.GuideType), Card.bInvertUV ? 1 : 0,
					Card.CardsInfo.NumCards, Card.CardsInfo.NumCardVertices,
					CardMesh ? *CardMesh->GetPathName() : TEXT("null"));
				Output += FString::Printf(TEXT("CARD_TEXTURES\t%d\tcount=%d\tlayout=%d\n"), CardIdx, Card.Textures.Textures.Num(), static_cast<int32>(Card.Textures.Layout));
				for (int32 TexIdx = 0; TexIdx < Card.Textures.Textures.Num(); ++TexIdx)
				{
					const UTexture2D* Tex = Card.Textures.Textures[TexIdx];
					Output += FString::Printf(TEXT("CARD_TEXTURE\t%d\t%d\t%s\t%d\t%d\n"), CardIdx, TexIdx,
						Tex ? *Tex->GetPathName() : TEXT("null"), Tex ? Tex->GetSizeX() : 0, Tex ? Tex->GetSizeY() : 0);
				}
				if (CardMesh != nullptr)
				{
					const FStaticMeshRenderData* RenderData = CardMesh->GetRenderData();
					Output += FString::Printf(TEXT("CARD_MESH\t%d\trenderData=%d\tlods=%d\n"), CardIdx, RenderData ? 1 : 0, RenderData ? RenderData->LODResources.Num() : 0);
					if (RenderData != nullptr)
					{
						for (int32 LodIdx = 0; LodIdx < RenderData->LODResources.Num(); ++LodIdx)
						{
							const FStaticMeshLODResources& LR = RenderData->LODResources[LodIdx];
							const FPositionVertexBuffer& PB = LR.VertexBuffers.PositionVertexBuffer;
							const uint32 NumVerts = PB.GetNumVertices();
							const FIndexArrayView Indices = LR.IndexBuffer.GetArrayView();
							const int32 NumIndices = Indices.Num();
							uint64 PosHash = 1469598103934665603ULL;
							for (uint32 Vi = 0; Vi < NumVerts; ++Vi)
							{
								const FVector3f Pos = PB.VertexPosition(Vi);
								PosHash = Fnv1aUpdate(PosHash, &Pos.X, sizeof(float) * 3);
							}
							uint64 IndexHash = 1469598103934665603ULL;
							for (int32 Ii = 0; Ii < NumIndices; ++Ii)
							{
								const uint32 Idx = Indices[Ii];
								IndexHash = Fnv1aUpdate(IndexHash, &Idx, sizeof(uint32));
							}
							Output += FString::Printf(TEXT("CARD_LOD\t%d\t%d\tverts=%u\tindices=%d\tsections=%d\tposHash=%s\tindexHash=%s\n"),
								CardIdx, LodIdx, NumVerts, NumIndices, LR.Sections.Num(), *Hex64(PosHash), *Hex64(IndexHash));
						}
					}
				}
			}
		}

		// Real C++ API: read the editor HairDescription that was serialized in
		// HairDescriptionBulkData (the source description, not the Derived Data Cache).
		FHairDescription Desc = Groom->LoadHairDescription(EHairDescriptionType::Source);
		const int32 NumStrands = Desc.GetNumStrands();
		const int32 NumVertices = Desc.GetNumVertices();
		Output += FString::Printf(TEXT("DESC\tvalid=%d\tstrands=%d\tvertices=%d\n"), Desc.IsValid() ? 1 : 0, NumStrands, NumVertices);

		TVertexAttributesConstRef<FVector3f> Positions = Desc.VertexAttributes().GetAttributesRef<FVector3f>(HairAttribute::Vertex::Position);
		TStrandAttributesConstRef<int> StrandVertexCounts = Desc.StrandAttributes().GetAttributesRef<int>(HairAttribute::Strand::VertexCount);
		TStrandAttributesConstRef<int> StrandGuides = Desc.StrandAttributes().GetAttributesRef<int>(HairAttribute::Strand::Guide);
		TStrandAttributesConstRef<int> StrandGroupIDs = Desc.StrandAttributes().GetAttributesRef<int>(HairAttribute::Strand::GroupID);
		Output += FString::Printf(
			TEXT("ATTR_VALID\tposition=%d\tvertexcount=%d\tguide=%d\tgroupid=%d\n"),
			Positions.IsValid() ? 1 : 0,
			StrandVertexCounts.IsValid() ? 1 : 0,
			StrandGuides.IsValid() ? 1 : 0,
			StrandGroupIDs.IsValid() ? 1 : 0);

		if (!Positions.IsValid() || !StrandVertexCounts.IsValid() || NumStrands <= 0 || NumVertices <= 0)
		{
			Output += FString::Printf(TEXT("DESC_DATA_MISSING\t%s\n"), *Groom->GetName());
			continue;
		}

		int32 MaxGroupID = -1;
		for (int32 StrandIndex = 0; StrandIndex < NumStrands; ++StrandIndex)
		{
			if (StrandGroupIDs.IsValid())
			{
				MaxGroupID = FMath::Max(MaxGroupID, StrandGroupIDs[FStrandID(StrandIndex)]);
			}
		}
		const int32 NumGroups = FMath::Max(1, MaxGroupID + 1);
		TArray<FGroupCounts> GroupCounts;
		GroupCounts.SetNum(NumGroups);

		int64 SumStrandVertexCounts = 0;
		int32 GuideStrands = 0;
		int64 GuideVertices = 0;
		int32 LoggedFirstStrand = 0;
		int32 LoggedFirstGuide = 0;

		float MinX = TNumericLimits<float>::Max();
		float MinY = TNumericLimits<float>::Max();
		float MinZ = TNumericLimits<float>::Max();
		float MaxX = TNumericLimits<float>::Lowest();
		float MaxY = TNumericLimits<float>::Lowest();
		float MaxZ = TNumericLimits<float>::Lowest();
		float GMinX = MinX;
		float GMinY = MinY;
		float GMinZ = MinZ;
		float GMaxX = MaxX;
		float GMaxY = MaxY;
		float GMaxZ = MaxZ;
		uint64 HashAll = 14695981039346656037ULL;
		uint64 HashGuides = 14695981039346656037ULL;
		int32 AllSamples = 0;
		int32 GuideSamples = 0;
		int32 OutOfRangeVertices = 0;
		int32 NonFiniteVertices = 0;
		int64 GlobalVertexIndex = 0;

		for (int32 StrandIndex = 0; StrandIndex < NumStrands; ++StrandIndex)
		{
			const FStrandID StrandID(StrandIndex);
			const int32 VertexCount = StrandVertexCounts[StrandID];
			const int32 GuideFlag = StrandGuides.IsValid() ? StrandGuides[StrandID] : 0;
			const int32 GroupID = StrandGroupIDs.IsValid() ? FMath::Clamp(StrandGroupIDs[StrandID], 0, NumGroups - 1) : 0;
			FGroupCounts& GroupCount = GroupCounts[GroupID];

			if (!StrandMetaBinPath.IsEmpty())
			{
				const int32 StrandRecord[3] = { VertexCount, GuideFlag, GroupID };
				StrandMetaDump.Append(reinterpret_cast<const uint8*>(StrandRecord), sizeof(StrandRecord));
			}

			SumStrandVertexCounts += VertexCount;
			GroupCount.Strands += 1;
			GroupCount.Vertices += VertexCount;
			if (GuideFlag == 1)
			{
				++GuideStrands;
				GuideVertices += VertexCount;
				GroupCount.Guides += 1;
				GroupCount.GuideVertices += VertexCount;
				if (!GuideBinPath.IsEmpty())
				{
					++DumpedGuideStrands;
				}
			}

			if (LoggedFirstStrand == 0 && VertexCount > 0 && GlobalVertexIndex < NumVertices)
			{
				const FVector3f P = Positions[FVertexID(GlobalVertexIndex)];
				Output += FString::Printf(TEXT("FIRST_STRAND\t%d\t%d\t%d\t%d\t%.9g\t%.9g\t%.9g\n"), StrandIndex, VertexCount, GuideFlag, GroupID, P.X, P.Y, P.Z);
				LoggedFirstStrand = 1;
			}

			for (int32 VertexOffset = 0; VertexOffset < VertexCount; ++VertexOffset)
			{
				const int64 VertexIndex = GlobalVertexIndex + VertexOffset;
				if (VertexIndex >= NumVertices)
				{
					++OutOfRangeVertices;
					continue;
				}
				const FVector3f P = Positions[FVertexID(static_cast<int32>(VertexIndex))];
				if (!FullVertexBinPath.IsEmpty())
				{
					FullVertexDump.Append(reinterpret_cast<const uint8*>(&P), sizeof(FVector3f));
				}
				if (!(FMath::IsFinite(P.X) && FMath::IsFinite(P.Y) && FMath::IsFinite(P.Z)))
				{
					++NonFiniteVertices;
					continue;
				}

				MinX = FMath::Min(MinX, P.X);
				MinY = FMath::Min(MinY, P.Y);
				MinZ = FMath::Min(MinZ, P.Z);
				MaxX = FMath::Max(MaxX, P.X);
				MaxY = FMath::Max(MaxY, P.Y);
				MaxZ = FMath::Max(MaxZ, P.Z);
				HashAll = Fnv1aUpdate(HashAll, &P, sizeof(FVector3f));

				if (AllSamples < 5)
				{
					Output += FString::Printf(TEXT("SAMPLE_ALL\t%d\t%d\t%.9g\t%.9g\t%.9g\n"), StrandIndex, VertexOffset, P.X, P.Y, P.Z);
					++AllSamples;
				}

				if (GuideFlag == 1)
				{
					GMinX = FMath::Min(GMinX, P.X);
					GMinY = FMath::Min(GMinY, P.Y);
					GMinZ = FMath::Min(GMinZ, P.Z);
					GMaxX = FMath::Max(GMaxX, P.X);
					GMaxY = FMath::Max(GMaxY, P.Y);
					GMaxZ = FMath::Max(GMaxZ, P.Z);
					HashGuides = Fnv1aUpdate(HashGuides, &P, sizeof(FVector3f));
					if (GuideSamples < 5)
					{
						Output += FString::Printf(TEXT("SAMPLE_GUIDE\t%d\t%d\t%.9g\t%.9g\t%.9g\n"), StrandIndex, VertexOffset, P.X, P.Y, P.Z);
						++GuideSamples;
					}
					if (!GuideBinPath.IsEmpty())
					{
						GuideDump.Append(reinterpret_cast<const uint8*>(&P), sizeof(FVector3f));
						++DumpedGuideVertices;
					}
				}
			}
			GlobalVertexIndex += VertexCount;
		}

		Output += FString::Printf(
			TEXT("COUNTS\t%d\t%d\t%lld\t%d\t%lld\t%d\t%d\t%d\n"),
			NumStrands,
			NumVertices,
			static_cast<long long>(SumStrandVertexCounts),
			GuideStrands,
			static_cast<long long>(GuideVertices),
			OutOfRangeVertices,
			NonFiniteVertices,
			SumStrandVertexCounts == static_cast<int64>(NumVertices) ? 1 : 0);
		Output += FString::Printf(TEXT("BOUNDS_ALL\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\n"), MinX, MinY, MinZ, MaxX, MaxY, MaxZ);
		Output += FString::Printf(TEXT("BOUNDS_GUIDES\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\n"), GMinX, GMinY, GMinZ, GMaxX, GMaxY, GMaxZ);
		Output += FString::Printf(TEXT("HASH_ALL\t%s\n"), *Hex64(HashAll));
		Output += FString::Printf(TEXT("HASH_GUIDES\t%s\n"), *Hex64(HashGuides));
		Output += FString::Printf(TEXT("FULLSEGMENT_VERTEX\t%d\t%d\t%d\t%lld\t%lld\n"), AssetIndex, FullVertexStartIndex, NumVertices, static_cast<long long>(FullVertexStartByte), static_cast<long long>(NumVertices) * 12);
		Output += FString::Printf(TEXT("FULLSEGMENT_STRAND\t%d\t%d\t%d\t%lld\t%lld\n"), AssetIndex, StrandMetaStartIndex, NumStrands, static_cast<long long>(StrandMetaStartByte), static_cast<long long>(NumStrands) * 12);

		for (int32 GroupID = 0; GroupID < NumGroups; ++GroupID)
		{
			const FGroupCounts& GroupCount = GroupCounts[GroupID];
			Output += FString::Printf(TEXT("STRANDGROUP\t%d\t%d\t%d\t%lld\t%lld\n"), GroupID, GroupCount.Strands, GroupCount.Guides, static_cast<long long>(GroupCount.Vertices), static_cast<long long>(GroupCount.GuideVertices));
		}

		// Also query the builder's grouped representation. It reports raw source
		// curve/point counts for strands and guides per group.
		const FHairDescriptionGroups& DGroups = Groom->GetHairDescriptionGroups();
		Output += FString::Printf(TEXT("DGROUPS\t%d\t%d\n"), DGroups.HairGroups.Num() > 0 ? 1 : 0, DGroups.HairGroups.Num());
		Output += FString::Printf(TEXT("DGROUPS_BOUNDS\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\n"), DGroups.Bounds.Origin.X, DGroups.Bounds.Origin.Y, DGroups.Bounds.Origin.Z, DGroups.Bounds.BoxExtent.X, DGroups.Bounds.BoxExtent.Y, DGroups.Bounds.BoxExtent.Z, DGroups.Bounds.SphereRadius);
		for (int32 GroupIndex = 0; GroupIndex < DGroups.HairGroups.Num(); ++GroupIndex)
		{
			const FHairDescriptionGroup& G = DGroups.HairGroups[GroupIndex];
			Output += FString::Printf(
				TEXT("DGROUP\t%d\t%d\t%d\t%s\t%d\t%d\t%d\t%d\t%.9g\t%d\t%d\t%d\t%d\n"),
				GroupIndex,
				G.Info.GroupIndex,
				G.Info.GroupID,
				*G.Info.GroupName.ToString(),
				G.Info.NumCurves,
				G.Info.NumGuides,
				G.Info.NumCurveVertices,
				G.Info.NumGuideVertices,
				G.Info.MaxCurveLength,
				static_cast<int32>(G.Strands.GetNumCurves()),
				static_cast<int32>(G.Strands.GetNumPoints()),
				static_cast<int32>(G.Guides.GetNumCurves()),
				static_cast<int32>(G.Guides.GetNumPoints()));
		}

		const int32 PlatformGroupCount = Groom->GetHairGroupsPlatformData().Num();
		Output += FString::Printf(TEXT("PLATFORM_GROUPS\t%d\n"), PlatformGroupCount);

		// ---------------- Round 8: source HairDescription attribute evidence ----------------
		{
			auto SortedNames = [](TArray<FName> InNames) -> FString
			{
				InNames.Sort([](const FName& A, const FName& B) { return A.ToString() < B.ToString(); });
				TArray<FString> Strings;
				Strings.Reserve(InNames.Num());
				for (const FName& N : InNames) Strings.Add(N.ToString());
				return FString::Join(Strings, TEXT(","));
			};
			TArray<FName> VNames;
			TArray<FName> SNames;
			TArray<FName> GNames;
			Desc.VertexAttributes().GetAttributeNames(VNames);
			Desc.StrandAttributes().GetAttributeNames(SNames);
			Desc.GroomAttributes().GetAttributeNames(GNames);
			Output += FString::Printf(TEXT("ATTR_NAMES_VERTEX\t%s\n"), *SortedNames(VNames));
			Output += FString::Printf(TEXT("ATTR_NAMES_STRAND\t%s\n"), *SortedNames(SNames));
			Output += FString::Printf(TEXT("ATTR_NAMES_GROOM\t%s\n"), *SortedNames(GNames));
			Output += FString::Printf(TEXT("ATTR_FLAGS\twidth=%d\tcolor=%d\troughness=%d\tao=%d\trootuv=%d\tclumpid=%d\tstrandid=%d\tprecomputedguideweights=%d\n"),
				Desc.HasAttribute(EHairAttribute::Width) ? 1 : 0,
				Desc.HasAttribute(EHairAttribute::Color) ? 1 : 0,
				Desc.HasAttribute(EHairAttribute::Roughness) ? 1 : 0,
				Desc.HasAttribute(EHairAttribute::AO) ? 1 : 0,
				Desc.HasAttribute(EHairAttribute::RootUV) ? 1 : 0,
				Desc.HasAttribute(EHairAttribute::ClumpID) ? 1 : 0,
				Desc.HasAttribute(EHairAttribute::StrandID) ? 1 : 0,
				Desc.HasAttribute(EHairAttribute::PrecomputedGuideWeights) ? 1 : 0);

			// Round 8 follow-up: dump arrays for all three grooms, not just MessyWavy.
			const bool bDumpAttrs = true;
			FString SelectedBase = TEXT("groom-attr-messy");
			if (Groom->GetName() == TEXT("Hair_M_UpdoDutchBraid")) SelectedBase = TEXT("groom-attr-updo-dutch-braid");
			else if (Groom->GetName() == TEXT("Hair_L_HighPonytail")) SelectedBase = TEXT("groom-attr-high-ponytail");

			// ---- Vertex Width (float, in cm; GroomBuilder uses PointsRadius = Width * 0.5) ----
			TVertexAttributesConstRef<float> VertexWidths = Desc.VertexAttributes().GetAttributesRef<float>(HairAttribute::Vertex::Width);
			Output += FString::Printf(TEXT("ATTR_VERTEX_WIDTH_VALID\t%d\t%d\n"), VertexWidths.IsValid() ? 1 : 0, VertexWidths.IsValid() ? (int32)VertexWidths.GetNumElements() : 0);
			if (VertexWidths.IsValid())
			{
				uint64 Hash = 14695981039346656037ULL;
				float MinV = TNumericLimits<float>::Max();
				float MaxV = TNumericLimits<float>::Lowest();
				double SumV = 0.0;
				int32 ZeroCount = 0;
				int32 NonFinite = 0;
				TArray<uint8> Dump;
				const int32 WidthCount = VertexWidths.GetNumElements();
				if (bDumpAttrs && !AttrOutDir.IsEmpty()) Dump.Reserve(WidthCount * 4);
				for (int32 i = 0; i < WidthCount; ++i)
				{
					const float W = VertexWidths[FVertexID(i)];
					if (!FMath::IsFinite(W)) ++NonFinite;
					if (W == 0.0f) ++ZeroCount;
					MinV = FMath::Min(MinV, W); MaxV = FMath::Max(MaxV, W); SumV += W;
					Hash = Fnv1aUpdate(Hash, &W, 4);
					if (bDumpAttrs && !AttrOutDir.IsEmpty()) Dump.Append(reinterpret_cast<const uint8*>(&W), 4);
					if (i < 5) Output += FString::Printf(TEXT("ATTR_SAMPLE_VERTEX_WIDTH\t%d\t%.9g\n"), i, W);
				}
				Output += FString::Printf(TEXT("ATTR_WIDTH_VERTEX\t%d\t%d\t%.9g\t%.9g\t%.9g\t%d\t%d\t%s\n"),
					WidthCount == NumVertices ? 1 : 0, WidthCount, MinV, MaxV, SumV / FMath::Max(1, WidthCount), ZeroCount, NonFinite, *Hex64(Hash));
				if (bDumpAttrs && !AttrOutDir.IsEmpty() && Dump.Num() > 0)
				{
					const FString Path = FPaths::Combine(AttrOutDir, SelectedBase + TEXT("-vertex-width-f32.bin"));
					const bool bOk = FFileHelper::SaveArrayToFile(Dump, *Path);
					Output += FString::Printf(TEXT("ATTR_BIN_VERTEX_WIDTH\t%s\t%d\t%s\t%d\t%s\n"), *Path, Dump.Num(), *Hex64(Hash), bOk ? 1 : 0, TEXT("float32 per vertex, vertex order, units cm, represents diameter (GroomBuilder PointsRadius=Width*0.5)"));
				}
			}
			// ---- Strand Width (float, in cm; fallback when vertex width is absent) ----
			TStrandAttributesConstRef<float> StrandWidths = Desc.StrandAttributes().GetAttributesRef<float>(HairAttribute::Strand::Width);
			Output += FString::Printf(TEXT("ATTR_STRAND_WIDTH_VALID\t%d\t%d\n"), StrandWidths.IsValid() ? 1 : 0, StrandWidths.IsValid() ? (int32)StrandWidths.GetNumElements() : 0);
			if (StrandWidths.IsValid())
			{
				uint64 Hash = 14695981039346656037ULL;
				float MinV = TNumericLimits<float>::Max();
				float MaxV = TNumericLimits<float>::Lowest();
				double SumV = 0.0;
				int32 ZeroCount = 0;
				int32 NonFinite = 0;
				TArray<uint8> Dump;
				const int32 WidthCount = StrandWidths.GetNumElements();
				if (bDumpAttrs && !AttrOutDir.IsEmpty()) Dump.Reserve(WidthCount * 4);
				for (int32 i = 0; i < WidthCount; ++i)
				{
					const float W = StrandWidths[FStrandID(i)];
					if (!FMath::IsFinite(W)) ++NonFinite;
					if (W == 0.0f) ++ZeroCount;
					MinV = FMath::Min(MinV, W); MaxV = FMath::Max(MaxV, W); SumV += W;
					Hash = Fnv1aUpdate(Hash, &W, 4);
					if (bDumpAttrs && !AttrOutDir.IsEmpty()) Dump.Append(reinterpret_cast<const uint8*>(&W), 4);
					if (i < 5) Output += FString::Printf(TEXT("ATTR_SAMPLE_STRAND_WIDTH\t%d\t%.9g\n"), i, W);
				}
				Output += FString::Printf(TEXT("ATTR_WIDTH_STRAND\t%d\t%d\t%.9g\t%.9g\t%.9g\t%d\t%d\t%s\n"),
					WidthCount == NumStrands ? 1 : 0, WidthCount, MinV, MaxV, SumV / FMath::Max(1, WidthCount), ZeroCount, NonFinite, *Hex64(Hash));
				if (bDumpAttrs && !AttrOutDir.IsEmpty() && Dump.Num() > 0)
				{
					const FString Path = FPaths::Combine(AttrOutDir, SelectedBase + TEXT("-strand-width-f32.bin"));
					const bool bOk = FFileHelper::SaveArrayToFile(Dump, *Path);
					Output += FString::Printf(TEXT("ATTR_BIN_STRAND_WIDTH\t%s\t%d\t%s\t%d\t%s\n"), *Path, Dump.Num(), *Hex64(Hash), bOk ? 1 : 0, TEXT("float32 per strand, strand order, units cm, represents diameter"));
				}
				if (WidthCount == NumStrands)
				{
					int32 GuideWidthCount = 0;
					double GuideWidthSum = 0.0;
					float GuideMin = TNumericLimits<float>::Max();
					float GuideMax = TNumericLimits<float>::Lowest();
					for (int32 i = 0; i < NumStrands; ++i)
					{
						if (StrandGuides.IsValid() && StrandGuides[FStrandID(i)] == 1)
						{
							const float W = StrandWidths[FStrandID(i)];
							GuideWidthCount++;
							GuideWidthSum += W;
							GuideMin = FMath::Min(GuideMin, W); GuideMax = FMath::Max(GuideMax, W);
						}
					}
					Output += FString::Printf(TEXT("ATTR_WIDTH_STRAND_GUIDES\t%d\t%.9g\t%.9g\t%.9g\n"), GuideWidthCount, GuideMin, GuideMax, GuideWidthSum / FMath::Max(1, GuideWidthCount));
				}
			}
			// ---- Groom Width (float) ----
			TGroomAttributesConstRef<float> GroomWidths = Desc.GroomAttributes().GetAttributesRef<float>(HairAttribute::Groom::Width);
			Output += FString::Printf(TEXT("ATTR_GROOM_WIDTH_VALID\t%d\t%d\n"), GroomWidths.IsValid() ? 1 : 0, GroomWidths.IsValid() ? (int32)GroomWidths.GetNumElements() : 0);
			if (GroomWidths.IsValid() && GroomWidths.GetNumElements() > 0)
			{
				Output += FString::Printf(TEXT("ATTR_GROOM_WIDTH_VALUE\t%.9g\n"), GroomWidths[FGroomID(0)]);
			}

			// ---- Vertex Color (FVector3f) ----
			TVertexAttributesConstRef<FVector3f> VertexColors = Desc.VertexAttributes().GetAttributesRef<FVector3f>(HairAttribute::Vertex::Color);
			Output += FString::Printf(TEXT("ATTR_VERTEX_COLOR_VALID\t%d\t%d\n"), VertexColors.IsValid() ? 1 : 0, VertexColors.IsValid() ? (int32)VertexColors.GetNumElements() : 0);
			if (VertexColors.IsValid())
			{
				uint64 Hash = 14695981039346656037ULL;
				float MinC[3] = {TNumericLimits<float>::Max(), TNumericLimits<float>::Max(), TNumericLimits<float>::Max()};
				float MaxC[3] = {TNumericLimits<float>::Lowest(), TNumericLimits<float>::Lowest(), TNumericLimits<float>::Lowest()};
				double SumC[3] = {0.0, 0.0, 0.0};
				int32 NonFinite = 0;
				TArray<uint8> Dump;
				if (bDumpAttrs && !AttrOutDir.IsEmpty()) Dump.Reserve((int32)VertexColors.GetNumElements() * 12);
				for (int32 i = 0; i < NumVertices; ++i)
				{
					const FVector3f C = VertexColors[FVertexID(i)];
					if (!FMath::IsFinite(C.X) || !FMath::IsFinite(C.Y) || !FMath::IsFinite(C.Z)) ++NonFinite;
					MinC[0] = FMath::Min(MinC[0], C.X); MaxC[0] = FMath::Max(MaxC[0], C.X);
					MinC[1] = FMath::Min(MinC[1], C.Y); MaxC[1] = FMath::Max(MaxC[1], C.Y);
					MinC[2] = FMath::Min(MinC[2], C.Z); MaxC[2] = FMath::Max(MaxC[2], C.Z);
					SumC[0] += C.X; SumC[1] += C.Y; SumC[2] += C.Z;
					const float Raw[3] = {C.X, C.Y, C.Z};
					Hash = Fnv1aUpdate(Hash, Raw, 12);
					if (bDumpAttrs && !AttrOutDir.IsEmpty()) Dump.Append(reinterpret_cast<const uint8*>(Raw), 12);
					if (i < 5) Output += FString::Printf(TEXT("ATTR_SAMPLE_COLOR\t%d\t%.9g\t%.9g\t%.9g\n"), i, C.X, C.Y, C.Z);
				}
				Output += FString::Printf(TEXT("ATTR_COLOR_VERTEX\t%d\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%d\t%s\n"),
					NumVertices, MinC[0], MaxC[0], MinC[1], MaxC[1], MinC[2], MaxC[2], SumC[0]/NumVertices, SumC[1]/NumVertices, SumC[2]/NumVertices, NonFinite, *Hex64(Hash));
				if (bDumpAttrs && !AttrOutDir.IsEmpty() && Dump.Num() > 0)
				{
					const FString Path = FPaths::Combine(AttrOutDir, SelectedBase + TEXT("-vertex-color-f32.bin"));
					const bool bOk = FFileHelper::SaveArrayToFile(Dump, *Path);
					Output += FString::Printf(TEXT("ATTR_BIN_COLOR\t%s\t%d\t%s\t%d\t%s\n"), *Path, Dump.Num(), *Hex64(Hash), bOk ? 1 : 0, TEXT("float32x3 per vertex, vertex order"));
				}
			}

			// ---- Roughness / AO (optional scalar vertex attributes) ----
			TVertexAttributesConstRef<float> VertexRough = Desc.VertexAttributes().GetAttributesRef<float>(HairAttribute::Vertex::Roughness);
			TVertexAttributesConstRef<float> VertexAO = Desc.VertexAttributes().GetAttributesRef<float>(HairAttribute::Vertex::AO);
			Output += FString::Printf(TEXT("ATTR_EXTRA_VALID\troughness=%d\tcount=%d\tao=%d\tcount=%d\n"),
				VertexRough.IsValid() ? 1 : 0, VertexRough.IsValid() ? (int32)VertexRough.GetNumElements() : 0,
				VertexAO.IsValid() ? 1 : 0, VertexAO.IsValid() ? (int32)VertexAO.GetNumElements() : 0);

			// The HairDescription has no stored RootNormal/Normal attribute.
			// HairInterpolationBuilder::ExtractRoots computes FHairRoot::Normal as
			// normalize(P1 - P0) (fallback (0,0,1) if the first segment is zero).
			// Reproduce that here per strand and dump it separately.
			{
				uint64 Hash = 14695981039346656037ULL;
				int32 Count = 0;
				int32 Degenerate = 0;
				int32 InvalidVertexCount = 0;
				float RootDirMinZ = TNumericLimits<float>::Max();
				float RootDirMaxZ = TNumericLimits<float>::Lowest();
				double RootDirSumZ = 0.0;
				double RootDirSumX = 0.0;
				double RootDirSumY = 0.0;
				TArray<uint8> Dump;
				if (bDumpAttrs && !AttrOutDir.IsEmpty()) Dump.Reserve(NumStrands * 12);
				int32 Offset = 0;
				for (int32 StrandIndex = 0; StrandIndex < NumStrands; ++StrandIndex)
				{
					const int32 Vc = StrandVertexCounts[FStrandID(StrandIndex)];
					FVector3f N(0.0f, 0.0f, 1.0f);
					if (Vc >= 2 && Offset + 1 < NumVertices)
					{
						const FVector3f P0 = Positions[FVertexID(Offset)];
						const FVector3f P1 = Positions[FVertexID(Offset + 1)];
						N = (P1 - P0).GetSafeNormal();
						if (N.SizeSquared() == 0.0f)
						{
							N = FVector3f(0.0f, 0.0f, 1.0f);
							++Degenerate;
						}
					}
					else
					{
						++InvalidVertexCount;
					}
					++Count;
					RootDirMinZ = FMath::Min(RootDirMinZ, N.Z); RootDirMaxZ = FMath::Max(RootDirMaxZ, N.Z);
					RootDirSumX += N.X; RootDirSumY += N.Y; RootDirSumZ += N.Z;
					const float Raw[3] = {N.X, N.Y, N.Z};
					Hash = Fnv1aUpdate(Hash, Raw, 12);
					if (bDumpAttrs && !AttrOutDir.IsEmpty()) Dump.Append(reinterpret_cast<const uint8*>(Raw), 12);
					Offset += Vc;
				}
				Output += FString::Printf(TEXT("ATTR_ROOTDIR_STATS\tcount=%d\tmeanX=%.9g\tmeanY=%.9g\tmeanZ=%.9g\tminZ=%.9g\tmaxZ=%.9g\tdegenerateFirstSegment=%d\tinvalidVertexCount=%d\tverticesCovered=%d\thash=%s\n"),
					Count, RootDirSumX / FMath::Max(1, Count), RootDirSumY / FMath::Max(1, Count), RootDirSumZ / FMath::Max(1, Count), RootDirMinZ, RootDirMaxZ, Degenerate, InvalidVertexCount, Offset, *Hex64(Hash));
				Output += TEXT("ATTR_ROOTDIR_SOURCE\tcomputed=normalize(P1-P0); no HairDescription RootNormal/Normal attribute; formula from HairInterpolationBuilder::ExtractRoots, fallback=(0,0,1)\n");
				if (bDumpAttrs && !AttrOutDir.IsEmpty() && Dump.Num() > 0)
				{
					const FString Path = FPaths::Combine(AttrOutDir, SelectedBase + TEXT("-strand-root-direction-f32.bin"));
					const bool bOk = FFileHelper::SaveArrayToFile(Dump, *Path);
					Output += FString::Printf(TEXT("ATTR_BIN_ROOTDIR\t%s\t%d\t%s\t%d\t%s\n"), *Path, Dump.Num(), *Hex64(Hash), bOk ? 1 : 0, TEXT("float32x3 per strand, strand order; computed normalize(P1-P0), not a stored attribute"));
				}
			}

			UE_LOG(LogGroomCppProbe, Display, TEXT("Round 8 ATTR query done for %s: vertexWidthValid=%d strandWidthValid=%d colorValid=%d"),
				*Groom->GetName(), VertexWidths.IsValid() ? 1 : 0, StrandWidths.IsValid() ? 1 : 0, VertexColors.IsValid() ? 1 : 0);
		}

		// ---------------- Round 8: GroomBindingAsset root/triangle/barycentric evidence ----------------
		if (BindingPaths.IsValidIndex(AssetIndex) && !BindingPaths[AssetIndex].IsEmpty())
		{
			const FString BindingObj = BindingPaths[AssetIndex];
			UGroomBindingAsset* Binding = LoadObject<UGroomBindingAsset>(nullptr, *BindingObj);
			Output += FString::Printf(TEXT("BINDING_LOAD\t%d\t%s\t%s\n"), Binding ? 1 : 0, *BindingObj, Binding ? *Binding->GetPathName() : TEXT("null"));
			if (Binding != nullptr)
			{
				Output += FString::Printf(TEXT("BINDING_BEFORE_COMPILE\tisCompiling=%d\tisValid=%d\tplatformGroups=%d\n"), Binding->IsCompiling() ? 1 : 0, Binding->IsValid() ? 1 : 0, Binding->GetHairGroupsPlatformData().Num());
				// PostLoad schedules BeginCacheDerivedDatas() asynchronously. Wait for it,
				// otherwise the platform root arrays are empty in an unattended commandlet.
				FGroomBindingCompilingManager::Get().FinishCompilation({ Binding });
				Output += FString::Printf(TEXT("BINDING_AFTER_COMPILE\tisCompiling=%d\tisValid=%d\tplatformGroups=%d\n"), Binding->IsCompiling() ? 1 : 0, Binding->IsValid() ? 1 : 0, Binding->GetHairGroupsPlatformData().Num());
				if (Binding->IsValid() && Binding->GetHairGroupsPlatformData().Num() > 0)
				{
					Binding->StreamInForCPUAccess(true);
				}
				Output += FString::Printf(TEXT("BINDING_META\ttype=%d\tnumberOfInterpolationPoints=%d\tmatchingSection=%d\ttargetBindingAttribute=%s\tsource=%s\ttarget=%s\n"),
					(int32)Binding->GetGroomBindingType(), Binding->GetNumInterpolationPoints(), Binding->GetMatchingSection(),
					*Binding->GetTargetBindingAttribute().ToString(),
					Binding->GetSourceSkeletalMesh() ? *Binding->GetSourceSkeletalMesh()->GetPathName() : TEXT("null"),
					Binding->GetTargetSkeletalMesh() ? *Binding->GetTargetSkeletalMesh()->GetPathName() : TEXT("null"));
				const TArray<FGoomBindingGroupInfo>& GInfos = Binding->GetGroupInfos();
				Output += FString::Printf(TEXT("BINDING_GROUP_INFOS\t%d\n"), GInfos.Num());
				for (int32 Gi = 0; Gi < GInfos.Num(); ++Gi)
				{
					Output += FString::Printf(TEXT("BINDING_GROUP_INFO\t%d\trenRoots=%d\trenLODs=%d\tsimRoots=%d\tsimLODs=%d\n"),
						Gi, GInfos[Gi].RenRootCount, GInfos[Gi].RenLODCount, GInfos[Gi].SimRootCount, GInfos[Gi].SimLODCount);
				}
				const TArray<UGroomBindingAsset::FHairGroupPlatformData>& HGP = Binding->GetHairGroupsPlatformData();
				Output += FString::Printf(TEXT("BINDING_PLATFORM_GROUPS\t%d\n"), HGP.Num());
				for (int32 Gi = 0; Gi < HGP.Num(); ++Gi)
				{
					const UGroomBindingAsset::FHairGroupPlatformData& GP = HGP[Gi];
					Output += FString::Printf(TEXT("BINDING_PLATFORM_GROUP\t%d\ttargetMeshMinLOD=%d\trenLODs=%d\tsimLODs=%d\tcardsRootSets=%d\n"),
						Gi, GP.TargetMeshMinLOD, GP.RenRootBulkDatas.Num(), GP.SimRootBulkDatas.Num(), GP.CardsRootBulkDatas.Num());
					const FHairStrandsRootBulkData* ShowBulk = GP.RenRootBulkDatas.Num() > 0 ? &GP.RenRootBulkDatas[0] : nullptr;
					if (ShowBulk != nullptr)
					{
						const FHairStrandsRootBulkData::FHeader& H = ShowBulk->Header;
						Output += FString::Printf(TEXT("BINDING_REN0_HEADER\tgroup=%d\tLODIndex=%d\tRootCount=%u\tPointCount=%u\tSampleCount=%u\tMeshSectionCount=%u\tUniqueTriangleCount=%u\tFlags=%u\tbulkRootToUniqueLoaded=%d\tbulkBaryLoaded=%d\tbulkUniqueTriLoaded=%d\tbulkRestTriLoaded=%d\n"),
							Gi, H.LODIndex, H.RootCount, H.PointCount, H.SampleCount, H.MeshSectionCount, H.UniqueTriangleCount, H.Flags,
							ShowBulk->Data.RootToUniqueTriangleIndexBuffer.IsBulkDataLoaded() ? 1 : 0,
							ShowBulk->Data.RootBarycentricBuffer.IsBulkDataLoaded() ? 1 : 0,
							ShowBulk->Data.UniqueTriangleIndexBuffer.IsBulkDataLoaded() ? 1 : 0,
							ShowBulk->Data.RestUniqueTrianglePositionBuffer.IsBulkDataLoaded() ? 1 : 0);
					}
					const FHairStrandsRootBulkData* ShowSim = GP.SimRootBulkDatas.Num() > 0 ? &GP.SimRootBulkDatas[0] : nullptr;
					if (ShowSim != nullptr)
					{
						const FHairStrandsRootBulkData::FHeader& H = ShowSim->Header;
						Output += FString::Printf(TEXT("BINDING_SIM0_HEADER\tgroup=%d\tLODIndex=%d\tRootCount=%u\tPointCount=%u\tSampleCount=%u\tMeshSectionCount=%u\tUniqueTriangleCount=%u\tFlags=%u\n"),
							Gi, H.LODIndex, H.RootCount, H.PointCount, H.SampleCount, H.MeshSectionCount, H.UniqueTriangleCount, H.Flags);
					}
				}

				// The source root positions are in the exact same HairDescription order.
				if (Groom->GetName() == TEXT("G_Hair_F_Ponytail_MessyWavy_01") && HGP.Num() == 1)
				{
					TArray<FVector3f> RenRoots;
					TArray<FVector3f> SimRoots;
					int32 ScanOffset = 0;
					for (int32 StrandIndex = 0; StrandIndex < NumStrands; ++StrandIndex)
					{
						const int32 Vc = StrandVertexCounts[FStrandID(StrandIndex)];
						const bool bGuide = StrandGuides.IsValid() && StrandGuides[FStrandID(StrandIndex)] == 1;
						if (Vc > 0 && ScanOffset < NumVertices)
						{
							const FVector3f R = Positions[FVertexID(ScanOffset)];
							(bGuide ? SimRoots : RenRoots).Add(R);
						}
						ScanOffset += Vc;
					}
					Output += FString::Printf(TEXT("BINDING_ROOT_ORDER\trenRoots=%d\tsimRoots=%d\tallVertexCountsSum=%d\n"), RenRoots.Num(), SimRoots.Num(), ScanOffset);

					auto AnalyzeRootBulk = [&](const TCHAR* Kind, const FHairStrandsRootBulkData& Bulk, const TArray<FVector3f>& SourceRoots)
					{
						const FHairStrandsRootBulkData::FHeader& H = Bulk.Header;
						Output += FString::Printf(TEXT("BINDING_ROOT_BULK\t%s\trootCount=%u\tsourceRoots=%d\tpointCount=%u\tsampleCount=%u\tuniqueTriangles=%u\n"),
							Kind, H.RootCount, SourceRoots.Num(), H.PointCount, H.SampleCount, H.UniqueTriangleCount);
						const bool bLoaded = Bulk.Data.RootToUniqueTriangleIndexBuffer.IsBulkDataLoaded()
							&& Bulk.Data.RootBarycentricBuffer.IsBulkDataLoaded()
							&& Bulk.Data.RestUniqueTrianglePositionBuffer.IsBulkDataLoaded()
							&& Bulk.Data.UniqueTriangleIndexBuffer.IsBulkDataLoaded();
						if (!bLoaded)
						{
							Output += FString::Printf(TEXT("BINDING_ROOT_DECODE\t%s\tskipped_bulk_not_loaded=1\n"), Kind);
							return;
						}
						FHairStrandsRootData RD;
						FGroomBindingBuilder::GetRootData(RD, Bulk);
						Output += FString::Printf(TEXT("BINDING_ROOT_DATA\t%s\tRootCount=%u\tPointCount=%u\tSampleCount=%u\tuniqueTri=%u\trestTri=%d\trootBary=%d\trootToUnique=%d\tweights=%d\tsampleIndices=%d\trestSamples=%d\n"),
							Kind, RD.RootCount, RD.PointCount, RD.SampleCount, RD.UniqueTriangleIndexBuffer.Num(), RD.RestUniqueTrianglePositionBuffer.Num(), RD.RootBarycentricBuffer.Num(), RD.RootToUniqueTriangleIndexBuffer.Num(), RD.MeshInterpolationWeightsBuffer.Num(), RD.MeshSampleIndicesBuffer.Num(), RD.RestSamplePositionsBuffer.Num());
						if (RD.RootToUniqueTriangleIndexBuffer.Num() != SourceRoots.Num() || RD.RootBarycentricBuffer.Num() != SourceRoots.Num() || RD.RestUniqueTrianglePositionBuffer.Num() != (int32)RD.UniqueTriangleIndexBuffer.Num() * 3)
						{
							Output += FString::Printf(TEXT("BINDING_ROOT_DECODE\t%s\tcount_or_array_mismatch=1\n"), Kind);
							return;
						}
						TArray<float> Distances;
						Distances.Reserve(SourceRoots.Num());
						double SumD=0, SumDz=0, SumDx=0, SumDy=0;
						float MinD=TNumericLimits<float>::Max(), MaxD=TNumericLimits<float>::Lowest();
						float MinDz=TNumericLimits<float>::Max(), MaxDz=TNumericLimits<float>::Lowest();
						float SourceMaxZ=TNumericLimits<float>::Lowest();
						float BoundMaxZ=TNumericLimits<float>::Lowest();
						float BoundMinZ=TNumericLimits<float>::Max();
						int32 InvalidIdx=0, InvalidBary=0, Far10=0;
						uint64 BoundPosHash=14695981039346656037ULL;
						for (int32 i=0; i<SourceRoots.Num(); ++i)
						{
							const uint32 Uid=RD.RootToUniqueTriangleIndexBuffer[i];
							const uint32 Packed=RD.RootBarycentricBuffer[i];
							const FVector2f Bxy=UnpackHairBarycentricsLocal(Packed);
							const float B2=1.0f-Bxy.X-Bxy.Y;
							if (Uid >= (uint32)RD.UniqueTriangleIndexBuffer.Num() || Uid*3+2 >= (uint32)RD.RestUniqueTrianglePositionBuffer.Num()
								|| !FMath::IsFinite(Bxy.X) || !FMath::IsFinite(Bxy.Y) || !FMath::IsFinite(B2))
							{
								if (Uid >= (uint32)RD.UniqueTriangleIndexBuffer.Num() || Uid*3+2 >= (uint32)RD.RestUniqueTrianglePositionBuffer.Num()) ++InvalidIdx; else ++InvalidBary;
								continue;
							}
							const FVector4f& T0=RD.RestUniqueTrianglePositionBuffer[Uid*3+0];
							const FVector4f& T1=RD.RestUniqueTrianglePositionBuffer[Uid*3+1];
							const FVector4f& T2=RD.RestUniqueTrianglePositionBuffer[Uid*3+2];
							const FVector3f BP = FVector3f(T0.X,T0.Y,T0.Z)*Bxy.X + FVector3f(T1.X,T1.Y,T1.Z)*Bxy.Y + FVector3f(T2.X,T2.Y,T2.Z)*B2;
							const FVector3f D = SourceRoots[i]-BP;
							const float Dist=FMath::Sqrt(D|D);
							Distances.Add(Dist);
							SumD+=Dist; SumDx+=D.X; SumDy+=D.Y; SumDz+=D.Z;
							MinD=FMath::Min(MinD,Dist); MaxD=FMath::Max(MaxD,Dist);
							MinDz=FMath::Min(MinDz,D.Z); MaxDz=FMath::Max(MaxDz,D.Z);
							SourceMaxZ=FMath::Max(SourceMaxZ,SourceRoots[i].Z);
							BoundMaxZ=FMath::Max(BoundMaxZ,BP.Z); BoundMinZ=FMath::Min(BoundMinZ,BP.Z);
							if (Dist>10.0f) ++Far10;
							const float Braw[3]={BP.X,BP.Y,BP.Z};
							BoundPosHash=Fnv1aUpdate(BoundPosHash,Braw,12);
						}
						Distances.Sort();
						const int32 N=Distances.Num();
						const float P50=N?Distances[FMath::Clamp(N/2,0,N-1)]:0;
						const float P95=N?Distances[FMath::Clamp((N*95)/100,0,N-1)]:0;
						const float P99=N?Distances[FMath::Clamp((N*99)/100,0,N-1)]:0;
						Output += FString::Printf(TEXT("BINDING_ROOT_DISTANCE\t%s\tvalid=%d\tinvalidIndex=%d\tinvalidBary=%d\tmin=%.9g\tmean=%.9g\tmax=%.9g\tp50=%.9g\tp95=%.9g\tp99=%.9g\tmeanDx=%.9g\tmeanDy=%.9g\tmeanDz=%.9g\tminDz=%.9g\tmaxDz=%.9g\tcountFar10cm=%d\tsourceRootMaxZ=%.9g\tboundRootMinZ=%.9g\tboundRootMaxZ=%.9g\tboundRootTop=%.9g\tboundPosHash=%s\n"),
							Kind, N, InvalidIdx, InvalidBary, MinD, SumD/FMath::Max(1,N), MaxD, P50, P95, P99, SumDx/FMath::Max(1,N), SumDy/FMath::Max(1,N), SumDz/FMath::Max(1,N), MinDz, MaxDz, Far10, SourceMaxZ, BoundMinZ, BoundMaxZ, BoundMaxZ-BoundMinZ, *Hex64(BoundPosHash));
					};
					// The render strands were built with bAllowCurveReordering=true (GroomAsset.cpp:631).
					// GetCurveShuffleIndices (GroomBuilder.cpp:2825) is deterministic; reproduce its
					// exact FRandomStream seed and swap sequence so RootData order matches.
					TArray<FVector3f> ShuffledRenRoots;
					{
						const int32 CurveCount = RenRoots.Num();
						TArray<uint32> CurveRandomizedIndex;
						CurveRandomizedIndex.SetNum(CurveCount);
						for (uint32 i=0; i<(uint32)CurveCount; ++i) CurveRandomizedIndex[i] = i;
						FRandomStream Random;
						Random.Initialize(0xdeedbeed);
						for (uint32 i=0; i<(uint32)CurveCount; ++i)
						{
							const uint32 RandIndex = (uint32)Random.RandRange(0, CurveCount - 1);
							CurveRandomizedIndex.Swap(i, RandIndex);
						}
						ShuffledRenRoots.Reserve(CurveCount);
						for (int32 i=0; i<CurveCount; ++i) ShuffledRenRoots.Add(RenRoots[CurveRandomizedIndex[i]]);
						Output += FString::Printf(TEXT("BINDING_REN_SHUFFLE\tcurveCount=%d\tseed=0xdeedbeed\tmethod=GroomBuilder::GetCurveShuffleIndices\tfirst=%u,%u,%u,%u,%u,%u,%u,%u\n"),
							CurveCount, CurveRandomizedIndex[0], CurveRandomizedIndex[1], CurveRandomizedIndex[2], CurveRandomizedIndex[3], CurveRandomizedIndex[4], CurveRandomizedIndex[5], CurveRandomizedIndex[6], CurveRandomizedIndex[7]);
					}
					if (HGP[0].RenRootBulkDatas.Num() > 0) AnalyzeRootBulk(TEXT("ren_shuffled"), HGP[0].RenRootBulkDatas[0], ShuffledRenRoots);
					if (HGP[0].SimRootBulkDatas.Num() > 0) AnalyzeRootBulk(TEXT("sim"), HGP[0].SimRootBulkDatas[0], SimRoots);
				}
			}
		}
		UE_LOG(LogGroomCppProbe, Display, TEXT("Round 8 binding query done for %s"), *Groom->GetName());
		UE_LOG(LogGroomCppProbe, Display, TEXT("Probed %s: strands=%d vertices=%d guides=%d guide_vertices=%lld"), *Groom->GetName(), NumStrands, NumVertices, GuideStrands, static_cast<long long>(GuideVertices));
	}

	Output += FString::Printf(TEXT("GUIDEBIN\t%s\t%u\t%u\t%d\n"), *GuideBinPath, DumpedGuideStrands, DumpedGuideVertices, GuideDump.Num());
	if (!GuideBinPath.IsEmpty())
	{
		if (FFileHelper::SaveArrayToFile(GuideDump, *GuideBinPath))
		{
			UE_LOG(LogGroomCppProbe, Display, TEXT("Wrote %d guide vertex float32 triples (%d bytes) to %s"), DumpedGuideVertices, GuideDump.Num(), *GuideBinPath);
			Output += TEXT("GUIDEBIN_OK\t1\n");
		}
		else
		{
			Output += TEXT("GUIDEBIN_OK\t0\n");
			UE_LOG(LogGroomCppProbe, Error, TEXT("Failed to write guide binary %s"), *GuideBinPath);
		}
	}

	if (!FullVertexBinPath.IsEmpty() && !StrandMetaBinPath.IsEmpty())
	{
		const bool bFullVerticesOk = FFileHelper::SaveArrayToFile(FullVertexDump, *FullVertexBinPath);
		const bool bStrandMetaOk = FFileHelper::SaveArrayToFile(StrandMetaDump, *StrandMetaBinPath);
		Output += FString::Printf(TEXT("FULLBIN_VERTEX\t%s\t%d\t%lld\n"), *FullVertexBinPath, FullVertexDump.Num(), static_cast<long long>(FullVertexDump.Num()) / 12);
		Output += FString::Printf(TEXT("FULLBIN_STRAND\t%s\t%d\t%lld\n"), *StrandMetaBinPath, StrandMetaDump.Num(), static_cast<long long>(StrandMetaDump.Num()) / 12);
		Output += FString::Printf(TEXT("FULLBIN_VERTEX_OK\t%d\n"), bFullVerticesOk ? 1 : 0);
		Output += FString::Printf(TEXT("FULLBIN_STRAND_OK\t%d\n"), bStrandMetaOk ? 1 : 0);
		UE_LOG(LogGroomCppProbe, Display, TEXT("Wrote full vertex dump %d bytes (%d triples) to %s; strand meta %d bytes to %s"), FullVertexDump.Num(), FullVertexDump.Num() / 12, *FullVertexBinPath, StrandMetaDump.Num(), *StrandMetaBinPath);
	}

	// ---------------- Round 8B: built Texture2D platform data (C++ / real RHI) ----------------
	if (!TextureListPath.IsEmpty())
	{
		TArray<FString> TexturePaths;
		const bool bLoadedTexList = FFileHelper::LoadFileToStringArray(TexturePaths, *TextureListPath);
		Output += FString::Printf(TEXT("TEX_LIST\tloaded=%d\tcount=%d\tpath=%s\n"), bLoadedTexList ? 1 : 0, TexturePaths.Num(), *TextureListPath);
		for (int32 Ti = 0; Ti < TexturePaths.Num(); ++Ti)
		{
			FString ObjectPath = TexturePaths[Ti];
			if (!ObjectPath.Contains(TEXT(".")))
			{
				ObjectPath += TEXT(".") + FPaths::GetBaseFilename(ObjectPath);
			}
			UTexture2D* Tex = LoadObject<UTexture2D>(nullptr, *ObjectPath);
			Output += FString::Printf(TEXT("TEX_LOAD\t%d\t%s\t%s\n"), Tex ? 1 : 0, *TexturePaths[Ti], Tex ? *Tex->GetPathName() : TEXT("null"));
			if (Tex == nullptr) continue;
			Output += FString::Printf(TEXT("TEX_ASSET_PROPS\t%d\tSRGB=%d\tCompressionSettings=%d\tLODGroup=%d\tMipGenSettings=%d\tAvailability=%d\tNeverStream=%d\tVirtualTextureStreaming=%d\tSourceSizeX=%d\tSourceSizeY=%d\n"),
				Ti, Tex->SRGB ? 1 : 0, (int32)Tex->CompressionSettings.GetValue(), (int32)Tex->LODGroup.GetValue(), (int32)Tex->MipGenSettings.GetValue(), (int32)Tex->Availability, Tex->NeverStream ? 1 : 0, Tex->VirtualTextureStreaming ? 1 : 0, (int32)Tex->Source.GetSizeX(), (int32)Tex->Source.GetSizeY());
			const bool bAsyncBefore = Tex->IsAsyncCacheComplete();
			const FTexturePlatformData* PD0 = Tex->GetPlatformData();
			Output += FString::Printf(TEXT("TEX_BEFORE_BUILD\t%d\tasyncComplete=%d\tplatformData=%d\tpixelFormat=%d\tmips=%d\tSizeX=%d\tSizeY=%d\n"),
				Ti, bAsyncBefore ? 1 : 0, PD0 ? 1 : 0, PD0 ? (int32)PD0->PixelFormat : -1, PD0 ? PD0->Mips.Num() : -1, PD0 ? PD0->SizeX : -1, PD0 ? PD0->SizeY : -1);
			// The UTexture documentation says to call BlockOnAnyAsyncBuild before
			// reading PlatformData. UpdateResourceWithParams(Synchronous) asks
			// the editor texture compiler to fetch/build derived data synchronously.
			Tex->UpdateResourceWithParams(UTexture::EUpdateResourceFlags::Synchronous);
			Tex->BlockOnAnyAsyncBuild();
			{
				TArray<UTexture*> TexArray;
				TexArray.Add(Tex);
				FTextureCompilingManager::Get().FinishCompilation(TexArray);
			}
			Tex->WaitForPendingInitOrStreaming();
			const FTexturePlatformData* PD = Tex->GetPlatformData();
			const int32 NumMipsCalculated = Tex->GetNumMips();
			Output += FString::Printf(TEXT("TEX_AFTER_BUILD\t%d\tasyncComplete=%d\tplatformData=%d\tpixelFormat=%d\tpixelFormatName=%s\tNumMipsApi=%d\tMipsNum=%d\tSizeX=%d\tSizeY=%d\tPackedData=%u\tSRGB=%d\n"),
				Ti, Tex->IsAsyncCacheComplete() ? 1 : 0, PD ? 1 : 0, PD ? (int32)PD->PixelFormat : -1,
				PD ? GetPixelFormatString(PD->PixelFormat) : TEXT("null"), NumMipsCalculated, PD ? PD->Mips.Num() : -1,
				PD ? PD->SizeX : -1, PD ? PD->SizeY : -1, PD ? PD->PackedData : 0, Tex->SRGB ? 1 : 0);
			if (PD != nullptr)
			{
				const int32 ShowMips = FMath::Min(PD->Mips.Num(), 20);
				for (int32 Mi = 0; Mi < ShowMips; ++Mi)
				{
					const FTexture2DMipMap& M = PD->Mips[Mi];
					Output += FString::Printf(TEXT("TEX_MIP\t%d\t%d\tSizeX=%d\tSizeY=%d\tSizeZ=%d\tbulkBytes=%lld\tbulkLoaded=%d\n"),
						Ti, Mi, (int32)M.SizeX, (int32)M.SizeY, (int32)M.SizeZ, (long long)M.BulkData.GetBulkDataSize(), M.BulkData.IsBulkDataLoaded() ? 1 : 0);
				}
				int64 SumBulk = 0;
				for (int32 Mi = 0; Mi < PD->Mips.Num(); ++Mi) SumBulk += PD->Mips[Mi].BulkData.GetBulkDataSize();
				Output += FString::Printf(TEXT("TEX_MIPS_TOTAL\t%d\tcount=%d\tsumBulkBytes=%lld\n"), Ti, PD->Mips.Num(), (long long)SumBulk);
			}
			FSharedImageConstRef Cpu = Tex->GetCPUCopy();
			const bool bCpuValid = Cpu.IsValid();
			Output += FString::Printf(TEXT("TEX_CPUC_COPY\t%d\tvalid=%d\n"), Ti, bCpuValid ? 1 : 0);
			if (bCpuValid)
			{
				Output += FString::Printf(TEXT("TEX_CPUC_COPY_INFO\t%d\twidth=%lld\theight=%lld\trawBytes=%lld\tformat=%d\n"),
					Ti, (long long)Cpu->GetWidth(), (long long)Cpu->GetHeight(), (long long)Cpu->RawData.Num(), (int32)Cpu->Format);
			}
			Output += FString::Printf(TEXT("TEX_CPUC_FIELD\t%d\tplatformDataCPUCopyValid=%d\n"), Ti, (PD && PD->CPUCopy.IsValid()) ? 1 : 0);
		}
	}

	Output += FString::Printf(TEXT("DONE\t1\n"));
	if (OutPath.IsEmpty() || !FFileHelper::SaveStringToFile(Output, *OutPath, FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM))
	{
		UE_LOG(LogGroomCppProbe, Error, TEXT("Could not write output %s"), *OutPath);
		return 1;
	}
	UE_LOG(LogGroomCppProbe, Display, TEXT("GroomCppProbe done: %s"), *OutPath);
	return 0;
}
