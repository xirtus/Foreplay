#include "ClothCppProbe.h"

#include "Modules/ModuleManager.h"
#include "ChaosClothAsset/ClothAsset.h"
#include "ChaosClothAsset/CollectionClothFacade.h"
#include "ChaosOutfitAsset/OutfitAsset.h"
#include "Misc/FileHelper.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Misc/EngineVersion.h"

DEFINE_LOG_CATEGORY_STATIC(LogClothCppProbe, Display, All);
IMPLEMENT_MODULE(FDefaultModuleImpl, ClothCppProbe);

using UE::Chaos::ClothAsset::FCollectionClothConstFacade;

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

static FString MakeObjectPath(const FString& PackagePath)
{
	FString ObjectPath = PackagePath;
	if (!ObjectPath.Contains(TEXT(".")))
	{
		ObjectPath += TEXT(".") + FPaths::GetBaseFilename(PackagePath);
	}
	return ObjectPath;
}

int32 UClothCppProbeCommandlet::Main(const FString& Params)
{
	FString OutPath;
	FString AssetListPath;
	FString OutfitListPath;
	FString DataBinPath;
	FParse::Value(*Params, TEXT("Out="), OutPath);
	FParse::Value(*Params, TEXT("AssetList="), AssetListPath);
	FParse::Value(*Params, TEXT("OutfitList="), OutfitListPath);
	FParse::Value(*Params, TEXT("DataBin="), DataBinPath);
	UE_LOG(LogClothCppProbe, Display, TEXT("ClothCppProbe start: Out=%s AssetList=%s"), *OutPath, *AssetListPath);

	TArray<FString> AssetPaths;
	if (AssetListPath.IsEmpty() || !FFileHelper::LoadFileToStringArray(AssetPaths, *AssetListPath))
	{
		UE_LOG(LogClothCppProbe, Error, TEXT("Could not read asset list %s"), *AssetListPath);
		return 1;
	}

	FString Output;
	Output.Reserve(1 << 20);
	Output += TEXT("#MC_TINA_CLOTH_CPP_PROBE_V1\n");
	Output += FString::Printf(TEXT("ENGINE\t%s\n"), *FEngineVersion::Current().ToString());
	Output += FString::Printf(TEXT("ASSET_COUNT\t%d\n"), AssetPaths.Num());

	TArray<uint8> Data;
	if (!DataBinPath.IsEmpty())
	{
		Data.Reserve(24 * 1024 * 1024);
	}

	// Warm-up pass. On this machine the first LoadObject of the commandlet can
	// return null for a package that then loads correctly immediately afterward.
	for (const FString& PackagePath : AssetPaths)
	{
		const FString ObjectPath = MakeObjectPath(PackagePath);
		UChaosClothAsset* Warm = LoadObject<UChaosClothAsset>(nullptr, *ObjectPath);
		Output += FString::Printf(TEXT("WARMUP\t%s\t%d\n"), *ObjectPath, Warm ? 1 : 0);
		if (Warm != nullptr)
		{
			break;
		}
	}

	for (int32 AssetIndex = 0; AssetIndex < AssetPaths.Num(); ++AssetIndex)
	{
		const FString& PackagePath = AssetPaths[AssetIndex];
		const FString ObjectPath = MakeObjectPath(PackagePath);
		Output += FString::Printf(TEXT("ASSET\t%d\t%s\n"), AssetIndex, *PackagePath);

		UChaosClothAsset* Cloth = LoadObject<UChaosClothAsset>(nullptr, *ObjectPath);
		if (Cloth == nullptr)
		{
			Output += TEXT("LOAD\t0\n");
			continue;
		}
		Output += TEXT("LOAD\t1\n");
		Output += FString::Printf(TEXT("OBJECT\t%s\n"), *Cloth->GetPathName());

		const TArray<TSharedRef<const FManagedArrayCollection>>& Collections = Cloth->GetClothCollections();
		Output += FString::Printf(TEXT("COLLECTIONS\t%d\n"), Collections.Num());
		UE_LOG(LogClothCppProbe, Display, TEXT("%s collections=%d"), *Cloth->GetName(), Collections.Num());

		for (int32 LodIndex = 0; LodIndex < Collections.Num(); ++LodIndex)
		{
			const TSharedRef<const FManagedArrayCollection>& Collection = Collections[LodIndex];
			FCollectionClothConstFacade Facade(Collection);
			const bool bValid = Facade.IsValid();
			Output += FString::Printf(TEXT("COLLECTION\t%d\tvalid=%d\n"), LodIndex, bValid ? 1 : 0);
			if (!bValid)
			{
				continue;
			}

			const bool bHasRender = Facade.HasValidRenderData();
			const bool bHasSim = Facade.HasValidSimulationData();
			const bool bHasData = Facade.HasValidData();
			const int32 NumRenderPatterns = Facade.GetNumRenderPatterns();
			const int32 NumRenderVertices = Facade.GetNumRenderVertices();
			const int32 NumRenderFaces = Facade.GetNumRenderFaces();
			const int32 NumSimPatterns = Facade.GetNumSimPatterns();
			const int32 NumSimVertices2D = Facade.GetNumSimVertices2D();
			const int32 NumSimVertices3D = Facade.GetNumSimVertices3D();
			const int32 NumSimFaces = Facade.GetNumSimFaces();
			Output += FString::Printf(TEXT("CLOTHCOUNTS\t%d\thasRender=%d\thasSim=%d\thasData=%d\trenderPatterns=%d\trenderVertices=%d\trenderFaces=%d\tsimPatterns=%d\tsimVertices2D=%d\tsimVertices3D=%d\tsimFaces=%d\n"),
				LodIndex, bHasRender ? 1 : 0, bHasSim ? 1 : 0, bHasData ? 1 : 0,
				NumRenderPatterns, NumRenderVertices, NumRenderFaces, NumSimPatterns,
				NumSimVertices2D, NumSimVertices3D, NumSimFaces);

			const auto RenderPositions = Facade.GetRenderPosition();
			const auto RenderNormals = Facade.GetRenderNormal();
			const auto RenderTangentU = Facade.GetRenderTangentU();
			const auto RenderTangentV = Facade.GetRenderTangentV();
			const auto RenderUVs = Facade.GetRenderUVs();
			const auto RenderColor = Facade.GetRenderColor();
			const auto RenderIndices = Facade.GetRenderIndices();
			const auto RenderBoneIndices = Facade.GetRenderBoneIndices();
			const auto RenderBoneWeights = Facade.GetRenderBoneWeights();
			const auto SimPosition3D = Facade.GetSimPosition3D();
			const auto SimPosition2D = Facade.GetSimPosition2D();
			const auto SimNormal = Facade.GetSimNormal();
			const auto SimIndices3D = Facade.GetSimIndices3D();
			const auto SimIndices2D = Facade.GetSimIndices2D();
			const auto SimVertex3DLookup = Facade.GetSimVertex3DLookup();
			const auto SimBoneIndices = Facade.GetSimBoneIndices();
			const auto SimBoneWeights = Facade.GetSimBoneWeights();
			int32 MinUvChannels = MAX_int32;
			int32 MaxUvChannels = 0;
			int64 TotalUvComponents = 0;
			for (const TArray<FVector2f>& Uv : RenderUVs)
			{
				MinUvChannels = FMath::Min(MinUvChannels, Uv.Num());
				MaxUvChannels = FMath::Max(MaxUvChannels, Uv.Num());
				TotalUvComponents += Uv.Num();
			}
			if (RenderUVs.Num() == 0)
			{
				MinUvChannels = 0;
			}
			int64 TotalBoneInfluences = 0;
			int32 MaxBoneInfluences = 0;
			for (const TArray<int32>& I : RenderBoneIndices)
			{
				TotalBoneInfluences += I.Num();
				MaxBoneInfluences = FMath::Max(MaxBoneInfluences, I.Num());
			}

			Output += FString::Printf(TEXT("RENDER_ARRAYS\t%d\tposition=%d\tnormal=%d\ttangentU=%d\ttangentV=%d\tuvs=%d\tcolor=%d\tindices=%d\tboneIndices=%d\tboneWeights=%d\tuvChannelsMin=%d\tuvChannelsMax=%d\tuvComponents=%lld\tboneInfluences=%lld\tboneInfluencesMax=%d\n"),
				LodIndex, RenderPositions.Num(), RenderNormals.Num(), RenderTangentU.Num(), RenderTangentV.Num(),
				RenderUVs.Num(), RenderColor.Num(), RenderIndices.Num(), RenderBoneIndices.Num(), RenderBoneWeights.Num(),
				MinUvChannels, MaxUvChannels, static_cast<long long>(TotalUvComponents),
				static_cast<long long>(TotalBoneInfluences), MaxBoneInfluences);
			Output += FString::Printf(TEXT("SIM_ARRAYS\t%d\tposition3D=%d\tnormal=%d\tindices3D=%d\tposition2D=%d\tindices2D=%d\tlookup3D=%d\n"),
				LodIndex, SimPosition3D.Num(), SimNormal.Num(), SimIndices3D.Num(), SimPosition2D.Num(), SimIndices2D.Num(), SimVertex3DLookup.Num());

			if (RenderPositions.Num() > 0)
			{
				const FVector3f P = RenderPositions[0];
				Output += FString::Printf(TEXT("SAMPLE_RENDER_POSITION\t%d\t0\t%.9g\t%.9g\t%.9g\n"), LodIndex, P.X, P.Y, P.Z);
			}
			if (RenderUVs.Num() > 0)
			{
				for (int32 C = 0; C < RenderUVs[0].Num() && C < 8; ++C)
				{
					Output += FString::Printf(TEXT("SAMPLE_RENDER_UV\t%d\t0\t%d\t%.9g\t%.9g\n"), LodIndex, C, RenderUVs[0][C].X, RenderUVs[0][C].Y);
				}
			}
			if (RenderIndices.Num() > 0)
			{
				const FIntVector3 I = RenderIndices[0];
				Output += FString::Printf(TEXT("SAMPLE_RENDER_FACE\t%d\t0\t%d\t%d\t%d\n"), LodIndex, I.X, I.Y, I.Z);
			}
			if (SimPosition3D.Num() > 0)
			{
				const FVector3f P = SimPosition3D[0];
				Output += FString::Printf(TEXT("SAMPLE_SIM_POSITION\t%d\t0\t%.9g\t%.9g\t%.9g\n"), LodIndex, P.X, P.Y, P.Z);
			}
			if (SimIndices3D.Num() > 0)
			{
				const FIntVector3 I = SimIndices3D[0];
				Output += FString::Printf(TEXT("SAMPLE_SIM_FACE\t%d\t0\t%d\t%d\t%d\n"), LodIndex, I.X, I.Y, I.Z);
			}
			if (SimVertex3DLookup.Num() > 0)
			{
				Output += FString::Printf(TEXT("SAMPLE_SIM_LOOKUP3D\t%d\t0\t%d\n"), LodIndex, SimVertex3DLookup[0]);
			}

			if (!DataBinPath.IsEmpty())
			{
				auto AddBlock = [&](const TCHAR* BlockName, const void* DataPtr, int32 ByteCount, int32 ElementCount, const TCHAR* Kind)
				{
					const int32 BlockOffset = Data.Num();
					if (ByteCount > 0)
					{
						Data.Append(static_cast<const uint8*>(DataPtr), ByteCount);
					}
					const uint64 BlockHash = ByteCount > 0 ? Fnv1aUpdate(14695981039346656037ULL, DataPtr, ByteCount) : 14695981039346656037ULL;
					Output += FString::Printf(TEXT("DATABLOCK\t%d\t%d\t%s\t%d\t%d\t%d\t%s\t%s\n"), AssetIndex, LodIndex, BlockName, BlockOffset, ElementCount, ByteCount, Kind, *Hex64(BlockHash));
				};

				AddBlock(TEXT("render_positions"), RenderPositions.GetData(), RenderPositions.Num() * static_cast<int32>(sizeof(FVector3f)), RenderPositions.Num(), TEXT("f32x3"));
				AddBlock(TEXT("render_normals"), RenderNormals.GetData(), RenderNormals.Num() * static_cast<int32>(sizeof(FVector3f)), RenderNormals.Num(), TEXT("f32x3"));
				AddBlock(TEXT("render_tangent_u"), RenderTangentU.GetData(), RenderTangentU.Num() * static_cast<int32>(sizeof(FVector3f)), RenderTangentU.Num(), TEXT("f32x3"));
				AddBlock(TEXT("render_tangent_v"), RenderTangentV.GetData(), RenderTangentV.Num() * static_cast<int32>(sizeof(FVector3f)), RenderTangentV.Num(), TEXT("f32x3"));
				AddBlock(TEXT("render_colors"), RenderColor.GetData(), RenderColor.Num() * static_cast<int32>(sizeof(FLinearColor)), RenderColor.Num(), TEXT("f32x4"));
				AddBlock(TEXT("render_indices"), RenderIndices.GetData(), RenderIndices.Num() * static_cast<int32>(sizeof(FIntVector3)), RenderIndices.Num(), TEXT("i32x3"));

				TArray<int32> RenderUvChannelCounts;
				TArray<FVector2f> RenderUvFlat;
				RenderUvChannelCounts.Reserve(RenderUVs.Num());
				RenderUvFlat.Reserve(static_cast<int32>(TotalUvComponents));
				int32 RenderUvChannelMismatch = 0;
				for (const TArray<FVector2f>& Uv : RenderUVs)
				{
					RenderUvChannelCounts.Add(Uv.Num());
					RenderUvFlat.Append(Uv);
					if (Uv.Num() != MaxUvChannels)
					{
						++RenderUvChannelMismatch;
					}
				}
				AddBlock(TEXT("render_uvs"), RenderUvFlat.GetData(), RenderUvFlat.Num() * static_cast<int32>(sizeof(FVector2f)), RenderUvFlat.Num(), TEXT("f32x2"));
				AddBlock(TEXT("render_uv_channel_counts"), RenderUvChannelCounts.GetData(), RenderUvChannelCounts.Num() * static_cast<int32>(sizeof(int32)), RenderUvChannelCounts.Num(), TEXT("i32"));

				TArray<int32> RenderBoneInfluenceCounts;
				TArray<int32> RenderBoneIndicesFlat;
				TArray<float> RenderBoneWeightsFlat;
				RenderBoneInfluenceCounts.Reserve(RenderBoneIndices.Num());
				RenderBoneIndicesFlat.Reserve(static_cast<int32>(TotalBoneInfluences));
				RenderBoneWeightsFlat.Reserve(static_cast<int32>(TotalBoneInfluences));
				int32 RenderBoneLengthMismatch = 0;
				for (int32 VertexIndex = 0; VertexIndex < RenderBoneIndices.Num(); ++VertexIndex)
				{
					const TArray<int32>& Indices = RenderBoneIndices[VertexIndex];
					RenderBoneInfluenceCounts.Add(Indices.Num());
					RenderBoneIndicesFlat.Append(Indices);
					if (VertexIndex < RenderBoneWeights.Num())
					{
						const TArray<float>& Weights = RenderBoneWeights[VertexIndex];
						RenderBoneWeightsFlat.Append(Weights);
						if (Weights.Num() != Indices.Num())
						{
							++RenderBoneLengthMismatch;
						}
					}
				}
				AddBlock(TEXT("render_bone_influence_counts"), RenderBoneInfluenceCounts.GetData(), RenderBoneInfluenceCounts.Num() * static_cast<int32>(sizeof(int32)), RenderBoneInfluenceCounts.Num(), TEXT("i32"));
				AddBlock(TEXT("render_bone_indices"), RenderBoneIndicesFlat.GetData(), RenderBoneIndicesFlat.Num() * static_cast<int32>(sizeof(int32)), RenderBoneIndicesFlat.Num(), TEXT("i32"));
				AddBlock(TEXT("render_bone_weights"), RenderBoneWeightsFlat.GetData(), RenderBoneWeightsFlat.Num() * static_cast<int32>(sizeof(float)), RenderBoneWeightsFlat.Num(), TEXT("f32"));

				AddBlock(TEXT("sim_positions_3d"), SimPosition3D.GetData(), SimPosition3D.Num() * static_cast<int32>(sizeof(FVector3f)), SimPosition3D.Num(), TEXT("f32x3"));
				AddBlock(TEXT("sim_normals"), SimNormal.GetData(), SimNormal.Num() * static_cast<int32>(sizeof(FVector3f)), SimNormal.Num(), TEXT("f32x3"));
				AddBlock(TEXT("sim_indices_3d"), SimIndices3D.GetData(), SimIndices3D.Num() * static_cast<int32>(sizeof(FIntVector3)), SimIndices3D.Num(), TEXT("i32x3"));
				AddBlock(TEXT("sim_positions_2d"), SimPosition2D.GetData(), SimPosition2D.Num() * static_cast<int32>(sizeof(FVector2f)), SimPosition2D.Num(), TEXT("f32x2"));
				AddBlock(TEXT("sim_indices_2d"), SimIndices2D.GetData(), SimIndices2D.Num() * static_cast<int32>(sizeof(FIntVector3)), SimIndices2D.Num(), TEXT("i32x3"));
				AddBlock(TEXT("sim_vertex_3d_lookup"), SimVertex3DLookup.GetData(), SimVertex3DLookup.Num() * static_cast<int32>(sizeof(int32)), SimVertex3DLookup.Num(), TEXT("i32"));
				const auto SimImportVertexID = Facade.GetSimImportVertexID();
				AddBlock(TEXT("sim_import_vertex_ids"), SimImportVertexID.GetData(), SimImportVertexID.Num() * static_cast<int32>(sizeof(int32)), SimImportVertexID.Num(), TEXT("i32"));

				TArray<int32> SimBoneInfluenceCounts;
				TArray<int32> SimBoneIndicesFlat;
				TArray<float> SimBoneWeightsFlat;
				int32 SimBoneLengthMismatch = 0;
				for (int32 VertexIndex = 0; VertexIndex < SimBoneIndices.Num(); ++VertexIndex)
				{
					const TArray<int32>& Indices = SimBoneIndices[VertexIndex];
					SimBoneInfluenceCounts.Add(Indices.Num());
					SimBoneIndicesFlat.Append(Indices);
					if (VertexIndex < SimBoneWeights.Num())
					{
						const TArray<float>& Weights = SimBoneWeights[VertexIndex];
						SimBoneWeightsFlat.Append(Weights);
						if (Weights.Num() != Indices.Num())
						{
							++SimBoneLengthMismatch;
						}
					}
				}
				AddBlock(TEXT("sim_bone_influence_counts"), SimBoneInfluenceCounts.GetData(), SimBoneInfluenceCounts.Num() * static_cast<int32>(sizeof(int32)), SimBoneInfluenceCounts.Num(), TEXT("i32"));
				AddBlock(TEXT("sim_bone_indices"), SimBoneIndicesFlat.GetData(), SimBoneIndicesFlat.Num() * static_cast<int32>(sizeof(int32)), SimBoneIndicesFlat.Num(), TEXT("i32"));
				AddBlock(TEXT("sim_bone_weights"), SimBoneWeightsFlat.GetData(), SimBoneWeightsFlat.Num() * static_cast<int32>(sizeof(float)), SimBoneWeightsFlat.Num(), TEXT("f32"));

				Output += FString::Printf(TEXT("DATA_CHECKS\t%d\t%d\trenderUvChannelMismatch=%d\trenderBoneLengthMismatch=%d\tsimBoneLengthMismatch=%d\tsimBoneCounts=%d\tuvFlat=%d\trenderBoneInfluences=%d\tsimBoneInfluences=%d\n"),
					AssetIndex, LodIndex, RenderUvChannelMismatch, RenderBoneLengthMismatch, SimBoneLengthMismatch,
					SimBoneInfluenceCounts.Num(), RenderUvFlat.Num(), RenderBoneIndicesFlat.Num(), SimBoneIndicesFlat.Num());

				if (RenderPositions.Num() > 0)
				{
					FVector3f MinPos(TNumericLimits<float>::Max());
					FVector3f MaxPos(TNumericLimits<float>::Lowest());
					for (const FVector3f& P : RenderPositions)
					{
						MinPos = FVector3f(FMath::Min(MinPos.X, P.X), FMath::Min(MinPos.Y, P.Y), FMath::Min(MinPos.Z, P.Z));
						MaxPos = FVector3f(FMath::Max(MaxPos.X, P.X), FMath::Max(MaxPos.Y, P.Y), FMath::Max(MaxPos.Z, P.Z));
					}
					Output += FString::Printf(TEXT("RENDER_BOUNDS\t%d\t%d\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\n"), AssetIndex, LodIndex, MinPos.X, MinPos.Y, MinPos.Z, MaxPos.X, MaxPos.Y, MaxPos.Z);
				}
				if (SimPosition3D.Num() > 0)
				{
					FVector3f MinPos(TNumericLimits<float>::Max());
					FVector3f MaxPos(TNumericLimits<float>::Lowest());
					for (const FVector3f& P : SimPosition3D)
					{
						MinPos = FVector3f(FMath::Min(MinPos.X, P.X), FMath::Min(MinPos.Y, P.Y), FMath::Min(MinPos.Z, P.Z));
						MaxPos = FVector3f(FMath::Max(MaxPos.X, P.X), FMath::Max(MaxPos.Y, P.Y), FMath::Max(MaxPos.Z, P.Z));
					}
					Output += FString::Printf(TEXT("SIM3D_BOUNDS\t%d\t%d\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\n"), AssetIndex, LodIndex, MinPos.X, MinPos.Y, MinPos.Z, MaxPos.X, MaxPos.Y, MaxPos.Z);
				}
				if (SimPosition2D.Num() > 0)
				{
					FVector2f MinPos(TNumericLimits<float>::Max());
					FVector2f MaxPos(TNumericLimits<float>::Lowest());
					for (const FVector2f& P : SimPosition2D)
					{
						MinPos = FVector2f(FMath::Min(MinPos.X, P.X), FMath::Min(MinPos.Y, P.Y));
						MaxPos = FVector2f(FMath::Max(MaxPos.X, P.X), FMath::Max(MaxPos.Y, P.Y));
					}
					Output += FString::Printf(TEXT("SIM2D_BOUNDS\t%d\t%d\t%.9g\t%.9g\t%.9g\t%.9g\n"), AssetIndex, LodIndex, MinPos.X, MinPos.Y, MaxPos.X, MaxPos.Y);
				}
			}

			for (int32 PatternIndex = 0; PatternIndex < NumRenderPatterns; ++PatternIndex)
			{
				const auto Pattern = Facade.GetRenderPattern(PatternIndex);
				Output += FString::Printf(TEXT("RENDER_PATTERN\t%d\t%d\tvertices=%d\tvertexOffset=%d\tfaces=%d\tfaceOffset=%d\tmaterial=%s\n"),
					LodIndex, PatternIndex,
					Pattern.GetNumRenderVertices(), Pattern.GetRenderVerticesOffset(),
					Pattern.GetNumRenderFaces(), Pattern.GetRenderFacesOffset(),
					*Pattern.GetRenderMaterialSoftObjectPathName().ToString());
			}
			for (int32 PatternIndex = 0; PatternIndex < NumSimPatterns; ++PatternIndex)
			{
				const auto Pattern = Facade.GetSimPattern(PatternIndex);
				Output += FString::Printf(TEXT("SIM_PATTERN\t%d\t%d\tvertices2D=%d\tvertex2DOffset=%d\tfaces=%d\tfaceOffset=%d\tfabricIndex=%d\n"),
					LodIndex, PatternIndex,
					Pattern.GetNumSimVertices2D(), Pattern.GetSimVertices2DOffset(),
					Pattern.GetNumSimFaces(), Pattern.GetSimFacesOffset(), Pattern.GetFabricIndex());
			}
		}
		UE_LOG(LogClothCppProbe, Display, TEXT("Probed %s"), *Cloth->GetName());
	}

	// Optional ChaosOutfitAsset inspection. Uses the public UChaosClothAssetBase
	// interface so the private override on UChaosOutfitAsset remains usable.
	TArray<FString> OutfitPaths;
	if (!OutfitListPath.IsEmpty() && FFileHelper::LoadFileToStringArray(OutfitPaths, *OutfitListPath))
	{
		for (const FString& PackagePath : OutfitPaths)
		{
			const FString ObjectPath = MakeObjectPath(PackagePath);
			UChaosOutfitAsset* Outfit = LoadObject<UChaosOutfitAsset>(nullptr, *ObjectPath);
			Output += FString::Printf(TEXT("OUTFIT_ASSET\t%s\tload=%d\n"), *PackagePath, Outfit ? 1 : 0);
			if (Outfit == nullptr)
			{
				continue;
			}
			UChaosClothAssetBase* Base = Outfit;
			const int32 NumModels = Base->GetNumClothSimulationModels();
			Output += FString::Printf(TEXT("OUTFIT_MODELS\t%d\n"), NumModels);
			for (int32 ModelIndex = 0; ModelIndex < NumModels; ++ModelIndex)
			{
				const FName ModelName = Base->GetClothSimulationModelName(ModelIndex);
				const TArray<TSharedRef<const FManagedArrayCollection>>& Collections = Base->GetCollections(ModelIndex);
				Output += FString::Printf(TEXT("OUTFIT_MODEL\t%d\t%s\tcollections=%d\n"), ModelIndex, *ModelName.ToString(), Collections.Num());
				for (int32 LodIndex = 0; LodIndex < Collections.Num(); ++LodIndex)
				{
					FCollectionClothConstFacade Facade(Collections[LodIndex]);
					const bool bValid = Facade.IsValid();
					Output += FString::Printf(TEXT("OUTFIT_COLLECTION\t%d\t%d\tvalid=%d\n"), ModelIndex, LodIndex, bValid ? 1 : 0);
					if (!bValid)
					{
						continue;
					}
					Output += FString::Printf(TEXT("OUTFIT_CLOTHCOUNTS\t%d\t%d\thasRender=%d\thasSim=%d\trenderPatterns=%d\trenderVertices=%d\trenderFaces=%d\tsimPatterns=%d\tsimVertices2D=%d\tsimVertices3D=%d\tsimFaces=%d\n"),
						ModelIndex, LodIndex,
						Facade.HasValidRenderData() ? 1 : 0,
						Facade.HasValidSimulationData() ? 1 : 0,
						Facade.GetNumRenderPatterns(), Facade.GetNumRenderVertices(), Facade.GetNumRenderFaces(),
						Facade.GetNumSimPatterns(), Facade.GetNumSimVertices2D(), Facade.GetNumSimVertices3D(), Facade.GetNumSimFaces());
				}
			}
		}
	}

	if (!DataBinPath.IsEmpty())
	{
		const bool bDataOk = FFileHelper::SaveArrayToFile(Data, *DataBinPath);
		Output += FString::Printf(TEXT("DATABIN\t%s\t%d\n"), *DataBinPath, Data.Num());
		Output += FString::Printf(TEXT("DATABIN_OK\t%d\n"), bDataOk ? 1 : 0);
		UE_LOG(LogClothCppProbe, Display, TEXT("Wrote %d bytes of cloth mesh data to %s"), Data.Num(), *DataBinPath);
	}

	Output += TEXT("DONE\t1\n");
	if (OutPath.IsEmpty() || !FFileHelper::SaveStringToFile(Output, *OutPath, FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM))
	{
		UE_LOG(LogClothCppProbe, Error, TEXT("Could not write output %s"), *OutPath);
		return 1;
	}
	UE_LOG(LogClothCppProbe, Display, TEXT("ClothCppProbe done: %s"), *OutPath);
	return 0;
}
