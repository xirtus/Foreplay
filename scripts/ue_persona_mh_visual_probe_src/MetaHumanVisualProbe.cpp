#include "MetaHumanVisualProbe.h"

#include "Modules/ModuleManager.h"
#include "Engine/World.h"
#include "Editor/EditorEngine.h"
#include "MetaHumanCharacter.h"
#include "MetaHumanCharacterEditorSubsystem.h"
#include "MetaHumanCharacterThumbnailRenderer.h"
#include "MetaHumanCharacterEditorActor.h"
#include "Engine/DirectionalLight.h"
#include "Components/DirectionalLightComponent.h"
#include "Engine/SkyLight.h"
#include "Components/SkyLightComponent.h"
#include "Engine/SceneCapture2D.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Engine/TextureRenderTarget2D.h"
#include "Engine/TextureCube.h"
#include "TextureResource.h"
#include "Components/SkeletalMeshComponent.h"
#include "Components/PrimitiveComponent.h"
#include "EngineUtils.h"
#include "AssetCompilingManager.h"
#include "ShaderCompiler.h"
#include "GroomComponent.h"
#include "ContentStreaming.h"
#include "ThumbnailHelpers.h"
#include "Engine/Canvas.h"
#include "SceneView.h"
#include "Math/RotationMatrix.h"
#include "SceneViewExtension.h"
#include "LegacyScreenPercentageDriver.h"
#include "RendererInterface.h"
#include "EngineModule.h"
#include "GroomVisualizationData.h"
#include "DataDrivenShaderPlatformInfo.h"
#include "HAL/IConsoleManager.h"
#include "ThumbnailRendering/ThumbnailManager.h"
#include "ObjectTools.h"
#include "Misc/ObjectThumbnail.inl"
#include "ImageUtils.h"
#include "Misc/FileHelper.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Misc/App.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformProcess.h"
#include "HAL/PlatformTime.h"
#include "RenderingThread.h"
#include "Commandlets/Commandlet.h"

DEFINE_LOG_CATEGORY_STATIC(LogMetaHumanVisualProbe, Display, All);
IMPLEMENT_MODULE(FDefaultModuleImpl, MetaHumanVisualProbe);

// An FThumbnailPreviewScene-style view family has bIsSceneCapture=false.
// That matters for HairStrands: SceneVisibility.cpp only runs
// ProcessGuideInterpolation/Deformation when FViewInfo::AllowGPUParticleUpdate()
// is true, and that function explicitly returns false for scene captures.
// This small scene uses the same FOV/orbit formula as the MetaHuman thumbnail
// scene and its normal default directional lights, but renders through the
// ordinary view-family path instead of a SceneCapture2D view.
class FMetaHumanHairViewScene : public FThumbnailPreviewScene
{
public:
	FMetaHumanHairViewScene()
		: FThumbnailPreviewScene(FConstructionValues()
			.SetCreateSkySphere(false)
			.SetDefaultLightingThumbnailScene(true)
			.SetSkyCubeMap(false)
			.SetCreateFloorPlane(false))
	{
	}

	void SetPreviewBounds(const FBoxSphereBounds& InBounds) { PreviewBounds = InBounds; }

	virtual void GetViewMatrixParameters(const float InFOVDegrees, FVector& OutOrigin, float& OutOrbitPitch, float& OutOrbitYaw, float& OutOrbitZoom) const override
	{
		FBoxSphereBounds Bounds = PreviewBounds;
		Bounds = Bounds.ExpandBy((0.95f - 1.0f) * Bounds.SphereRadius);
		const float Radius = FMath::Max<float>(Bounds.GetBox().GetExtent().Size(), 10.0f);
		const float HalfFOVRadians = FMath::DegreesToRadians<float>(InFOVDegrees) * 0.5f;
		OutOrigin = FVector(0.0, 0.0, -Bounds.Origin.Z);
		OutOrbitPitch = 0.0f;
		OutOrbitYaw = 180.0f;
		OutOrbitZoom = Radius / FMath::Tan(HalfFOVRadians);
	}

	virtual float GetFOV() const override { return 18.001738f; }

private:
	FBoxSphereBounds PreviewBounds;
};

// Ordinary perspective FSceneView with a caller-supplied camera.  Unlike the
// SceneCapture helper, this leaves bIsSceneCapture=false so HairStrands guide
// interpolation/deformation runs.  The view-space rotation construction is the
// canonical UE form used by LocalPlayer::CalcSceneView:
//   FInverseRotationMatrix(ViewRotation) * X<->Y<->Z permutation.
static FSceneView* CreateMatchedPerspectiveView(
	FSceneViewFamily* Family,
	int32 Size,
	const FVector& Eye,
	const FRotator& ViewRotation,
	float FOVYDegrees,
	float Near,
	float Far)
{
	FSceneViewInitOptions Options;
	Options.ViewFamily = Family;
	Options.SetViewRectangle(FIntRect(0, 0, Size, Size));
	Options.ViewOrigin = Eye;
	Options.ViewLocation = Eye;
	Options.ViewRotation = ViewRotation;
	Options.ViewRotationMatrix = FInverseRotationMatrix(ViewRotation) * FMatrix(
		FPlane(0, 0, 1, 0),
		FPlane(1, 0, 0, 0),
		FPlane(0, 1, 0, 0),
		FPlane(0, 0, 0, 1));
	Options.ProjectionMatrix = FReversedZPerspectiveMatrix(
		FMath::DegreesToRadians(FOVYDegrees) * 0.5f, 1.0f, 1.0f, Near);
	Options.BackgroundColor = FLinearColor::Black;
	Options.WorldToMetersScale = 100.0f;
	Options.OverrideFarClippingPlaneDistance = Far;
	Options.FOV = FOVYDegrees;
	Options.DesiredFOV = FOVYDegrees;
	FSceneView* NewView = new FSceneView(Options);
	Family->Views.Add(NewView);
	NewView->StartFinalPostprocessSettings(Eye);
	NewView->EndFinalPostprocessSettings(Options);
	return NewView;
}

int32 UMetaHumanVisualProbeCommandlet::Main(const FString& Params)
{
	FString OutPath;
	FString CharacterPath;
	FString ReportPath;
	FParse::Value(*Params, TEXT("Out="), OutPath);
	FParse::Value(*Params, TEXT("Character="), CharacterPath);
	FParse::Value(*Params, TEXT("Report="), ReportPath);
	if (CharacterPath.IsEmpty())
	{
		CharacterPath = TEXT("/Game/Tina/MC_Tina.MC_Tina");
	}

	FString Report;
	auto Line = [&Report](const FString& Text)
	{
		Report += Text + TEXT("\n");
		UE_LOG(LogMetaHumanVisualProbe, Display, TEXT("%s"), *Text);
	};

	const double StartTime = FPlatformTime::Seconds();
	Line(FString::Printf(TEXT("MetaHumanVisualProbe start: Out=%s Character=%s"), *OutPath, *CharacterPath));
	Line(FString::Printf(TEXT("ENV engine=%s canEverRender=%d allowCommandletRendering=%d rhiInitialized=%d geditor=%d"),
		*FEngineVersion::Current().ToString(), FApp::CanEverRender() ? 1 : 0,
		IsAllowCommandletRendering() ? 1 : 0, GIsRHIInitialized ? 1 : 0, GEditor ? 1 : 0));
	if (GEditor)
	{
		Line(FString::Printf(TEXT("EDITOR world=%s"), GEditor->GetEditorWorldContext().World() ? *GEditor->GetEditorWorldContext().World()->GetPathName() : TEXT("null")));
	}

	UMetaHumanCharacter* Character = LoadObject<UMetaHumanCharacter>(nullptr, *CharacterPath);
	Line(FString::Printf(TEXT("CHARACTER load=%d ptr=%s"), Character ? 1 : 0, Character ? *Character->GetPathName() : TEXT("null")));
	if (Character == nullptr)
	{
		if (!ReportPath.IsEmpty()) FFileHelper::SaveStringToFile(Report, *ReportPath);
		return 1;
	}

	UMetaHumanCharacterEditorSubsystem* Subsystem = UMetaHumanCharacterEditorSubsystem::Get();
	Line(FString::Printf(TEXT("SUBSYSTEM ptr=%d"), Subsystem ? 1 : 0));
	if (Subsystem == nullptr)
	{
		if (!ReportPath.IsEmpty()) FFileHelper::SaveStringToFile(Report, *ReportPath);
		return 1;
	}

	Line(FString::Printf(TEXT("CHARACTER valid=%d highResTextures=%d alreadyEditing=%d"),
		Character->IsCharacterValid() ? 1 : 0, Character->HasHighResolutionTextures() ? 1 : 0,
		Subsystem->IsObjectAddedForEditing(Character) ? 1 : 0));

	const double AddStart = FPlatformTime::Seconds();
	const bool bAdded = Subsystem->TryAddObjectToEdit(Character);
	Line(FString::Printf(TEXT("ADD_EDIT ok=%d seconds=%.3f"), bAdded ? 1 : 0, FPlatformTime::Seconds() - AddStart));
	if (!bAdded)
	{
		if (!ReportPath.IsEmpty()) FFileHelper::SaveStringToFile(Report, *ReportPath);
		return 1;
	}

	FMetaHumanCharacterPreviewAssets PreviewAssetsBefore;
	const bool bPreviewAssetsBefore = Subsystem->TryGetCharacterPreviewAssets(Character, PreviewAssetsBefore);
	Line(FString::Printf(TEXT("PREVIEW_ASSETS_BEFORE ok=%d face=%s body=%s merged=%s"),
		bPreviewAssetsBefore ? 1 : 0,
		PreviewAssetsBefore.FaceMesh ? *PreviewAssetsBefore.FaceMesh->GetPathName() : TEXT("null"),
		PreviewAssetsBefore.BodyMesh ? *PreviewAssetsBefore.BodyMesh->GetPathName() : TEXT("null"),
		PreviewAssetsBefore.MergedHeadAndBodyMesh ? *PreviewAssetsBefore.MergedHeadAndBodyMesh->GetPathName() : TEXT("null")));

	// Let the editor subsystem consume any texture futures it created during TryAddObjectToEdit.
	int32 PumpIterations = 0;
	while (Subsystem->IsTickable() && PumpIterations < 120)
	{
		Subsystem->Tick(0.2f);
		FPlatformProcess::Sleep(0.2f);
		++PumpIterations;
	}
	Line(FString::Printf(TEXT("PENDING_TEXTURE_PUMP iterations=%d tickableAfter=%d"), PumpIterations, Subsystem->IsTickable() ? 1 : 0));

	const double BuildStart = FPlatformTime::Seconds();
	Subsystem->RunCharacterEditorPipelineForPreview(Character);
	Line(FString::Printf(TEXT("PIPELINE_PREVIEW seconds=%.3f"), FPlatformTime::Seconds() - BuildStart));

	FMetaHumanCharacterPreviewAssets PreviewAssetsAfter;
	const bool bPreviewAssetsAfter = Subsystem->TryGetCharacterPreviewAssets(Character, PreviewAssetsAfter);
	Line(FString::Printf(TEXT("PREVIEW_ASSETS_AFTER ok=%d face=%s body=%s merged=%s"),
		bPreviewAssetsAfter ? 1 : 0,
		PreviewAssetsAfter.FaceMesh ? *PreviewAssetsAfter.FaceMesh->GetPathName() : TEXT("null"),
		PreviewAssetsAfter.BodyMesh ? *PreviewAssetsAfter.BodyMesh->GetPathName() : TEXT("null"),
		PreviewAssetsAfter.MergedHeadAndBodyMesh ? *PreviewAssetsAfter.MergedHeadAndBodyMesh->GetPathName() : TEXT("null")));

	Line(FString::Printf(TEXT("RHI pre-capture initialized=%d canEverRender=%d"), GIsRHIInitialized ? 1 : 0, FApp::CanEverRender() ? 1 : 0));

	UThumbnailManager& ThumbnailManager = UThumbnailManager::Get();
	FThumbnailRenderingInfo* RenderInfo = ThumbnailManager.GetRenderingInfo(Character);
	Line(FString::Printf(TEXT("THUMBNAIL_INFO info=%d renderer=%s rendererClass=%s"),
		RenderInfo ? 1 : 0,
		(RenderInfo && RenderInfo->Renderer) ? *RenderInfo->Renderer->GetPathName() : TEXT("null"),
		(RenderInfo && RenderInfo->Renderer) ? *RenderInfo->Renderer->GetClass()->GetName() : TEXT("null")));

	UMetaHumanCharacterThumbnailRenderer* Renderer = RenderInfo ? Cast<UMetaHumanCharacterThumbnailRenderer>(RenderInfo->Renderer) : nullptr;
	Line(FString::Printf(TEXT("THUMBNAIL_RENDERER_META_HUMAN ptr=%d"), Renderer ? 1 : 0));
	if (Renderer == nullptr)
	{
		Line(TEXT("BLOCKER no UMetaHumanCharacterThumbnailRenderer registered for MC_Tina"));
		if (!ReportPath.IsEmpty()) FFileHelper::SaveStringToFile(Report, *ReportPath);
		return 1;
	}

	FString OutDir = FPaths::GetPath(OutPath);
	if (!OutDir.IsEmpty())
	{
		IFileManager::Get().MakeDirectory(*OutDir, true);
	}

	const EMetaHumanCharacterThumbnailCameraPosition OldPosition = Renderer->CameraPosition;
	Renderer->CameraPosition = EMetaHumanCharacterThumbnailCameraPosition::Character_Body;

	FObjectThumbnail Thumbnail;
	ThumbnailTools::RenderThumbnail(Character, 1280, 1280, ThumbnailTools::EThumbnailTextureFlushMode::AlwaysFlush, nullptr, &Thumbnail);
	FlushRenderingCommands();
	Line(FString::Printf(TEXT("THUMBNAIL_RENDERED width=%d height=%d"), Thumbnail.GetImageWidth(), Thumbnail.GetImageHeight()));

	FImage Image;
	Thumbnail.GetImage().CopyTo(Image);
	Line(FString::Printf(TEXT("IMAGE width=%d height=%d rawBytes=%d format=%d"), Image.SizeX, Image.SizeY, (int32)Image.RawData.Num(), (int32)Image.Format));

	TArray64<uint8> PngBytes;
	const bool bCompressed = FImageUtils::CompressImage(PngBytes, TEXT("png"), Image);
	Line(FString::Printf(TEXT("PNG compressed=%d bytes=%d"), bCompressed ? 1 : 0, (int32)PngBytes.Num()));
	bool bSaved = false;
	if (bCompressed)
	{
		bSaved = FFileHelper::SaveArrayToFile(PngBytes, *OutPath);
	}
	Line(FString::Printf(TEXT("PNG_SAVED ok=%d path=%s fileBytes=%lld"), bSaved ? 1 : 0, *OutPath, IFileManager::Get().FileSize(*OutPath)));

	Renderer->CameraPosition = OldPosition;

	// ------------------------------------------------------------------
	// Custom fallback path: spawn the same MetaHuman preview actor in the
	// editor world, light it, and capture with ASceneCapture2D.  The built-in
	// thumbnail renderer above returned a valid-sized but all-black image,
	// so this explicitly logs and tests the actor bounds, world and lights.
	// ------------------------------------------------------------------
	UWorld* World = GEditor ? GEditor->GetEditorWorldContext().World() : nullptr;
	bool bCustomSaved = false;
	Line(FString::Printf(TEXT("CUSTOM_WORLD ptr=%d world=%s scene=%d"), World ? 1 : 0,
		World ? *World->GetPathName() : TEXT("null"), (World && World->Scene) ? 1 : 0));
	if (World != nullptr)
	{
		int32 WorldActorsBefore = 0;
		for (TActorIterator<AActor> It(World); It; ++It) { ++WorldActorsBefore; }
		Line(FString::Printf(TEXT("CUSTOM_ACTORS_BEFORE %d"), WorldActorsBefore));

		TScriptInterface<IMetaHumanCharacterEditorActorInterface> EditorActorInterface = Subsystem->CreateMetaHumanCharacterEditorActor(Character, World);
		AActor* PreviewActor = Cast<AActor>(EditorActorInterface.GetObject());
		Line(FString::Printf(TEXT("CUSTOM_ACTOR ptr=%d name=%s class=%s"), PreviewActor ? 1 : 0,
			PreviewActor ? *PreviewActor->GetName() : TEXT("null"),
			PreviewActor ? *PreviewActor->GetClass()->GetName() : TEXT("null")));
		if (PreviewActor != nullptr)
		{
			EditorActorInterface->SetForcedLOD(0);
			EditorActorInterface->SetHairVisibilityState(EMetaHumanHairVisibilityState::Shown);
			PreviewActor->SetActorEnableCollision(false);
			PreviewActor->SetActorLocation(FVector::ZeroVector, false);

			TArray<USkeletalMeshComponent*> SkelComps;
			PreviewActor->GetComponents(SkelComps);
			Line(FString::Printf(TEXT("CUSTOM_SKEL_COMPONENTS %d"), SkelComps.Num()));
			for (USkeletalMeshComponent* Comp : SkelComps)
			{
				if (Comp == nullptr) continue;
				Comp->UpdateBounds();
				Line(FString::Printf(TEXT("CUSTOM_SKEL %s mesh=%s visible=%d boundsOrigin=(%.2f,%.2f,%.2f) radius=%.2f"),
					*Comp->GetName(),
					Comp->GetSkeletalMeshAsset() ? *Comp->GetSkeletalMeshAsset()->GetName() : TEXT("null"),
					Comp->IsVisible() ? 1 : 0, Comp->Bounds.Origin.X, Comp->Bounds.Origin.Y, Comp->Bounds.Origin.Z,
					Comp->Bounds.SphereRadius));
			}

			World->SendAllEndOfFrameUpdates();
			FlushRenderingCommands();

			// The first built-in thumbnail was captured before the newly-created
			// preview actor's groom binding compile and hair shaders completed.
			// Block on both compilers now that the actor's real components exist,
			// then re-query bounds so hair is included in the framing.
			Line(TEXT("CUSTOM_COMPILE_WAIT begin"));
			const double CompileStart = FPlatformTime::Seconds();
			FlushAsyncLoading();
			FAssetCompilingManager::Get().FinishAllCompilation();
			if (GShaderCompilingManager) { GShaderCompilingManager->FinishAllCompilation(); }
			UTexture::ForceUpdateTextureStreaming();
			IStreamingManager::Get().StreamAllResources();
			FlushRenderingCommands();
			FPlatformProcess::Sleep(1.0f);
			FAssetCompilingManager::Get().FinishAllCompilation();
			if (GShaderCompilingManager) { GShaderCompilingManager->FinishAllCompilation(); }
			UTexture::ForceUpdateTextureStreaming();
			IStreamingManager::Get().StreamAllResources();
			World->SendAllEndOfFrameUpdates();
			FlushRenderingCommands();
			Line(FString::Printf(TEXT("CUSTOM_COMPILE_WAIT end seconds=%.3f"), FPlatformTime::Seconds() - CompileStart));

			TArray<UGroomComponent*> GroomComps;
			PreviewActor->GetComponents(GroomComps);
			Line(FString::Printf(TEXT("CUSTOM_GROOM_COMPONENTS %d"), GroomComps.Num()));
			for (UGroomComponent* Groom : GroomComps)
			{
				if (Groom == nullptr) continue;
				const bool bGroomCompiling = Groom->IsCompiling();
				Line(FString::Printf(TEXT("CUSTOM_GROOM %s visible=%d compiling=%d forcedLOD=%d numLODs=%d groom=%s binding=%s"),
					*Groom->GetName(), Groom->IsVisible() ? 1 : 0, bGroomCompiling ? 1 : 0,
					Groom->GetForcedLOD(), Groom->GetNumLODs(),
					Groom->GroomAsset ? *Groom->GroomAsset->GetPathName() : TEXT("null"),
					Groom->BindingAsset ? *Groom->BindingAsset->GetPathName() : TEXT("null")));
			}

			Line(FString::Printf(TEXT("CUSTOM_HAIR_ENV groomEnabled=%d supportHairStrandGeometry=%d shaderPlatform=%d"),
				IsGroomEnabled() ? 1 : 0,
				FDataDrivenShaderPlatformInfo::GetSupportsHairStrandGeometry(GMaxRHIShaderPlatform) ? 1 : 0,
				(int32)GMaxRHIShaderPlatform));
			{
				const TCHAR* CVarNames[] = {
					TEXT("r.HairStrands.Enable"), TEXT("r.HairStrands.Strands"), TEXT("r.HairStrands.Cards"),
					TEXT("r.HairStrands.Meshes"), TEXT("r.HairStrands.Binding"), TEXT("r.HairStrands.Simulation")
				};
				for (const TCHAR* CVarName : CVarNames)
				{
					IConsoleVariable* CVar = IConsoleManager::Get().FindConsoleVariable(CVarName);
					const int32 Before = CVar ? CVar->GetInt() : -99;
					if (CVar) { CVar->Set(1, ECVF_SetByCode); }
					Line(FString::Printf(TEXT("CUSTOM_HAIR_CVAR %s before=%d after=%d"), CVarName, Before, CVar ? CVar->GetInt() : -99));
				}
			}
			Line(FString::Printf(TEXT("CUSTOM_HAIR_ENV_AFTER groomEnabled=%d supportHairStrandGeometry=%d"),
				IsGroomEnabled() ? 1 : 0,
				FDataDrivenShaderPlatformInfo::GetSupportsHairStrandGeometry(GMaxRHIShaderPlatform) ? 1 : 0));

			// Careful: this is an in-memory test on the transient preview component only.
			// First use the loaded asset/binding without changing them; then ask the
			// component to rebuild its render state from the same data.
			for (UGroomComponent* Groom : GroomComps)
			{
				if (Groom && Groom->GroomAsset && Groom->BindingAsset)
				{
					Line(FString::Printf(TEXT("CUSTOM_GROOM_STATE %s bUseCards=%d registered=%d renderState=%d groups=%d"),
						*Groom->GetName(), Groom->bUseCards ? 1 : 0, Groom->IsRegistered() ? 1 : 0,
						Groom->IsRenderStateCreated() ? 1 : 0, (int32)Groom->GetGroupCount()));
					Groom->SetGroomAsset(Groom->GroomAsset, Groom->BindingAsset);
					Line(FString::Printf(TEXT("CUSTOM_GROOM_RESET %s done"), *Groom->GetName()));
				}
			}
			FAssetCompilingManager::Get().FinishAllCompilation();
			if (GShaderCompilingManager) { GShaderCompilingManager->FinishAllCompilation(); }
			FlushRenderingCommands();
			{
				int32 TotalGroomGroups = 0;
				for (UGroomComponent* Groom : GroomComps) { if (Groom != nullptr) TotalGroomGroups += Groom->GetGroupCount(); }
				Line(FString::Printf(TEXT("CUSTOM_GROOM_AFTER_RESET components=%d totalGroups=%d"), GroomComps.Num(), TotalGroomGroups));
			}

			FVector ActorOrigin(0.0, 0.0, 0.0);
			FVector ActorExtent(0.0, 0.0, 0.0);
			PreviewActor->GetActorBounds(false, ActorOrigin, ActorExtent, false);
			FBox ActorBox(ForceInit);
			for (USkeletalMeshComponent* Comp : SkelComps)
			{
				if (Comp != nullptr) ActorBox += Comp->Bounds.GetBox();
			}
			Line(FString::Printf(TEXT("CUSTOM_ACTOR_BOUNDS actorOrigin=(%.3f,%.3f,%.3f) actorExtent=(%.3f,%.3f,%.3f) boxMin=(%.3f,%.3f,%.3f) boxMax=(%.3f,%.3f,%.3f)"),
				ActorOrigin.X, ActorOrigin.Y, ActorOrigin.Z, ActorExtent.X, ActorExtent.Y, ActorExtent.Z,
				ActorBox.Min.X, ActorBox.Min.Y, ActorBox.Min.Z, ActorBox.Max.X, ActorBox.Max.Y, ActorBox.Max.Z));

			// Character lighting: one shadow-casting key plus two non-shadow fill/rim directionals.
			auto SpawnDirectional = [World, &Line](const TCHAR* Label, const FRotator& Rotation, float Intensity, const FLinearColor& Color, bool bCastShadows)
			{
				ADirectionalLight* Light = World->SpawnActor<ADirectionalLight>(ADirectionalLight::StaticClass(), FTransform(Rotation, FVector::ZeroVector));
				if (!Light) { Line(FString::Printf(TEXT("CUSTOM_LIGHT %s spawn=0"), Label)); return; }
				if (ULightComponent* LC = Light->GetLightComponent())
				{
					LC->SetMobility(EComponentMobility::Movable);
					LC->SetIntensity(Intensity);
					LC->SetLightColor(Color);
					LC->SetCastShadows(bCastShadows);
				}
				Line(FString::Printf(TEXT("CUSTOM_LIGHT %s ptr=%d rotation=(%.2f,%.2f,%.2f) intensity=%.3f color=(%.2f,%.2f,%.2f) shadows=%d"),
					Label, Light ? 1 : 0, Rotation.Pitch, Rotation.Yaw, Rotation.Roll, Intensity, Color.R, Color.G, Color.B, bCastShadows ? 1 : 0));
			};
			SpawnDirectional(TEXT("key"), FRotator(-25.0f, 225.0f, 0.0f), 5.0f, FLinearColor::White, true);
			SpawnDirectional(TEXT("fill"), FRotator(-15.0f, -45.0f, 0.0f), 2.5f, FLinearColor(0.85f, 0.90f, 1.0f), false);
			SpawnDirectional(TEXT("rim"), FRotator(-10.0f, 90.0f, 0.0f), 4.0f, FLinearColor(1.0f, 0.95f, 0.9f), false);

			if (USkyLightComponent* SkyComponent = World->SpawnActor<ASkyLight>()->GetLightComponent())
			{
				SkyComponent->SetMobility(EComponentMobility::Movable);
				SkyComponent->SourceType = ESkyLightSourceType::SLS_SpecifiedCubemap;
				UTextureCube* AmbientCube = UThumbnailManager::Get().AmbientCubemap;
				if (AmbientCube) { SkyComponent->SetCubemap(AmbientCube); }
				SkyComponent->SetIntensity(0.6f);
				SkyComponent->RecaptureSky();
				Line(FString::Printf(TEXT("CUSTOM_SKYLIGHT ambientCubemap=%s intensity=0.6"), AmbientCube ? *AmbientCube->GetPathName() : TEXT("null")));
			}

			const int32 Size = 1280;
			UTextureRenderTarget2D* RT = NewObject<UTextureRenderTarget2D>(GetTransientPackage(), TEXT("MC_Tina_CustomCaptureRT"));
			RT->RenderTargetFormat = RTF_RGBA8;
			RT->ClearColor = FLinearColor(0.015f, 0.015f, 0.02f, 1.0f);
			RT->bAutoGenerateMips = false;
			RT->InitAutoFormat(Size, Size);
			RT->UpdateResourceImmediate(true);
			RT->AddToRoot();

			ASceneCapture2D* CaptureActor = World->SpawnActor<ASceneCapture2D>(ASceneCapture2D::StaticClass(), FTransform::Identity);
			USceneCaptureComponent2D* Capture = CaptureActor ? CaptureActor->GetCaptureComponent2D() : nullptr;
			Line(FString::Printf(TEXT("CUSTOM_CAPTURE actor=%d component=%d rt=%d"), CaptureActor ? 1 : 0, Capture ? 1 : 0, RT ? 1 : 0));
			if (Capture != nullptr && RT != nullptr)
			{
				Capture->TextureTarget = RT;
				Capture->CaptureSource = ESceneCaptureSource::SCS_FinalColorLDR;
				Capture->bCaptureEveryFrame = false;
				Capture->bCaptureOnMovement = false;
				Capture->bAlwaysPersistRenderingState = true;
				Capture->FOVAngle = 18.0f;
				Line(FString::Printf(TEXT("CUSTOM_CAPTURE_SHOWFLAG Hair=%d Lighting=%d Atmosphere=%d"),
					Capture->ShowFlags.Hair ? 1 : 0, Capture->ShowFlags.Lighting ? 1 : 0, Capture->ShowFlags.Atmosphere ? 1 : 0));

				const FVector Center = ActorOrigin;
				const float Radius = FMath::Max<float>(ActorExtent.Size(), 10.0f);
				const float FovRad = FMath::DegreesToRadians(18.0f);
				const float Distance = FMath::Max(48.0f, (Radius * 1.05f) / FMath::Tan(FovRad * 0.5f));
				Line(FString::Printf(TEXT("CUSTOM_CAMERA center=(%.3f,%.3f,%.3f) radius=%.3f fov=18.0 distance=%.3f"), Center.X, Center.Y, Center.Z, Radius, Distance));

				struct FShot { const TCHAR* Label; FVector Dir; };
				const FShot Shots[] = {
					{ TEXT("plusX"), FVector(1.0, 0.0, 0.0) },
					{ TEXT("minusX"), FVector(-1.0, 0.0, 0.0) },
					{ TEXT("plusY"), FVector(0.0, 1.0, 0.0) },
					{ TEXT("minusY"), FVector(0.0, -1.0, 0.0) }
				};
				const FString CustomOutDir = FPaths::GetPath(OutPath);

				// Warm-up capture to let the renderer create the HairStrands
				// resources/global textures referenced by the groom material,
				// then wait again before taking the real candidate shots.
				{
					const FVector CamPos = Center + FVector(0.0, 1.0, 0.0) * Distance;
					CaptureActor->SetActorLocationAndRotation(CamPos, (Center - CamPos).Rotation());
					Capture->CaptureScene();
					FlushRenderingCommands();
					FAssetCompilingManager::Get().FinishAllCompilation();
					if (GShaderCompilingManager) { GShaderCompilingManager->FinishAllCompilation(); }
					UTexture::ForceUpdateTextureStreaming();
					IStreamingManager::Get().StreamAllResources();
					FlushRenderingCommands();
					Line(TEXT("CUSTOM_HAIR_WARMUP_CAPTURE done"));
				}

				for (const FShot& Shot : Shots)
				{
					const FVector CamPos = Center + Shot.Dir * Distance;
					CaptureActor->SetActorLocationAndRotation(CamPos, (Center - CamPos).Rotation());
					Capture->CaptureScene();
					FlushRenderingCommands();
					FTextureRenderTargetResource* RTResource = RT->GameThread_GetRenderTargetResource();
					TArray<FColor> Pixels;
					Pixels.SetNum(Size * Size);
					FReadSurfaceDataFlags ReadFlags;
					const bool bRead = RTResource && RTResource->ReadPixels(Pixels, ReadFlags);
					int32 NonBlack = 0;
					int32 MaxCh = 0;
					for (const FColor& C : Pixels)
					{
						if (C.R != 0 || C.G != 0 || C.B != 0) ++NonBlack;
						MaxCh = FMath::Max(MaxCh, FMath::Max((int32)C.R, FMath::Max((int32)C.G, (int32)C.B)));
					}
					FString ShotPath = FPaths::Combine(CustomOutDir, FString::Printf(TEXT("mc-tina-ue-reference-%s.png"), Shot.Label));
					TArray64<uint8> ShotPng;
					if (bRead) FImageUtils::PNGCompressImageArray(Size, Size, TArrayView64<const FColor>(Pixels.GetData(), Pixels.Num()), ShotPng);
					const bool bShotSaved = bRead && ShotPng.Num() > 0 && FFileHelper::SaveArrayToFile(ShotPng, *ShotPath);
					Line(FString::Printf(TEXT("CUSTOM_SHOT %s read=%d nonBlack=%d maxChannel=%d pngBytes=%d saved=%d path=%s"), Shot.Label, bRead ? 1 : 0, NonBlack, MaxCh, (int32)ShotPng.Num(), bShotSaved ? 1 : 0, *ShotPath));
					bCustomSaved = bCustomSaved || bShotSaved;
				}
				// Diagnostic unlit capture: shows base color if lighting somehow remains black.
				Capture->ShowFlags.SetLighting(false);
				Capture->ShowFlags.SetAtmosphere(false);
				Capture->ShowFlags.SetFog(false);
				{
					const FVector CamPos = Center + FVector(1.0, 0.0, 0.0) * Distance;
					CaptureActor->SetActorLocationAndRotation(CamPos, (Center - CamPos).Rotation());
					Capture->CaptureScene();
					FlushRenderingCommands();
					FTextureRenderTargetResource* RTResource = RT->GameThread_GetRenderTargetResource();
					TArray<FColor> Pixels;
					Pixels.SetNum(Size * Size);
					FReadSurfaceDataFlags ReadFlags;
					const bool bRead = RTResource && RTResource->ReadPixels(Pixels, ReadFlags);
					int32 NonBlack = 0;
					for (const FColor& C : Pixels) if (C.R != 0 || C.G != 0 || C.B != 0) ++NonBlack;
					FString ShotPath = FPaths::Combine(CustomOutDir, TEXT("mc-tina-ue-reference-unlit.png"));
					TArray64<uint8> ShotPng;
					if (bRead) FImageUtils::PNGCompressImageArray(Size, Size, TArrayView64<const FColor>(Pixels.GetData(), Pixels.Num()), ShotPng);
					const bool bShotSaved = bRead && ShotPng.Num() > 0 && FFileHelper::SaveArrayToFile(ShotPng, *ShotPath);
					Line(FString::Printf(TEXT("CUSTOM_SHOT unlit read=%d nonBlack=%d pngBytes=%d saved=%d path=%s"), bRead ? 1 : 0, NonBlack, (int32)ShotPng.Num(), bShotSaved ? 1 : 0, *ShotPath));
					bCustomSaved = bCustomSaved || bShotSaved;
				}
			}
		}
	}

	bool bHairViewSaved = false;
	bool bMatchedSaved = false;
	{
		// ------------------------------------------------------------------
		// HairStrands path that is NOT a scene capture. SceneVisibility.cpp skips
		// ProcessGuideInterpolation/ProcessGuideDeformation when
		// FViewInfo::AllowGPUParticleUpdate() is false; that helper explicitly
		// returns false for bIsSceneCapture. FThumbnailPreviewScene::CreateView
		// builds a normal FSceneView with bIsSceneCapture=false, so this route
		// should run the guide interpolation for the same preview actor.
		// ------------------------------------------------------------------
		Line(TEXT("HAIR_VIEW begin"));
		FMetaHumanHairViewScene HairScene;
		UWorld* HairWorld = HairScene.GetWorld();
		Line(FString::Printf(TEXT("HAIR_VIEW world=%s scene=%d"), HairWorld ? *HairWorld->GetPathName() : TEXT("null"), (HairWorld && HairWorld->Scene) ? 1 : 0));
		TScriptInterface<IMetaHumanCharacterEditorActorInterface> HairIface = Subsystem->CreateMetaHumanCharacterEditorActor(Character, HairWorld);
		AActor* HairActor = Cast<AActor>(HairIface.GetObject());
		Line(FString::Printf(TEXT("HAIR_VIEW actor=%d"), HairActor ? 1 : 0));
		if (HairActor != nullptr)
		{
			HairIface->SetForcedLOD(0);
			HairIface->SetHairVisibilityState(EMetaHumanHairVisibilityState::Shown);
			HairActor->SetActorEnableCollision(false);
			HairActor->SetActorLocation(FVector::ZeroVector, false);

			HairWorld->SendAllEndOfFrameUpdates();
			FlushRenderingCommands();
			FlushAsyncLoading();
			FAssetCompilingManager::Get().FinishAllCompilation();
			if (GShaderCompilingManager) { GShaderCompilingManager->FinishAllCompilation(); }
			UTexture::ForceUpdateTextureStreaming();
			IStreamingManager::Get().StreamAllResources();
			FPlatformProcess::Sleep(1.0f);
			FAssetCompilingManager::Get().FinishAllCompilation();
			if (GShaderCompilingManager) { GShaderCompilingManager->FinishAllCompilation(); }
			HairWorld->SendAllEndOfFrameUpdates();
			FlushRenderingCommands();

			const USkeletalMeshComponent* HairBody = HairIface->GetBodyComponent();
			if (HairBody != nullptr)
			{
				const_cast<USkeletalMeshComponent*>(HairBody)->UpdateBounds();
				const FBoxSphereBounds BodyBounds = HairBody->Bounds;
				HairScene.SetPreviewBounds(BodyBounds);
				Line(FString::Printf(TEXT("HAIR_VIEW bodybounds origin=(%.3f,%.3f,%.3f) radius=%.3f fov=18.001738"), BodyBounds.Origin.X, BodyBounds.Origin.Y, BodyBounds.Origin.Z, BodyBounds.SphereRadius));
			}

			const int32 Size = 1280;
			UTextureRenderTarget2D* RT = NewObject<UTextureRenderTarget2D>(GetTransientPackage(), TEXT("MC_Tina_HairViewRT"));
			RT->RenderTargetFormat = RTF_RGBA8;
			RT->ClearColor = FLinearColor(0.015f, 0.015f, 0.02f, 1.0f);
			RT->bAutoGenerateMips = false;
			RT->InitAutoFormat(Size, Size);
			RT->UpdateResourceImmediate(true);
			RT->AddToRoot();
			FTextureRenderTargetResource* RTRes = RT->GameThread_GetRenderTargetResource();
			FCanvas Canvas(RTRes, nullptr, FGameTime::GetTimeSinceAppStart(), GMaxRHIFeatureLevel);
			Canvas.Clear(FLinearColor::Black);

			FSceneViewFamilyContext ViewFamily(FSceneViewFamily::ConstructionValues(
				RTRes, HairScene.GetScene(), FEngineShowFlags(ESFIM_Game))
				.SetTime(FGameTime::GetTimeSinceAppStart())
				.SetAdditionalViewFamily(false));
			ViewFamily.EngineShowFlags.DisableAdvancedFeatures();
			ViewFamily.EngineShowFlags.MotionBlur = 0;
			ViewFamily.EngineShowFlags.LOD = 0;
			ViewFamily.EngineShowFlags.SetHair(true);
			ViewFamily.EngineShowFlags.ScreenPercentage = false;
			ViewFamily.SetScreenPercentageInterface(new FLegacyScreenPercentageDriver(ViewFamily, 1.0f));

			FSceneView* View = HairScene.CreateView(&ViewFamily, 0, 0, Size, Size);
			Line(FString::Printf(TEXT("HAIR_VIEW createView=%d showflagHair=%d"), View ? 1 : 0, ViewFamily.EngineShowFlags.Hair ? 1 : 0));
			if (View != nullptr)
			{
				ViewFamily.ViewExtensions = GEngine->ViewExtensions->GatherActiveExtensions(FSceneViewExtensionContext(ViewFamily.Scene));
				for (const FSceneViewExtensionRef& Extension : ViewFamily.ViewExtensions)
				{
					Extension->SetupViewFamily(ViewFamily);
					Extension->SetupView(ViewFamily, *View);
				}
				GetRendererModule().BeginRenderingViewFamily(&Canvas, &ViewFamily);
				Canvas.Flush_GameThread();
				FlushRenderingCommands();

				TArray<FColor> Pixels;
				Pixels.SetNum(Size * Size);
				FReadSurfaceDataFlags ReadFlags;
				const bool bRead = RTRes && RTRes->ReadPixels(Pixels, ReadFlags);
				int32 NonBlack = 0;
				int32 MaxCh = 0;
				for (const FColor& C : Pixels)
				{
					if (C.R != 0 || C.G != 0 || C.B != 0) ++NonBlack;
					MaxCh = FMath::Max(MaxCh, FMath::Max((int32)C.R, FMath::Max((int32)C.G, (int32)C.B)));
				}
				FString HairViewPath = FPaths::Combine(FPaths::GetPath(OutPath), TEXT("mc-tina-ue-reference-hair.png"));
				TArray64<uint8> HairPng;
				if (bRead) FImageUtils::PNGCompressImageArray(Size, Size, TArrayView64<const FColor>(Pixels.GetData(), Pixels.Num()), HairPng);
				const bool bHairSaved = bRead && HairPng.Num() > 0 && FFileHelper::SaveArrayToFile(HairPng, *HairViewPath);
				Line(FString::Printf(TEXT("HAIR_VIEW pixels read=%d nonBlack=%d maxChannel=%d pngBytes=%d saved=%d path=%s"), bRead ? 1 : 0, NonBlack, MaxCh, (int32)HairPng.Num(), bHairSaved ? 1 : 0, *HairViewPath));
				bHairViewSaved = bHairSaved;
			}

			// ==============================================================
			// Round 7 — matched Persona comparison camera (camera-only match).
			// Constants are exactly those in persona_gpu.rs:
			// render_persona_comparison_rgba -> render_persona_scene_offscreen_rgba
			//   bounds (-0.125,1.431,-0.072)..(0.125,1.764,0.153)
			//   yaw 2.0 deg, pitch 0.5 deg, fit_pad_y 1.02, fit_pad_x 1.00,
			//   target_y_bias 0.0, vertical FOV 35.0 deg, aspect 1.0.
			// ==============================================================
			const USkeletalMeshComponent* HairFace = HairIface->GetFaceComponent();
			FBoxSphereBounds FaceBounds = FBoxSphereBounds(ForceInit);
			FVector FaceTop = FVector::ZeroVector;
			if (HairFace != nullptr)
			{
				const_cast<USkeletalMeshComponent*>(HairFace)->UpdateBounds();
				FaceBounds = HairFace->Bounds;
				FaceTop = FaceBounds.Origin + FVector(0, 0, FaceBounds.BoxExtent.Z);
				Line(FString::Printf(TEXT("MATCHED_FACE origin=(%.3f,%.3f,%.3f) boxExtent=(%.3f,%.3f,%.3f) sphereRadius=%.3f topZ=%.3f"),
					FaceBounds.Origin.X, FaceBounds.Origin.Y, FaceBounds.Origin.Z,
					FaceBounds.BoxExtent.X, FaceBounds.BoxExtent.Y, FaceBounds.BoxExtent.Z,
					FaceBounds.SphereRadius, FaceTop.Z));
			}

			// Numeric camera derivation, exactly matching persona_camera_for_bounds.
			const float PersonaYawDeg = 2.0f;
			const float PersonaPitchDeg = 0.5f;
			const float PersonaFOVYDeg = 35.0f;
			const float PersonaFitPadY = 1.02f;
			const float PersonaFitPadX = 1.00f;
			const float PersonaTargetYBias = 0.0f;
			const FVector PBMIN(-0.125, 1.431, -0.072);
			const FVector PBMAX(0.125, 1.764, 0.153);
			const FVector PCenter = (PBMIN + PBMAX) * 0.5;
			const FVector PExtent = PBMAX - PBMIN;
			const float PExtZHalf = PExtent.Z * 0.5f;
			const float PTargetY = PCenter.Y + PExtent.Y * PersonaTargetYBias;
			const float YawRad = FMath::DegreesToRadians(PersonaYawDeg);
			const float PitchRad = FMath::DegreesToRadians(PersonaPitchDeg);
			const FVector PersonaDir(FMath::Sin(YawRad) * FMath::Cos(PitchRad), FMath::Sin(PitchRad), FMath::Cos(YawRad) * FMath::Cos(PitchRad));
			const float TanHalfY = FMath::Tan(FMath::DegreesToRadians(PersonaFOVYDeg) * 0.5f);
			const float TanHalfX = TanHalfY; // width == height == 1280 => aspect 1.0
			const float FitHalfY = PExtent.Y * 0.5f * PersonaFitPadY;
			const float FitHalfX = (PExtent.X * 0.5f * FMath::Abs(FMath::Cos(YawRad)) + PExtent.Z * 0.5f * FMath::Abs(FMath::Sin(YawRad))) * PersonaFitPadX;
			const float DistM = FMath::Max(FitHalfY / TanHalfY, FitHalfX / TanHalfX) + PExtZHalf * 0.32f;
			const float NearU = FMath::Max(DistM * 0.05f, 0.01f) * 100.0f;
			const float FarU = (DistM * 4.0f + PExtent.Size()) * 100.0f;
			Line(FString::Printf(TEXT("MATCHED_PERSONA center=(%.5f,%.5f,%.5f) extent=(%.5f,%.5f,%.5f) yaw=%.3f pitch=%.3f fovY=35.0 fitPadY=1.02 fitPadX=1.00 targetYBias=0.0 dir=(%.9f,%.9f,%.9f) fitHalfY=%.9f fitHalfX=%.9f distM=%.9f nearU=%.5f farU=%.5f focalPxAt1280=%.4f"),
				PCenter.X, PCenter.Y, PCenter.Z, PExtent.X, PExtent.Y, PExtent.Z,
				PersonaYawDeg, PersonaPitchDeg, PersonaDir.X, PersonaDir.Y, PersonaDir.Z,
				FitHalfY, FitHalfX, DistM, NearU, FarU, 640.0f / TanHalfY));

			// The documented Round 5 DNA->Persona mapping (persona=(UE.y,UE.z,UE.x)
			// with offsets) assumes UE +X is the actor's front.  The actually
			// rendered MetaHuman actor faces +Y (Round 5 plusY view shows the face;
			// plusX is a the profile).  Use the empirically correct UE axis order
			// here: Persona x(right)->UE x, Persona z(front)->UE y, Persona y(up)->UE z.
			// Vertically align the comparison anchor to the UE face box's top:
			// Persona actual head top = 1.7284, anchor target Y = 1.5975.
			if (HairFace != nullptr)
			{
				const FVector UE_Target(FaceBounds.Origin.X, FaceBounds.Origin.Y, FaceTop.Z - 13.09f);
				const FVector UE_CamOffset(FMath::Sin(YawRad) * FMath::Cos(PitchRad), FMath::Cos(YawRad) * FMath::Cos(PitchRad), FMath::Sin(PitchRad));
				const FVector UE_Eye = UE_Target + UE_CamOffset * DistM * 100.0f;
				const FVector UE_Forward = (UE_Target - UE_Eye).GetSafeNormal();
				const FRotator UE_Rot = FRotationMatrix::MakeFromXZ(UE_Forward, FVector::UpVector).Rotator();
				Line(FString::Printf(TEXT("MATCHED_CAMERA eye=(%.4f,%.4f,%.4f) target=(%.4f,%.4f,%.4f) forward=(%.9f,%.9f,%.9f) rotatorPitch=%.4f yaw=%.4f roll=%.4f"),
					UE_Eye.X, UE_Eye.Y, UE_Eye.Z, UE_Target.X, UE_Target.Y, UE_Target.Z,
					UE_Forward.X, UE_Forward.Y, UE_Forward.Z, UE_Rot.Pitch, UE_Rot.Yaw, UE_Rot.Roll));

				auto RenderMatched = [&](const TCHAR* Suffix, float InYawDeg) -> bool
				{
					const float DummyYaw = InYawDeg; // kept explicit in the final log below
					const FVector LocalOffset(FMath::Sin(FMath::DegreesToRadians(InYawDeg)) * FMath::Cos(PitchRad), FMath::Cos(FMath::DegreesToRadians(InYawDeg)) * FMath::Cos(PitchRad), FMath::Sin(PitchRad));
					const FVector LocalEye = UE_Target + LocalOffset * DistM * 100.0f;
					const FVector LocalForward = (UE_Target - LocalEye).GetSafeNormal();
					const FRotator LocalRot = FRotationMatrix::MakeFromXZ(LocalForward, FVector::UpVector).Rotator();

					FTextureRenderTargetResource* MatchedRTRes = RT->GameThread_GetRenderTargetResource();
					FCanvas MatchedCanvas(MatchedRTRes, nullptr, FGameTime::GetTimeSinceAppStart(), GMaxRHIFeatureLevel);
					MatchedCanvas.Clear(FLinearColor::Black);
					FSceneViewFamilyContext MatchedFamily(FSceneViewFamily::ConstructionValues(
						MatchedRTRes, HairScene.GetScene(), FEngineShowFlags(ESFIM_Game))
						.SetTime(FGameTime::GetTimeSinceAppStart())
						.SetAdditionalViewFamily(false));
					MatchedFamily.EngineShowFlags.DisableAdvancedFeatures();
					MatchedFamily.EngineShowFlags.MotionBlur = 0;
					MatchedFamily.EngineShowFlags.LOD = 0;
					MatchedFamily.EngineShowFlags.SetHair(true);
					MatchedFamily.EngineShowFlags.ScreenPercentage = false;
					MatchedFamily.SetScreenPercentageInterface(new FLegacyScreenPercentageDriver(MatchedFamily, 1.0f));
					FSceneView* MatchedView = CreateMatchedPerspectiveView(&MatchedFamily, Size, LocalEye, LocalRot, PersonaFOVYDeg, NearU, FarU);
					Line(FString::Printf(TEXT("MATCHED_VIEW suffix=%s yaw=%.3f createView=%d showflagHair=%d fovy=35.0"), Suffix, DummyYaw, MatchedView ? 1 : 0, MatchedFamily.EngineShowFlags.Hair ? 1 : 0));
					if (MatchedView == nullptr) return false;
					MatchedFamily.ViewExtensions = GEngine->ViewExtensions->GatherActiveExtensions(FSceneViewExtensionContext(MatchedFamily.Scene));
					for (const FSceneViewExtensionRef& Extension : MatchedFamily.ViewExtensions)
					{
						Extension->SetupViewFamily(MatchedFamily);
						Extension->SetupView(MatchedFamily, *MatchedView);
					}
					GetRendererModule().BeginRenderingViewFamily(&MatchedCanvas, &MatchedFamily);
					MatchedCanvas.Flush_GameThread();
					FlushRenderingCommands();
					TArray<FColor> LPixels;
					LPixels.SetNum(Size * Size);
					FReadSurfaceDataFlags LFlags;
					const bool bRead = MatchedRTRes && MatchedRTRes->ReadPixels(LPixels, LFlags);
					int32 NonBlack = 0;
					int32 MaxCh = 0;
					for (const FColor& C : LPixels)
					{
						if (C.R != 0 || C.G != 0 || C.B != 0) ++NonBlack;
						MaxCh = FMath::Max(MaxCh, FMath::Max((int32)C.R, FMath::Max((int32)C.G, (int32)C.B)));
					}
					FString MatchedPath = FPaths::Combine(FPaths::GetPath(OutPath), FString::Printf(TEXT("mc-tina-ue-reference-%s.png"), Suffix));
					TArray64<uint8> Png;
					if (bRead) FImageUtils::PNGCompressImageArray(Size, Size, TArrayView64<const FColor>(LPixels.GetData(), LPixels.Num()), Png);
					const bool bSavedLoc = bRead && Png.Num() > 0 && FFileHelper::SaveArrayToFile(Png, *MatchedPath);
					Line(FString::Printf(TEXT("MATCHED_PIXELS suffix=%s eye=(%.4f,%.4f,%.4f) rotPitch=%.4f yaw=%.4f roll=%.4f read=%d nonBlack=%d maxChannel=%d pngBytes=%d saved=%d path=%s"),
						Suffix, LocalEye.X, LocalEye.Y, LocalEye.Z, LocalRot.Pitch, LocalRot.Yaw, LocalRot.Roll,
						bRead ? 1 : 0, NonBlack, MaxCh, (int32)Png.Num(), bSavedLoc ? 1 : 0, *MatchedPath));
					return bSavedLoc;
				};
				const bool bSavedPrimary = RenderMatched(TEXT("matched"), PersonaYawDeg);
				const bool bSavedAlt = RenderMatched(TEXT("matched-opposite"), -PersonaYawDeg);
				bMatchedSaved = bSavedPrimary;
				Line(FString::Printf(TEXT("MATCHED primarySaved=%d oppositeSaved=%d"), bSavedPrimary ? 1 : 0, bSavedAlt ? 1 : 0));
			}
		}
	}

	Line(FString::Printf(TEXT("DONE ok=%d customSaved=%d hairViewSaved=%d matchedSaved=%d totalSeconds=%.3f"), (bSaved || bCustomSaved || bHairViewSaved || bMatchedSaved) ? 1 : 0, bCustomSaved ? 1 : 0, bHairViewSaved ? 1 : 0, bMatchedSaved ? 1 : 0, FPlatformTime::Seconds() - StartTime));

	if (!ReportPath.IsEmpty())
	{
		FFileHelper::SaveStringToFile(Report, *ReportPath);
	}
	return (bSaved || bCustomSaved || bHairViewSaved || bMatchedSaved) ? 0 : 1;
}
