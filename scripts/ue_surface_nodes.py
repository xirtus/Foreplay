# SPDX-License-Identifier: GPL-3.0-only
"""UE editor technical graph capture. No geometry, labels, paths, shader text or image data."""
from collections import Counter
from pathlib import Path
import re
import struct

from ue_city_properties import (Decoder, Reader, Unsupported, require, export_stride,
                                properties, object_class, nested, MAX_EXPORT, graph, values)

# Exclude combat-specific packages before selecting any property slices.
EXCLUDED = re.compile(r"weapon|munitions?|firearm|ammunition|ammo|pistol|rifle|shotgun|"
                      r"gun|sniper|launcher|recoil|muzzle|grenade|rocket|missile|"
                      r"explosi|projectile|bullet|cartridge|turret|bomb|melee|sword|blade|knife|"
                      r"crosshair|ballistic|crossbow|archery|arrowhead|holster|"
                      r"(?:^|[/_.-])(?:wpn|smg|rpg7|ak47|ar15|ak74|mg42|lmg|hmg)(?:[/_.-]|$)",re.I)
ART = set("""StaticMesh SkeletalMesh GeometryCollection Texture2D TextureCube Texture2DArray
LandscapeHeightfieldCollisionComponent""".split())
MAIN = ART | set("""Material MaterialEditorOnlyData MaterialInstanceConstant MaterialFunction
MaterialFunctionInstance MaterialFunctionMaterialLayer MaterialFunctionMaterialLayerInstance
MaterialParameterCollection MaterialInstanceEditorOnlyData BodySetup SkeletalBodySetup
PhysicsAsset PhysicsConstraintTemplate PhysicsConstraintComponent PhysicalMaterial PhysicalMaterialMask
ChaosClothConfig ChaosClothSharedSimConfig PhysicsAssetEditorSkeletalMeshComponent
Landscape LandscapeProxy LandscapeStreamingProxy LandscapeComponent LandscapeGrassType
LandscapeLayerInfoObject FoliageType_InstancedStaticMesh FoliageType_Actor
HierarchicalInstancedStaticMeshComponent FoliageInstancedStaticMeshComponent
InstancedStaticMeshComponent RuntimeVirtualTexture VirtualTexture2D VolumeTexture
TextureRenderTarget2D TextureRenderTargetCube TextureLightProfile DirectionalLightComponent
SkyLightComponent PointLightComponent SpotLightComponent RectLightComponent LightComponent
SkyAtmosphereComponent ExponentialHeightFogComponent VolumetricCloudComponent
PostProcessVolume PostProcessComponent NiagaraSystem NiagaraScript NiagaraEmitter
NiagaraEffectType NiagaraComponent NiagaraSpriteRendererProperties NiagaraMeshRendererProperties
NiagaraRibbonRendererProperties NiagaraLightRendererProperties NiagaraDecalRendererProperties
ParticleSystem ParticleEmitter ParticleSpriteEmitter ParticleLODLevel""".split())
PREFIX = ("MaterialExpression","NiagaraNode","NiagaraDataInterface","ParticleModule")
INPUTS = {"ExpressionInput":(36,), "MaterialAttributesInput":(36,),
          "ColorMaterialInput":(44,56), "VectorMaterialInput":(52,),
          "ScalarMaterialInput":(44,), "Vector2MaterialInput":(48,)}
PORTS = set("""A B C D X Y Z Alpha AEqualsB AGreaterThanB ALessThanB Coordinates
TextureObject Texture Input Inputs Preview Value Base Exponent Height Time Position
WorldPosition WorldPositionOffset PixelDepthOffset BaseColor EmissiveColor Opacity
OpacityMask Refraction Normal MaterialAttributes SignedDistance Roughness Metallic Specular
AmbientOcclusion Tangent Anisotropy CustomizedUVs SubsurfaceColor ClearCoat ClearCoatRoughness
VectorInput Default PixelShader VertexShader Blend Bottom Top MipValue DDX DDY Mask
Speed Min Max MinDefault MaxDefault Fallback QualityLevels FrontMaterial ShadingModel
Displacement Thickness TransmittanceColor True False FeatureLevel""".split())
# Only engine scalar controls and recognized enumerators survive. No transforms,
# vector/color defaults, dimensions of collision shapes or parameter labels.
SCALARS = set("""TwoSided bUseMaterialAttributes bFullyRough bUseHighQualityBRDF
bCastDynamicShadowAsMasked bDisableDepthTest OpacityMaskClipValue DitheredLODTransition
bUsesDistortion bUsedWithNiagaraSprites bUsedWithNiagaraMeshParticles bUsedWithInstancedStaticMeshes
bUseEmissiveForStaticLighting bUseFullPrecision bTangentSpaceNormal bAllowNegativeEmissiveColor
bIsSky bEnableResponsiveAA bAutomaticallySetUsageInEditor bUseAlphaToCoverage
NumCustomizedUVs ConstA ConstB ConstAlpha ConstExponent UTiling VTiling CoordinateIndex
bUnMirrorU bUnMirrorV SpeedX SpeedY Period bFractionalPart bOverride_Period
bAutomaticViewMipBias bIgnoreAlpha bApplyViewMipBias bMipValueMode
SRGB CompressionNoAlpha CompressionNone CompressionForceAlpha bFlipGreenChannel
VirtualTextureStreaming NeverStream LODBias MaxTextureSize NumCinematicMipLevels
bPreserveBorder bUseYCoCgStreamingCompression bCompressWithoutAlpha
LightMapResolution LightMapCoordinateIndex bGenerateMeshDistanceField
bSupportRayTracing bAllowCPUAccess bSupportUniformlyDistributedSampling
bAutoComputeLODScreenSize MinLOD MaxNumLODs bEnableNanite bEnabled bPreserveArea
KeepPercentTriangles TrimRelativeError FallbackPercentTriangles FallbackRelativeError
PositionPrecision NormalPrecision TangentPrecision bExplicitTangents
bRecomputeNormals bRecomputeTangents bUseMikkTSpace bRemoveDegenerates bBuildReversedIndexBuffer
bUseHighPrecisionTangentBasis bUseFullPrecisionUVs bGenerateLightmapUVs
MinLightmapResolution DistanceFieldResolutionScale bGenerateDistanceFieldAsIfTwoSided
PercentTriangles PercentVertices MaxDeviation ScreenSize LODDistanceFactor
bDoubleSidedGeometry bGenerateMirroredCollision bGenerateNonMirroredCollision bMeshCollideAll
bConsiderForBounds bSkipScaleFromAnimation bNeverNeedsCookedCollisionData
bUseCCD bSimulatePhysics bEnableGravity bNotifyRigidBodyCollision bStartAwake bAutoWeld
bUseComplexAsSimpleCollision MassScale LinearDamping AngularDamping MaxAngularVelocity
PositionSolverIterationCount VelocitySolverIterationCount Friction StaticFriction
Restitution Density RaiseMassToPower SleepLinearVelocityThreshold SleepAngularVelocityThreshold
Stiffness Damping bSoftConstraint bEnableProjection ProjectionLinearAlpha ProjectionAngularAlpha
bEnableShockPropagation ShockPropagationAlpha bDisableCollision bEnableMassConditioning
bEnableClothLOD bUseSelfCollisions SelfCollisionThickness DampingCoefficient
CastShadow CastShadows bCastStaticShadow bCastDynamicShadow bCastContactShadow
bAffectDistanceFieldLighting bAffectDynamicIndirectLighting bCastVolumetricShadow
bCastRaytracedShadow bAffectsWorld bUseTemperature Temperature Intensity SourceRadius SoftSourceRadius
AttenuationRadius InnerConeAngle OuterConeAngle IndirectLightingIntensity VolumetricScatteringIntensity
bUseInverseSquaredFalloff LightFalloffExponent ShadowBias ShadowSlopeBias ShadowResolutionScale
DynamicShadowDistanceMovableLight DynamicShadowDistanceStationaryLight DynamicShadowCascades
bEnableLightShaftOcclusion bRealTimeCapture CubemapResolution FogDensity FogHeightFalloff
bEnableVolumetricFog VolumetricFogScatteringDistribution VolumetricFogExtinctionScale
VolumetricFogDistance MultiScatteringFactor RayleighExponentialDistribution MieAnisotropy
AutoExposureBias AutoExposureMinBrightness AutoExposureMaxBrightness BloomIntensity
VignetteIntensity MotionBlurAmount LumenSceneLightingQuality LumenSceneDetail
LumenFinalGatherQuality LumenReflectionQuality AmbientOcclusionIntensity AmbientOcclusionRadius
bInfiniteExtent NumberOfSubsections SubsectionSizeQuads ComponentSizeQuads
LOD0ScreenSize LOD0DistributionSetting LODDistributionSetting MaxLODLevel
bUseDynamicMaterialInstance CollisionMipLevel SimpleCollisionMipLevel bCastFarShadow
bEnableDensityScaling bEnableDiscardOnLoad DensityAdjustmentFactor Radius
AlignToNormal AlignMaxAngle RandomYaw RandomPitchAngle bRandomYaw GroundSlopeAngle
bAlignToSurface bUseGrid PlacementJitter GrassDensity StartCullDistance EndCullDistance
bReceivesDecals bUseLandscapeLightmap bUseAsOccluder bUseDefaultCollision
InstanceStartCullDistance InstanceEndCullDistance bEnableCullDistanceScaling
bLocalSpace bDeterminism bInterpolatedSpawning bRequiresPersistentIDs bFixedBounds
bFixedTickDelta FixedTickDeltaTime WarmupTime WarmupTickCount WarmupTickDelta
bLimitDeltaTime MaxDeltaTime MaxParticleCount AllocationEstimate MaxGPUParticlesSpawnPerFrame
bEnableGpuLowLatencyTranslucency bSubImageBlend SortOrderHint bSortOnlyWhenTranslucent
bEnableCameraDistanceCulling MinCameraDistance MaxCameraDistance bGenerateAccurateMotionVectors
bEnableAccurateMotionVectors MaxTessellationFactor TessellationAngle
bCullByDistance bCullMaxInstanceCount bCullPerSystemMaxInstanceCount MaxDistance
MaxInstances MaxSystemInstances bAllowScalability bUseCustomDefaultRendererBindings""".split())
ENUMS = set("""MaterialDomain BlendMode ShadingModel TranslucencyLightingMode SamplerType
SamplerSource MipValueMode CompressionSettings LODGroup Filter AddressX AddressY AddressZ
MipGenSettings PowerOfTwoMode LossyCompressionAmount CollisionTraceFlag PhysicsType
CollisionEnabled FrictionCombineMode RestitutionCombineMode Mobility IntensityUnits
DynamicGlobalIlluminationMethod ReflectionMethod SimTarget AllocationMode SortMode
Alignment FacingMode LocalSpace ExecutionState ScalabilityMode CullReaction""".split())
ENUM_VALUE = re.compile(r"(?:[A-Z][A-Za-z0-9_]*::)?[A-Za-z][A-Za-z0-9_]{0,95}")
COUNTS = set("""SphereElems BoxElems SphylElems ConvexElems TaperedCapsuleElems LevelSetElems
SkinnedLevelSetElems SkeletalBodySetups ConstraintSetup SourceModels LODInfo StaticMaterials
Materials LODSettings GrassTypes GrassVarieties LandscapeLayers LayerAllocations
VectorParameterValues ScalarParameterValues TextureParameterValues StaticSwitchParameters
StaticComponentMaskParameters RuntimeVirtualTextureParameterValues RendererProperties
Emitters EventHandlerScriptProps SimulationStages FunctionInputs FunctionOutputs""".split())
REFS = set("MaterialFunction Parent Texture PhysMaterial Material GrassType FunctionScript".split())
EXTRA_ART = set("""NumMips NumSlices bComputeWeightedNormals SrcLightmapIndex DstLightmapIndex
BaseLODModel bRecalculateNormals bGenerateUniqueLightmapUVs LightmapUVVersion LightmapUVDensity
bNormalizeNormals bUseNewMipFilter WorldPositionOffsetDisableDistance ReapplyDensity
AverageNormal bUseLandscapeLightmap GrassDensityQuality StartCullDistanceQuality EndCullDistanceQuality
bEnableDiscardOnLoad bCastDynamicShadow bCastStaticShadow MinQualityLevelLOD bSupportGpuScene
bEnableAutoLODGeneration bCanAffectNavigation bGenerateOverlapEvents bIncludeInHLOD
bEvaluateWorldPositionOffset bAffectDynamicIndirectLighting bReceivesDecals
bEvaluateWorldPositionOffsetInRayTracing bEnableAutoLODGeneration""".split())
INTERVALS={"CullDistance","GroundSlopeAngle"}
QUALITY_CLASSES = {"LandscapeGrassType","FoliageType_InstancedStaticMesh","FoliageType_Actor",
                   "Landscape","LandscapeProxy","LandscapeStreamingProxy"}
PLATFORM_TYPES={"PerPlatformFloat","PerPlatformInt","PerPlatformBool","PerQualityLevelFloat",
                "PerQualityLevelInt"}
PLATFORMS={"Windows","Linux","Mac","Desktop","Mobile","Android","IOS","iOS","Console",
           "WindowsEditor","MacEditor","LinuxEditor","Switch","Vulkan","Metal"}
OVERRIDES=PLATFORMS | {"Other"} | {"Q"+str(i) for i in range(8)}


def native_levels(decoder,c,kind):
    # TPerPlatformProperty and FPerQualityLevelProperty archive serializers
    # (PerPlatformPropertiesImpl.inl and PerQualityLevelProperties.cpp).
    cooked=c.flag()
    quality=kind.startswith("PerQualityLevel")
    take=c.flag if kind.endswith("Bool") else c.i if kind.endswith("Int") else lambda:c.floats("f")[0]
    result=[[None,take()]]
    if quality or not cooked:
        used=set()
        for _ in range(c.count(8 if quality else 12)):
            key=c.i() if quality else decoder.name(c)
            require(key not in used,"duplicate_override")
            used.add(key)
            label="Q"+str(key) if quality else key
            result.append([label if label in OVERRIDES else "Other",take()])
    return {"levels":result}


def route_refs(row,ids,counts):
    found=[]
    for o in row["objects"]:
        if o["id"] not in ids or o["class"]!="MaterialExpressionNamedRerouteUsage":
            continue
        props=values(o)
        target=props.get("Declaration")
        if type(target)==int and target in ids:
            declaration=row["objects"][target-1]
            if (declaration["class"]=="MaterialExpressionNamedRerouteDeclaration"
                    and props.get("DeclarationGuid") and props["DeclarationGuid"]==values(declaration).get("VariableGuid")):
                found.append([target,o["id"]])
                continue
        counts["unresolved_reroute"]+=1
    return found


def relevant(kind):
    return kind in MAIN or kind.startswith(PREFIX)


def expression(kind):
    return kind.startswith("MaterialExpression") and kind!="MaterialExpressionComment"


def unpack_input(c,kind,decoder):
    # FExpressionInput::Serialize in MaterialShared.cpp. Editor records include
    # FPackageIndex, output ordinal, FName and five signed channel selectors.
    src=decoder.ref(c)
    output=c.i()
    decoder.name(c)
    mask=c.unpack("5i")
    require(src>=0 and (0<=output<=65535 or (src==0 and output==-1)) and all(x in (0,1) for x in mask),"material_input")
    if src:
        cls=object_class(decoder.pkg,decoder.pkg["exports"][src-1][0])
        require(expression(cls),"non_expression")
    bits=sum(x<<i for i,x in enumerate(mask))
    constant=False
    if kind not in ("ExpressionInput","MaterialAttributesInput"):
        size=c.remaining()+36
        require(size in INPUTS[kind],"constant_size")
        constant=c.flag()
        c.take(c.remaining())  # Do not keep the fallback color/vector.
    return {"socket":[src,output,bits,constant]}


class SurfaceDecoder(Decoder):
    def value(self,c,kind,args,depth):
        if kind=="StructProperty" and args and args[0][0] in INPUTS:
            return unpack_input(c,args[0][0],self)
        if kind=="StructProperty" and args and args[0][0] in PLATFORM_TYPES:
            return native_levels(self,c,args[0][0])
        return super().value(c,kind,args,depth)


def settings(tags,kind):
    out=[]
    for p in nested({"properties":tags}):
        key=p["name"]
        v=p.get("value")
        if key in INTERVALS and isinstance(v,dict):
            for end in ("Min","Max"):
                n=values(v).get(end)
                if type(n) in (int,float):
                    out.append([key+end,n])
        elif isinstance(v,dict) and (key in SCALARS or key in EXTRA_ART) and "levels" in v:
            for label,n in v["levels"]:
                out.append([key+("."+label if label else ""),n])
        elif kind in ART and kind.startswith("Texture") and key in ("SizeX","SizeY") and type(v)==int:
            out.append(["Texture"+key,v])
        elif (key in SCALARS or key in EXTRA_ART) and type(v) in (int,float,bool):
            out.append([key,v])
        elif key in ENUMS and isinstance(v,str) and ENUM_VALUE.fullmatch(v):
            out.append([key,v.split("::")[-1]])
        elif key in COUNTS and isinstance(v,list):
            out.append([key+"Count",len(v)])
    return out


def inputs(tags,owner,counts):
    sockets=[]
    for p in nested({"properties":tags}):
        value=p.get("value")
        typ=p.get("params",[[""]])[0][0]
        if typ in INPUTS and p.get("opaque"):
            counts["opaque_inputs"]+=1
        values=value if isinstance(value,list) else [value]
        for v in values:
            if not isinstance(v,dict) or "socket" not in v:
                continue
            src,output,mask,constant=v["socket"]
            port=p["name"] if p["name"] in PORTS else "aux"
            sockets.append([src,output,owner,port,p.get("index",0),mask,constant])
    return sockets


def export_range(header,d,index):
    pkg=d.pkg
    pos=pkg["summary"]["export_offset"]+(index-1)*export_stride(d.version)
    head=Reader(header,pos,pos+export_stride(d.version))
    require(head.i()==pkg["exports"][index-1][0],"stride")
    head.take(12)
    d.name(head)
    head.take(4)
    length,start=head.unpack("qq")
    require(length>=0 and len(header)<=start<=pkg["file_size"]-length,"range")
    begin,end=(0,length) if d.version<1010 else struct.unpack_from("<qq",header,pos+96)
    require(0<=begin<=end<=length,"script_range")
    return start,begin,end,length


def technique(file,header,d,obj,counts,read):
    # Re-read only the tagged ranges normally omitted or opaque. Niagara's
    # UEdGraphNode pin table follows its property end and optional GUID.
    kind=obj["class"]
    index=obj["id"]
    tags=obj.get("properties",[])
    pins=[]
    art=kind in ART
    vfx=kind.startswith("NiagaraNode")
    material=kind.startswith("Material")
    if not (art or vfx or material or kind in QUALITY_CLASSES):
        return tags,pins
    try:
        start,begin,end,length=export_range(header,d,index)
        if end==begin:
            counts["empty_script"]+=1
            return tags,pins
        if vfx and d.version>=1010:
            require(end<=length<=MAX_EXPORT,"pin_size")
            data=read(file,start+end,length-end)
            c=Reader(data)
        else:
            span=(length if vfx else end)-begin
            require(0<span<=MAX_EXPORT,"script_size")
            data=read(file,start+begin,span)
            c=Reader(data,0,end-begin)
            # Large source model setting arrays can exceed the usual property
            # count. Reuse the bounded PCG budget, retaining the byte cap.
            fresh=properties(d,c,point_data=kind=="StaticMesh")
            require(d.version<1010 or not c.remaining(),"script_tail")
            if art:
                counts["technical_art_exports"]+=1
            if material:
                counts["material_exports"]+=1
            tags=fresh
            c.stop=len(data)
        if vfx:
            pins=d.pins(c,index,map_types=True)
            counts["pin_tables"]+=1
    except Unsupported as exc:
        bucket="pin" if vfx else "art" if art else "material" if material else "quality"
        counts[bucket+"_failure_"+str(exc)]+=1
    return tags,pins


def import_links(pkg,tags,package_ids,owner):
    links=[]
    for p in tags:
        ref=p.get("value")
        if p["name"] not in REFS or type(ref)!=int or ref>=0 or -ref>len(pkg["imports"]):
            continue
        outer=pkg["imports"][-ref-1][2]
        if outer<0 and -outer<=len(pkg["imports"]):
            package=pkg["imports"][-outer-1][3].casefold()
            if (target:=package_ids.get(package)):
                links.append([owner,p["name"],target])
    return links


def vfx_links(nodes,counts):
    # Reuse both-direction UEdGraph link checks. Emit ordinals, never GUIDs,
    # pin labels, shader parameters, graph coordinates or source expressions.
    ports={(n["id"],p["id"]):i for n in nodes for i,p in enumerate(n["pins"])}
    require(len(ports)==sum(len(n["pins"]) for n in nodes),"duplicate_pin_ids")
    refs=sum(len(p["links"]) for n in nodes for p in n["pins"])
    edges=[]
    for a,p,b,q in graph(nodes)["pin_links"]:
        edges.append([a,ports[a,p],b,ports[b,q]])
    counts["pin_refs"]+=refs
    counts["unpaired_pin_refs"]+=refs-2*len(edges)
    return edges
