# Voyager: Third-Person Shooter V3 (`VoyagerThirdPersonShooter`) — Stage A Feature & Architecture Audit

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`)
> **Source UE Project:** `/Users/xmacbookm5/Documents/Unreal Projects/VoyagerThirdPersonShooter` (inspected in-place; **zero `.uasset`/`.umap` files copied** into Foreplay)
> **Extract Manifest:** [ue_extract.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/voyager-fps/ue_extract.json)
> **Audit Scope:** 100% disk inventory across `.uproject`, `Config/*.ini`, `Plugins/` (absent), `Source/` (absent), and all 7,999 files under `Content/`.
> **Project Version:** `Voyager: Third-Person Shooter V3` v`3.4.2` (`ProjectID`: `4D73AE8327FE4506BA2D9F0BFA0F0618`, Company: `Game Dev Voyager`)

---

## 1. Executive Summary & Disk Footprint

`VoyagerThirdPersonShooter` is a **100% Blueprint-driven hybrid Third-Person / First-Person Shooter (TPS/FPS) template** targeting **Unreal Engine 5.8** (`FileVersion: 3`, `EngineAssociation: "5.8"`). There is **no `Source/` directory** (0 C++ files) and **no project-local `Plugins/` directory**; all combat, perspective switching, weapon handling, cover, traversal, AI, survival, UI, and save-game systems are built with Blueprint ActorComponents, Blueprint Actions/Abilities, Enhanced Input, DataTables, and UE 5.8's built-in **Game Animation Sample Project (GASP)** motion-matching stack (`PoseSearch`, `Chooser`, `MotionWarping`, `AnimationWarping`, `Mover`).

### 1.1 Engine & Plugin Manifest (`VoyagerThirdPersonShooter.uproject`)

| Plugin Name | Enabled | Role in `VoyagerThirdPersonShooter` |
|---|---|---|
| `CommonUI` | **true** | Unified gamepad/KB+M UI input routing (`WB_CommonButton`, `BP_CommonTextStyle`, `BP_GamepadControllerData`) |
| `EnhancedInput` | **true** | 8 `IMC_*` mapping contexts + 59 `IA_*` actions across TPS, FPP, Cover, Scope, Holster, MountedGun, Vehicle |
| `FieldSystemPlugin` | **true** | Chaos destructible fracture fields (`Addons/Destructibles/`) |
| `AnimationWarping` | **true** | Stride/orientation warping in GASP locomotion (`ABP_SandboxCharacter`) |
| `RigLogic` | **true** | MetaHuman facial rig evaluation (`BP_MainCharMetahuman`, `ABP_Kellan_Face_PostProcess`) |
| `LiveLink` / `LiveLinkControlRig` | **true** | GASP/MetaHuman control rig integration |
| `PoseSearch` | **true** | UE5 Motion Matching pose databases (`MotionMatching.*` tags in `Addons/GASP/`) |
| `AnimationLocomotionLibrary` | **true** | Distance matching, turn-in-place, pivot warping |
| `MotionWarping` | **true** | Root-motion target alignment for `AC_TraceTraversal` hurdle/mantle/climb |
| `HairStrands` | **true** | Groom hair on MetaHuman/Echo characters (`ABP_Echo_Hair`) |
| `Chooser` | **true** | Data-driven animation/traversal selection tables in GASP |
| `Mover` | **true** | UE5 modular movement plugin enabled alongside legacy `CharacterMovementComponent` |
| `EditorScriptingUtilities` | **true** | Editor utility widgets (`EUW_*`, `EUB_OpenWidget` in GASP) |

### 1.2 Global Disk Footprint & Dual-Tier Split

- **Total Content Files:** **7,999 files** (**6,350.45 MB** / ~6.20 GiB)
- **Tier-0 Logic & Data (Port Priority):** **188.00 MB** (`blueprint` 784 / 155.25 MB, `ai` 52 / 3.36 MB, `input` 141 / 2.57 MB, `ui` 33 / 2.29 MB, `data` 98 / 1.02 MB, `level` 22 / 23.51 MB)
- **Tier-1 Heavy Media (Never Copied Raw):** **6,162.46 MB** (`texture` 1,700 / 3,275.07 MB, `material` 1,865 / 1,038.87 MB, `other` 647 / 679.75 MB, `animation` 854 / 401.29 MB, `static_mesh` 572 / 380.49 MB, `audio` 1,103 / 226.95 MB, `skeletal_mesh` 27 / 109.04 MB, `vfx` 101 / 50.99 MB)

| Directory | Files | `.umap` | Size (MB) | Primary Role |
|---|---:|---:|---:|---|
| `Voyager/Addons` | 3,493 | 2 | 3,757.42 | 26 modular addons: GASP (2,066 MB), Survival (760 MB), AmmoPack, ItemPack, VFX, AdvancedAI, Destructibles, Ladder, Squeeze, SaveSystem, Settings, ScreenIndicator, WeaponWheel, etc. |
| `Voyager/Demo` | 3,732 | 20 | 2,482.70 | 20 demo levels, 18 weapon/character AnimBPs, Paragon Greystone, audio, meshes, textures, VFX |
| `Voyager/Blueprints` | 521 | 0 | 97.44 | Core TPS/FPS framework: 43 ActorComponents, 11 firearms, 7 melee weapons, 13 projectiles, 12 actions, 6 abilities, AI, HUD/Crosshairs/Scopes, SaveGames |
| `Localization` / `Splash` | 24 | 0 | 11.39 | Localization tables & splash assets |
| `Voyager/Datatables` | 59 | 0 | 0.76 | 4 combo tables, 32 dialogue/bubble tables, 17 rich-text tables, levels, XP, credits, inputs |
| `Voyager/StructsAndEnums` | 87 | 0 | 0.33 | All core enums & structs (perspective, recoil, hitmarker, cover, weapons, stats, loot, dialogue) |
| `Voyager/Inputs` | 67 | 0 | 0.24 | 8 `IMC_*` contexts + 59 `IA_*` actions |
| `Voyager/DataAssets` | 10 | 0 | 0.16 | AnimBP/AnimMontage skeleton mappings (UE4M/UE5M/UEFN) & BloodSpill settings |
| `Voyager/PhysicMats` | 6 | 0 | 0.01 | `PM_Flesh`, `PM_FleshVulnarable`, `PM_Grass`, `PM_GrenadePhysicsMat`, `PM_Metal`, `PM_MetalVulnarable` |

---

## 2. Config Defaults, Collision Channels, Physics & Gameplay Tags (`Config/*.ini`)

### 2.1 `Config/DefaultEngine.ini`
- **Maps & Modes:**
  - `GlobalDefaultGameMode`: `/Game/Voyager/Blueprints/GameModes/ChildActors/BP_GameModeDefault.BP_GameModeDefault_C`
  - `GameDefaultMap`: `/Game/Voyager/Demo/Levels/LevelMainMenu.LevelMainMenu`
  - `EditorStartupMap`: `/Game/Voyager/Addons/Survival/Levels/LevelSurvival.LevelSurvival`
  - `GameInstanceClass`: `/Game/Voyager/Blueprints/BP_MyGameInstance.BP_MyGameInstance_C`
  - `bUseSplitscreen=False`
- **Custom Collision Channels (`ECC_GameTraceChannel1`..`9`):**
  1. `Ragdoll` (`ECR_Block`; overlaps `Projectile` via `EditProfiles`)
  2. `DefaultCharMesh` (`ECR_Ignore`; redirected from `EnemyChar`/`EnemyCharMesh`)
  3. `MainCharMesh` (`ECR_Ignore`; redirected from `MainChar`)
  4. `Projectile` (`ECR_Block`)
  5. `NonTargetable` (`ECR_Block`; redirected from `Interactive`)
  6. `WorldStaticOnly` (`ECR_Ignore`)
  7. `FadingMesh` (`ECR_Block` — camera obstruction fade traces)
  8. `CoverPlane` (`ECR_Ignore` — dedicated cover surface query channel)
  9. `TurretMesh` (`ECR_Block`)
- **Physics & Physical Surfaces (`/Script/Engine.PhysicsSettings`):**
  - `DefaultGravityZ = -1800.0` (1.84x Earth gravity for snappy arcade-tactical jumps), `MaxPhysicsDeltaTime = 0.033333`, `bSubstepping = False`, `bDisableCCD = False`, `bEnableEnhancedDeterminism = False`.
  - Custom `PhysicalSurfaces`: `SurfaceType1 = Flesh`, `SurfaceType2 = FleshVulnarable`, `SurfaceType3 = Metal`, `SurfaceType4 = MetalVulnarable`.
- **Renderer Settings:**
  - `r.DefaultFeature.AutoExposure=False`, `r.CustomDepth=3` (EnabledWithStencil for scan/outline shaders like `PC_Scan`), `r.AntiAliasingMethod=2` (TAA), `r.GPUSkin.Support16BitBoneIndex=True`, `r.GPUSkin.UnlimitedBoneInfluences=True`, `r.SkinCache.CompileShaders=True`.

### 2.2 `Config/DefaultGameplayTags.ini` (25 Tags)
Voyager does **not** use UE's Gameplay Ability System (GAS); its 25 GameplayTags come exclusively from the bundled **GASP** addon:
- **Traversal / Contextual:** `Abilities.ContextualAnim`, `Abilities.MoveTo`, `GameplayCue.ContextualAnim`
- **Motion Matching:** `MotionMatching`, `MotionMatching.Default`, `MotionMatching.Idle`, `MotionMatching.Loops`, `MotionMatching.Pivots`, `MotionMatching.Starts`, `MotionMatching.Stops`
- **Procedural Foley:** `Foley`, `Foley.Event.{Handplant, Jump, Land, Run, RunBackwds, RunStrafe, Scuff, ScuffPivot, ScuffWall, Tumble, Walk, WalkBackwds}`

### 2.3 Enhanced Input Architecture (`Voyager/Inputs/` — 67 Assets)
- **8 Mapping Contexts:** `IMC_Default`, `IMC_FirstPersonPerspective`, `IMC_Cover`, `IMC_Scope`, `IMC_HolsterWeapon`, `IMC_MountedGun`, `IMC_Vehicle`, `IMC_Persistent`
- **Input Actions (59):**
  - Axes: `IA_MoveForward`, `IA_MoveRight`, `IA_MouseRight`, `IA_MouseUp`, plus FPP-specific `IA_FirstPersonMouseRight`/`Up` and Vehicle axes.
  - FPP/TPP Actions: `IA_SwitchToFPP`, `IA_SwitchToTPP`, `IA_ChangeViewmode`, `IA_FirstPersonAim`, `IA_FirstPersonSprint`, `IA_FirstPersonDashAndCover`.
  - Combat & Tactical Actions: `IA_Fire`, `IA_Aim`, `IA_Reload`, `IA_MeleeAttack`, `IA_TossGrenade`, `IA_Cover`, `IA_AimCover`, `IA_CoverTraversal`, `IA_JumpAndCover`, `IA_LeaveCover`, `IA_HolsterWeapon`, `IA_PrimaryAbility`, `IA_SecondaryAbility`, `IA_UseMedkit`, `IA_FlashlightToggle`, `IA_SlowMotionToggle`, `IA_FastMotionToggle`, `IA_SwitchTo{Primary,Secondary,Third,Fourth}Weapon`.

---

## 3. Core FPS/TPS Gameplay Systems Audit

### 3.1 FPS/TPS Body Awareness & Perspective Switching
Voyager implements **true full-body FPS/TPS** (single skeletal character mesh visible when looking down in FPP, rather than disconnected floating arms):
- **Perspective Modes (`GamePerspectiveModeEnum`):** `FPP Lock`, `FPP To TPP`, `TPP Lock`, `TPP To FPP Switch`. Persisted across sessions via `SG_FirstPersonPerspective` and `SG_ViewMode`, selectable via `WB_GamePerspectiveSelection`.
- **FPP Camera Rig:** `FirstPersonPerspectiveSceneComp` + `BP_ActionFirstPersonPerspective` manages a dedicated `FirstPersonCameraComp` (`CineCameraComponent`) with `AdjustTheFirstPersonPerspectiveSceneZ` for crouch/stance height alignment, `OnFirstPersonCameraActivated` / `Deactivated` hooks, and `CanSwitchToTPP` clearance validation via `CameraCheckerComp`.
- **Head/Obstruction Handling:** `BP_MainCharParent` separates `FPPHeadMesh` / `ArmorHeadSK` so the head mesh (and helmet) can be hidden from the first-person owner camera while still casting shadows, preventing near-plane head clipping. `FadeMeshComp` (`FadingMesh` collision channel) fades obstructing world geometry between the TPP camera and character.
- **Skeleton Portability:** `BP_MainCharParent` supports UE4 Mannequin, UE5 Manny/Quinn, UEFN Mannequin, MetaHuman (`BP_MainCharMetahuman`), Modular (`BP_MainCharModular` + `ModularCharacterComp`), and Novaborn via `DA_AnimBPsUE4M`/`UE5M` and `DA_AnimMontagesUE4M`/`UE5M`/`UEFN`.

### 3.2 Procedural Weapon Sway, Recoil, ADS & Optics
- **Weapon Architecture:** `WeaponComp` (2.33 MB) + `BP_WeaponParent` (1.78 MB) govern 11 firearms (`BP_AssaultRifle`, `BP_BlastPistol`, `BP_ElectricGun`, `BP_FlameThrower`, `BP_HeavyMachineGun`, `BP_HeavyMachineGunForUE5M`, `BP_Launcher`, `BP_MurdockShotgun`, `BP_PlasmaRifle`, `BP_PlasmaVehicleWeapon`, `BP_SniperRifle`) plus 7 melee weapons (`BP_MeleeWeaponParent` + `MeleeComp`) and mounted guns (`BP_MountedGunParent`).
- **Recoil System:**
  - **Camera Pitch Kick & Recovery:** `WeaponComp` & `BP_WeaponParent` drive recoil via `AimRecoilPerShot`, `AimRecoilLimit`, `AddedAimRecoilValue`, `AddMouseUpInputForMakingAimRecoil`, and `AimRecoilEnum` (`ReturnToInitialAimPitch`).
  - **Animation Recoil Montages:** `CallDeterminationOfRecoilMontageType` selects per-class recoil montages (`AM_PistolRecoil`, `AM_RifleRecoil`, `AM_ShotgunRecoil`, `AM_OtherRecoil`).
  - **Camera Shakes:** 6 dedicated firing shakes (`BP_WeaponFiringShake{Default, Electric, FlameThrower, MountedGun, Pistol, Shotgun}`).
  - **Overheat / Heat State:** `HeatStatusEnum` supports heat-based energy weapons alongside magazine/ammo pools.
- **ADS & Hand IK:**
  - `BP_WeaponParent::FPPAimRelativeLocation` computes first-person sight alignment offset for ADS transitions.
  - `HandIKType` (`IKAnimationCurveWithSnapshot`, `IKAnimationCurveWithoutSnapshot`, `NoIK`) paired with `ANS_IKAnimationCurveWithSnapshot` / `WithoutSnapshot` anim notifies keeps the off-hand locked to weapon foregrips during reloads and aiming.
- **Optics & Scopes:**
  - `WeaponScopeCameraComp` (subclass of `CineCameraComponent`) attaches to scoped weapons (`ActivateScope` / `DeactivateScope`), switching input to `IMC_Scope` and scaling look sensitivity via `CalculateScopeMovement` / `GetScopeMouseMovementMultiplier`.
  - 3 scope overlay widgets (`WB_WeaponScope1`, `WB_WeaponScope2`, `WB_WeaponScope3`) plus material-driven holo/screen scopes (`M_Carr_HoloScope`, `M_CARR_Infil3_V3_Scope_Screen_Mat`).
- **Honest Audit Gap (Weapon Sway):** Stock Voyager v3.4.2 has **zero dedicated procedural weapon sway/breathing/lag Blueprints** (no `sway`, `spread`, or `bloom` assets). Foreplay's Rust weapon feel module should **upgrade** this with spring-damped procedural sway, movement bob, ADS inertia, and dynamic recoil/spread curves exposed as `FeelSpecKnob`s.

### 3.3 Ballistics, Projectiles, Penetration & Surface Vulnerability
- **Projectile Spawning (`ProjectileSpawnTypeEnum`):** 4 modes — `Default` (single projectile), `Spread` (shotgun pellet fan), `Flamethrower` (continuous stream), and `ProjectileVolumeElectirical` (beam/arc volume `BP_ElectricBeamVolume` / `BP_BeamVolumeParent`).
- **Ballistic Simulation (`BP_ProjectileParent` + 13 `ProjectileBP` subclasses):**
  - Uses UE `ProjectileMovementComponent` with per-projectile `ProjectileGravityScale` and `bEnableGravity` for parabolic drop.
  - **Honest Audit Gap (Material Penetration & Drag):** Although `BP_ProjectileParent` references Unreal's standard `FHitResult::PenetrationDepth` / `bStartPenetrating` depenetration fields, Voyager has **no multi-wall ballistic penetration, air drag, or ricochet solver**. Foreplay should implement a deterministic ballistic solver with aerodynamic drag, exit-wound material thickness penetration, and ricochet angle checks in `foreplay-physics`.
- **Hit Zones & Surface Multipliers (`BP_PhysicalMaterialLibrary`):**
  - Maps `PM_Flesh`, `PM_FleshVulnarable` (e.g., headshot/weakspot multiplier up to 10x), `PM_Metal`, and `PM_MetalVulnarable` to `CriticalHit` (2x), `VulnarableDamageMultiplier`, and per-surface Niagara VFX, legacy particles, and impact SFX (`ATT_BulletImpacts`).
- **Damage Taxonomy:** 11 custom damage types (`BP_DamageTypeBullet`, `Critical`, `Electrical`, `Flame`, `Melee`, `MeleeWithKnockdown`, `Plasma`, `Radial`, `RadialFlame`, `RadialPlasma`).

### 3.4 Tactical Locomotion (GASP, Vault/Mantle, Cover Lean, Dash, Ladder, Squeeze)
- **GASP Motion Matching (`Addons/GASP/` — 1,978 files):** Full UE5 `PoseSearch` + `Chooser` + `MotionWarping` locomotion with `E_Gait`, `E_Stance`, `E_RotationMode`, `E_MovementDirection`, `Curve_StrafeSpeedMap`, `PreCMCTick`, `BP_VoyagerGaitModeVolume`, and foley anim notifies (`BP_AnimNotify_FoleyEvent_*`).
- **Traversal / Vault / Mantle / Climb (`AC_TraceTraversal` + `AC_TraceTraversal_Calculations`):**
  - Capsule-trace obstacle geometry probe (`S_TraversalCheckInputs` -> `S_TraversalCheckResult`) classifying `E_TraversalActionType` (`Hurdle`, `Mantle`, `Climb`, `Low fence`, `Tall fence`, `"CLIMB EVERYWHERE"`).
- **Cover & Tactical Lean (`BP_ActionCover` + `BP_CoverPlane` + `IMC_Cover`):**
  - Dedicated `CoverPlane` collision channel, `CoverCollisionEnum`, `CoverDirectionEnum`, `CoverMovementType` (`MoveInCover`, `PreventMoveInCover`, `LeaveCover`), and `CoverRepositioningTypeEnum` (**`LeftLean`**, **`RightLean`**, **`CrouchToStanding`**, **`NoRepositioning`**) with `AimBackTrace` wall-clearance checks and `AnimBP_Cover`/`AnimBP_Cover_Uefn`.
- **Additional Traversal Actions:**
  - `BP_AbilityDash`: High-speed directional dash with dynamic material trail (`M_Dash_Inst`, `SCue_Lyra_Dash_01`).
  - `Addons/Ladder/`: `BP_ActionLadderClimb` + `ABP_LadderClimb` + `BP_Ladder`.
  - `Addons/Squeeze/`: `BP_ActionSqueeze` + `ABP_Squeeze` + `BP_SqueezePath` (narrow crevice traversal).
- **Honest Audit Gap (Free-Form Lean & Tactical Slide):** Lean (`LeftLean`/`RightLean`) only exists **inside cover** (`CoverRepositioningTypeEnum`), and there is **no dedicated sprint-to-crouch tactical slide** (dash + crouch are separate). Foreplay should promote both to first-class locomotion states: free-form Q/E tactical lean with procedural spine/camera roll and momentum-preserving crouch-slide with slope acceleration.

### 3.5 Hitmarkers, Crosshairs & Combat Feedback
- **Hitmarkers:** `HitMarkerTargetActorComp` triggers `WB_HitMarker` driven by `HitMarkerStatus` (`HideHitMarker`, `ShowHitMarker`, `ShowDeathMarker`), playing `HitMarkerShowAnim`, `HitMarkerDeathAnim`, or `HitMarkerHideAnim` across 4 reticle variants (`T_HitMarker`..`T_HitMarker4`).
- **Dynamic Crosshairs:** `WB_CrosshairParent` + 6 subclasses (`Angular`, `Circle`, `Cross`, `MountedGun`, `Shotgun`, `SquareCross`) with `CrosshairPartsEnum` and `CrosshairTargetingTypeEnum` (hostile/friendly/neutral color & expansion).
- **Juice & Gore Feedback:** `DamageTextComp` + `WB_DamageText` (floating numbers), `DamageFlashComp` (hit flash), `HitReactionComp` (`ReactHitType`), `BloodSpillComp` (`DA_BloodSettingsRed`/`Green`, `BP_BloodPoolDecal`, `BP_BloodDrop*`, `BP_Meat*`, gore toggle via `BPI_SettingsActorGore`), `RagdollComp`, `DissolveComp` (`DissolveTypeEnum`), `BP_ScreenIndicatorManager` (directional grenade/detection/loot/interaction indicators), and `ANS_SlowMotion` hitstop/bullet-time.

### 3.6 Supporting Systems (AI, Abilities, Survival, Vehicles, Save)
- **AI:** 2 AI stacks — Core (`BP_AIControllerParent`, `BP_SoldierAIController`, `BP_MeleeAIController`, 12 Behavior Trees, 11 EQS queries, 6 companion soldiers) + `Addons/AdvancedAI` (`BP_AdvancedAI_Controller`, `BT_AdvancedAI`, `BP_DeadBodyStimuli`, `EQS_RollLocation`, `EQS_RunFromGrenade`).
- **Abilities (`AbilityComp`):** 5 Blueprint abilities (`BP_AbilityDash`, `BP_AbilityEnergyBarrier`, `BP_AbilityHealingProbe`, `BP_AbilitySlam`, `BP_AbilityTurretCompanion`).
- **Survival Addon (`Addons/Survival/` — 557 files):** Focused-view 3D item inspection (`AC_InspectionComp`, `BP_ExaminationStage`), keypads, key-item doors, readable documents, weapon tune-up bench (`AC_WeaponTuneUpComp`), trading, and body flashlight.
- **Save System:** 10 `SG_*` save objects + `Addons/MultiSlotSaveSystem` (`AC_SaveSystem`, `BP_SaveStation`).

### 3.7 Netcode & Replication Audit
- **Ground-Truth Finding:** Voyager v3.4.2 is **strictly single-player**.
  - Binary/string inspection across all 521 core Blueprints and `Config/*.ini` confirms **0 custom `Server_`/`Client_`/`Multicast_` RPCs**, **0 `OnRep_` functions**, **0 `NetDriver` / `OnlineSubsystem` configs**, and `bUseSplitscreen=False`. (Only UE's default `UObject` reflection metadata tokens like `NumReplicatedProperties` appear in `.uasset` headers.)
  - **Implication for Foreplay:** Do not port single-player Blueprint tick chains as-is; design the Foreplay FPS/TPS template from day one as **client-predicted + rollback/lag-compensated** over `foreplay-net` and `foreplay-abilities`.

---

## 4. Legacy UE -> Better Rust / Bevy `0.20` / WGSL Architecture Mapping

| Voyager UE 5.8 Subsystem | Legacy UE Bottleneck / Gap | Foreplay Better Rust / Bevy `0.20` / WGSL Target | Target Crate (`MPL-2.0` Runtime) |
|---|---|---|---|
| `FirstPersonPerspectiveSceneComp` + `BP_ActionFirstPersonPerspective` + `FPPHeadMesh` | Blueprint camera-swap boilerplate; near-plane clipping hacks | Unified `PerspectiveMode` (`Fpp`, `Tpp`, `Hybrid`) ECS component; single skeleton with shadow-only head render layer (`RenderLayers`) & WGSL dither fade replacing `FadeMeshComp` | `foreplay-render`, `foreplay-core` |
| `WeaponComp` + `BP_WeaponParent` + `AimRecoilEnum` | 2.33 MB monolithic Blueprint graph; no procedural sway/bloom | Pure-data `WeaponSpec` + deterministic `RecoilSpring` / `ProceduralSway` / `AdsBlend` ECS systems with live `FeelSpecKnob` tuning | `foreplay-ir`, `foreplay-core` |
| `WeaponScopeCameraComp` + `WB_WeaponScope1..3` + `M_Carr_HoloScope` | Full second `CineCameraComponent` scene capture overhead or 2D UMG mask | Dual-render PiP scope pass with WGSL lens distortion/parallax reticle shader + automatic sensitivity scaling | `foreplay-render` |
| `BP_ProjectileParent` + `BP_PhysicalMaterialLibrary` | Simple `ProjectileMovementComponent`; no drag, ricochet, or wall penetration | Deterministic fixed-tick ballistic solver (drag, gravity, thin-wall material penetration, ricochet) + `HitZoneMaterial` weakspot table | `foreplay-physics`, `foreplay-core` |
| `Addons/GASP` (`PoseSearch`, `Chooser`, `MotionWarping`) + `AC_TraceTraversal` | 2.06 GB opaque UE5 plugin graph; Blueprint capsule traces | Rust `MotionMatcher` KD-tree pose search + analytical `TraversalProbe` (hurdle/vault/mantle/climb) + free-form `TacticalLean` & momentum `CrouchSlide` | `foreplay-core`, `foreplay-physics` |
| `BP_ActionCover` + `BP_CoverPlane` | Level-placed `BP_CoverPlane` actors required | Automatic navmesh/geometry edge cover detection + cover-snap & free-form Q/E lean | `foreplay-physics`, `foreplay-ai` |
| `HitMarkerTargetActorComp` + `WB_HitMarker` + `WB_Crosshair*` | UMG widget animation overhead per hit | Retained GPU/egui HUD overlay driven by typed `HitConfirmedEvent { kind: Normal | Crit | Kill, surface }` | `foreplay-render`, `foreplay-core` |
| `AbilityComp` (5 BP abilities) + `StatsComp` + `HealthComp` | Ad-hoc Blueprint components without tags or rollback | Unified `foreplay-abilities` (`AbilitySystemComponent`, hierarchical `GameplayTag`s, `AttributeSet`, deterministic cooldowns & hitstop) | `foreplay-abilities` |
| `BT_Soldier` / `BT_AdvancedAI` / EQS | Blueprint Behavior Tree tick overhead | Rust Behavior Tree / Utility AI + spatial tactical cover/grenade-evasion queries | `foreplay-ai` |
| Single-player only (no netcode) | Zero multiplayer support | Authoritative server + client-side movement/weapon prediction + lag-compensated hitscan/ballistic rewind via `SpeculativeFrameBuffer` | `foreplay-net`, `foreplay-abilities` |

---

## 5. Clean-Room & Licensing Verification
- **Zero `.uasset`/`.umap` files copied** into `/Users/xmacbookm5/Projects/sexlife/Foreplay`.
- All runtime crates (`foreplay-ir`, `foreplay-core`, `foreplay-abilities`, `foreplay-physics`, `foreplay-render`, `foreplay-ai`, `foreplay-net`, `foreplay-audio`) remain strictly **`MPL-2.0`**.
- All Voyager-derived mechanics are re-authored clean-room in Rust/Bevy `0.20`/WGSL with parametric `FeelSpecKnob`s and deterministic rollback support.
