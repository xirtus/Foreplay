# Voyager FPS v3 (`VoyagerThirdPersonShooter` 3.4.2) — Headless Exhaustion Spec & Foreplay Gap Checklist

> Read-only offline UE 5.8 asset, map, Blueprint, DataTable, PhysicalMaterial, EnhancedInput, and `.ini` audit extracted directly on macOS from `/Users/xmacbookm5/Documents/Unreal Projects/VoyagerThirdPersonShooter/`, compared directly against Foreplay's runtime crates (`crates/foreplay-fps/`, `crates/foreplay-physics/`, `crates/foreplay-render/`, `crates/foreplay-ai/`, `crates/foreplay-assets/`, and `crates/foreplay-player/`).

---

## 1. Source Verification & Archive Inventory

- **Source Project:** `Voyager: Third-Person Shooter V3` (`ProjectVersion=3.4.2`, `CompanyName=Game Dev Voyager`), pure Blueprint/data project (`0` C++ gameplay source files).
- **Archive Integrity (`port_mounts/port-archives/voyager-fps/reference/index.sqlite`):**
  - `8,020` indexed rows total (`7,975` under `Content/Voyager/`; `7,976` files on disk under `Content/Voyager/`, `8,017/8,020` SHA-256 exact match, `diff=2`, `missing=1`).
  - **Kind breakdown (`index.sqlite`):** `assets: 7,919`, `media: 38`, `maps: 22`, `config: 20`, `other: 20`, `descriptor: 1`.
  - **Top-level `Content/Voyager/` directory counts:** `Demo: 3,732`, `Addons: 3,493`, `Blueprints: 521`, `StructsAndEnums: 87`, `Inputs: 67`, `Datatables: 59`, `DataAssets: 10`, `PhysicMats: 6`.
  - **Primary asset class totals (`index.sqlite`):**
    - `Texture2D`: `1,680`
    - `AnimSequence`: `1,457` (`Addons/GASP: 990`, `Demo/Animations: 410`, `Addons/Squeeze: 33`, `Addons/Survival: 9`, `Demo/Characters: 7`, `Addons/Ladder: 4`, `Demo/Levels: 4`)
    - `SoundWave`: `800` (+ `SoundCue: 198`, `SoundClass: 36`, `SoundAttenuation: 19`, `MetaSoundSource: 13`, `SoundConcurrency: 10`)
    - `Blueprint`: `665`
    - `Material`: `577`, `MaterialInstanceConstant`: `357`, `MaterialFunction`: `188`
    - `StaticMesh`: `436`, `SkeletalMesh`: `99`, `PhysicsAsset`: `63`, `Skeleton`: `41`
    - `WidgetBlueprint`: `159`
    - `InputAction`: `114`, `InputMappingContext`: `15`
    - `UserDefinedEnum`: `103`, `UserDefinedStruct`: `95`, `DataTable`: `80`
    - `AnimMontage`: `103`, `PoseAsset`: `84`, `PoseSearchDatabase`: `55`, `AnimBlueprint`: `40`, `AimOffsetBlendSpace1D`: `19`, `BlendSpace`: `16`, `ControlRigBlueprint`: `13`, `IKRetargeter`: `10`, `BlendSpace1D`: `10`, `IKRigDefinition`: `9`, `PoseSearchSchema`: `8`, `ChooserTable`: `5`
    - `ParticleSystem` (Cascade): `51`, `NiagaraSystem`: `42`
    - `BehaviorTree`: `11`, `EnvQuery`: `8`, `BlackboardData`: `3`
    - `World` (`.umap`): `22`, `MapBuildDataRegistry`: `22`
    - `BP_InputIconDataAsset_C`: `20`, `BP_WeaponTuneUpDataAsset_C`: `10`
- **All `26` `Content/Voyager/Addons/` Sub-Packs (`3,493` files):**
  `GASP: 1,978`, `Survival: 557`, `VoyagerVFX: 189`, `AdvancedAI: 97`, `GamepadButtons: 71`, `ScreenIndicator: 55`, `AmmoPack: 52`, `Squeeze: 51`, `LyraButtons: 47`, `Destructibles: 46`, `SettingsMenu: 45`, `DemoRoom: 44`, `Ladder: 44`, `UMGInputSystem: 39`, `ItemPack: 30`, `SmartMessageSystem: 25`, `MultiSlotSaveSystem: 22`, `FontPacks: 21`, `LevelSelection: 21`, `ObjectiveManager: 12`, `UMGElements: 12`, `WeaponWheel: 11`, `MetalMasterMaterial: 9`, `KeyboardButtons: 7`, `EventTriggerMesh: 5`, `LoadingScreen: 3`.
- **Global Physics & Chaos Config (`Config/DefaultEngine.ini`):**
  - `DefaultGravityZ = -1800.0` cm/s² (`-18.0 m/s²`, nearly `1.84g` for crisp shooter fall/jump timing).
  - `MaxPhysicsDeltaTime = 0.033333` (`bSubstepping = False`, `MaxSubstepDeltaTime = 0.016667`, `MaxSubsteps = 6`).
  - `ChaosSettings=(DefaultThreadingModel=TaskGraph,DedicatedThreadTickMode=VariableCappedWithTarget,DedicatedThreadBufferMode=Double)`.
  - `PhysicErrorCorrection`: `MaxLinearHardSnapDistance=400.0`, `PingLimit=100.0`, `PingExtrapolation=0.1`.
  - Custom collision channels include `DefaultCharMesh`, `NonTargetable`, plus standard `Destructible` / `Vehicle` profiles; physical surfaces `SurfaceType1="Flesh"`, `SurfaceType2="FleshVulnarable"`, `SurfaceType3="Metal"`, `SurfaceType4="MetalVulnarable"`.

---

## 2. Complete `.umap` Inventory (`22` Levels)

### 2.1 Focus `.umap` Levels (`7` Primary Showcase Maps)

| Map | Path | Size (MB) | Objects | Actors | Notable Placed Actors & Spawner Breakdown |
|---|---|---:|---:|---:|---|
| **`LevelWeapons`** | `Content/Voyager/Demo/Levels/LevelWeapons.umap` | `0.38` | `523` | `66` | Firing gallery + vendor: `BP_LootSpawner_C` (`23` pickups: all `7` firearms except HMG_UE5M/VehiclePlasma + `5` melee [`CyberBladeGreen`, `CyberBladeRed`, `Glimmer`, `HeroSword`, `IceAxe`] + `10` ammo crates), `BP_DemoEnemySpawner_C` (`19` target lanes), `BP_MountedGun_C` (`1`), `BP_MountCamera_C` (`1`), `BP_Merchant_C` (`1`), `BP_DestructibleVase1_C` (`2`), `BP_DestructibleVase2_C` (`2`), `BP_Brazier_C` (`1`). |
| **`LevelCity`** | `Content/Voyager/Demo/Levels/LevelCity.umap` | `1.64` | `1,334` | `137` | Urban combat street: `217` `StaticMeshActor`s (`319` SMCs), `25` `BP_ActorSpawnerTarget_C` (`BP_Gruntling: 8`, `BP_Spiderling: 5`, `BP_Trooper: 5`, `BP_Sniper: 4`, `BP_HeavyGunner: 1`, `BP_FlameGunner: 1`, `BP_SpiderBoss: 1`), `54` trashbags (`BP_Trahbag` variants), `BP_MinibotParent_C` (`3`), `BP_SoldierCompanion1_C` (`1`), `BP_Chest_C` (`4`), `BP_VendingMachine_C` (`2`), `BP_DestructibleBox_C` (`3`), `BP_DestructibleWideBox_C` (`1`), `BP_StreetLight_C` (`10`), `BP_Security_Camera_Tracking_C` (`1`), `BP_EventTrigger_C` (`5`), `BP_ObjectiveManager_C` (`1`). |
| **`LevelScifiHallway`** | `Content/Voyager/Demo/Levels/LevelScifiHallway.umap` | `6.35` | `5,434` | `160` | Largest geometry map (`1,861` `StaticMeshActor`s / `1,983` SMCs): `42` `BP_ActorSpawnerTarget_C` (`BP_TrooperVictim: 13`, `BP_SpiderScifiHallway: 12`, `BP_WarriorWraith: 3`, `BP_FlameGunner: 2`, `BP_Gruntling: 2`, `BP_GruntlingTough: 2`, `BP_GruntlingGuardianTough: 2`, `BP_SpiderBossScifiHallway: 2`, `BP_ShotgunTrooper: 1`, `BP_Trooper: 1`, `BP_GruntlingGuardian: 1`, `BP_SoldierCompanionMurdock: 1`), `BP_DoubleDoors_C` (`8`), `BP_EventTrigger_C` (`18`), `BP_CineCamera_C` (`8`), `SC_LootSpawnerComp_C` (`6`), `BP_Console_C` (`4`), `BP_SecurityScreenButton_C` (`4`), `BP_DestructibleWideBox_C` (`3`), `BP_VoyagerGaitModeVolume_C` (`2`), `BP_BarrelExplosive_C` (`1`), `BP_BarrelPlasma_C` (`1`), `BP_ReadablePaper_C` (`3`), `BP_FocusedViewActor_C` (`2`). |
| **`LevelAdvancedAI`** | `Content/Voyager/Demo/Levels/LevelAdvancedAI.umap` | `0.55` | `654` | `73` | `AdvancedAI` patrol/cover/roll/grenade arena: `11` `BP_ActorSpawnerTarget_C` (`BP_FlameGunner: 2`, `BP_ShotgunTrooper: 2`, `BP_Sniper: 2`, `BP_HeavyGunnerBoss: 1`, `BP_Trooper: 1`, `BP_TrooperWithHelmet: 1`, `BP_Warrior4: 1`, `BP_LootMedkit: 1`), `15` `GeometryCollectionComponent` (`DestructibleSmallBox: 6`, `Vase1: 4`, `Vase2: 4`, `WideBox: 1`), `BP_BarrelExplosive_C` (`3`), `BP_BarrelPlasma_C` (`3`), `BP_MountedGun_C` (`1`), `BP_LootLauncher_C`/`PlasmaRifle`/`SniperRifle`/`Medkit` (`1` each), `BP_ObjectiveManager_C` (`1`). |
| **`LevelVehiclePossession`** | `Content/Voyager/Demo/Levels/LevelVehiclePossession.umap` | `0.74` | `767` | `69` | Hover UFO combat arena: `BP_VehiclePawn_C` (`1`, dual `BP_PlasmaVehicleWeapon_C`), `BP_SpiderBossVehiclePossessionMap_C` (`9`!), `BP_FlameGunner_C` (`4`), `BP_HeavyGunner_C` (`2`), `BP_ShotgunTrooper_C` (`2`), `BP_Trooper_C` (`1`), `BP_SoldierCompanion1_C` (`1`), `BP_SoldierCompanion2_C` (`1`), `BP_MountedGun_C` (`1`), `AIComp_C` (`20`), `WeaponComp_C` (`11`). |
| **`LevelDestructibles`** | `Content/Voyager/Demo/Levels/LevelDestructibles.umap` | `0.49` | `584` | `71` | Chaos fracture gallery: `18` `GeometryCollectionComponent` (`BP_DestructibleVase1: 4`, `Vase2: 4`, `WideBox: 4`, `Box: 3`, `SmallBox: 3`), `BP_EmissiveLightingActorRed_C` (`9`), `BP_SecurityAlarm_C` (`3`), `BP_Minibot2_C` (`1`), `BP_EQSTestingPawn_C` (`1`), `BP_Blast_C` (`1`), `BP_Chest_C` (`1`), `BP_DoubleDoors_C` (`1`), `AIComp_C` (`2`). |
| **`LevelModularCharacter`** | `Content/Voyager/Demo/Levels/LevelModularCharacter.umap` | `0.87` | `484` | `32` | Uses `BP_GameModeModularCharacter` -> `BP_MainCharModular_C`: `6` `BP_ActorSpawnerTarget_C` (`BP_TurretMinigunEnemy: 4`, `BP_TurretSmall: 2`), `BP_MountedGunParent_C` (`1`), `BP_DestructibleBox_C` (`2`), `BP_VendingMachine_C` (`1`), `BP_Chest_C` (`1`), `BP_TriggerButton_C` (`1`). |

### 2.2 Remaining `15` `.umap` Levels (`DT_GameLevels` & `Addons`)

| Map | Path | Size (MB) | Objects | Actors | Summary |
|---|---|---:|---:|---:|---|
| `LevelUndergroundBase` | `Content/Voyager/Demo/Levels/` | `2.61` | `2,621` | `252` | `64` spawners (`BP_TrainingSoldier{Small,Medium,Large}`, `BP_Gruntling`), `73` emissive lights (`35G/19B/19R`), `12` double doors, `9` chests, `5` checkpoints, `3` security cameras, `2` vending machines. |
| `LevelDialogueBlockout` | `Content/Voyager/Demo/Levels/` | `2.76` | `1,602` | `106` | `19` `BP_DocumentationActor`, `11` `BP_Blast`, `11` AI/weapons, `8` doors, `5` `BP_MinibotV2`, dialogue branching showcase. |
| `LevelBlockout` | `Content/Voyager/Demo/Levels/` | `2.37` | `1,661` | `128` | `22` `AIComp`/`WeaponComp` (`12` Troopers, `3` HeavyGunners, `3` Snipers, `2` Boomers), `10` chests, `9` explosive barrels, `6` destructible boxes. |
| `LevelGASP` | `Content/Voyager/Addons/GASP/Levels/` | `0.93` | `776` | `22` | `64` Landscape components, `28` `LevelBlock_Traversable_C` vault/mantle/hurdle geometry, `3` `BP_Trooper`, `2` chests, `BP_LootFlameThrower`/`SniperRifle`. |
| `LevelMountedGunWave` | `Content/Voyager/Demo/Levels/` | `0.72` | `578` | `64` | `25` wave spawners (`BP_Gruntling`, `BP_Sniper`, `BP_Spiderling`), `BP_MountedGunParent`, `3` security alarms, `1` vending machine. |
| `LevelTest5` | `Content/Voyager/Demo/Levels/TestLevels/` | `0.63` | `733` | `62` | Ladder (`2x BP_Ladder`, `2x BP_LadderTopInteraction`) + Squeeze (`2x BP_SqueezePath`) + keys (`3x RustyKey`, `2x KeyWithStrap`) + wearable (`BP_DarkVest`). |
| `LevelCover` | `Content/Voyager/Demo/Levels/` | `0.59` | `360` | `26` | Cover test range: `6` turret spawners (`4x BP_TurretMinigunEnemy`, `2x BP_TurretSmall`), `BP_MountedGunParent`, `4` visualizers. |
| `LevelWaveAssault` | `Content/Voyager/Demo/Levels/` | `0.59` | `503` | `55` | `24` wave spawners (`BP_Sniper`, `BP_Spiderling`), `3` security alarms, `BP_VendingMachine`, `BP_Minibot2`. |
| `LevelTest4` | `Content/Voyager/Demo/Levels/TestLevels/` | `0.51` | `519` | `46` | Survival/combat sandbox (`3` event triggers, `3` destructibles, explosive barrel, `BP_KeyWithStrap`, `BP_EQSTestingPawn`). |
| `LevelTest2` | `Content/Voyager/Demo/Levels/TestLevels/` | `0.40` | `467` | `33` | Dialogue + mounted gun + EQS sandbox (`3` AI, `2` mounted guns, `BP_DialogueNPCParent`, `2` vending machines). |
| `LevelSurvival` | `Content/Voyager/Addons/Survival/Levels/` | `0.37` | `524` | `43` | Survival pack showcase (`BP_Merchant`/`AC_TraderActorComp`, `BP_Keypad`, `BP_KeyItemCashBox`, `BP_AluminumCase`, `4x BP_Inspectable*`, `BP_FocusedViewReadable`, `BP_Ladder`, `BP_PhysicDoor`/`DoubleDoor`, `BP_LootGoldBar100K`/`RoyalCrown`/`PocketWatch`). |
| `LevelTest3` | `Content/Voyager/Demo/Levels/TestLevels/` | `0.36` | `382` | `24` | Scan/loot sandbox (`BP_ScanActor`, `BP_LootAssaultRifle`/`Launcher`/`GoldBar`, `2` vending machines). |
| `LevelMainMenu` | `Content/Voyager/Demo/Levels/` | `0.29` | `238` | `8` | Title/level-select backdrop (`DT_GameLevels` entry point -> `LevelScifiHallway`). |
| `LevelTest` | `Content/Voyager/Demo/Levels/TestLevels/` | `0.28` | `319` | `26` | Basic test (`BP_EnforcerTrousers`, `2` mounted guns, `BP_EQSTestingPawn`, `BP_LootAssaultRifle`/`ElectricGun`). |
| `LevelElevator` | `Content/Voyager/Demo/Levels/` | `0.24` | `254` | `23` | Elevator/platform trigger test (`3` spawners, `3` trigger buttons, `BP_Scaffold`, explosive barrel). |

> **`DT_GameLevels` (`10` sequential campaign entries):** `LevelMainMenu` -> `LevelScifiHallway` -> `LevelCity` -> `LevelUndergroundBase` -> `LevelMountedGunWave` -> `LevelBlockout` -> `LevelWaveAssault` -> `LevelAdvancedAI` -> `LevelTest5` -> `LevelWeapons`. (`DT_LevelSelection` lists `16` playable entries in the UI.)

---

## 3. Firearms, Melee Weapons, Mounted Guns & Projectiles (Exact UE Numbers)

### 3.1 `BP_WeaponParent` & `WeaponComp` Defaults
- **`BP_WeaponParent` CDO (`Content/Voyager/Blueprints/Weapons/BP_WeaponParent.uasset`):**
  - `MagazineSize = 30`, `FireRate = 10.0` (shots/s = `600` RPM), `AimRecoilPerShot = 0.4`, `AimRecoilLimit = 2.0`, `RecoilMultiplierWhenAiming = 0.5`.
  - `FirearmHoldingType = FirearmIdleType::NewEnumerator4` (`Shotgun` default enum slot; subclasses override to `Pistol=0`, `Other=2`, `None=3`, `Rifle=5`), `ProjectileSpawnType = Default`.
  - `bShellEjectEnabled = true` (`SM_RifleShell` + `NiagaraComponent` `ShellEjectNiagara`), `EnableLeftHandIK = true`, `FiringLightDuration = 0.07` s (`AttenuationRadius=10000.0`, `Intensity=3.0 cd`, color `[0, 124, 255, 255]`).
  - `MaxCrosshairMovingPartsValue = 70.0`, `CrosshairWB = WB_CrosshairCross_C`, `ScopeWbClass = WB_WeaponScope2_C`, `BackHolsterScaleMultiplier = 1.0`, `TuneUpDataAsset = DA_TuneUpGeneric`.
- **`WeaponComp` CDO (`Content/Voyager/Blueprints/Components/WeaponComp.uasset`):**
  - `WeaponSocketNameRightHand = "hand_rSocket"`, `WeaponDissolveStartDelay = 7.0` s, `FiringZActivated = true`, `AddedAimRecoilValue = 1.0`, `ElbowFlareDirection = [-0.7, -0.7, 0.0]`, `ElbowFlareStrength = 0.6`.
  - Uses `AimRecoilEnum` (`AddMouseUpInputForMakingAimRecoil`, `ReturnToInitialAimPitch`) and `WeaponSlotEnum` (`Primary`, `Secondary`, `Melee`, `Third Slot`, `Fourth Slot`, `No Slot`).

### 3.2 Complete Firearm & Mounted Gun Table (`11` Firearms + `2` Mounted BPs)

Unlisted fields inherit `BP_WeaponParent` (`Mag=30`, `FireRate=10.0`, `AimRecoilPerShot=0.4`, `AimRecoilLimit=2.0`, `RecoilMultAiming=0.5`, `ShellEject=true`, `Crosshair=Cross`, `MaxCrosshairMove=70.0`). Projectile speed converted using `100 cm = 1 m`.

| Blueprint | Holding (`FirearmIdleType`) | Mag | FireRate (Hz / RPM) | DeflectionRate | AimRecoil / Limit | Aiming Mult | Spawn Type (`ProjectileSpawnType`) | Optic / Crosshair | Projectile Class & Speed / Damage |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| `BP_AssaultRifle` | `Rifle` (`5`) | `30` | `8.0` / `480` | `0.5` | `0.7` / `5.0` | `0.5` | `Default` (`0`) | `HasHoloSight=true`, `Cross` | `BP_AssaultRifleBullet`: `120 m/s`, dmg `10` |
| `BP_BlastPistol` | `Pistol` (`0`) | `12` | `2.0` / `120` | `0.5` | `2.0` / `10.0` | `0.5` | `Default` (`0`) | `Circle`, `SM_pistolshell` | `BP_BlastPistolBullet`: `190 m/s`, dmg `50` |
| `BP_ElectricGun` | `Shotgun` (`4`*) | `100` | `15.0` / `900` | `0.0`* | `0.8` / `10.0` | `0.5` | `ProjectileVolumeElectirical` (`2`) | `Cross`, shell `false`, `BP_ElectricBeamVolume` (`BaseDamage=40`) | `BP_ElectricGunShard`: `40 m/s`, dmg `50`, crit `0.7`, `Electrical` |
| `BP_FlameThrower` | `Other` (`2`) | `70` | `10.0` / `600`* | `0.0`* | `0.4` / `10.0` | `0.5` | `Flamethrower` (`3`) | `HasHoloSight=true`, shell `false`, `BP_FlameThrowerEffects` | `BP_FlameThrowerProjectile`: `23 m/s`, `grav=-0.04`, life `0.5s`, dmg `30`, crit `0.7`, radius `15cm`, `Flame` |
| `BP_HeavyMachineGun` | `Rifle` (`5`) | `50` | `7.0` / `420` | `0.6` | `1.0` / `3.0` | `0.5` | `Default` (`0`) | `HasHoloSight=true`, `FiringLightDur=0.01s` | `BP_HeavyMachineGunProjectile`: `100 m/s`, dmg `30`, `VulnMult=20.0`, `NS_MachinegunTrail` |
| `BP_HeavyMachineGunForUE5M` | `Rifle` (`5`) | `50` | `10.0` / `600`* | `0.3` | `0.4` / `2.0`* | `0.5` | `Default` (`0`) | Variant for UE5 skeleton | `BP_HeavyMachineGunProjectile`: `100 m/s`, dmg `30` |
| `BP_Launcher` | `Shotgun` (`4`*) | `5` | `1.0` / `60` | `0.0`* | `10.0` / `20.0` | `0.5` | `Default` (`0`) | `HasHoloSight=true`, `SquareCross`, shell `false` | `BP_LauncherProjectile`: `30 m/s`, dmg `333`, crit `1.0`, `EffectRadius=500cm` (`5m`), `RadialForce R=700cm, Imp=70000` |
| `BP_MurdockShotgun` | `Shotgun` (`4`*) | `8` | `1.0` / `60` | `0.7` | `7.0` / `30.0` | `0.3` | `Spread` (`1`) | `HasHoloSight=true`, `Shotgun` (`MaxMove=50`) | `BP_ShotgunProjectile`: `120 m/s`, dmg `50`, `VulnMult=7.0`, crit `0.7` |
| `BP_PlasmaRifle` | `Shotgun` (`4`*) | `15` | `3.0` / `180` | `0.1` | `0.5` / `5.0` | `2.0` | `Default` (`0`) | `HasScope=true`, `WB_WeaponScope3`, `SM_PlasmaShell` | `BP_PlasmaRifleProjectile`: `300 m/s`, dmg `50`, `VulnMult=3.0`, crit `0.7`, `Plasma`, `NS_PlasmaTrail` |
| `BP_PlasmaVehicleWeapon` | `None` (`3`) | `15` | `3.0` / `180` | `0.1` | `0.4` / `2.0`* | `0.5` | `Default` (`0`) | Vehicle child actor (`0.25x`), shell `false` | `BP_PlasmaVehicleProjectile`: `70 m/s`, dmg `150`, `VulnMult=3.0`, crit `0.7`, `SphereR=19.8cm` |
| `BP_SniperRifle` | `Other` (`2`) | `5` | `1.0` / `60` | `0.3` | `2.0` / `7.0` | `1.0` | `Default` (`0`) | `HasScope=true`, `WB_WeaponScope2` (inherited), `HolsterScale=0.9` | `BP_SniperRifleBullet`: `300 m/s`, dmg `233`, `VulnMult=3.0`, `NS_SniperTrail` |
| `BP_MountedGunParent` / `BP_MountedGun` | Mounted | N/A (`Heat`) | Tick/Timer | `0.5` / `0.3` | Heat-driven (`HeatStatusEnum`: `Normal`, `StartToHeat`, `HeatOverflow`) | N/A | Turret projectile | `MinRotationYaw=-80°`, `MaxRotationYaw=+80°`, `Capsule R=51.4 H=69.4` | `BP_MountedGunProjectile`: `200 m/s`, dmg `15`, crit `0.7133`, `NS_MachinegunTrail` |

*(Additional enemy projectiles: `BP_TurretBossProjectile` `50 m/s` parent / dmg `100`, `VulnMult=3.0`, crit `0.2`; `BP_TurretSmallProjectile` `50 m/s` / dmg `30`, crit `0.1`. `BP_ProjectileParent` defaults: `InitialSpeed=5000 cm/s` (`50 m/s`), `ProjectileGravityScale=0.0`, `Damage=10.0`, `Vulnarable Damage Multiplier=10.0`, `CriticalHitRate=0.5`, `SphereRadius=7.0 cm`, `RadialForce Radius=6.08 cm, ForceStrength=1000.0, DestructibleDamage=10.0`, `InitialLifeSpan=4.0 s`.)*

### 3.3 `PhysicMats/` Surface Response Table (`6` Assets)
- `PM_Flesh` -> `SurfaceType1` (`"Flesh"`)
- `PM_FleshVulnarable` -> `SurfaceType2` (`"FleshVulnarable"`, head/crit weakpoint multiplier)
- `PM_Grass` -> `SurfaceType3`
- `PM_Metal` -> `SurfaceType3` (`"Metal"`)
- `PM_MetalVulnarable` -> `SurfaceType4` (`"MetalVulnarable"`, mechanical weakpoint)
- `PM_GrenadePhysicsMat` -> `Friction=100.0`, `StaticFriction=100.0`, `FrictionCombineMode=Max`, `Restitution=0.0`, `RestitutionCombineMode=Max` (dead-stop sticky floor placement; zero bounce!).

### 3.4 Melee Weapons (`7` BPs + `4` Combo DataTables)
- **`BP_MeleeWeaponParent`:** `MeleeDamageMin=50.0`, `MeleeDamageMax=100.0`, `ImpulseMultiplier=1.0`, `ComboDatatable=DT_ComboSword`.
- **Concrete Melee Weapons:**
  - `BP_CyberBladeGreen`: `70–80` dmg, `Impulse=2.2`, price `3,500`
  - `BP_CyberBladeRed`: `80–100*` dmg, `Impulse=2.4`, price `5,000`
  - `BP_Glimmer`: `60–70` dmg, `Impulse=1.7`, price `1,500`
  - `BP_GruntlingWeapon`: `100–150` dmg, `Impulse=1.0*`
  - `BP_HeroSword`: `100–130` dmg, `Impulse=2.0`, price `2,500`
  - `BP_IceAxe`: `90–110` dmg, `Impulse=2.7`, price `6,000`
  - `BP_Machette`: `65–75` dmg, `Impulse=2.0`, price `2,500`
- **Combo DataTables (`ComboSectionStruct`):**
  - `DT_ComboSword`: `Attack1` (`cooldown=0.25s`, alt prob `0.2`), `Attack2` (`0.25s`), `Whirlwind` (`1.3s`)
  - `DT_ComboAxe`: `Attack1`/`Attack2`/`Attack3` (`1.0s` cooldown each, `0.2` alt prob)
  - `DT_ComboSoldierMelee`: `Attack1` (`1.0s`, alt `SpecialAttack1` at `0.2`), `Attack2` (`0.25s`, alt `SpecialAttack1` at `0.2`), `Whirlwind` (`1.0s`)
  - `DT_ComboZombie`: `Scratch` (`0.25s`, alt prob `0.2`)

### 3.5 Survival Addon Weapon Tune-Up (`AC_WeaponTuneUpComp` + `10` `DA_TuneUp*`)
- `4` upgrade stats (`E_WeaponTuneUpType`: `Power`, `AmmoCapacity`, `RateOfFire`, `Precision`), `4` upgrade tiers (`5` for `DA_TuneUpGeneric`), e.g.:
  - `DA_TuneUpAssaultRifle` / `HeavyMachineGun`: Power `+0.3/+0.6/+1.0/+1.4` (`22k/36k/50k/64k`), Ammo `+5/+10/+15/+20` (`8k/14k/20k/26k`), RoF `+0.15/+0.30/+0.50/+0.75` (`10k/16k/24k/32k`), Precision `+0.15/+0.30/+0.45/+0.60` (`6k/10k/16k/24k`).
  - `DA_TuneUpSniperRifle`: Firepower `+0.7..+2.8` (`10k..50k`), Magazine `+2..+8` (`6k..12k`), Fire Rate `+0.03..+0.11` (`10k..16k`), Aim Precision `+0.1..+0.3` (`8k..18k`, 3 levels).
  - `DA_TuneUpPlasmaRifle`: Plasma Power `+0.8/+1.6/+2.5/+3.5` (`28k..90k`), Capacity `+3/+6/+10/+15`, Pulse Rate `+0.12..+0.70`, Focus `+0.3..+1.2`.
  - `DA_TuneUpShotgun`: Shot Power `+1.6/+3.2/+4.8/+6.4` (`20k..65k`), Shell Capacity `+2..+8`, Fire Rate `+0.15..+0.90`, Shot Focus `+0.2..+0.8`.

---

## 4. Optics, Scopes, Crosshairs & Perspective System

- **Camera Architecture on `BP_MainCharParent`:**
  - **TPP Follow Camera (`CineCamera`):** `CurrentFocalLength=12.0`, `CurrentAperture=5.4`, `CustomNearClippingPlane=1.0`, `FieldOfView=89.42416°`, attached to `SpringArmDefault` (`TargetArmLength=200.0`, `SocketOffset=[0, 68.65, 0]`, `CameraLagSpeed=20.0`, `Loc=[0, -14.25, 152.9]`) and `SpringArmAim` (`TargetArmLength=133.0`, `SocketOffset=[0, 77.0, 27.0]`, `CameraLagSpeed=30.0`, `Loc=[19.05, -2.13, 104.31]`, `Rot=[0, -10°, 0]`).
  - **1P Camera (`FirstPersonCameraComp`):** `FieldOfView=89.42416°`, `CurrentFocalLength=12.0`, `CurrentAperture=6.6`, `CustomNearClippingPlane=1.0`, `FocusMethod=Disable`, parented under `FirstPersonPerspectiveScene` (`RelativeLocation=[-7.82, 35.73, 175.41]`).
  - **`BP_ActionFirstPersonPerspective`:** Hides `"head"` bone (`HidingBoneNames=["head"]`), clamps pitch `[-70.0°, +65.0°]` (`K2Node_CallFunction_35`), scope offset/movement clamped `[-50.0, +50.0]` (`K2Node_CallFunction_41`), exposes `GetScopeMouseMovementMultiplier` + `CalculateScopeMovement`, activates/deactivates active weapon's scope (`IMC_Scope`, 1 mapping).
- **Optics & Scope Widgets in Voyager UE:**
  - `BP_WeaponParent` supports **HoloSight** (`HasHoloSight: bool`, `HoloSight` `StaticMeshComponent` using `M_CrosshairHoloSight` / `M_RedDotHoloSight` / `M_Carr_HoloScope`, enabled on `BP_AssaultRifle`, `BP_FlameThrower`, `BP_HeavyMachineGun`, `BP_Launcher`, `BP_MurdockShotgun`) and **Overlay Scope** (`HasScope: bool`, `WeaponScopeCameraComp` inheriting `CineCameraComponent`, enabled on `BP_SniperRifle` and `BP_PlasmaRifle`).
  - `BP_WeaponParent::ActivateScope` graph calls `SetFieldOfView(20.0)` (base zoomed FOV `20°`!), clamps zoom scalar `1.0..20.0` (`Min=1.0, Max=20.0`), mouse sensitivity scale clamped `0.01..3.0` (`Min=0.01, Max=3.0`), mapped via `MapRangeClamped(0..1 -> 0..5.0)`.
  - **`3` Scope Overlays (`8000×4500` UI Image Brush):** `WB_WeaponScope1` (`T_SniperScope`), `WB_WeaponScope2` (`T_SniperScope2`, default on `BP_WeaponParent` / `BP_SniperRifle`), `WB_WeaponScope3` (`T_SniperScope3`, used by `BP_PlasmaRifle`).
  - **`6` Crosshair Widgets:** `WB_CrosshairCross` (default), `WB_CrosshairCircle` (`BlastPistol`), `WB_CrosshairSquareCross` (`Launcher`), `WB_CrosshairShotgun` (`MurdockShotgun`, `MaxMove=50`), `WB_CrosshairAngular`, `WB_CrosshairMountedGun`.

---

## 5. Gadgets, Abilities, Vitals & Explosives

- **Grenades (`BP_Grenade`, `BP_GrenadeAttached`, `ThrowComp`):**
  - `ExplodeDelay = 3.0` s, `GrenadeRadius = 500.0` cm (`5.0 m`), `BaseDamage = 700.0`, `RadialForce` (`Radius=500.0 cm`, `ImpulseStrength=70000.0`, `ForceStrength=5000.0`, `DestructibleDamage=100.0`), `PointLight` (`Intensity=133.0`, `AttenuationRadius=100.0`).
  - Uses `PM_GrenadePhysicsMat` (`Friction=100.0`, `Restitution=0.0`) so thrown grenades halt on contact instead of bouncing across floors; `ThrowComp` computes parabolic arc preview (`PredictNiagara` + `PredictDecalComp`).
- **Medkit & Vitals (`HealthComp` & `BP_LootMedkit`):**
  - `BP_MainCharParent`: `Health = 700.0 / 700.0` (`BP_MainCharNovaborn = 1000.0`, `BP_MainCharUefn = 2000.0`). `HealthComp` CDO default: `Health = 500.0`, `MedkitHealthBenefit = 1000.0`, with `MedkitParticle` (`P_UseMedkit`) and `IsInUsingMedkitCooldown`.
  - `EnergyComp`: `EnergyValue = 100.0 / 100.0`, `FillingSpeed = 10.0 /s`, `RefillStartDelay = 3.0 s`.
- **`5` Player Abilities (`BP_AbilityParent`: default `CD=3.0s, Energy=20.0`):**
  1. `BP_AbilityDash`: `Cooldown=0.0s`, `Energy=5.0`
  2. `BP_AbilityEnergyBarrier`: `Duration=30.0s`, `Cooldown=60.0s`, `Energy=30.0`
  3. `BP_AbilityHealingProbe`: `SelfDestructTime=15.0s`, `Cooldown=30.0s`, `Energy=70.0`
  4. `BP_AbilitySlam`: `Cooldown=5.0s`, `Energy=30.0`, unlock cost `13,000`
  5. `BP_AbilityTurretCompanion`: `SelfDestructTime=15.0s`, `Cooldown=5.0s`, `Energy=30.0`
- **Explosive World Props:** `BP_BarrelExplosive` and `BP_BarrelPlasma` (`Health=30.0`, `ExplodeDamage=333.0`).

---

## 6. Modular Character, RPG Stats, Vehicle, Destructibles, Cover, AI & Animation

### 6.1 Modular Character & Wearables (`LevelModularCharacter`)
- **`BP_MainCharModular` + `ModularCharacterComp`:**
  - Uses `ModularMeshLogicType = ModularCharacterComp For MainChar`, swapping `3` modular skeletal mesh slots onto `SK_HeadBase` / `SK_TorsoBase` / `SK_LegsBase` (`ArmorHeadSKTag="ArmorHeadSK"`, `ArmorLegsSKTag="ArmorLegsSK"`, `RealMesh` for torso; `CrouchedHalfHeight=40.0`).
  - **`29` Wearable Loot BPs:** `13` Head helmets (`BP_Head1..5` modular SK + `BP_DefenderHelmet`, `HammerHeadHelmet`, `HeavyRigHelmet`, `MechrhinoHelmet`, `SensorHelmet`, `TrooperHelmet`, `VelocityHelmet`, plus parent), `11` Torso vests (`BP_Torso1..5` + `DarkVest`, `DefenderVest`, `FlatlinerRig`, `OperatorArmor`, `PowerArmor`, `PowerArmorMk2`, `RunnerCoat`), `12` Legs (`BP_Legs1..5` + `DefenderLegs`, `EnforcerTrousers`, `FreeflowPants`, `MechWarriorLegs`, `PulsionLegs`, `RunnerTrousers`, `SmugglerPants`).
  - **RPG `StatTypeEnum` & `DT_XPLevels`:** `MaxHealth`, `Armor`, `XPMultiplier`, `CriticalRate`, `Reasoning`, `Manipulation`, `Intimidation`; `127` XP levels (`Level1 -> 1000 XP`, `Level2 -> 2000 XP`, `Level3 -> 3000 XP`, `Level4 -> 4000 XP`...).

### 6.2 Hover Vehicle (`BP_VehiclePawn` in `LevelVehiclePossession`)
- Parent `Pawn` (`bUseControllerRotationYaw=true`), `HealthComp = 1500.0 / 1500.0`, `HpWidgetComp` (`"UFO"`).
- `Box` collider `BoxExtent = [200.10, 177.40, 33.66]` cm (`~4.0m × 3.55m × 0.67m`, `ECC_Vehicle`), `InteractionCollision SphereRadius=350 cm`, `InteractionDistance=400 cm`.
- `FloatingPawnMovement` (`Acceleration = 7000.0` cm/s² = `70 m/s²`), `SpringArm` (`TargetArmLength=600.0 cm`, `bEnableCameraRotationLag=true`, `CameraRotationLagSpeed=7.0`, `RelRot Pitch=-17.58°`).
- **Dual Wing Weapons:** `PlasmaChildActorLeft` (`RelLoc=[34.75, -12.50, -6.15]`, scale `0.25`) & `PlasmaChildActorRight` (`RelLoc=[35.19, +12.50, -6.15]`, scale `0.25`) spawning `BP_PlasmaVehicleWeapon` (`150` dmg, `70 m/s`). **Note:** Voyager UE has **only this single UFO hover pawn** (`0` wheeled cars or motorcycles!).

### 6.3 Chaos Destructibles (`Addons/Destructibles` in `LevelDestructibles`)
- **`BP_DestructibleParent` + `5` child BPs:** `BP_DestructibleBox`, `BP_DestructibleSmallBox`, `BP_DestructibleWideBox` (`ProjectileDamageThreshold = 50.0`), `BP_DestructibleVase1`, `BP_DestructibleVase2` (`ProjectileDamageThreshold = 10.0`).
- Uses UE Chaos `GeometryCollectionComponent` (`ObjectState=Sleeping` until damaged by projectile/radial blast OR player melee kick via `BP_ActionBreakDestructible` / `EQS_DestructibleBreak`), triggers `NS_DestructibleSmoke` + `SCue_CrateSmash`/`VaseBreak`, and spawns drops via `LootComp_C` (`80%` drop chance in demo setups).

### 6.4 Cover, Traversal & GASP Motion Matching (`Addons/GASP`, `Ladder`, `Squeeze`)
- **Character Speeds (`BP_MainCharParent`):** `RunSpeeds = [400.0, 350.0, 300.0]` cm/s (`4.0 / 3.5 / 3.0 m/s`), `SprintSpeeds = [600.0, 700.0, 700.0]` cm/s (`6.0–7.0 m/s`), `WeaponRange = 10000.0` cm (`100 m`), `SqueezeMaxWristBend = 180.0°`.
- **GASP Traversal (`AC_TraceTraversal_Calculations`):** `Min Ledge Width = 30.0 cm`, `Max Ledge Sideways Depth = 70.0 cm`, `Min Front Ledge Depth = 37.5226 cm`, `Trace Complex = true`; `Banned Tags = [Banned, Vault, Mantle, Hurdle]`; `5` `ChooserTable`s + `55` `PoseSearchDatabase`s + `8` `PoseSearchSchema`s (`PSS_Default`, `Idle`, `Jump`, `Stop`, `Traversal`, etc.) + `DT_MontageDetermination` (`16` rows).
- **Cover (`BP_ActionCover` + `AnimBP_Cover_Uefn` / `AnimBP_Cover_UE5M`):** `CoverSearchDistance = 333.0 cm` (`3.33 m`), `InitialFieldOfView = 127.27°` (baseline variable), arrow probes (`CoverTraceArrowLeft/Right` at `y=±30 cm`, `UpCoverTraceArrow` at `z=50 cm`), `CoverRepositioningTypeEnum` (`NoRepositioning`, `LeftLean`, `RightLean`, `CrouchToStanding`).
- **Ladder & Squeeze Addons:** `BP_ActionLadderClimb` (`ClimbStepHeight=74.3 cm`, `ExitTopRise=108.0 cm`, `EnterTopForwardOffset=97.3 cm`, `AlignSpeed=250.0`), `BP_ActionSqueeze` (`HandWallOffset=6.0`, `HandReach=60.0`, `SqueezeArmLength=120.0`, `StartArmLength=300.0`, `CameraEntryPitch=-12.0`).
- **Enhanced Input (`15` `IMC_*`, `114` `IA_*`):** `IMC_Default` (`49`), `IMC_Cover` (`46`), `IMC_HolsterWeapon` (`41`), `IMC_UmgInputs` (`40`), `IMC_Sandbox` (`25`), `IMC_Vehicle` (`19`), `IMC_FirstPersonPerspective` (`15`), `IMC_MountedGun` (`14`), `IMC_Persistent` (`14`), `IMC_Examination` (`14`), `IMC_Keypad` (`13`), `IMC_Inspection` (`9`), `IMC_FocusedViewReadables` (`6`), `IMC_FocusedView` (`4`), `IMC_Scope` (`1`).

### 6.5 AdvancedAI (`Addons/AdvancedAI` & `Blueprints/AI`)
- **`11` BehaviorTrees:** `BT_AdvancedAI`, `BT_Soldier`, `BT_MeleeSoldier`, `BT_FlameGunner`, `BT_ElectricGunner`, `BT_Gruntling`, `BT_GruntlingBomber`, `BT_Spider`, `BT_Spiderling`, `BT_Zombie`, `BT_DialogueNPC`.
- **`3` Blackboards:** `BB_AdvancedAI` (`17` keys: `TargetActor`, `bCanSeeTarget`, `PatrolPoint`, `bIsTargetInAttackRange`, `LastSeenLocation`, `InvestigateLocation`, `bUsePatrolPath`, `AttackPath`, `bShouldRoll`, `MinDistanceToTarget`, etc.), `BB_Soldier` (`12` keys), `BB_Minibot` (`2` keys).
- **`8` EQS Queries:** `EQS_RollLocation`, `EQS_RunFromGrenade`, `EQS_DestructibleBreak`, `EQS_BehindQuerier`, `EQS_CompanionFindLocationBehindPlayer`, `EQS_FindEmptySpot`, `EQS_FindShootingSpot`, `EQS_HidingSpot`.
- **`AdvancedAIStateEnum` (`7` states):** `Idle`, `Patrol`, `Attack`, `Investigation`, `InvestigateDeadBody`, `InvestigateAfterSeeingTarget`, `InvestigateDeadTarget`.
- **`AIComp` / `BP_AdvancedAI_Controller` Defaults:** `MinDistanceToTarget = 1500.0 cm` (`15 m`), `BTT_SetMovingSpeed WalkSpeed=400.0`, `BTT_FindRandomPatrol Speed=125.0 Radius=200.0`, `BTT_Strafe Distance=200.0`, `BTT_CrouchSwitch`/`UnCrouch Prob=0.2`, `BTT_StartAttack AimPitchZCorrection=50.0`, `BTService_TurnToTarget TurnSpeed=15.0`, `BP_TurretParent SightRadius=2000.0, LoseSightRadius=2300.0`.
- **Enemy Health / Speed / XP Benchmarks:** `BP_Minibot` (`30 HP`, `100 cm/s`, `10 XP`), `BP_Gruntling` (`70 HP`, `650 cm/s`), `BP_Trooper` (`150 HP`, `400 cm/s`, `200 XP`), `BP_Warrior` (`200–500 HP`, `450 cm/s`, `300 XP` Wraith), `BP_Sniper` (`300 HP`), `BP_Boomer` (`300 HP`, `300 cm/s`, Launcher), `BP_GruntlingBomber` (`300 HP`, melee `400–500`), `BP_HeavyGunner` (`700 HP`, `350 cm/s`, `300 XP`), `BP_Zombie` (`1300 HP`, `150 cm/s`), `BP_HeavyGunnerBoss` (`2000 HP`), `BP_TurretBoss` (`3000 HP`), `BP_SpiderParent` (`7000 HP`, `3000 XP`), `BP_SpiderBoss` (`13000 HP`), `BP_SpiderBossScifiHallway` (`23000 HP`, melee `2500–3500`).

---

## 7. Gap Checklist: Voyager UE 3.4.2 vs Foreplay Rust Crates

Evidence checked directly across `crates/foreplay-fps/src/{voyager_port.rs, weapon.rs, ballistics.rs, locomotion.rs, first_person_scene.rs, hyper_fps_rig.rs, attachments.rs, heroic_combat.rs, unified_controller.rs, unified_sandbox.rs}`, `crates/foreplay-physics/src/{chaos_fracture.rs, vehicle.rs}`, `crates/foreplay-render/src/destructible_meshlet.rs`, `crates/foreplay-assets/src/mannequins.rs`, `crates/foreplay-ai/src/{athena_ecs.rs, companion.rs, tactics.rs}`, and `crates/foreplay-player/src/{hyper_view.rs, fernbank_zones.rs}`.

### 7.1 What Foreplay Already Has Stronger / Clean-Room Complete
- **Ballistics & Lag Compensation (`voyager_port.rs` + `ballistics.rs`):** Quadratic aerodynamic drag `drag_k`, material penetration & oblique ricochet (`SurfaceMaterial`), `HitboxHistoryRing` rewind raycasts (`confirm_hit_rewound`), deterministic golden-angle shotgun pellet fan (`GOLDEN_ANGLE_RAD`) — **beats UE's `ProjectileMovementComponent`** (`ProjectileGravityScale=0.0` straight-line actors).
- **120 Hz Tactical Weapon & Stance Rig (`voyager_port.rs` + `hyper_fps_rig.rs` + `first_person_scene.rs`):** Closed-bolt `+1` chamber reload vs empty reload, fire selector (`Safe/Semi/Burst3/Auto`), spring-damper recoil recovery, continuous lean `[-1, 1]` with wall clearance, crouch/slide eye-height interpolation, 1P anti-clipping near-plane transform — **more responsive than UE's `AimRecoilEnum` pitch timer**.
- **Continuous Beam & Attachments (`heroic_combat.rs` + `attachments.rs`):** `ContinuousBeamWeapon` and picatinny `WeaponBuild` attachment graph ready for reuse.

### 7.2 Minute Gaps & Divergences to Close

| # | Area | Voyager UE Reality | Current Foreplay State & Gap | Target Crate / Owner |
|---|---|---|---|---|
| **G1** | **Weapon Arsenal Parity (`5` vs `10`+`7` Melee)** | `10` distinct firearms (`AssaultRifle`, `BlastPistol`, `ElectricGun`, `FlameThrower`, `HeavyMachineGun`, `Launcher`, `MurdockShotgun`, `PlasmaRifle`, `PlasmaVehicleWeapon`, `SniperRifle`) + `BP_MountedGun` + `7` melee weapons + `4` `DT_Combo*` tables (`Attack1/2/3/Whirlwind`). | `VoyagerWeaponArchetype` (`voyager_port.rs:43-50`) only models **`5` classic archetypes** (`Carbine`, `Sidearm`, `MarksmanRifle`, `Shotgun`, `Smg`). Missing **`FlameThrower`** (`ProjectileGravityScale=-0.04` rising gas, `0.5s` life, `Flame` DoT), **`ElectricGun`** (100-cap continuous `BP_ElectricBeamVolume` / `40` dps arc), **`Launcher`** (`30 m/s` rocket, `5m` blast radius, `333` dmg), **`HeavyMachineGun`** (`50`-rd `420` RPM, `20x` weakpoint mult), **`PlasmaRifle`**, **`BP_MountedGun`** (`±80°` yaw clamp + `HeatStatus`), and **all `7` melee combo weapons**. | `foreplay-fps/src/voyager_port.rs` (+ `heroic_combat.rs` for beam/flame) |
| **G2** | **Projectile Speed, Frag Damage & Sticky Grenade Physics** | UE `DefaultGravityZ = -1800 cm/s²` (`-18 m/s²`), `BP_Grenade`: `BaseDamage=700.0`, `ExplodeDelay=3.0s`, `Radius=5.0m`, `PM_GrenadePhysicsMat` (`Friction=100.0, Restitution=0.0` sticky stop!) + throw arc preview (`ThrowComp`). Also projectile speeds `23–300 m/s` + `Vulnarable` multipliers (`3x`–`20x`). | `VoyagerGadgetKind::FragGrenade` (`voyager_port.rs:1425`) hardcodes `fuse_s=3.5`, `radius_m=8.0`, `max_damage=135.0`, and `voyager_port.rs:1737` bounces with **`0.42` restitution / `0.78` lateral damping** instead of configurable zero-bounce sticky friction (`PM_GrenadePhysicsMat`) or sticky attach (`BP_GrenadeAttached`). Note `voyager_port.rs` adds `Flashbang` & `SmokeCanister` (Foreplay extras) while missing **throwing arc preview**, **sticky attach**, **`MedkitHealthBenefit` / healing probe**, and **wire-to-render VFX** for `BP_BarrelExplosive`/`Plasma` (`333` blast dmg). | `foreplay-fps/src/voyager_port.rs` |
| **G3** | **Scope / Optic FOV & Holographic Sight Fidelity** | UE `WeaponScopeCameraComp` + `BP_WeaponParent::ActivateScope` sets `FOV = 20.0°` (`Clamp 1..20°` zoom), `Sensitivity Clamp(0.01..3.0)`, **`3` overlay reticles (`WB_WeaponScope1..3`)**, and world-mesh **`HasHoloSight` reticle shader (`M_CrosshairHoloSight`)**; `BP_MainCharParent` hip FOV `89.42°`. Note `fernbank_zones.rs:1002-1060` defines a *duplicate* `VoyagerOpticSpec` (`ads_fov_deg=28/14`) separate from `voyager_port.rs:75-170` (`base_ads_fov_deg=76/74/72`!). | **Two divergent optic tables** exist (`voyager_port.rs` vs `fernbank_zones.rs`), and in `hyper_view.rs` neither scope magnification (`20°` / dual-render PiP pass) nor `HoloSight` holographic parallax reticle shader is rendered in the active viewport — `hyper_view.rs:715` only spawns a bare `VoyagerWeaponController::new(Carbine, ...)` without weapon-switching, optics cycling, or scope overlay pass! | `foreplay-fps`, `foreplay-player/src/hyper_view.rs`, `fernbank_zones.rs` |
| **G4** | **5 Player Energy Abilities + `EnergyComp` Loop** | `EnergyComp` (`Max=100, Refill=10/s, Delay=3s`) powers `5` active abilities: `Dash` (`5 E, 0s CD`), `EnergyBarrier` (`30 E, 30s dur, 60s CD` projectile-blocking shield mesh `SM_EnergyBarrier`), `HealingProbe` (`70 E, 15s dur, 30s CD` AoE heal deployable), `Slam` (`30 E, 5s CD` AoE slam), and `TurretCompanion` (`30 E, 15s dur, 5s CD` autonomous deployable turret). | `TacticalLocomotion` (`locomotion.rs`) only has a basic dodge dash; Foreplay has **no `EnergyComp` stamina/energy pool** driving `EnergyBarrier` deployable wall collision, `HealingProbe`, ground `Slam`, or deployable `TurretCompanion`! | `foreplay-fps` + `foreplay-player` |
| **G5** | **Weapon Tune-Up Upgrades & RPG Stat Benefits** | `AC_WeaponTuneUpComp` + `10` `DA_TuneUp*` assets apply 4-tier multipliers to `Power`, `AmmoCapacity`, `RateOfFire`, `Precision`; `BP_LootWearableParent` + `DT_XPLevels` (`127` levels) grant `StatTypeEnum` (`MaxHealth`, `Armor`, `XPMultiplier`, `CriticalRate`, `Reasoning`, `Manipulation`, `Intimidation`). | `attachments.rs` handles modular rail parts (`AttachmentStatModifiers`), **not** persistent credit-purchased `WeaponTuneUpLevels` or wearable RPG stats (`Armor`, `CriticalRate`, `MaxHealth` additive/percent `StatDeterminationTypeEnum`). | `foreplay-fps/src/attachments.rs` + `foreplay-rpg` |
| **G6** | **Hover Vehicle (`BP_VehiclePawn`) vs Wheeled Cars** | Voyager UE `LevelVehiclePossession` centers on an agile **`FloatingPawnMovement` Hover UFO (`BP_VehiclePawn`: `Accel=7000`, `1500 HP`, `SpringArm=600, Lag=7.0`, dual `BP_PlasmaVehicleWeapon` `150` dmg, instant mount/dismount via `ExitCarScene`)**. | `foreplay-physics/src/vehicle.rs` implements deep `RaycastVehicle` + `TwoWheelDirtbikeRig` (Ackermann/Pacejka/gearbox/Burnout, wired to `fernbank_vehicles.rs`), **not** a 6-DoF hover-thrust UFO pawn with wing-mounted `PlasmaVehicleWeapon` twin cannons and `BP_SpiderBoss` wave encounters! | `foreplay-physics/src/vehicle.rs` + `foreplay-player` |
| **G7** | **Chaos `GeometryCollection` Destructibles & Break Action** | `BP_DestructibleParent` (`5` prop classes: `Box/SmallBox/WideBox` `50` dmg threshold, `Vase1/2` `10` threshold) fractures via UE Chaos `GeometryCollection` + `RadialForce` (`Grenade`/`Launcher`) + `BP_ActionBreakDestructible` kick + `LootComp` drops. | `foreplay-physics/src/chaos_fracture.rs` (`StructuralStressGraph`) + `foreplay-render/src/destructible_meshlet.rs` (`DestructibleWorldMutator` voxel/meshlet carving) exist as unit-tested primitives, **not wired** into `hyper_view.rs` / Voyager runtime props with threshold-triggered loot drops or `EQS_DestructibleBreak`! | `foreplay-physics`, `foreplay-render`, `foreplay-player` |
| **G8** | **Modular 3-Slot Skeletal Armor (`BP_MainCharModular`)** | `ModularCharacterComp` hot-swaps `ArmorHeadSK`, `RealMesh` (Torso), and `ArmorLegsSK` (`SK_Head1..5`, `SK_Torso1..5`, `SK_Legs1..5`) dynamically and updates stats/price. | `foreplay-assets/src/mannequins.rs` has `CustomizableCharacterBuilder` + `MutableMeshPart` + cull tags (`JACKET_OCCLUDERS`, etc.), **no Voyager `.fpm`/skinned wearable loader** attaching head/torso/legs armor meshes onto `BP_MainCharModular`! | `foreplay-assets/src/mannequins.rs` |
| **G9** | **Cover System (`BP_ActionCover`), Ladder (`BP_ActionLadderClimb`) & Squeeze (`BP_ActionSqueeze`)** | Full wall-hug cover (`CoverSearchDistance=333 cm`, L/R/Up wall traces, `LeftLean/RightLean/CrouchToStanding` blindfire & peek, `AnimBP_Cover_Uefn`), physical ladder climb (`ClimbStepHeight=74.3 cm`, `ExitTopRise=108 cm`, `EnterTopForwardOffset=97.3 cm`), and tight-gap shimmy (`SqueezeArmLength=120 cm`, `HandReach=60 cm`). | `locomotion.rs` models basic `LadderClimbing` (`attach_ladder`) and free lean; **missing automatic wall-hug cover entry/repositioning (`BP_ActionCover`)** and **`Squeeze` tight-space shimmy mode**! | `foreplay-fps/src/locomotion.rs` |
| **G10** | **AdvancedAI Behaviors, Grenade Dodge & Multi-Team Combat** | `7` AI alert states (`InvestigateDeadBody`, `InvestigateAfterSeeingTarget`, etc.), `EQS_RunFromGrenade`, `EQS_RollLocation` dodge-roll, `BTT_DetermineToThrowGrenade`, `BP_DeadBodyStimuli`, team tagging (`MainChar`, `CompanionTeam`, `SoldierTeam`, `MonsterTeam`, `TurretTeam`), + enemy roster (`SpiderBoss`, `GruntlingBomber`, `FlameGunner`, `Minibot`, `Turret`, `Companion`). | `foreplay-ai` has `athena_ecs.rs`, `perception.rs`, `tactics.rs`, `companion.rs`, `htn.rs`, **not wired** to Voyager's `5`-faction hostility matrix (`Monster` vs `Soldier` infighting in `LevelCity`/`LevelScifiHallway`), grenade-flee EQS, dead-body alertness stimuli, or `BT_Spider`/`BT_FlameGunner` boss combat loops! | `foreplay-ai` + `foreplay-player` |
| **G11** | **Scene Mesh & Survival / GASP Animation Porting** | `Voyager` ships `436` `StaticMesh`es, `99` `SkeletalMesh`es (`ue5` `.uasset`), `1,457` `AnimSequence`s, `55` `PoseSearchDatabase`s, `103` `AnimMontage`s, plus full `Addons/Survival` (`Merchant`, `Keypad`, `Inspection`, `Readables`, `MultiSlotSaveSystem`). | Only `hyper-view` test scene exists (`hyper_view.rs:715` mounts `Carbine` alone on Fernbank zone); **none** of the `22` Voyager `.umap` scenes (`LevelWeapons`, `LevelCity`, `LevelScifiHallway`, etc.) or cooked `.fpm` props / GASP motion-matching databases are mounted yet! | `scripts/ue_surface_mesh.py` + `foreplay-player` |
