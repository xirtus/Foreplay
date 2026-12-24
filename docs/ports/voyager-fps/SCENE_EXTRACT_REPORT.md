# Voyager FPS (`VoyagerThirdPersonShooter`) — Full Scene & Mesh Extraction Report

> **Lane:** Wave 39 (Lane 39B) — Real UE 5.x Scene, StaticMesh, SkeletalMesh & World Extraction
> **Extractor Script:** [ue_extract_voyager_scene.py](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/scripts/ue_extract_voyager_scene.py) (`GPL-3.0-only`)
> **Output Directory:** `port_mounts/port-archives/voyager-fps/scene/` (gitignored local mount)
> **Source Project:** `/Users/xmacbookm5/Documents/Unreal Projects/VoyagerThirdPersonShooter/` (`ue5` package version `1013`, `7,941` SHA-256 verified `.uasset`/`.umap` packages)

---

## 1. Summary Totals

| Metric | Extracted Count | Format / Schema | Verification |
|---|---:|---|---|
| **`static_meshes`** | **`436`** (`436 / 436`) | `meshes/<id>.fpm` (`FPUE5MSH`) | `100%` validated via `ue_surface_mesh.validate_mesh` (`4,469,871` verts, `1,489,957` tris, `641` sections, `160,931,768` bytes) |
| **`skeletal_meshes`** | **`99`** (`99 / 99`) | `skeletal/<id>.fpa` (`89` `FPSKIN01`, `10` `FPSKIN02`) | `100%` validated via `validate_fpa` (`1,816,317` verts, `2,871,000` tris, `10,450` joints, `155,068,014` bytes; `85` with `<= 256` joints, `14` MetaHumans `> 256`) |
| **`maps`** | **`22`** (`22 / 22`) | `world.json` (`foreplay.voyager_world/1`) | All `22` `.umap`s (`15` Demo + `5` TestLevels + `2` Addons), `7,673,524` bytes |
| **`actors`** | **`4,688`** | `world.json["maps"][*]["actors"]` | `2,789` `StaticMeshActor`, `35` `SkeletalMeshActor`, `22` `PlayerStart`, `3,925` `StaticMesh`/`ISM` parts (`77` ISMs / `308` instances), `178` `skeletal_parts` (`168` bound), `79` destructibles, `335` lights, `137` trigger actors |
| **`spawners`** | **`251`** (`251 / 251` resolved) | `BP_ActorSpawnerTarget_C`, `BP_LootSpawner_C`, `BP_DemoEnemySpawner_C` | `209` `BP_ActorSpawnerTarget_C` + `23` `BP_LootSpawner_C` + `19` `BP_DemoEnemySpawner_C` (all `251` resolved with target class + mesh/skeletal IDs) |
| **`materials`** | **`934`** (`577` `Material` + `357` `MaterialInstanceConstant`) | `scene/materials.json` (`foreplay.pbr_materials/1`) | `387` mesh-referenced, `561` albedo, `406` normal, `312` ORM/roughness/metallic/mask, `191` emissive; `535` meshes / `791` slots (`654` bound + `137` default) |
| **`pbr_textures`** | **`1,006`** PNGs (`<= 1024px`) | `scene/textures/<id>_<name>.png` (RGBA8 PNG) | `100%` verified via `ue_extract_pbr_textures.py --verify` (`664,733,125` bytes; `399` albedo, `274` normal, `258` ORM, `53` emissive, `22` other; `453` sRGB, `553` linear) |

- **Unresolved `/Game/` Assets:** **`0`** (`unresolved_skeletal_meshes = {}`; only `40` `/engine/...` editor-only mesh placements across `5` Engine paths: `sm_cube_02`: `23`, `sm_template_map_floor`: `8`, `s_ev_simplelightbeam_03`: `6`, `sm_cube_03`: `2`, `sm_colorcalibrator`: `1`).
- **Coordinate System (`world.json`):** Foreplay Y-up meters:
  - Position: `[UE.Y * 0.01, UE.Z * 0.01, -UE.X * 0.01]`
  - Rotation quaternion: `[-q_ue.y, -q_ue.z, q_ue.x, q_ue.w]`
  - Scale: `[scale_ue.y, scale_ue.z, scale_ue.x]`
  - Note: `.fpm` (`FPUE5MSH`) and `.fpa` (`FPSKIN01`/`FPSKIN02`) vertex buffers keep standard UE cm Z-up coordinates matching `ue_surface_mesh.py`, `ue_actor_mount.py`, `fernbank_world_props.rs::parse_fpm_static`, and `voyager_fps.rs::parse_fpskin01_static`; runtime loaders convert vertices via `[py, pz, -px] * 0.01` before multiplying by `matrix_fp`.

---

## 2. Per-Map Extraction Breakdown (`22` `.umap` Levels)

| Map | Category | Actors | `StaticMeshActor` | Mesh Parts | ISM Inst | Skeletal Parts | `PlayerStart` | Spawners | Destructibles | Lights | Trigger Actors |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `LevelAdvancedAI` | `demo` | `95` | `21` | `71` | `173` | `4` | `1` | `11` | `21` | `8` | `2` |
| `LevelBlockout` | `demo` | `202` | `88` | `129` | `0` | `22` | `1` | `0` | `16` | `4` | `9` |
| `LevelCity` | `demo` | `357` | `217` | `319` | `0` | `6` | `1` | `25` | `4` | `29` | `5` |
| `LevelCover` | `demo` | `67` | `25` | `34` | `0` | `0` | `1` | `6` | `0` | `3` | `2` |
| `LevelDestructibles` | `demo` | `86` | `27` | `49` | `0` | `3` | `1` | `0` | `18` | `15` | `2` |
| `LevelDialogueBlockout` | `demo` | `221` | `82` | `157` | `0` | `16` | `1` | `0` | `0` | `14` | `13` |
| `LevelElevator` | `demo` | `42` | `13` | `55` | `92` | `0` | `1` | `3` | `1` | `6` | `5` |
| `LevelMainMenu` | `demo` | `30` | `5` | `9` | `0` | `7` | `1` | `0` | `0` | `9` | `1` |
| `LevelModularCharacter` | `demo` | `75` | `26` | `39` | `0` | `0` | `1` | `6` | `2` | `4` | `2` |
| `LevelMountedGunWave` | `demo` | `104` | `33` | `68` | `0` | `2` | `1` | `25` | `0` | `20` | `3` |
| `LevelScifiHallway` | `demo` | `2,116` | `1,861` | `1,983` | `0` | `37` | `1` | `42` | `7` | `36` | `26` |
| `LevelUndergroundBase` | `demo` | `523` | `213` | `451` | `0` | `3` | `1` | `64` | `2` | `74` | `27` |
| `LevelVehiclePossession` | `demo` | `88` | `45` | `59` | `0` | `22` | `1` | `0` | `0` | `7` | `0` |
| `LevelWaveAssault` | `demo` | `89` | `29` | `53` | `0` | `2` | `1` | `24` | `0` | `16` | `3` |
| `LevelWeapons` | `demo` | `85` | `4` | `33` | `0` | `1` | `1` | `42` | `4` | `31` | `0` |
| `LevelTest` | `test` | `41` | `6` | `30` | `0` | `4` | `1` | `0` | `0` | `7` | `2` |
| `LevelTest2` | `test` | `53` | `7` | `27` | `0` | `12` | `1` | `0` | `0` | `6` | `2` |
| `LevelTest3` | `test` | `48` | `10` | `23` | `0` | `9` | `1` | `0` | `0` | `4` | `2` |
| `LevelTest4` | `test` | `64` | `9` | `42` | `0` | `11` | `1` | `1` | `4` | `7` | `5` |
| `LevelTest5` | `test` | `120` | `45` | `129` | `32` | `8` | `1` | `2` | `0` | `11` | `9` |
| `LevelGASP` | `addon` | `85` | `0` | `82` | `0` | `5` | `1` | `0` | `0` | `2` | `12` |
| `LevelSurvival` | `addon` | `97` | `23` | `83` | `11` | `4` | `1` | `0` | `0` | `22` | `5` |
| **Total** | **22 maps** | **`4,688`** | **`2,789`** | **`3,925`** | **`308`** | **`178`** | **`22`** | **`251`** | **`79`** | **`335`** | **`137`** |

---

## 3. Extracted Archive Files (`port_mounts/port-archives/voyager-fps/scene/`)

- `meshes/<id>.fpm` (`436` files) + `meshes/mesh-index.json` + `mesh-bounds.json`:
  - Weapons & ammo crates (`SM_AssaultRifleAmmo`, `SM_EnergyAmmo`, `SM_FlameThrowerFuel`, `SM_HandgunAmmoBox`, `SM_HeavyMachineGunAmmoCrate`, `SM_PlasmaAmmoBox`, `SM_RocketAmmoCrate`, `SM_ShotgunAmmoBox`, `SM_SniperAmmoBox`, `SM_Grenade`, `SM_Server`, `SM_TurretMain` `7041`, `SM_TurretMinigun` `7042`, `SM_TurretStand` `7043`, `SM_TurretGun` `7022`, `SM_TurretGun2` `7023`)
  - Hover vehicle & city vehicles (`SM_UFO_Main` `6504`, `SM_UFO_Hub` `6503`, `SM__MET_Vehicles_Taxi01`, `SM_MET_Car_Interior`)
  - Sci-fi hallway architecture (`LevelScifiHallway` walls, floors, stairs, pillars, doors, pipes, consoles), NYC Midtown city buildings & sidewalks, cover barriers, crates, destructible intact meshes (`SM_WoodenBox` `279`, `SM_WoodenBoxSmall` `280`, `SM_WoodenBoxWide` `281`, `SM_Vase1` `273`, `SM_Vase2` `274`, `SM_WoodenBarrel` `270`), explosive barrels (`SM_Barrel`), and firing-range targets (`SM_Target*`).
- `skeletal/<id>.fpa` (`99` files) + `skeletal/skeletal-index.json`:
  - Characters & companions: `SKM_Manny` (`756`, `5268`), `SKM_Quinn` (`758`, `FPSKIN02`), `SKM_UEFN_Mannequin` (`1904`, `FPSKIN02`), `SK_MannequinMain` (`7044`), `SK_Hero` (`5263`), `SK_Murdock` (`5271`), `SK_MurdockExecutioner` (`5273`), `SK_MurdockWasteland` (`5274`), `SK_Trooper` (`5284`), `SK_ShadowOps` (`5275`), `SK_WraithLunarOps` (`5286`), `SK_Greater_Spider` (`5276`), `SK_Minibot` (`6038`), `SK_Gruntling_Guardian` (`5259`), `SK_Exodus_Gruntling` (`5257`), `SK_Gruntling_Avalanche` (`5258`), `SKM_Echo` (`678`), `SK_Novaborn` (`712`), `SKM_TwinBlast_ActionHero` (`721`).
  - Modular character armor (`18` parts): `SK_HeadBase`, `SK_TorsoBase`, `SK_LegsBase`, `SK_Head1..5` (`6945..6949`), `SK_Legs1..5` (`6950..6954`), `SK_Torso1..5` (`6955..6959`).
  - Firearm & melee skeletal meshes: `SK_AssaultRifle` (`6836`), `SK_SniperRifle` (`6974`), `SK_Launcher` (`6900`), `SK_HeavyMachineGun` (`6897`), `SK_MurdockShotgun` (`6961`), `SK_Shotgun` (`7036`), `SK_TwinblastPistol` (`6964`), `SK_PlasmaRifleV2` (`6970`), `SK_GrimElectricGun` (`6864`), `SK_GrimFlameThrower` (`6867`), `SK_Dual_Blade_Machete` (`6906`), `SK_Blade_BlackKnight` (`6909`), `SK_Blade_Glimmer` (`6927`), `SK_Blade_HeroSword10` (`6931`), `SK_Blade_IceElemental` (`6933`).
- `world.json`:
  - `schema: "foreplay.voyager_world/1"`
  - Includes `mesh_catalog`, `skeletal_catalog`, `startup`, per-map `actors` with `transform` (`position_m`, `rotation_quat_fp`, `scale_fp`, `matrix_fp`), `parts` (`StaticMeshComponent` & `ISM`/`HISM` with Foreplay-converted `instances`), `skeletal_parts`, `start` (`PlayerStart`), `spawner`, `destructible`, `lights`, and `triggers`.

---

## 4. UE 5.x (`version = 1013`) Quirks Handled

1. **Weapon / Combat Assets Bypass `EXCLUDED`:** `ue_surface_mesh.Bundle` filters out `weapon`, `rifle`, `pistol`, `turret`, `ammo`, etc. via `ue_surface_nodes.EXCLUDED`. `VoyagerBundle` removes this filter so all FPS weapons, turrets, and combat props extract cleanly.
2. **`FObjectImport` `FName::Number` Truncation in `properties.jsonl.gz`:** `ue_deep_uasset_scrape.py` stored `names[on_i]` while dropping `on_n` (`FName::Number`). Reading `<7i` imports directly from the SHA-256-verified `.uasset`/`.umap` headers recovered all numbered assets (`SM_NYC_Sidewalks_Straight_3`, `SM_Hallway_Floor_600`, `SM_DemoDivider_1`, `SM_Frame_1`, `SM_Vase_1`, `SM_Keypad_Key_10..11`, `BP_Trahbag_2..4`), eliminating all unresolved `/Game/` references.
3. **Sparse `PolygonGroups` (`holes > 0`):** `SM_SubwayEntranceSide_01` (`5748`), `SM_SubwayPit2x_01` (`5749`), and `SKM_TwinBlast_ActionHero` (`721`) retain an unused hole in `PolygonGroups` (`ImportedMaterialSlotName` contains `'None'`) while `Vertices`, `VertexInstances`, and `Triangles` are dense (`holes == 0`) and all triangle group indices address active slots.
4. **`FSkeletalMaterial` Layout (`24` vs `28` bytes):** `ue_actor_mount.py` assumes UE `1018` (`28` bytes after `ImportedMaterialSlotName`, including `OverlayMaterialInterface`). Voyager (`ue5 == 1013`) serializes `24` bytes (`FMeshUVChannelInfo`: `2 * int32 + 4 * float32`).
5. **Morph Targets, Unskinned Weapon Vertices, Missing UVs & Renamed Material Slots:**
   - `SKM_Echo` (`678`) has `195` vertex attributes (morph targets), exceeding `ue_actor_mount.py`'s `64`-attribute cap (raised to `512`).
   - `SK_AssaultRifle` (`6836`) has `7,871 / 13,969` static receiver vertices with empty `SkinWeights = ()`; defaulted to root bone `0` weight `65535` (`(65535,)`).
   - Two `_UCX` collision rigs (`6916`, `6923`) omit `TextureCoordinate` channels; defaulted to `(0.0, 0.0)`.
   - `m_med_nrw_body` (`2227`) uses `PolygonGroups` slot `'lambert1'` vs material `'MI_BodySynthesized_Simplified'`; resolved via positional fallback.
   - `Config/DefaultEngine.ini` drifted by `+2` bytes on disk (`47621 -> 47623`) relative to `index.sqlite`; read defensively for startup map/mode metadata while keeping strict SHA-256 verification on all `7,941` `.uasset`/`.umap` packages.

---

## 5. Verification Commands

- Full extraction & inline verification:
  `python3 scripts/ue_extract_voyager_scene.py` (passed: `436/436` `.fpm`, `99/99` `.fpa`, `22/22` `.umap`s, `4,688` actors, `0` errors)
- Offline source-free verification:
  `python3 scripts/ue_extract_voyager_scene.py --verify` (passed: re-validated every `.fpm` with `ue_surface_mesh.validate_mesh`, every `.fpa` with `validate_fpa`, `mesh-bounds.json`, and every `world.json` actor/part/instance/skeletal reference).

---

## 6. PBR Textures & Material Slot Bindings (Wave 41 / Lane 41A)

- **Extractor Script (`GPL-3.0-only`):** [ue_extract_pbr_textures.py](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/scripts/ue_extract_pbr_textures.py)
- **Outputs:**
  - `port_mounts/port-archives/voyager-fps/scene/textures/<id>_<name>.png` (`1,006` RGBA8 PNGs capped at `<= 1024px`, `664,733,125` bytes; `453` sRGB, `553` linear)
  - `port_mounts/port-archives/voyager-fps/scene/materials.json` (`foreplay.pbr_materials/1`), mapping `meshes[mesh_id] -> [slot_materials]` (`535` total meshes: `436` StaticMesh + `99` SkeletalMesh; `791` slots: `654` bound + `137` default `WorldGridMaterial`), `materials[name]`, `materials_by_id[id]` (`934` total: `577` `Material` + `357` `MaterialInstanceConstant`), and `textures[rel_path]`.
- **Format Coverage:** Decodes `TSF_BGRA8`, `TSF_G8`, `TSF_G16`, `TSF_RGBA16`, and `TSF_RGBA16F` (`TSCF_None`, `TSCF_UEDELTA` including 16-bit `0x8080`-biased `ImageCoreDelta` restoration, `TSCF_JPEG`), resolving `MaterialInstanceConstant` `TextureParameterValues` / `VectorParameterValues` / `ScalarParameterValues` inheritance, `MaterialAttributes`, `MaterialFunctionCall`, and weapon/combat materials excluded from `surface.jsonl.gz`.
- **Verification:**
  `python3 scripts/ue_extract_pbr_textures.py --verify` (passed: `1,006/1,006` PNGs verified for magic, `IHDR <= 1024px`, per-chunk CRC32, `zlib` `IDAT` scanline length, SHA-256 digests, and `100%` mesh/material coverage).
