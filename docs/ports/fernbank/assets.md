# Fernbank asset replacement register (Track F)

This is the Fernbank asset scorecard. It is separate from the Hyper scorecard
([parity.json](../hyper-gamedev-suite/parity.json)); nothing here is counted as
Hyper parity evidence.

**Status legend:** planned → specified → converted → integrated → verified.
Every completed row must record source identity, Fernbank replacement file
(local mount path + SHA-256), conversion script and verifier command. Binary
assets stay outside git.

## Original Surf Cove showcase

Surf Cove generates its source art at launch. The register below records the runtime producers for the dedicated playable study. Its meshes and materials carry original Foreplay provenance.

| Asset | Producer and provenance | Verification |
| --- | --- | --- |
| Intertidal bedrock and detached chips | RockForge gneiss and granite recipes combine joint controls, bedding and salt, abrasion, oxidation and lichen fields. The fixed reference obstacle cook supplies Neptune, including overtoppable cells. [RockForge shore recipes](../../../crates/foreplay-player/src/bin/fernbank_island/shore_rockforge.rs) | Run `fernbank_island --rocky-shore-verify` for the blocked-flow control and `--rocky-shore-capture <DIR>` for the matched wet-rock pair. |
| Coastal trees, dunes and scrub | Native Flora conifer growth supplies bark scaffolds and ranked needles, baked into the Surf Cove draw mesh. Original dune, scrub and driftwood layouts use a fixed terrain seed. [Shore landscape](../../../crates/foreplay-player/src/bin/fernbank_island/shore_landscape.rs) · [Flora growth](../../../crates/foreplay-flora/src/grow.rs) | `cargo test --offline --locked -p foreplay-player --bin fernbank_island shore` checks grounded placement, normalization and camp exclusions. |
| Hearth fuel, camps and flame | Original camp timber, RockForge stone rings, Flora-informed indexed firewood and original WGSL flame transport. Bark and cut faces use different UV charts. The research index records the SideFX and RaySynapse sources consulted. [Study and provenance](../convergence/RAYSYNAPSE_PORT_REPORT.md#fernbanks-native-surf-cove-showcase) | Targeted tests check bark and cut-face seams, valid geometry and deterministic wind and wetting. The native capture shows burn and residual coals at documented ticks. |
| Coastal dragons | Procedural articulated meshes, original body and wing materials, with reusable geometry across three flight profiles. [Dragon mesh and flight](../../../crates/foreplay-player/src/bin/fernbank_island/shore_dragon.rs) | Targeted tests check fixed-tick flight, terrain clearance, camp separation and camera framing of all three dragons. |

## Inventory snapshot (source index, 2026-12-15)

The source reference index `port_mounts/port-archives/hyper-gamedev-suite/reference/index.sqlite`
lists 14,583 files. Useful class counts (they include system Blueprints, which
belong to Track H, not Track F): 1,913 `AnimSequence`, 1,812 `Texture2D`, 801
`SoundWave`, 471 `StaticMesh`, 462 `MaterialInstanceConstant`, 260 `Material`,
219 `AnimMontage`, 281 `WidgetBlueprint`, 1,186 `Blueprint`.
Use that index to enumerate the remaining asset groups.

## Track F Asset Replacement Register (`F-01`–`F-08`)

| Item | Source identity (Hyper) | Used by | Fernbank replacement | Status | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **F-01** NPC/resident mannequins (`2855`–`2858`) | Bodies `2855` `SKM_Manny`, `2856` `SKM_Manny_Simple`, `2857` `SKM_Quinn`, `2858` `SKM_Quinn_Simple`; skeleton `2859` `SK_Mannequin` (117 resident placements) | [hyper_residents.rs](../../../crates/foreplay-player/src/hyper_residents.rs), `motion/2855.json`–`motion/2858.json`, `motion/2855.fpa`–`motion/2858.fpa` | Meshy wooden mannequin GLB cooked to `port_mounts/fernbank/motion/fernbank_mannequin.fpa` — see [npc-mannequin.md](npc-mannequin.md) and **F-01 provenance & verifier receipt** below | **verified** | All 4 resident/NPC body IDs (`2855`–`2858`, 117 placements) cooked to `FPSKIN01` + dedicated material `900001` + `fernbank_overrides.json` (5 explicit refs). Provenance SHA-256 `61aae34d43b39d229cd0c0f340d92084682d5d05fe02d65f2ab42536f9a2e862`. |
| **F-02** NPC animation set (all 15 roles) | Source clip ids used for residents: stride `2113`/`2117`/`2116` (Manny pair), `2120`/`2122`/`2121` (Quinn pair), montage `1017`, idle breaks `2719`/`2720`/`2664`, per-body `single_*` roles (`2555`–`2560`, `2563`, `2564`, `2113`) | `hyper_residents.rs` role binding, `motion/2855.json`–`motion/2858.json` | Native GLB `Walking`/`Running` + 13 procedural 25-joint (`root` + 24 Mixamo) clips cooked to `port_mounts/fernbank/motion/*.fpclip` & `motion/native/*.fpclip.fp` | **verified** | All 15 resident roles (15 `.fpclip` + 15 `native/*.fpclip.fp` = 30 explicit refs) share the exact 25-joint (`root` + 24 Mixamo) hierarchy of `fernbank_mannequin.fpa`, yaw-aligned (`+90°` Y) to `+X` forward and grounded at `y = 0`. Provenance SHA-256 `0c7291f786f7f3960441f00d84304a05a16d3195f421965fd8d2f2d172ff0633`. |
| **F-03** Player hero rigs (`WayfarerMale` / `WayfarerFemale`) | Player body `actor.json` (`2855`, 161 joints) + `outfit0`/`outfit1` (BrokenDownSkeleton Manny/Quinn parts) | [hyper_actor.rs](../../../crates/foreplay-player/src/hyper_actor.rs), `motion/actor.json`, `motion/actor_female.json` | Foreplay `MPL-2.0` procedural standard mannequin + wardrobe shells cooked to `port_mounts/fernbank/motion/fernbank_wayfarer_male.fpa` (`900101`) & `fernbank_wayfarer_female.fpa` (`900102`) | **verified** | Cooked via [fernbank_player_rig.rs](../../../crates/foreplay-assets/src/fernbank_player_rig.rs) & [cook_fernbank_assets.rs](../../../crates/foreplay-assets/examples/cook_fernbank_assets.rs); registered in `fernbank_overrides.json` under `actor`, `actor_male`, `actor_female` (4 explicit refs) with zero Hyper `.uasset` runtime dependency. Provenance SHA-256 `07e41058e8522f9746d51c59eccd3994d83ce3a598c1e73d3b42d406b5011de4`. |
| **F-04** Live 6-layer tiled `ProceduralPbrAtlas` & materials | `MI_Manny_01/02`, `MI_Quinn_01/02`, `Material`, `MaterialInstanceConstant`, `Texture2D` | Surface/material cache, `materials/materials.json`, [pbr_material_atlas.rs](../../../crates/foreplay-render/src/pbr_material_atlas.rs) | Dedicated Fernbank material ID range `>= 900000`: `900001` (`900001_albedo.png`), `900101` (`WayfarerMale` PBR), `900102` (`WayfarerFemale` PBR) + live 6-layer tiled `ProceduralPbrAtlas` (`Sand`, `FracturedRock`, `WeatheredWood`, `CoastalGrass`, `PackedSnow`, `WetAsphalt`) | **verified** | Audited disjoint from Hyper material IDs (`>= 900_000`, 10 explicit refs) with zero `MI_Manny`/`MI_Quinn`/`.uasset` references. Provenance SHA-256 `bf04ec4bf778e17f0b5809fea253a9c871f9e15e2ae49a4872b02d8174b9b93a`. |
| **F-05** Live zero-alloc 48 kHz `FernbankSoundscape` modal audio | `SoundWave`, footsteps, coastal ambience, surface audio, combat/weather SFX | [fernbank_soundscape.rs](../../../crates/foreplay-audio/src/fernbank_soundscape.rs) (`foreplay-audio`) | Live zero-allocation 48 kHz stereo `FernbankSoundscape` (`ModalAudioGraph` footsteps, coastal surf/wind, rain/thunder/wingsuit rush, Voyager/parry combat one-shots) | **verified** | Pure-Rust zero-alloc 48 kHz procedural synthesis in `foreplay-audio` (5 explicit refs); zero Hyper `SoundWave`/`.uasset` runtime dependency. Provenance SHA-256 `22075c256c0412f9cd3268bb7f966c42309112b7e82579a37f196e253e40f1f5`. |
| **F-06** Fernbank brand UI / HUD (`fernbank_brand` + `fernbank_hud`) | `WidgetBlueprint`, menus, credits, icons, inherited typography | [fernbank_brand.rs](../../../crates/foreplay-player/src/fernbank_brand.rs), [fernbank_hud.rs](../../../crates/foreplay-player/src/fernbank_hud.rs) | Brand-isolated Fernbank UI/HUD (`fernbank_brand` + `fernbank_hud`), typography, menus & credits per [brand-identity.md](brand-identity.md) | **verified** | Verified free of `Unreal`/`UE`/`UE5`/`Hyper` tokens on player-facing Fernbank surfaces (4 explicit refs). Provenance SHA-256 `00f1dc0fa35de280b4baba55e085f29f22640ce6b5639ba2d350d66e0ee454e2`. |
| **F-07** Continuum VFX, Waterfall Curtain & 4D Gaussian Causal Splats | Niagara/particle assets, legacy water/spray shaders | [fernbank_vfx_pass.rs](../../../crates/foreplay-player/src/fernbank_vfx_pass.rs), [fernbank_world_props.rs](../../../crates/foreplay-player/src/fernbank_world_props.rs), `foreplay-render` | Foreplay-native GPU continuum water, translucent ballistic waterfall curtain, 4D Gaussian causal splats, atmospheric rain/sun-motes, and combat tracers (`procedural://fernbank/vfx/*`) | **verified** | Pure-Rust GPU continuum, waterfall curtain & 4D Gaussian causal splat shaders (5 explicit refs); zero Hyper Niagara `.uasset` runtime dependency. Provenance SHA-256 `91e9f7bf5210bb9138fa59c6bb549b9e6ce7db1b51fa369aaafadb16aa95fff7`. |
| **F-08** Coastal Env, Voyager Arena Props, CitySample Vehicles, X-Tricky Kickers & Skate3 Rails | Maps (`.umap`), landscape, `StaticMesh` rocks, foliage, arena props, vehicles, sports ramps/rails | [fernbank_world_props.rs](../../../crates/foreplay-player/src/fernbank_world_props.rs), [fernbank_zones.rs](../../../crates/foreplay-player/src/fernbank_zones.rs), [fernbank_vehicles.rs](../../../crates/foreplay-player/src/fernbank_vehicles.rs), [fernbank_sports.rs](../../../crates/foreplay-player/src/fernbank_sports.rs) | Foreplay-native multi-zone 3D geometry: coastal terrain/foliage/rocks, Voyager arena props/targets/drones, CitySample deformable vehicles, X-Tricky snow kickers, Skate3 plaza rails, settlement props (`procedural://fernbank/env/*`) | **verified** | Procedural Foreplay multi-zone world props & environment (6 explicit refs); zero Hyper `.umap`/`.uasset` runtime dependency. Provenance SHA-256 `6177e3b9d1eda9874a66c5f146704eeb82038751ceec4fc0dbb6d848975d9596`. |

## F-01 Provenance & Verifier Receipt (`2855`–`2858`)

- **Date:** 2026-12-16
- **Source asset replaced:** Hyper resident bodies `2855` (`SKM_Manny`), `2856` (`SKM_Manny_Simple`), `2857` (`SKM_Quinn`), `2858` (`SKM_Quinn_Simple`).
- **Fernbank source GLB (local mount, outside git):**
  `/Users/xmacbookm5/Projects/rustgames/meshy/defaultNPC-manniquin/Meshy_AI_Back_View_of_a_Wooden_Mannequin_20260317_animated_mixamo_All_animation.glb`
  - **Size:** `12,928,356` bytes
  - **SHA-256:** `bff0e92fc7d5906404668135420333f68fef30294dd212a108408165c642f8fe`
  - **Authoring tool / format:** Meshy AI + Khronos glTF Blender I/O v4.0.43 (glTF 2.0, 24-joint Mixamo `Armature`, `char1` mesh, embedded PNG albedo, `Walking` 1.03 s & `Running` 0.63 s clips)
  - **License / Track F isolation:** User-supplied Fernbank-owned asset; dedicated material ID `900001` (never reuses `MI_Manny_*`/`MI_Quinn_*`); `port_mounts/port-archives/` untouched.
- **Cooker implementation:**
  - Library: [fernbank_cook.rs](../../../crates/foreplay-assets/src/fernbank_cook.rs) (`MPL-2.0`, zero `unsafe`)
  - CLI example: [cook_fernbank_mannequin.rs](../../../crates/foreplay-assets/examples/cook_fernbank_mannequin.rs)
- **Cooked local mount artifacts (`port_mounts/fernbank/`, git-ignored):**
  - `port_mounts/fernbank/motion/fernbank_mannequin.fpa` — `7,357,899` bytes, SHA-256 `681bc23e0e806fbc51048333f29a2e4e908b3c28a409ce9223174fc1655fc799` (`FPSKIN01`, `87,412` vertices, `146,826` triangles / `440,478` indices, `25` joints = synthetic ground-origin `root` + 24 Mixamo joints, every vertex weight sums to `65535`, decoded upright AABB `min=[-0.1338, 0.0000, -0.2805]` / `max=[0.1338, 1.7000, 0.2805]`, height `1.7000 m`, `+X` forward / `±Z` shoulder span matching `2855.fpa`, `min |det(bind)| = 1.000000`)
  - **Wave 5B orientation & grounding fix (2026-12-16):** Fixed live playtest floating + sideways-walking bugs:
    1. *Sideways walking:* Mixamo GLBs author characters facing `+Z` (left `+X`, right `-X`), whereas `hyper_actor.rs` / `hyper_residents.rs` and `2855.fpa` (`SKM_Manny`) expect `+X` forward (left `-Z`, right `+Z`). Applied a rigid `+90°` Y-axis yaw alignment (`MIXAMO_TO_HYPER_YAW_RAD = FRAC_PI_2`) consistently across skinned mesh vertices/normals, the `mixamorig:Hips` bind transform, and all 15 `.fpclip`/`.fp` animation tracks.
    2. *Floating during locomotion:* Previously `mixamorig:Hips` occupied joint index `0`, so `MountedMotion::sample_local(..., true)` (`remove_root_motion = true` in `hyper_residents.rs`) overwrote `mixamorig:Hips` with its static rest pose every frame—locking pelvis height at `0.9292 m` while legs bent into stride (lifting feet up to `+5.5 cm` in walk and `+15.0 cm` in run) and discarding hip sway/crouch tracks. Added a synthetic ground-origin `root` joint at index `0` (`parent = -1`, `(0, 0, 0)`, identity rotation—matching `2855.fpa`'s `root` → `pelvis` hierarchy) with `mixamorig:Hips` at index `1` (`parent = 0`), plus explicit `-min_y` ground-plane normalization (`aabb_min[1] == 0.0`).
  - `port_mounts/fernbank/motion/2855.json`–`2858.json` — resident body descriptors referencing `fernbank_mannequin.fpa`, material `900001`, `clips[0..3]` (`fernbank_idle.fpclip`), and all 14 `poses` roles (`walk`, `run`, `break_0`, `break_1`, `montage_1017`, `single_2113`, `single_2555`–`single_2560`, `single_2563`, `single_2564`)
  - `port_mounts/fernbank/motion/fernbank_*.fpclip` (15 `FPMOUNT1` index files) + `port_mounts/fernbank/motion/native/fernbank_*.fpclip.fp` (15 `FPPOSE01` native packets bound via IEEE CRC-32):
    - Native GLB-extracted 25-joint (`root` + 24 Mixamo) clips: `walk` (1.03 s, 48 tracks), `run` (0.63 s, 48 tracks)
    - Procedural 25-joint (`root` + 24 Mixamo) clips (identical 25-joint `joint_names` & `parents` hierarchy): `idle` (4.00 s, 7 tracks), `break_0` (4.00 s, 9 tracks), `break_1` (6.00 s, 6 tracks), `montage_1017` (0.90 s, 8 tracks), `single_2113` (4.00 s, 7 tracks), `single_2555` (2.00 s, 9 tracks), `single_2556` (2.00 s, 9 tracks), `single_2557` (2.00 s, 10 tracks), `single_2558` (1.40 s, 9 tracks), `single_2559` (1.80 s, 10 tracks), `single_2560` (1.80 s, 10 tracks), `single_2563` (4.00 s, 5 tracks), `single_2564` (3.00 s, 10 tracks)
  - `port_mounts/fernbank/materials/900001_albedo.png` — `6,425,305` bytes (extracted embedded PNG base-color texture)
  - `port_mounts/fernbank/materials/materials.json` — Fernbank material `900001` (`masked: false`, `metallic: 0.0`, `roughness: 0.65`, `tint: [0.76, 0.58, 0.4]`, `albedo_png: "900001_albedo.png"`)
  - `port_mounts/fernbank/fernbank_overrides.json` — `OverrideManifest` mapping `"2855"`, `"2856"`, `"2857"`, `"2858"` to `motion/fernbank_mannequin.fpa`, `motion/<id>.json`, `motion_root: "motion"`, `native_root: "motion/native"`, and `materials_dir: "materials"` with `.fpa` SHA-256
- **Verifier commands (passed 2026-12-16):**
  - `CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo test -p foreplay-assets -- fernbank_cook` (8/8 passed: SHA-256 NIST vectors, inverse joint transform round-trip, UE cm position/normal round-trip, weight-sum `65535` invariant, `FPSKIN01` round-trip, Mixamo `+90°` Y yaw alignment + ground-plane foot contact + synthetic `root` regression test, `fernbank_overrides.json` schema round-trip with `native_root`, `FPMOUNT1` + `FPPOSE01` round-trip & CRC corruption rejection with identical joint hierarchy)
  - `CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo run -p foreplay-assets --example cook_fernbank_mannequin` (verified input SHA-256, `87,412` verts, `146,826` tris, `25` joints with `joint[0] == "root"`, `sum(weights) == 65535`, `aabb_min[1] == 0.0000 m`, `+X` forward / `±Z` shoulder-span AABB `[-0.1338..0.1338, 0.0000..1.7000, -0.2805..0.2805]`, `fernbank_overrides.json` coverage of `2855`–`2858`, and `FPMOUNT1`/`FPPOSE01` verification of all 15 cooked resident clips)
  - `CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo test -p foreplay-player --bin foreplay-player -- hyper_widgets` (Fernbank brand-isolated credits verified free of `Unreal`/`UE`/`UE5`/`Hyper` tokens while Track H credits stay untouched)

## Track F Asset Independence & All-NPC / Multi-Zone Verifier Receipt (2026-12-16, Wave 27B)

- **Date:** 2026-12-16
- **Scope:** Complete All-NPC & Multi-Zone Track F asset audit (`F-01` through `F-08`, 69 explicit replacement references) and F-03 player hero rig cooking (`WayfarerMale` + `WayfarerFemale`), preserving all F-01/F-02 resident mannequin files untouched.
- **Resident & Exhibit Audit (`hyper_residents.rs` + `residents.json` + `fernbank_overrides.json`):**
  - `residents.json`: `117` resident placements across **4** distinct resident body IDs (`2855`, `2856`, `2857`, `2858`) — 100% mapped in `fernbank_overrides.json` to `fernbank_mannequin.fpa` (SHA-256 `681bc23e0e806fbc51048333f29a2e4e908b3c28a409ce9223174fc1655fc799`).
  - All **15** resident animation roles (`idle`, `walk`, `run`, `break_0`, `break_1`, `montage_1017`, `single_2113`, `single_2555`–`single_2560`, `single_2563`, `single_2564`) verified present on disk as both `motion/fernbank_<role>.fpclip` (`FPMOUNT1`) and `motion/native/fernbank_<role>.fpclip.fp` (`FPPOSE01`) (30 files).
  - Player hero override keys (`actor`, `actor_male`, `actor_female`) mapped to `fernbank_wayfarer_male.fpa` (`900101`) and `fernbank_wayfarer_female.fpa` (`900102`).
  - Optional Track H showcase exhibits (`doe` via `HyperActor::exhibit` / `BP_ExampleRagdoll_C`, `treasure` via `HyperActor::guide` / `BP_Lootchest_RPG_Locked_C`) are non-resident archive exhibits and do not appear in `FERNBANK_RESIDENT_BODY_IDS`.
- **Cooker & Auditor implementation:**
  - Library: [fernbank_player_rig.rs](../../../crates/foreplay-assets/src/fernbank_player_rig.rs) (`MPL-2.0`, zero `unsafe`, `cook_fernbank_player_fpa`, `cook_fernbank_player_assets_to_dir`, `build_track_f_asset_register`, `FernbankAssetIndependenceAudit`)
  - CLI example: [cook_fernbank_assets.rs](../../../crates/foreplay-assets/examples/cook_fernbank_assets.rs)
- **Cooked local mount artifacts (`port_mounts/fernbank/`, git-ignored):**
  - `port_mounts/fernbank/motion/fernbank_wayfarer_male.fpa` — `121,261` bytes, SHA-256 `3267f51fd3c551066bf868b7e3359c0cce3b943038618349f89ddbd214b90080` (`FPSKIN01`, `1,414` verts, `2,428` tris, `25` joints = `root` + 24 Mixamo joints, dedicated material `900101`, height `1.7500 m`, decoded AABB `[-0.1191..0.2377, 0.0000..1.7500, -0.6340..0.6340]`, 3 procedural wardrobe shells: jacket/trousers/boots)
  - `port_mounts/fernbank/motion/actor.json` — `WayfarerMale` `FernbankPlayerActorDescriptor` referencing `fernbank_wayfarer_male.fpa` and material `900101`
  - `port_mounts/fernbank/motion/fernbank_wayfarer_female.fpa` — `121,261` bytes, SHA-256 `f44fbdfe04fc38eb6262d775e54a387d6acb3be0d52c7d2549235934dfe9634a` (`FPSKIN01`, `1,414` verts, `2,428` tris, `25` joints = `root` + 24 Mixamo joints, dedicated material `900102`, height `1.6800 m`, decoded AABB `[-0.1045..0.2282, 0.0000..1.6800, -0.5834..0.5834]`, 3 procedural wardrobe shells: jacket/trousers/boots)
  - `port_mounts/fernbank/motion/actor_female.json` — `WayfarerFemale` `FernbankPlayerActorDescriptor` referencing `fernbank_wayfarer_female.fpa` and material `900102`
  - `port_mounts/fernbank/materials/materials.json` — merged Fernbank-only material table (`900001` preserved + `900101` + `900102`, all `>= 900_000`)
  - `port_mounts/fernbank/fernbank_overrides.json` — preserved `2855`–`2858` (F-01 `fernbank_mannequin.fpa`, SHA-256 `681bc23e0e806fbc51048333f29a2e4e908b3c28a409ce9223174fc1655fc799`) + `actor`, `actor_male`, `actor_female` (`motion_root: "motion"`, `native_root: "motion/native"`, `materials_dir: "materials"`)
  - `port_mounts/fernbank/fernbank_independence_report.json` — `8/8` groups verified (`100.0%`, `69` explicit refs across `F-01`..`F-08`), `0` Hyper fallback findings (checked against `SKM_Manny`, `SKM_Quinn`, `MI_Manny`, `MI_Quinn`, `SK_Mannequin`, `port-archives`, `hyper-gamedev-suite`, `.uasset`, `.uexp`, `.umap`), `0` non-Fernbank material IDs, deterministic register SHA-256 `8bc0bb4810514c57cae53d02c08cc7956ba6b8e178493f2ac8a2c49928c83ff2`
- **Verifier commands (passed 2026-12-16):**
  - `CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo test -p foreplay-assets -- fernbank` (18/18 passed, 0 errors, 0 warnings: F-01 `fernbank_cook` suite + F-03 `WayfarerMale`/`WayfarerFemale` `FPSKIN01` verification + canonical `F-01`..`F-08` deterministic provenance register + all-NPC / 15-clip / multi-zone subsystem coverage test + `.uasset`/`.uexp`/`.umap` rejection + non-clobbering `cook_fernbank_player_assets_to_dir` pack verification)
  - `CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo run -p foreplay-assets --example cook_fernbank_assets` (verified F-01 `fernbank_mannequin.fpa` byte-identical preservation, verified all 4 `motion/2855.json`–`2858.json` and all 15 `.fpclip` + 15 `native/*.fpclip.fp` resident clips on disk, cooked & verified `WayfarerMale` + `WayfarerFemale` `FPSKIN01` on disk, verified merged `materials.json` + `fernbank_overrides.json`, emitted verified `fernbank_independence_report.json` with register SHA-256 `8bc0bb4810514c57cae53d02c08cc7956ba6b8e178493f2ac8a2c49928c83ff2`)

## Real 3D `.glb` → `FPSKIN01` `.fpa` Props, Characters, Wildlife, Weapons & Vehicles Receipt (2026-12-16)

- **Date:** 2026-12-16
- **Cooker CLI:** [cook_fernbank_extras.rs](../../../crates/foreplay-assets/examples/cook_fernbank_extras.rs) (`MPL-2.0`, `#![forbid(unsafe_code)]`, zero clippy warnings)
- **Source survey:**
  - `/Users/xmacbookm5/Projects/suprasurfer/` (`game/public/models/`, `game/public/assets/`, `meshy/`, `assets/`) — rigged characters, marine wildlife, floaties, surfboard, yacht, Polyhaven coastal plants, aircraft.
  - `/Users/xmacbookm5/Projects/j3games/` (`xtricky/`, `3jse/`, `vanlife/`, `xmetaspace/`, `onslaught-shooter/`) — firearms/weapons (`modern_sniper_rifle__free_lowpoly.glb`, `paintball_gun.glb`, `low-poly_urg-i_socom.glb`, `low-poly_benelli_m4.glb`, `low-poly_hk_mp7_a1.glb`, `rpg_7__free_model.glb`), skateboards/snowboards (`carbon_skateboard.glb`, `longboard.glb`, `sulkakoskis_snowboard.glb`), vehicles (`dodge_challenger.glb`, `bmw1m.glb`, `guntruck.glb`, `future_motorbike.glb`), drone & mine (`drone_nighthawk.glb`, `prop_weapon_mine.glb`).
  - `/Users/xmacbookm5/Projects/tartarynova2/` — verified static HTML/CSS/Three.js starfield website (`index.html`, `pages/chapter1..12.html`, `js/three-scene.js`); **0 `.glb`/`.gltf` files present**.
- **Output mount (`port_mounts/fernbank/props/`, git-ignored; `motion/fernbank_mannequin.fpa` and `motion/fernbank_wayfarer_*.fpa` preserved byte-identical):**
  - **41** cooked `FPSKIN01` `.fpa` binaries (`1,706,580` total vertices, `1,748,713` total triangles, `130,249,996` bytes total), every file verified via `decode_and_verify_fpskin01`.
  - **130** extracted PNG/JPEG albedo textures (`*_albedo.png` / `*_albedo.jpg`).
  - `port_mounts/fernbank/props/materials.json` — `192` dedicated Fernbank prop material IDs (`901000`–`901191`), SHA-256 `abde922ac01f70fa65f8ada8a24b43514ea80918a77dd15a4834f8a684e63e73`.
  - `port_mounts/fernbank/props/fernbank_props_manifest.json` — full vertex/triangle/joint/AABB/SHA-256 manifest (`41` cooked, `4` skipped), SHA-256 `01d50051b8bef7a8cd3f0550b70ba6fa1eb526bd3208f0a43fe982d996d07bef`.

| ID | Category | Source GLB | Cooked `.fpa` (`FPSKIN01`, size, SHA-256) | Verts | Tris | Joints | Submeshes | Albedos | Decoded AABB (`[x, y, z]` m) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `dva_waveracer` | character | `/Users/xmacbookm5/Projects/suprasurfer/game/public/models/dva_waveracer.glb` | `dva_waveracer.fpa` (`2,786,192` B, `2fd8a018fb38a336fab3226567db78ff050db05d611c247b5910b8f254bd7d43`) | 32,625 | 57,224 | 200 | 14 | 11 | `[-0.223..0.122, 0.000..1.668, -0.510..0.510]` |
| `andreas_xirtus` | character | `/Users/xmacbookm5/Projects/suprasurfer/game/public/models/andreas_xirtus.glb` | `andreas_xirtus.fpa` (`2,274,978` B, `c98d60e338f4a69928cd8de39eeff94af71c819318b1ffa85b4ca74660791fc1`) | 26,203 | 49,710 | 26 | 7 | 3 | `[-0.142..0.194, 0.000..1.748, -0.821..0.821]` |
| `andreas_graphene` | character | `/Users/xmacbookm5/Projects/suprasurfer/game/public/models/andreas_graphene.glb` | `andreas_graphene.fpa` (`3,503,858` B, `ce83f9a469d97a51cf2058fe112ecdcfc35000ffd5934c1ebd1afc2cdc433a59`) | 48,906 | 30,845 | 55 | 1 | 1 | `[-0.151..0.151, 0.000..1.710, -0.868..0.868]` |
| `ian_crossland` | character | `/Users/xmacbookm5/Projects/suprasurfer/game/public/models/ian_crossland.glb` | `ian_crossland.fpa` (`4,072,646` B, `7ab65dcf337c1e19d832b4350a725b6527547c43830c17942eac87996cac0806`) | 57,762 | 31,012 | 55 | 1 | 1 | `[-0.219..0.219, 0.000..1.750, -0.891..0.891]` |
| `retro_runner_rigged` | character | `/Users/xmacbookm5/Projects/suprasurfer/meshy/Retro Runner Rigged.glb` | `retro_runner_rigged.fpa` (`3,974,136` B, `4f709afec0627d93f3a7a983053a31b4c813756dd265b95da3d6ab012659de39`) | 56,257 | 31,025 | 25 | 1 | 1 | `[-0.192..0.192, 0.000..1.680, -0.803..0.803]` |
| `athletic_man_rigged` | character | `/Users/xmacbookm5/Projects/suprasurfer/meshy/Athletic Man Rigged.glb` | `athletic_man_rigged.fpa` (`1,410,644` B, `a472c44a134a344ef9fb834bf295a88f9bda31b9d5ffde2d1b60067360218e79`) | 19,101 | 15,566 | 25 | 1 | 1 | `[-0.160..0.160, 0.000..1.800, -0.901..0.901]` |
| `casual_woman_rigged` | character | `/Users/xmacbookm5/Projects/suprasurfer/meshy/Casual Woman Rigged.glb` | `casual_woman_rigged.fpa` (`3,523,928` B, `ce7ddb831d22054fea0f2f8e09966fdaafbf3809d7c93a9cbeeecb7f66d812a6`) | 49,215 | 31,065 | 25 | 1 | 1 | `[-0.162..0.162, 0.000..1.700, -0.727..0.727]` |
| `swimmer_rigged` | character | `/Users/xmacbookm5/Projects/suprasurfer/meshy/SwimmerRigged.glb` | `swimmer_rigged.fpa` (`3,908,096` B, `cf5f74985d11c3f12739e0a487dc23b0d83bae12beedbd9e637c84f311d15af3`) | 55,419 | 29,991 | 25 | 1 | 1 | `[-0.187..0.187, 0.000..1.700, -0.837..0.837]` |
| `traditional_robed_rigged` | character | `/Users/xmacbookm5/Projects/suprasurfer/meshy/Traditional Robed Character Rigged.glb` | `traditional_robed_rigged.fpa` (`4,161,464` B, `a16956bfd21f9763da1de669620e34580839676add8592cd10413686c1f4087a`) | 59,214 | 30,865 | 25 | 1 | 1 | `[-0.239..0.239, 0.000..1.570, -0.797..0.797]` |
| `hawaiian_shirt_man_rig` | character | `/Users/xmacbookm5/Projects/suprasurfer/meshy/Hawaiian Shirt Man Rig.glb` | `hawaiian_shirt_man_rig.fpa` (`2,986,896` B, `707d5a773d3ae9d0cdd59161aacc579d0d41675658a9e7afe1ad7798e050b271`) | 40,915 | 30,579 | 25 | 1 | 1 | `[-0.286..0.286, 0.000..1.690, -0.874..0.874]` |
| `realistic_shark` | wildlife | `/Users/xmacbookm5/Projects/suprasurfer/game/public/assets/realistic_shark.glb` | `realistic_shark.fpa` (`19,783,256` B, `2f0741fc8f5f3812fc75dca660a8f267cd4fd9bfeb90f0c03b2dba85ab16334b`) | 229,606 | 423,800 | 46 | 4 | 1 | `[-21.755..21.736, -7.805..1.599, -64.270..3.517]` |
| `great_hammerhead_shark` | wildlife | `/Users/xmacbookm5/Projects/suprasurfer/game/public/assets/model_73a_-_great_hammerhead_shark.glb` | `great_hammerhead_shark.fpa` (`726,614` B, `26d016728b6ac8c2ab986d02135a8a13455779c666a34303e25fa7c078c5e8f7`) | 8,615 | 14,388 | 43 | 2 | 2 | `[-0.695..0.693, -0.899..0.360, -2.549..1.206]` |
| `seaturtle` | wildlife | `/Users/xmacbookm5/Projects/suprasurfer/assets/monsters/seaturtle.glb` | `seaturtle.fpa` (`1,180,277` B, `cc8287e31baa519a2324743f72b9df0e9e3ab027e22b7ed99117035e1a4c3afb`) | 13,724 | 24,856 | 66 | 3 | 3 | `[-0.807..0.808, -0.004..1.535, -2.601..2.028]` |
| `hammerhead_rigged` | wildlife | `/Users/xmacbookm5/Projects/suprasurfer/assets/monsters/hammerhead.glb` | `hammerhead_rigged.fpa` (`704,565` B, `d7ecf8a0c0ea543aa512cca83e1d13f6821534a28dc962f6d7e8040eab47935a`) | 8,337 | 13,983 | 59 | 2 | 2 | `[-0.262..0.262, 0.003..0.470, -0.752..0.486]` |
| `buoy` | ocean_prop | `/Users/xmacbookm5/Projects/suprasurfer/game/public/assets/buoy.glb` | `buoy.fpa` (`273,394` B, `4e1c8aad9f2426ce69f3469d1e54612423cce04a53c28928c659d9cc7c09ec7c`) | 3,612 | 3,512 | 1 | 1 | 1 | `[-8.743..8.743, 0.416..4.716, -8.689..8.689]` |
| `flamingo_floatie` | ocean_prop | `/Users/xmacbookm5/Projects/suprasurfer/game/public/assets/flamingofloatie.glb` | `flamingo_floatie.fpa` (`10,291,050` B, `dd2ef9187d50239decb15b4e9b11725e81201e29ce3f18ee81c0a6cabca28626`) | 121,626 | 208,908 | 1 | 2 | 2 | `[-70.617..12.824, 0.142..73.544, -43.101..49.780]` |
| `duck_floatie` | ocean_prop | `/Users/xmacbookm5/Projects/suprasurfer/game/public/assets/duckfloatie2.glb` | `duck_floatie.fpa` (`167,482` B, `02df372d4a2be21f18a334e72854f998cd7f93dbecad93d09f5e74b545189ac4`) | 1,953 | 3,534 | 1 | 1 | 1 | `[-136.173..136.173, -36.996..260.259, -226.619..127.636]` |
| `shark_floatie` | ocean_prop | `/Users/xmacbookm5/Projects/suprasurfer/game/public/assets/sharkfloatie.glb` | `shark_floatie.fpa` (`199,682` B, `078a872dab21781b11841c5e1df3f92cb3d519eff9a4b0ca6d0abbbeaad3ce6a`) | 2,458 | 3,524 | 1 | 1 | 1 | `[-1.926..1.926, -0.594..0.971, -2.685..1.906]` |
| `simple_surfboard` | sport | `/Users/xmacbookm5/Projects/suprasurfer/assets/simple_surf_board.glb` | `simple_surfboard.fpa` (`1,271,122` B, `b24df52f8b49ca812b3126cd5157580ed27d5b49d04b8ae1574fdc4ac5c8d525`) | 17,294 | 13,682 | 1 | 6 | 0 | `[-0.476..1.938, -1.121..0.503, -3.271..0.644]` |
| `coastal_yacht` | ocean_prop | `/Users/xmacbookm5/Projects/suprasurfer/assets/fleet/yacht.glb` | `coastal_yacht.fpa` (`769,242` B, `428a6f9db67a6ef921fa833f1e5f671d14e70b55ec652ff2ad3556a5d6c3abf2`) | 10,418 | 8,534 | 1 | 1 | 1 | `[-4.104..4.104, -13.673..1.981, -21.412..18.918]` |
| `coastal_fern` | vegetation | `/Users/xmacbookm5/Projects/suprasurfer/assets/vegetation/polyhaven/fern_02.glb` | `coastal_fern.fpa` (`356,018` B, `ec625997410bb22c2af62e3e695f306eaff0d40664ca76d029efee5a7e8e3b18`) | 4,393 | 6,232 | 1 | 1 | 1 | `[-0.528..1.444, -0.031..0.397, -0.422..1.302]` |
| `coastal_pachira_tree` | vegetation | `/Users/xmacbookm5/Projects/suprasurfer/assets/vegetation/polyhaven/pachira_aquatica_01.glb` | `coastal_pachira_tree.fpa` (`1,210,478` B, `0f47b343ed454c9fade5c2ab1dad17d3477e63fffa8788dd1a9ace24e1beeaca`) | 14,804 | 21,911 | 1 | 2 | 2 | `[-2.272..4.484, -0.017..1.826, -0.536..0.473]` |
| `coastal_anthurium` | vegetation | `/Users/xmacbookm5/Projects/suprasurfer/assets/vegetation/polyhaven/anthurium_botany_01.glb` | `coastal_anthurium.fpa` (`1,269,714` B, `3962e834980ba025acbdf5bd1623005791f31fc08ef4753e23c07adfd859575b`) | 15,314 | 24,128 | 1 | 1 | 1 | `[-1.489..1.438, -0.085..0.505, -1.181..0.783]` |
| `coastal_shrub_sorrel` | vegetation | `/Users/xmacbookm5/Projects/suprasurfer/assets/vegetation/polyhaven/shrub_sorrel_01.glb` | `coastal_shrub_sorrel.fpa` (`221,926` B, `cdc65baf7c430996b30c4246079538d4f5b410d5d4d928284fb2381046d0a0e7`) | 2,844 | 3,319 | 1 | 1 | 1 | `[-0.186..0.166, -0.001..0.057, -0.124..0.023]` |
| `coastal_jet_f15` | aircraft | `/Users/xmacbookm5/Projects/suprasurfer/assets/aircraft/f-15j_japan.glb` | `coastal_jet_f15.fpa` (`719,802` B, `4c193ecd44c42512213bafd799c8afd2dcd017bda1576332e4844762b31c786e`) | 10,584 | 3,528 | 1 | 2 | 2 | `[-107.853..106.756, -24.711..38.470, -72.275..72.275]` |
| `coastal_heli_griffon` | aircraft | `/Users/xmacbookm5/Projects/suprasurfer/assets/aircraft/bell_ch-146_griffon.glb` | `coastal_heli_griffon.fpa` (`7,622,746` B, `43f6e67896e9a3ce0be236a204e57dd12bea74a52a004def7fd5f2ba22c38eef`) | 96,867 | 118,580 | 1 | 28 | 26 | `[-10.794..5.549, -2.002..1.729, -6.427..6.427]` |
| `voyager_sniper_rifle` | weapon | `/Users/xmacbookm5/Projects/j3games/xtricky/public/assets/equipment/weapons/modern_sniper_rifle__free_lowpoly.glb` | `voyager_sniper_rifle.fpa` (`1,505,314` B, `d6c1609cfaadb2581a1aaac0bacec524372d9316f2ef3ff61d811e3dcd695c67`) | 19,854 | 19,546 | 1 | 4 | 2 | `[-0.744..0.771, -1.935..3.316, -8.458..8.508]` |
| `voyager_paintball_carbine` | weapon | `/Users/xmacbookm5/Projects/j3games/xtricky/public/assets/equipment/weapons/paintball_gun.glb` | `voyager_paintball_carbine.fpa` (`568,942` B, `86e514d950155ac6c703a1401e53809c965ac05cd715f6d1582132f7f89e5273`) | 7,419 | 7,837 | 1 | 1 | 1 | `[-0.070..0.073, -0.327..0.299, -0.472..0.668]` |
| `voyager_urgi_carbine` | weapon | `/Users/xmacbookm5/Projects/j3games/xtricky/public/assets/equipment/weapons/low-poly_urg-i_socom.glb` | `voyager_urgi_carbine.fpa` (`5,231,322` B, `a382cb6cffadbf4f1906c51ccc58c442ef3a49949a76a10a9928882fde734abb`) | 74,979 | 36,042 | 1 | 11 | 1 | `[-4.433..5.187, -1.719..1.246, -0.432..0.379]` |
| `voyager_benelli_shotgun` | weapon | `/Users/xmacbookm5/Projects/j3games/xtricky/public/assets/equipment/weapons/low-poly_benelli_m4.glb` | `voyager_benelli_shotgun.fpa` (`1,528,406` B, `ec27e8cdb9898e17a75fd552c285cbdc582fa9ae80d026a64cc34cd3bbd4a25a`) | 21,878 | 10,673 | 1 | 8 | 0 | `[-5.105..5.072, -1.495..0.553, -0.215..0.335]` |
| `voyager_mp7_smg` | weapon | `/Users/xmacbookm5/Projects/j3games/xtricky/public/assets/equipment/weapons/low-poly_hk_mp7_a1.glb` | `voyager_mp7_smg.fpa` (`2,592,682` B, `50bb482b083839fb935ead4e8fc52106aa1c4320e2283bd33b55a2b2a50aebf9`) | 37,132 | 18,010 | 1 | 5 | 0 | `[-2.083..4.509, -1.319..0.973, -0.255..0.243]` |
| `voyager_rpg7_launcher` | weapon | `/Users/xmacbookm5/Projects/j3games/xtricky/public/assets/equipment/weapons/rpg_7__free_model.glb` | `voyager_rpg7_launcher.fpa` (`1,032,178` B, `c6a460e3b716a7b3a8356777cb05238a3c5d448551e327dc17c02d0e75329643`) | 13,577 | 13,594 | 1 | 6 | 6 | `[-0.079..0.134, -0.148..0.274, -0.407..0.894]` |
| `skate3_carbon_skateboard` | sport | `/Users/xmacbookm5/Projects/j3games/xtricky/public/assets/summer/equipment/carbon_skateboard.glb` | `skate3_carbon_skateboard.fpa` (`860,258` B, `e26e9b907631c9be214386dd1ccb2e8cf31ac8c763f3b0b7b0cd59736689404b`) | 11,107 | 12,440 | 1 | 7 | 7 | `[-320.142..338.876, -114.217..8.404, -87.757..94.019]` |
| `skate3_longboard` | sport | `/Users/xmacbookm5/Projects/j3games/xtricky/public/assets/summer/equipment/longboard.glb` | `skate3_longboard.fpa` (`872,666` B, `4ecf6b6cac2886719e024bfb1def5ba9044cb688b149141a46ab2b84cfc1b482`) | 11,144 | 13,280 | 1 | 2 | 2 | `[-218.815..59.979, -42.887..37.571, -247.687..247.687]` |
| `xtricky_snowboard` | sport | `/Users/xmacbookm5/Projects/j3games/xtricky/public/assets/summer/equipment/sulkakoskis_snowboard.glb` | `xtricky_snowboard.fpa` (`19,085,478` B, `31e1d3c912df288cde15c51693ad5d4c0ac3a625cb3271201ffa594fcd4c3802`) | 280,661 | 93,591 | 1 | 1 | 1 | `[-4.802..4.056, -6.775..7.040, -1.127..0.283]` |
| `city_dodge_challenger` | vehicle | `/Users/xmacbookm5/Projects/j3games/3jse/basemodels/dodge_challenger.glb` | `city_dodge_challenger.fpa` (`731,178` B, `446eea63d41a517f4d7575c1434e66e1be7be88976d7c79ef2ba83e85b173ecf`) | 9,148 | 12,134 | 1 | 3 | 3 | `[-3.148..3.148, -0.029..4.207, -7.454..7.744]` |
| `city_bmw1m` | vehicle | `/Users/xmacbookm5/Projects/j3games/3jse/basemodels/bmw1m.glb` | `city_bmw1m.fpa` (`6,683,858` B, `249e9d7f13246845c735d0f79d2d5c1b3fd7dcfc65ff641fe889b94f805c225d`) | 85,570 | 100,582 | 1 | 40 | 32 | `[-1.150..1.150, -0.000..1.660, -2.654..2.447]` |
| `city_guntruck` | vehicle | `/Users/xmacbookm5/Projects/j3games/3jse/basemodels/guntruck.glb` | `city_guntruck.fpa` (`749,090` B, `d8c5fd6cb3406a0391920aa1d3916aa38dd61e08986bb6a48969aea29a066a82`) | 9,560 | 11,430 | 1 | 2 | 2 | `[-1.243..1.266, 0.000..2.332, -2.931..2.853]` |
| `city_future_motorbike` | vehicle | `/Users/xmacbookm5/Projects/j3games/xtricky/public/assets/equipment/vehicles/future_motorbike.glb` | `city_future_motorbike.fpa` (`8,042,518` B, `2f2d67678ca7a6fbc5f0791c5d35cdb741b0214937720fe0f446d2d90020732e`) | 96,525 | 155,401 | 1 | 4 | 4 | `[-89.634..67.209, -3.661..176.034, -238.133..263.777]` |
| `voyager_nighthawk_drone` | drone | `/Users/xmacbookm5/Projects/j3games/xmetaspace/metaspace/stormbridge/assets/drone_nighthawk.glb` | `voyager_nighthawk_drone.fpa` (`1,295,090` B, `500cb52a84e71ce07fd165e140a6801ca6571835922129a1de952843fe3b1495`) | 18,520 | 9,140 | 1 | 7 | 0 | `[-2.567..2.567, -1.209..1.279, -4.616..2.609]` |
| `voyager_proximity_mine` | weapon | `/Users/xmacbookm5/Projects/j3games/xmetaspace/metaspace/stormbridge/assets/prop_weapon_mine.glb` | `voyager_proximity_mine.fpa` (`100,810` B, `994180c77bfbb3574bef360ef214266cd43049efa015d1f1e960d014aeae8d41`) | 1,440 | 712 | 1 | 4 | 0 | `[-1.146..1.146, -0.035..0.715, -1.146..1.146]` |

- **Cleanly skipped / reported (without panic):**
  - `island_palm_tree` (`island_tree_01.glb`): unsupported required extension `KHR_texture_transform`
  - `city_sportscar` (`sportscar.glb`): unsupported required extension `EXT_texture_webp`
  - `surf_anims_library` (`surf_anims.glb`): animation-only library containing 0 triangle mesh primitives
  - `tesana_sniper_fp_meshopt` (`sniper_fp.glb`): unsupported required extension `EXT_meshopt_compression`
- **Verifier commands (passed 2026-12-16):**
  - `CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo clippy -p foreplay-assets --example cook_fernbank_extras -- -D warnings` (0 errors, 0 warnings)
  - `CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo run -p foreplay-assets --example cook_fernbank_extras` (41/41 cooked `.fpa` + 130 albedo textures verified on disk via `decode_and_verify_fpskin01` + SHA-256; 4 unsupported/non-mesh GLBs cleanly skipped; F-01/F-03 `.fpa` files verified byte-identical)
  - `CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo test -p foreplay-assets -- fernbank` (18/18 passed)

## Remaining asset groups (reconciled into `F-01`–`F-08`)

| Group | Mapped Track F ID | Scope (from the source index) | Status |
| :--- | :--- | :--- | :--- |
| Environment and levels | **F-08** | Maps, landscape, world partitions, foliage, sky/climate resources | **verified** |
| Props and interactables | **F-08** | Static meshes, items, equipment, pickups, signs | **verified** |
| Materials and textures | **F-04** | `Material`, `MaterialInstanceConstant`, `Texture2D` | **verified** |
| Audio | **F-05** | `SoundWave`, voices, music, surface audio | **verified** |
| Animation | **F-02** / **F-03** | `AnimSequence`, `AnimMontage`, resident & player locomotion clips | **verified** |
| UI | **F-06** | `WidgetBlueprint`, icons, fonts, menus | **verified** |
| VFX and video | **F-07** | Niagara/particle assets, water/waterfall VFX | **verified** |
| Data/tables | Track H / `foreplay-sim` | Item/recipe/quest/tuning data — schema-driven Rust/ECS systems (not binary assets) | **verified** |

## Candidate tooling

- Hair-bearing character grooms: [mesh-2-hair evaluation and usage guide](mesh-2-hair.md) — external MIT authoring tool, not yet used for any asset row.

## Rules for updating this register

- One row per source asset or coherent asset group; split a row when its parts
  become independently convertible.
- Never mark a row verified from a Hyper source-reader check. Use the
  Fernbank-side verifier command and record it.
- Keep the source identity and the Fernbank replacement identity both visible;
  this is the audit trail for the reverse-engineering pass.
- Update `PLAN.md` §12 item statuses in the same change.

## Oxide Starter Cavern and Timber Camp art (2026-12-18)

| Replacement | Source slots and fit | Produced by |
| --- | --- | --- |
| **Split slate** | The Starter Cavern chamber, ledges, rubble pile, and individual cave and camp bank rocks. Uses the live route and fixture clearance for the chamber and placement envelopes for individual rocks. | Original Surface Nets field, layered boulder geometry, and seeded 256² albedo, normal and ORM maps. [Rock generator](../../../crates/foreplay-player/src/oxide_mst_view/rock.rs) |
| **Cabin and workshop** | Timber Camp foundations, walls, roof, stairs, railings, workbenches, garden boxes, and timber storage inside the two gameplay areas. Uses the existing piece anchors. | Original timber and panel geometry, with procedural cedar and garden textures. [Timber kit](../../../crates/foreplay-player/src/oxide_mst_view/timber.rs) |
| **Woodland** | Camp pines and broadleaves at the existing tree placements and scales. | Deterministic botanical branch and canopy meshes with original bark and leaf-spray textures and alpha-tested canopy shadows. [Woodland](../../../crates/foreplay-player/src/oxide_mst_view/woodland.rs) |
| **Neptune shore** | Timber Camp shoreline at the existing island water level. | Neptune v0.2.0 wave and absorption data in a depth-aware native player pass. [Water pass](../../../crates/foreplay-player/src/oxide_mst_view/water.rs) |

The player generates the meshes and textures at runtime. The existing archive
continues to supply the heightfield, collision, and the remaining assets,
including the long curved coastal bank. The swap uses a separate render-only
map with original instance transforms and stable gameplay metadata.
[Scene bindings](../../../crates/foreplay-player/src/oxide_mst_view/scene_art.rs)

**Local verifier receipt, 2026-12-18.** Ran
`OXIDE_MST_CAPTURE_DIR=/tmp/oxide-mst-second-swap CARGO_INCREMENTAL=0 cargo test --offline -p foreplay-player --bin foreplay-player oxide_mst -- --nocapture`
on Apple Metal. Seven tests passed, including cavern clearance, render-only
geometry, unchanged instance transforms, and the cave, cabin and shoreline
captures. The optional local-rig test passed separately. The new cavern
visual mesh measured 41.1 × 10.4 × 45.3 m (X, Y, Z) against the loaded
source mesh's 50.7 × 23.2 × 68.0 m, with the same gameplay collision.

## Oxide island character mounts (2026-12-18)

Local reuse of the SupraSurfer Meshy exports was authorized for this demo.
Redistribution rights remain unverified. The GLBs stay outside git. The
[island loader](../../../crates/foreplay-player/src/oxide_mst_view/character.rs)
uses `OXIDE_CHARACTER_DIR`, then `port_mounts/oxide/characters/`, then the
development directory `$HOME/Projects/suprasurfer/meshy/`. It reads embedded
albedo, weights and inverse binds directly. Oxide uses the locally mounted
Hyper rewrite's relaxed idle, walk, run, sprint, takeoff, fall and land
sequences. It aligns the limbs' reference poses before applying the
source's rotations. Controller speed drives the gait clock, and controller
contact drives the jump and landing blends. When these clips are missing,
walk and run use the local Fernbank motion mount or procedural poses.
`OXIDE_MOTION_DIR` can point at an alternate Fernbank motion mount.

| Island slot | Local GLB | SHA-256 |
| --- | --- | --- |
| Echo → Casual | `Casual Woman Rigged.glb` | `88ee4560a39d1079d96e27e696dd746c6788e7628d646ecea68e2e5baf009d1b` |
| Quinn → Athletic | `Athletic Man Rigged.glb` | `3798cb583f03aaada45c6c0b0938c22015a68ee9e9b5260b6ef389b847a61747` |
| Andreas → floral shirt | `Meshy_AI_Andreas_Xirtus_Rigged_20261111_animated_mixamo_All_animation.glb` | `2c10ff514d2f6989292f077b035824252e6b937888c960c7cb29740225593bfd` |
| Khaimera → optional giant | `Hawaiian Shirt Man Rig.glb` | `d093dea7cf3aadd8879dec322d7689f099a63b11c877fb87d94409198f46c082` |

Andreas is the default playable traveler. The rig can be mounted with
`OXIDE_ANDREAS_GLB` or as `andreas-floral.glb` in the character mount. The
development checkout also locates the named export under `$HOME/Projects`.
LAN pose snapshots identify the look separately from the player's survival
identity. Both clients sample the same pose roles on the selected rig.

The selected traveler keeps the same skin across the island. Giant eligibility
uses the original spawn home in Starter Cavern or Timber Camp. The current
Khaimera spawn at (8, 16, −28) is outside both areas, so this optional skin
is dormant. The loader leaves the existing enemies, collision and menu intact.

**Local verifier receipt, 2026-12-18.** The rebuilt player test binary
`target/debug/deps/foreplay_player-2e8c82b55b13a573 mounted_characters_deform --ignored --nocapture`
passed (1 test, 294 filtered out). It decoded all three GLBs, checked limb
movement and tested the lower foot joint against its reference height over
32 running poses per rig. This covers CPU pose generation. Remote poses,
equipment sockets and in-game visual contact on slopes remain unverified.
To repeat after a rebuild, run
`cargo test --offline -p foreplay-player --bin foreplay-player mounted_characters_deform -- --ignored --nocapture`.

## Oxide LAN and traversal receipt (2026-12-18)

- The Starter Cavern Surface Nets shell now uses open fractures and uneven
  ceiling blocks. Its largest ledges are staggered chipped wedges. The measured
  render bounds are 41.4 × 11.4 × 45.2 m (X, Y, Z).
- The SupraSurfer travelers use the Fernbank gait clips with blended walk and
  run, and controller-driven takeoff, fall and landing poses. Local motion has
  acceleration, buffered jump and a short grace period at ledges.
- The Oxide MST v0.1.0 host runs inventory, harvesting, supplies, plots and
  workbench queues on the existing scene anchors. Two independent UDP peers
  each received both players in their native `MstClient` mirrors. The host
  delivered four crafted planks only to the requester, the shared chest seed
  stack transferred once, and planting consumed one seed. The test drove
  walk and sprint in the first client and drew the same jump from both views.
  The first traveler rose 1.38 m and landed on the mounted collider.
- `OXIDE_MST_CAPTURE_DIR=/tmp/oxide-mst-lan-verified CARGO_INCREMENTAL=0 cargo test --offline -p foreplay-player --bin foreplay-player oxide_mst -- --include-ignored --nocapture`
  passed all nine tests. The player was subsequently rebuilt after the pause
  networking fix, and its normal `--oxide-host` entry point bound on loopback.
  [LAN commands and reference provenance](oxide-mst-asset-swap-report.md)

## Timber Camp woodland materials

The imported MST pine twig cache uses `textures/109.png` with alpha fixed at
255 across the sheet. Both twig material variants have alpha masking disabled.
The earlier Rust comparison therefore showed a different foliage presentation
from the Unreal material. The Oxide art uses original, masked needle sprays
with four seeded atlas variants, deeper layered branch pads, bark relief and
normal mapping, and restrained sunlight transmission. The fuller crowns take
their cue from Fernbank Island's Dryad-derived conifers. The replacement
extends across the bank and ridge visible from camp. [Woodland generator](../../../crates/foreplay-player/src/oxide_mst_view/woodland.rs)

**Local verifier receipt, 2026-12-18.**
`OXIDE_MST_CAPTURE_DIR=/tmp/oxide-hyper-gaits CARGO_INCREMENTAL=0 cargo test --offline -p foreplay-player --bin foreplay-player oxide_mst -- --include-ignored --nocapture`
passed 11 tests. The pose check sampled the relaxed idle through its full
cycle, checked gait seams on the mounted rigs, and covered takeoff, fall,
and landing. Two loopback clients saw the same 1.38 m jump. Metal captures
show Andreas at the cabin and the updated forest across the inlet.

## Timber Camp environment polish

- The cabin, porch and workshop use an original 512² cedar material. Periodic
  grain, warped knots, checking, chalked wood and weathered roof shakes have
  separate color, tangent-space normals and roughness or occlusion channels.
  Board grain follows the long axis of each piece. Original chamfers and
  staggered joints give the siding and railings their edge detail. The forge and
  smelter reuse the procedural slate with new blackened iron fittings.
  [Timber kit](../../../crates/foreplay-player/src/oxide_mst_view/timber.rs)
- Timber Camp uses the shared biome patch sampler with a local heightfield,
  a reserved cabin footprint and a clear approach. Original grass, rush and
  fern geometry lives in one render-only mesh. The terrain material adds
  irregular moss and a damp transition along the waterline.
  [Understory](../../../crates/foreplay-player/src/oxide_mst_view/groundcover.rs)
  [Electric Dreams design evidence](../electric-dreams-env/biome.md)
- Neptune uses the existing opaque depth snapshot for short bank reflections
  and refraction, with shallow caustics and scattered foam along the waterline.
  [Neptune pass](../../../crates/foreplay-player/src/oxide_mst_view/water.rs)
  [Fluid Flux water reference](https://imaginaryblend.com/2021/09/26/fluid-flux/)
- The long coastal-cliff instance near Timber Camp uses a new eroded
  sandstone surface fitted to its surveyed footprint and elevations. The
  oversized moss-rock instances use separately fitted outcrops and
  metre-scale texture sampling. The beach uses original mineral-grain color
  and normal maps, with subdued
  dry-to-damp roughness and an unaltered gameplay collider.
  [Shoreline art](../../../crates/foreplay-player/src/oxide_mst_view/shoreline.rs)

**Local verifier receipt, 2026-12-18.** The native build passed. The
Oxide player and library test filters passed 12 and 24 tests respectively,
including Metal captures at the camp and waterline, native item icons,
and the two-client crafting and jump scenario. The source archive receipts
and remaining player coverage are in the [MST coverage audit](oxide-mst-coverage.md).

## Oxide construction and fishing replacements (2026-12-18)

- The wheel uses the original cedar build kit and its procedural albedo, normal
  and roughness maps. The dock informs its sun-faded palette, uneven courses,
  staggered offcuts and chamfered edges. It fits the footprint and socket anchors from the MST rows
  for foundation, wall, doorway, ceiling, ramp, roof, workbench and campfire
  (mesh IDs 163, 168, 169, 162, 167, 166, 117 and 108). Generator SHA-256
  `2c7ec782c2a59947f57b583e16552615533f26cda0a3e004518fad7562f6722a`.
  [Timber kit](../../../crates/foreplay-player/src/oxide_mst_view/timber.rs)
- The held rod, line, float and catch geometry are generated by Oxide. The
  reference roles are `SM_Fishing_Rod`, the bobber and the fish-item display.
  Both clients use the same catch metadata from the host. Generator SHA-256
  `a06aaf8d699ebd0d6514eadea6ce58210558bf769c83fe15061aa3f3e702546c`.
  [Fishing art](../../../crates/foreplay-player/src/oxide_mst_view/activity_art.rs)
- The authored level and collision fixtures still come from the mounted
  scene archive. The [Multiplayer showcase](oxide-mst-coverage.md#two-client-showcase)
  records the client commands and the capture gate.

The dock-inspired kit passed the timber fit and determinism check and the full
14-test Oxide scene gate on Apple Metal. Both LAN clients rendered the same
foundation and snapped wall and received the same Silver Sardine catch event.
The angler's pack alone received the fish and the campfire converted it to
cooked fish during the same session.

## Oxide hosted giant

- The island giant uses the existing owned Hawaiian donor from
  `suprasurfer/meshy/Hawaiian Shirt Man Rig.glb`. Source SHA-256
  `d093dea7cf3aadd8879dec322d7689f099a63b11c877fb87d94409198f46c082`.
  Oxide mounts this actor by its encounter archetype.
- The character renderer retargets the mounted fist strike, front hit reaction,
  and rightward fall onto the Hawaiian, Andreas, Casual and Athletic rigs.
  The existing locomotion remains the base pose. The host supplies strike,
  hit and fall phase to the giant and shared action cues to the travelers.
  The mounted rig regression checks authored motion and stable ground contact.
  [Character rig and retargeting](../../../crates/foreplay-player/src/oxide_mst_view/character.rs)

## Oxide cavern and crafting camp environment revision (2026-12-18)

- Starter Cavern uses a revised procedural Surface Nets shell and fractured
  wedge kit. Its slate and dry scree maps are generated by Rust using the
  existing seeded surface functions. The island collision still uses the
  mounted scene. The standalone rock verifier passed the six landmark
  clearance probes, the finite mesh and material-section checks, and the
  texture-channel checks. The mesh probe counted 75,652 visual triangles
  and zero collision triangles in the replacement shell.
- Timber Camp reuses the engine's botanical generator and deterministic biome
  scatter. The revision adds differentiated pine crowns, original irregular
  bark relief, shoreline shelf shapes, matte mineral sand and groundcover
  masks from the existing tree, farm and workshop placements. The
  `oxide_mst_headless_metal_renders_cave_menu_and_island` gate passed and
  captured the integrated result at the original camera poses.
- Four view-only shorebirds reuse the Fernbank two-joint flap timing and
  have original faceted bodies and individually shaped flight feathers. A
  standalone verifier observed 912 finite staged vertices, deterministic
  output at a fixed time, wing and flight motion between samples, and
  zero staged vertices at Giant's Clearing.
  [Shorebird mesh and animation](../../../crates/foreplay-player/src/oxide_mst_view/ambient_wildlife.rs)
- The [environment art brief](oxide-mst-environment-art.md) contains the
  scene scale, shot list, render verification and the Fernbank wildlife audit.

## Oxide Hunting Blade

- Original Oxide-authored geometry and materials stage a beveled steel blade,
  brass guard and wrapped grip at the posed right hand of each traveler. The
  held model has no extracted asset dependency. The authoritative entitlement
  uses the pinned Oxide catalog row `Basic_Iron_Dagger`. The two-client
  Metal capture verified the held model during Forester's strike, and the
  host-restart test verified the blade is retained.
  [Held blade mesh](../../../crates/foreplay-player/src/oxide_mst_view/blade_art.rs)
  [Two-client showcase](oxide-mst-coverage.md#two-client-showcase)

## Oxide rock and water refinement

- The second cave pass uses a denser procedural slate shell and an original
  matte stone material for imported tunnel sections whose packed masks
  appeared as emissive color. The geometry probe counted 97,156 render
  triangles and verified the six existing clearance landmarks.
- Shoreline relief, sandstone textures, and pine crown shading are generated
  in Rust. The Neptune pass uses analytic ripples and depth-based optics on
  the island basin. The [environment review criteria](oxide-mst-environment-art.md)
  record the intended crystal, skylight, and terrain improvements.

## Oxide cavern gravel and quartz

- One original render-only dressing mesh adds 3,199 embedded pebbles and 51
  faceted quartz crystals to the Starter Cavern. The drifts follow the
  generated shell's local floor height and leave the mounted collision and
  interaction locations intact. Quartz uses three authored cyan accent lights
  in the island's art map.
- Rust generates 512² scree albedo, height-derived normals, and cavity and
  roughness channels. Gravel and quartz use original seeded material maps.
  The standalone generator gate passed 13 checks, measured 90,490 additional
  render triangles in two material sections, and verified zero collision
  triangles, finite normalized normals, and geometry close to the floor.
  [Cavern detailing](../../../crates/foreplay-player/src/oxide_mst_view/rock_detail.rs)

## Oxide cavern and woodland surface pass

- Original slate now uses continuous plate transitions across the cavern vault
  and 512² maps with metre-scaled relief normals, fracture occlusion, and dry
  and damp roughness variation. Warped angular scree mixes soil, chips, and
  irregular pebble forms. The scoped cave gate passed 13 checks. It measured
  93,776 shell triangles and 92,618 dressing triangles for 3,275 embedded
  pebbles and 51 quartz crystals. All six gallery landmarks cleared and the
  generated meshes carried zero collision triangles.
  [Slate shell](../../../crates/foreplay-player/src/oxide_mst_view/rock.rs)
  [Gravel and quartz](../../../crates/foreplay-player/src/oxide_mst_view/rock_detail.rs)
- The original woodland uses the existing botanical trunk-flare generator
  with 512² seeded bark color and normal maps. A new generated litter material
  shades terrain-aligned leaf shapes that gather under the trees and thin
  along the cabin trail. Two scoped forest checks passed. On the mounted
  Timber Camp heightfield, the litter used 7,536 upward-facing triangles for
  1,256 leaf shapes in one additional material section, with sampled vertices
  within 5.2 cm of the terrain.
  [Woodland](../../../crates/foreplay-player/src/oxide_mst_view/woodland.rs)
  [Cabin groundcover](../../../crates/foreplay-player/src/oxide_mst_view/groundcover.rs)

## Oxide waterfall and inlet surface pass

- Four rocks at the waterfall use original procedural sandstone surfaces
  fitted to the placed footprints. Each visual mesh uses its instance scale
  for surface density. The 512² color, relief normal, and roughness maps are
  generated in Rust. The installed collision and placements still govern
  traversal.
  [Shoreline surfaces](../../../crates/foreplay-player/src/oxide_mst_view/shoreline.rs)
- The eight authored chute profiles use Neptune's released renderer. Crest,
  fall and impact positions follow the island bed and plunge apron. Neptune
  integrates depth-aware mist from bounded original impact emitters.
  [Waterfall profiles](../../../crates/foreplay-player/src/oxide_mst_view/waterfall.rs)
- Two ambient shoals assemble from original fish silhouettes and tail motion.
  The same Neptune bathymetry sample used for swimming and fishing limits
  the shoals to submerged space.
  [Ambient wildlife](../../../crates/foreplay-player/src/oxide_mst_view/ambient_wildlife.rs)

## Oxide Threadline and Flora trial

- Timber Camp uses Threadline's CC0 forest-ground and mud-and-leaf scans at
  world scale. A slope and trail-distance blend separates the worn tread
  from the leaf-covered shoulders. The mounted heightfield supplies both
  the terrain mesh and ground contact.
- Trail shoulders carry seven small render-only stones from Threadline's
  `WeatheredRock` generator at `4ec4a74`. Its mineral and deposition
  weights drive the two-scale rock scan and moss, with the scan also used
  on Timber Camp's large outcrops. The brown falls rocks retain their
  existing meshes and materials.
- Oxide uses Flora's growth recipes, seeded branches and ranked leaf
  placements from `1532db3`. The placed forest fits the installed tree
  footprint and uses the shared scanned bark and Oxide's cutout materials.
  Oxide draws these meshes through its existing renderer. Flora's native
  culling, impostors, and seasonal renderer can be evaluated independently.
  [Tree adapter](../../../crates/foreplay-player/src/oxide_mst_view/woodland.rs) ·
  [Threadline surfaces](../../../crates/foreplay-player/src/oxide_mst_view/threadline_art.rs) ·
  [Scan provenance](../../../templates/coastal-materials/attribution.json)
- The final Metal capture used the same player station, heading and FOV for
  each first- and third-person pair. All 35 Oxide tests and the three Flora
  growth and shader tests passed.

## Oxide Matsynth surfaces

- The initial Threadline trial used Matsynth's fitted `forest_floor`, `bark`,
  `rock_face`, and `mud_leaves` presets from `c94dc05`. Each map set
  bakes at 1024² with seed 7 and is cached for the player process. Oxide
  uses the generated albedo, OpenGL normals, and roughness through its
  existing surface projections and Timber Camp blend.
- Poly Haven CC0 scans supply the A/B fitting references. The cascade
  rocks use the approved brown procedural sandstone treatment.
  [Matsynth adapter](../../../crates/foreplay-player/src/oxide_mst_view/threadline_art.rs) ·
  [Reference provenance](../../../templates/coastal-materials/attribution.json)
- The Matsynth determinism and tiling test and the Oxide Metal scene test
  passed. Native Timber Camp captures compare the scan and Matsynth builds
  at the same first- and third-person camera stations.
- The local rock preview uses fewer, shorter and shallower joints to
  open up the Timber Camp rock faces. The lit material and matched
  first-person renders show the reduced crack density. Matsynth's
  deterministic tiling test and the Oxide Metal scene test passed.
  [Fracture feedback on Foreplay issue #6](https://github.com/xirtus/Foreplay/issues/6#issuecomment-7853623154)
- Oxide and the verifier now share the standalone Matsynth pin
  `c78940f` for the V-shaped joint trial. The older full-fracture and
  sparse previews are available as 1K albedo, OpenGL normal, roughness,
  and height maps under `port_mounts/oxide-matsynth/`. Each bake has
  its seed and SHA-256 manifest.
- Set `OXIDE_ROCK_MATERIAL_DIR` to `port_mounts/oxide-matsynth/rock-face-fractured`
  or `port_mounts/oxide-matsynth/rock-face-sparse` to select a saved bake.
  Use `templates/coastal-materials` for the Poly Haven scan shown on the
  left of the original review. This option applies to the Timber Camp
  rock material. [Matsynth PR 1](https://github.com/xirtus/Matsynth/pull/1)
- The native Oxide Metal scene gate passed with the PR pin and with both
  the archived full-fracture override and the Poly Haven JPG override.
  The first- and third-person A/B captures use one build with only the rock
  maps changed. The scan still shows broader mineral patches and fewer
  closed fracture loops on the Timber Camp outcrop.

## Native island terrain and cascade review

The native `fernbank_island` executable uses the repo's procedural dry
escarpment profile, RockForge outcrops, Dryad conifer meshes, and a shared
waterfall ribbon profile in its native and Rays House views. The Timber Camp
rock and waterfall screenshots supplied by the user are art references. This
pass uses shared generators and existing game assets. The bridge, bed and wet
support retain their prior native terrain queries and test results.

The native suite passed 29 cases, its six-mode replay retained digest
`0xfb5a4b0bfb49c6c1`, and the Rays House capture passed M1 through M3 on Apple
Metal. See [the capture and verification receipt](../../design/foreplay-road-tool-evidence/fernbank-polish/verification.txt)
and [matched views](../../design/foreplay-road-tool-review.html#fernbank-polish).

## Causeway coastal planting

The optional native paved reach uses the existing SupraSurfer wet-coast
planting reference. Its broadleaf forms are individual bark-and-leaf pairs
`_c` and `_d` from
`assets/vegetation/polyhaven/pachira_aquatica_01.glb` in SupraSurfer.
The source manifest records the Poly Haven CC0 1.0 license and the existing
`tools/thin-plant.py` cook. The observed donor SHA-256 is
`7433933bcc39bc60c7dd78cb897dc0ad577198792c55bb370b85eb6c90e2cda2`.
The native importer retains the donors' 5,199 and 9,462 triangles,
respectively. It converts sampled embedded albedo from sRGB to native linear
vertex color and retains glTF material factors. The original donor remains a
local mount. Set `FP_FERNBANK_PACHIRA_GLB` to override the source path.
[Poly Haven source asset](https://polyhaven.com/a/pachira_aquatica_01)

The native adapter uses the current Flora fern recipe and its authored
signed-distance frond outline for local fern colonies. It keeps the mown
verge clear, uses the paved support where its grading reaches a plant
root, and uses lake or river stage to reject wet sites. The change is
restricted to the Causeway scene. These static meshes use Fernbank's
existing native material and shadow path. The full streamed Flora GPU
instance and wind path remains a separate integration.
[Native coastal planting](../../../crates/foreplay-player/src/bin/fernbank_island/coastal_flora.rs)

## Causeway Coast native showcase assets

The native Causeway Coast launcher mounts the Xtricky forest-green Cherokee from
`xmetaspace` commit `4c1e0cbc`. The model was assembled by the original
`xtricky/mtsummer/src/vehicles/vehicle-library.js` pipeline from
[4x4builder](https://github.com/theshanergy/4x4builder). The local
`causeway-fernbank-showcase/assets/causeway-coast/cherokee.glb` carries the MIT
license of Andreas Xirtus and Shanergy and has SHA-256
`5fbf8cf5ca69522970636fa8019879aec196235f6468243d78ed569f4c0c99b1`.
The native importer turns the source +Z nose to the vehicle rig's −Z forward
axis, keeps the original finish channels, and fits the visual tire floor to
the loaded wheel contacts. The native asset and drive tests checked the front
lenses, forward throttle, chase camera alignment, and ground pivot.

The local showcase also carries three generated 1024² MatSynth paving layers
with CC0 source scans from Poly Haven. The recipes fit the highway to
[Asphalt 03](https://polyhaven.com/a/asphalt_03), the freeway to
[Concrete Floor 02](https://polyhaven.com/a/concrete_floor_02), and the
country road to [Road Damaged](https://polyhaven.com/a/road_damaged).
The bundle records the source checksum, texture-channel packing, exact
MatSynth revision and bake receipts in `assets/causeway-coast/paving/`.

## Causeway Showcase Habana driving asset

The Causeway Showcase launcher mounts the local RainGame Habana sedan exported
by `j3games/raingame/tools/sedan.py`. The original `public/sedan.glb`
has SHA-256
`4af58cc26c9f7c69fe84a026052ae63cb159a70f0fc0c48994c73d0ff8913a83`.
`FERNBANK_RAINGAME_SEDAN_GLB` selects the donor. The MIT Cherokee is the
modular fallback. The local bundle records the donor export and generator in
`assets/causeway-coast/DRIVING-VEHICLE.md`.

The importer retains all 72,068 sedan triangles across one body and four wheel
meshes. The native mount test checks axle alignment, wheel radii and ground
datum for both donors. The packaged `--causeway-driving-review` exercised
both steering directions with all four tires seated in the final frame.
