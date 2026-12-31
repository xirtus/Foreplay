# Ecosystem Map — `starlight-kotor`

| Capability | In-House Invention / Crate Leveraged | License | Status |
|---|---|---|---|
| KOTOR I/II cRPG Core (`TwoDaTable`, `CinematicDlgSession`, `D20CombatRoundQueue`, `IceHackingGrid`, `DualAxisAlignment`, `CompanionInfluenceMatrix`, `DualCombatController`, `WorkbenchBreakdownTable`, `FmodAreaPackage`, `DisplayNameTable`) | `foreplay-rpg` (`kotor_immersive`, `kotor_modules`, `factory_waves`) | `MPL-2.0` | Live |
| Scene IR & Native Player (`120 Hz` headless hydration) | `foreplay-ir` + `foreplay-player` | `MPL-2.0` | Live |
| Procedural Ship Architecture (`HalfEdgeMesh`, `SopDag`, bevel/extrude/mirror) | `foreplay-polyamour` | `MPL-2.0` | Live |
| Procedural Worlds, Rivers, Waterfalls, Rocks, Flora, Surface Grip | `foreplay-core::{pcg_biome_assemblies, causal_field, rock_forge, pcg_botanical_tree}` + `neptune v0.3.0` | `MPL-2.0` | Live |
| Shooting / Ballistics (120 Hz, single-delivery hits, ricochet, rewind) | `foreplay-fps::sisko_bridge` (`sisko-core v0.1.0` pinned) | `MPL-2.0` | Live |
| Unified Biped Animation, 2-hand IK, ARKit-52, Instinct `.fipack` | `foreplay-core::shared_anim` + `foreplay-assets::OwnSkinRetargeter` | `MPL-2.0` | Live |
| Human Leads (0 Meshy credits) | Genny / `foreplay-persona` / `super-persona` / `hair` | `MPL-2.0` | Live (routed in `runtime_bridge.rs`) |
| Music Conductor & Portal Room Acoustics | `foreplay-audio::harmonix_gameplay_volumes` | `MPL-2.0` | Wiring in S3 |
| Native Metal/wgpu 3D Visual Capture | `wgpu 30` + `foreplay-assets::load_glb_or_gltf_bytes` + `foreplay-polyamour` | `MPL-2.0` | Wiring in S4 |
| Approved Hero Meshy Models (65 cr spent) | `platinum_dove_exterior.glb`, `dobrai_boss_ue5.glb`, `Meshy_AI_Crimson_Sasquatch_20261231_animate.glb` | Local/Verified | Validated |
