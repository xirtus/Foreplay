# Foreplay Moore's RPG — Clean-Room Open-World Medieval RPG Template (`Tier 0` Scaffold)

A lightweight, **`MPL-2.0`** Tier 0 tuning and schema scaffold capturing the signature subsystems of `MooreSRPGTemplate` (UE 5.8) in Foreplay's native Rust / Bevy `0.20` / WGSL architecture:
- **PoseSearch Motion Matching** (`foreplay-core::ik_motion` + `anim_tree`) replacing 4× duplicated Male/Female/MetaHuman AnimBPs.
- **CelestialVault & WorldClock** (`foreplay-render` physically based atmospheric sky + Julian ephemeris, lunar phase `MoonAge`, starfield catalog, and diurnal temperature curves).
- **Radial Lockpicking Minigame** (Skyrim-style tension-wrench + tumbler sweet-spot physics & break durability).
- **Dynamic 3D Books** (diegetic page-turning state machine + `cosmic-text` procedural page rasterization).
- **Universal Water Integration** (`foreplay-render::water` Gerstner lake/river cascades, river-to-lake transition blending, Jerlov optics, and buoyancy).

> **Zero Binary Asset Duplication:** This Tier 0 template contains pure JSON/Markdown configuration only — zero `.uasset`, `.umap`, or proprietary media binaries are copied into git.

---

## 1. Subsystem Mapping

| Moore's RPG Feature | Foreplay Crate (`MPL-2.0`) | Config Section in `moores_tuning.json` |
| :--- | :--- | :--- |
| `PoseSearch` + 61 BlendSpaces + 6 `ANS_*` | `foreplay-core::ik_motion`, `foreplay-core::anim_tree` | `pose_search` |
| `CelestialVaultDaySequenceActor` + `DateActor` | `foreplay-render::pbr_gi` (+ Wave 5 `celestial_sky`) | `celestial_vault` |
| `Lockpicking_Minigame` (`E_Lock_Difficulties`) | `foreplay-rpg` + `foreplay-core` | `lockpicking` |
| `Dynamic_Books` (`CRT_Flipping_Page_Class`, `ST_Books`) | `foreplay-core::text_server`, `foreplay-core::ui_layout` | `dynamic_books` |
| `WaterBodyLake` / `WaterBodyRiver` / `GerstnerWaves_Lake1` | `foreplay-render::water` | `water` |
| 14 `IMC_*` Contexts & 77 `IA_*` Actions | `foreplay-platform::input_map` | `input_context_stack` |

---

## 2. Quickstart Verification

```bash
python3 -m json.tool templates/moores-rpg/moores_tuning.json > /dev/null
cargo test -p foreplay-rpg -p foreplay-ai -p foreplay-render
```
