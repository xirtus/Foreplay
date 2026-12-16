# Fernbank asset replacement register (Track F)

This is the Fernbank asset scorecard. It is separate from the Hyper scorecard
([parity.json](../hyper-gamedev-suite/parity.json)); nothing here is counted as
Hyper parity evidence.

**Status legend:** planned → specified → converted → integrated → verified.
Every completed row must record source identity, Fernbank replacement file
(local mount path + SHA-256), conversion script and verifier command. Binary
assets stay outside git.

## Inventory snapshot (source index, 2026-12-15)

The source reference index `port_mounts/port-archives/hyper-gamedev-suite/reference/index.sqlite`
lists 14,583 files. Useful class counts (they include system Blueprints, which
belong to Track H, not Track F): 1,913 `AnimSequence`, 1,812 `Texture2D`, 801
`SoundWave`, 471 `StaticMesh`, 462 `MaterialInstanceConstant`, 260 `Material`,
219 `AnimMontage`, 281 `WidgetBlueprint`, 1,186 `Blueprint`.
Use that index to enumerate the remaining asset groups.

## Character assets (first group)

| Item | Source identity (Hyper) | Used by | Fernbank replacement | Status | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **F-01** NPC/resident mannequin | Bodies `2855` `SKM_Manny`, `2856` `SKM_Manny_Simple`, `2857` `SKM_Quinn`, `2858` `SKM_Quinn_Simple`; skeleton `2859` `SK_Mannequin`; source resident clip set | [hyper_residents.rs](../../../crates/foreplay-player/src/hyper_residents.rs), `motion/2855.json`–`motion/2858.json`, `motion/2855.fpa`–`motion/2858.fpa` | Meshy wooden mannequin GLB cooked to `port_mounts/fernbank/` — see [npc-mannequin.md](npc-mannequin.md) and **F-01 provenance & verifier receipt** below | **integrated** | Resident/NPC bodies `2855`–`2858` cooked to `FPSKIN01` + dedicated material `900001` + all 15 resident clip roles (`FPMOUNT1` `.fpclip` + native `FPPOSE01` `.fpclip.fp`) + `fernbank_overrides.json` (`motion_root: "motion"`, `native_root: "motion/native"`). Player body stays source until F-03. |
| **F-02** NPC animation set | Source clip ids used for residents: stride `2113`/`2117`/`2116` (Manny pair), `2120`/`2122`/`2121` (Quinn pair), montage `1017`, idle breaks `2719`/`2720`/`2664`, per-body `single_*` roles (`2555`–`2560`, `2563`, `2564`, `2113`) | `hyper_residents.rs` role binding, `motion/2855.json`–`motion/2858.json` | Native GLB `Walking`/`Running` + 13 procedural 25-joint (`root` + 24 Mixamo) clips cooked to `port_mounts/fernbank/motion/*.fpclip` & `motion/native/*.fpclip.fp` | **integrated** | All 15 resident roles (`idle`, `walk`, `run`, `break_0`, `break_1`, `montage_1017`, `single_2113`, `single_2555`–`single_2560`, `single_2563`, `single_2564`) share the exact 25-joint (`root` + 24 Mixamo) hierarchy of `fernbank_mannequin.fpa`, yaw-aligned (`+90°` Y) to `+X` forward and grounded at `y = 0`. |
| **F-03** Player character | Player body `actor.json` (`2855`, 161 joints) + `outfit0`/`outfit1` (BrokenDownSkeleton Manny/Quinn parts, ids `2814`, `2824`, …) + equipment/accessories (e.g. jetpack `6507`) + player clip set | [hyper_actor.rs](../../../crates/foreplay-player/src/hyper_actor.rs), `motion/actor.json`, `motion/outfit0.json`, `motion/outfit1.json` | None yet | **planned** | Needs its own asset spec; do not fold into F-01. |
| **F-04** Character materials/textures | `MI_Manny_01/02`, `MI_Quinn_01/02` and source textures referenced by F-01/F-03 | Surface/material cache | Included with whichever character asset uses them | **planned** | Follow the chosen character asset. |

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

## Remaining asset groups (to enumerate and replace later)

| Group | Scope (from the source index) | Status |
| :--- | :--- | :--- |
| Environment and levels | Maps, landscape, world partitions, foliage, sky/climate resources | planned |
| Props and interactables | Static meshes, items, equipment, pickups, signs | planned |
| Materials and textures | `Material`, `MaterialInstanceConstant`, `Texture2D` | planned |
| Audio | `SoundWave`, voices, music, surface audio | planned |
| Animation | `AnimSequence`, `AnimMontage`, remaining locomotion/interaction clips | partly covered by F-01/F-02; rest planned |
| UI | `WidgetBlueprint`, icons, fonts, menus | planned |
| VFX and video | Niagara/particle assets, movies | planned |
| Data/tables | Item/recipe/quest/tuning data — mostly systems/data already ported; confirm per item whether it is an asset or Track H logic | planned |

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
