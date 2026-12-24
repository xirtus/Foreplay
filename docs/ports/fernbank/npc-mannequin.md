# F-01 Fernbank NPC mannequin — first remade asset

**Status:** specified, not started. This document records the contract and
open decisions; no conversion or code change has been made for this asset.

## Scope

- **In scope:** the NPC/resident character bodies `2855`–`2858` and the
  animation roles residents use.
- **Out of scope for F-01:** the player character (`actor.json`, `outfit0`,
  `outfit1`, equipment) — that is F-03; and all non-character assets.
- **Track discipline:** the Hyper profile must keep rendering the source
  mannequin. Nothing in F-01 changes Hyper output or Hyper parity evidence.

## Source assets being replaced

Source meshes live under
`Content/Hyper/Locomotion/Chars/Mannequin_UE5/Meshes/` in the supplied
project. Their cached bodies in the port archive are `motion/2855.json`–
`motion/2858.json` and `motion/2855.fpa`–`motion/2858.fpa`; the common
skeleton is `2859` `SK_Mannequin`.

| Body id | Source mesh | Joints | Vertices | Triangles | Materials | Role keys present in the cached body |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| `2855` | `SKM_Manny` | 161 | 48,705 | 92,178 | `2774`, `2775` | `walk`, `run`, `break_0`, `break_1`, `montage_1017`, `single_2555`–`2560`, `2563`, `2564` |
| `2856` | `SKM_Manny_Simple` | 89 | 48,705 | 92,178 | `2774`, `2775` | `walk`, `run`, `break_0`, `break_1`, `montage_1017` |
| `2857` | `SKM_Quinn` | 161 | 46,038 | 87,280 | `2780`, `2781` | `walk`, `run`, `break_0`, `montage_1017` |
| `2858` | `SKM_Quinn_Simple` | 89 | 46,038 | 87,280 | `2780`, `2781` | `walk`, `run`, `break_0`, `montage_1017`, `single_2113` |

Resident placement selects one of these four body ids through
`motion/<id>.json`. The source clip bindings use the stride pair
`2113`/`2117`/`2116` (Manny) and `2120`/`2122`/`2121` (Quinn), montage
`1017`, idle breaks `2719`/`2720`/`2664`, and the per-body `single_*` roles
above. The resident contract is described in the Hyper
[motion mount](../hyper-gamedev-suite/motion-mount.md) notes.

## Candidate Fernbank replacement (verified facts)

Local mount:
`/Users/xmacbookm5/Projects/rustgames/meshy/defaultNPC-manniquin/Meshy_AI_Back_View_of_a_Wooden_Mannequin_20260317_animated_mixamo_All_animation.glb`

- 12,928,356 bytes, SHA-256 `bff0e92fc7d5906404668135420333f68fef30294dd212a108408165c642f8fe`.
- glTF 2.0, generator Khronos glTF Blender I/O v4.0.43.
- 1 mesh (`char1`), 1 material, 1 embedded PNG image, 87,412 vertices,
  146,826 triangles; local AABB roughly 0.56 m wide × 1.70 m tall.
- 1 skin (`Armature`) with 24 `mixamorig:` joints (Hips, Spine chain, Head,
  Neck, arms, hands, legs, feet, `HeadTop_End`).
- 2 animation clips only: `Walking` (1.03 s) and `Running` (0.63 s), 48
  channels each.
- Supplied by the user as the first Fernbank-owned NPC asset. Keep it in the
  local mount; do not commit the binary to git.

## Gaps to close

1. **Rig:** 24 Mixamo joints vs. the source 89/161-joint UE5 mannequin
   bodies. `foreplay-assets::mannequins` has a `RigDialect::Mixamo` resolver
   and an own-skin retargeter (`OwnSkinRetargeter`, see
   `crates/foreplay-assets/src/mannequins.rs`); use that direction rather than
   inventing a new retargeter. Rest-pose and scale alignment need checking.
2. **Animation coverage:** the GLB has only Walk/Run. Residents need idle,
   idle breaks, montage and the per-body `single_*` roles listed above.
   Options: retarget the source roles from the supplied clip set onto the
   Mixamo skeleton, or author replacement clips. Whichever is chosen, the
   Fernbank clip data is derived from the source for the GPL asset and must be
   recorded in [assets.md](assets.md).
3. **Four bodies → one mannequin?** Decide whether all four body ids map to
   the one Meshy mannequin (four source keys → same Fernbank body) or whether
   Fernbank gets variants. This is an asset-design choice, not a system rule.
4. **Cook target:** the renderer consumes `.fpa` caches plus mounted clip
   data (`hyper_actor.rs` / `hyper_residents.rs`). Preferred path is a cook
   step producing the same contract and keying the Meshy body by `2855`–
   `2858`, so logic and the override registry stay unchanged. If the 24-joint
   mixer or the material layout cannot fit that contract, write a short
   design note before adding a new Fernbank character path.
5. **Materials/textures:** map the GLB's embedded PNG/material to the
   Fernbank surface cache; do not reuse source `MI_Manny_*`/`MI_Quinn_*`
   instances.

## Draft acceptance criteria (to refine in the implementation wave)

- **Hyper unchanged:** existing workspace tests, mounted tests and
  source-reader galleries still pass with the source mannequin; `--hyper`
  never loads the Fernbank override.
- **Fernbank loads its own mannequin:** resident body ids `2855`–`2858`
  resolve to the Fernbank asset; no source `SKM_Manny`/`SKM_Quinn` family
  asset is read for residents.
- **Role coverage:** every resident role listed above binds and samples to
  finite transforms with plausible bounds; no fallback to a source body.
- **Render smoke:** offscreen Fernbank capture of residents is non-empty and
  visibly distinct from the source mannequin; record the capture command and
  result in the register.
- **Replay stability:** simulation state digests and checkpoints are unchanged
  because this is an asset-only swap; note any intentional divergence.
- **Provenance and license:** GLB path, SHA-256, authoring tool and
  GPL-compatibility decision recorded in [assets.md](assets.md).

## Open questions for the next agent

- Exact GPL-3.0-only asset/project boundary (see [README](README.md)).
- Map all four source bodies to one mannequin, or produce variants?
- `.fpa`/`.fpclip` compatibility vs. a Fernbank-native character pack.
- Which animation roles are visually required for residents at launch vs.
  later polish (idle/walk/run minimum; breaks/montage/singles after).
- Where the Fernbank mannequin mount lives in the Fernbank app bundle and how
  its SHA-256 is checked at load.
