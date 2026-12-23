# Metahuman example audit — functional anatomy and body systems

**Date:** 2026-12-22. **Mode:** ENGINE R&D, read-only reference audit. Illustrated pelvic-system check: [pelvic-system.html](pelvic-system.html).

The user pointed at `/Users/xmacbookm5/Projects/persona/metahuman/`:
Halloween, Tina, Mandy, Vicki, Nicole, James, Jason and related examples
"all have functional systems and are rigged and modeled". This note records
what is actually in those local files and what architecture Genny/People
should copy at the *design* level. No geometry, rig, weight, shape-key or
texture data was exported or added to the repository — see the licence
boundary at the end.

## Method

Blender 5.2.0 LTS was run headless with `--disable-autoexec` and only
inspection scripts. The `.blend` files were not saved. The Halloween GLB was
parsed as glTF JSON. The records below are counts and public object/bone/key
names; structural facts only.

## Inventory (measured)

| Example | Main body (rest, pre-subdivision) | Rig | Constraints/custom shapes | Shape-key library | Other systems |
|---|---|---|---|---|---|
| **Mandy V1.2** (855 MB) | `Base female` 17,801 v / 17,778 polys, 297 vertex groups (top-level; 38 match anatomy terms) | `Female Rig`: 387 bones, 320 deform | 439 constraints, 221 custom-shape objects | **557** keys on `Base female` (all meshes 637) | 16 Displace modifiers, Corrective Smooth, Subsurf, Rigid Body? no; 297 vgroups |
| **Vicki** (745 MB) | same base family: 17,801 v / 17,778 polys, 298 vertex groups | same `Female Rig`: 387 / 320 | 439 constraints, 221 custom shapes | **557** on `Base female` (all 635) | same body; mask modifier on body; 16 Displace, Corrective Smooth, Subsurf |
| **Nicole 1.0** (219 MB) | `Genesis 9 Mesh` 25,182 v / 50,312 tris, 126 vgroups; `MT_Smart_Body` 45,594 v | `Genesis 9`: **707 bones**, 302 deform | **763 constraints**, 287 custom shapes | **2,040** across objects; **568** on `Genesis 9 Mesh`, **745** on `MT_Smart_Body` | 15 Geometry Nodes modifiers, 19 Hook, 6 Surface Deform, 6 Subsurf; packaged clothing/dresses |
| **James Sunderland** (33 MB) | `James Mesh` 33,774 v / 67,492 tris, 155 vertex groups | `James Rig`: **535 bones**, 168 deform | **567 constraints**, 240 custom shapes | **193** on `James Mesh`; 557 across objects | 7 particle-hair instances, 4 Subsurf, 3 Hook; body has `Shaft1`, `Glans`, `Shaft2` material slots |
| **Jason concept** (239 MB) | `Jason Duval` 18,484 v / 36,572 tris, 189 vertex groups | `Jason rig`: **505 bones**, 184 deform | **541 constraints**, 263 custom shapes | **234** on `Jason Duval`; 240 across objects | `Jason Penis` material; 142k-vert `Torso hair`, 25,728-vert `Pubic hair`; MASK modifiers for clothes |
| **Volume_tracking_Smutbase** (2.9 MB) | `Main_Mesh` 843 v / 786 polys; `Boob_Proxy` 333 v | `Octo_main.001`: 59 bones | n/a | 4 keys (`Basis`, `NipBeGone`, `Troat`, `Bra`), 3 actions | `Boob_Proxy`: Mirror+Armature+**Cloth**+Collision; `Main_Mesh`: Armature+**Surface Deform**+**Corrective Smooth**+Multires |
| **Halloween** GLB (3.5 MB) | 10 meshes (9 Head chunks + Body), no skins | **None** | 0 constraints | **0 morph targets** | no animations, no materials, no images; static DCC output (with `body.dna`/`head.dna`) |
| **Tina** GLB export (1,188 nodes) | 2 meshes: Head 870 skin joints, Body 342 skin joints | head + body skins present | n/a (GLB constraints not encodable) | 6 morph targets on the Head | 2 animations in the performance export; the wardrobe export has 3, 4 meshes, 8 materials, and the same two skin joint counts. READMEs document source rig, morphs, skin maps and bound groom. |

The Metahuman examples are not uniform: Halloween is a static mesh output,
while Mandy/Vicki, Nicole, James, and Jason are full rigged characters. The
"functional systems" exist in the character blends, not Halloween itself.

## Genital-specific wiring found

### Mandy and Vicki — female rig plus direct controls

Bones (all on `Female Rig`, descendants of `pelvis` unless noted):

- `Genitals` (deform), with children `Clitoris`, `Labia_Minora_Left`,
  `Labia_Minora_Right`, `Labia_Majora_Left`, `Labia_Majora_Right`.
- `Genitalspull`, `Genitalspull_L`, `Genitalspull_R`: separate pull controls.
  `Genitals` copies location from `Genitalspull` at 0.3 and rotation at 1.0.
- `Anus` with children `Anus_Top`, `Anus_Bottom`, `Anus_Left`, `Anus_Right`,
  `Anus_Outer_Left`, `Anus_Outer_Right`, plus `AnusPull` copied into `Anus`
  (location 0.3, rotation 1.0).
- `pelvis_corrective.l/r`, `pelvis_corrective_front.l/r` and two corrective
  helpers (`chestLower_Rig_Constraint*`) show that the pelvis/chest volumes
  are already corrected against deformation, not just skinned.

These bones are really weighted on `Base female` (the relevant vertex groups
are present) and also drive cloth vertex groups (e.g. `undiesgstring` has
groups for `Genitals`, `Anus`, both labia pairs, and `Clitoris`).

The 557-key `Base female` library names include (examples, not a full list):
`PBMLabiaMajoraStyle01/02`, `PBMLabiaMinoraStyle1`, `PBMGens_Anus_Open`,
`PBMAnusOpen01`, `PBMG8FAnusOpen`, `PBMG8FPullLabiaLL/LR`,
`Clitoris Bigger`, `Clitoris Hang Height`, `PBMClitoralHoodDepth`,
`PBMClitoralHoodLeftRight`, `PBMClitoralHoodLength`, `PBMClitoralHoodSize`,
`PBMClitoralHoodStyle01`, `PBMGlansClitorisExpose`, `PBMGlansClitorisSizeE`,
`PBMGlansClitorisUp`, `PBMVaginaStyle01`, `PBMVaginalOrificeStyle01..03`;
anus controls include gape height/width, internal expand/depth, rim detail,
rim thickness, eversion/style and a pull control. There are also
`BreastUpper/Lower/Inner/Outer/Nipple.L/R`, `chestLower/Upper` bones and
large breast/nipple shape libraries (this is Claude's chest territory; noted
for architecture only, not for implementation here).

### Nicole / Genesis 9 — two genital add-on systems on one 707-bone rig

- Genital bone names include `DicktatorG9:pelvis2`, `DicktatorG9:anus_01/02`,
  `Anus Open`, `Anus Open Male`, `scrotum`, `l_testicle`, `r_testicle`,
  `testicleCrease`, `shaftFold`, `shaft_01..10` + their `(drv)` controls,
  `foreskin_01..09`, `glans`, `glans_tip`, `urethra`, `GoldenPalace_G9:anus_01/02`,
  `GoldenPalace_G9:pelvis2`, `vagina`, `clitoris`, `urethra1/2`.
- `MT_Smart_Body` carries 45 relevant vertex groups (including
  `Genitals`, `vagina`, `clitoris`, `urethra1/2`, `Right/Left Nipple`, shaft
  segments, foreskin, glans, testicles, `GoldenPalace_G9:*`, `DicktatorG9:*`),
  so the functional layer is skinned into the body itself and clothing
  deforms through it.
- Key families include `GP_Clitoris_Erection1/2`, `GP_Clitoris_Scale1/2`,
  `GP_Vagina_Open1..5`, `GP_VaginaProlapse_*`, `GP_Anus_Open1..3`,
  `GP_Anus_Bump1..5`, `GP_Anus_Contraction*`, `DK_Anus_*`, and
  `GP_VaginaProlapse_CervixOpening1..4`. These are demonstrated *morph
  library* state controls; the bone add-ons provide pose control.

### James — male shaft/foreskin controls plus testicles and anus

- Anatomy-relevant bone names include `scrotum`, `l_testicle`, `r_testicle`,
  `testicleCrease`, `shaftFold`, `shaft_01(drv)`…`shaft_10(drv)`,
  `foreskin_01..09(drv)`, `glans(drv)`, `glans_tip(drv)`, `urethra(drv)`,
  `anus_01`, `anus_02`, `legs_crease`, plus `pelvis`, `pelvis2`.
- `James Mesh` vertex groups include `scrotum`, both testicles,
  `testicleCrease`, both anus bones, `legs_crease`, etc.
- Material slots `Shaft1`, `Glans`, `Shaft2` make the anatomical surface a
  distinct material region of the same body mesh. `James Mesh` has 193 keys,
  including body shape families and `DK_Shaft_Shorten`.
- 168 deform bones plus 567 constraints show the richness is in corrective
  rigging, not just one auto-skin chain.

### Jason — seven-segment shaft with distributed rotation

- Genital hierarchy: `pelvis.twk → shaftRoot → shaft1 → shaft2 → … → shaft7`,
  with `scrotum → lTesticle / rTesticle`, `legsCrease`, and helper `shaft`.
- `shaft2..7` copy decreasing fractions of `shaft` rotation (0.25, 0.111,
  0.062, 0.04, 0.028, 0.02), producing a curved multi-segment bend from one
  control; `shaftRoot` has LIMIT_ROTATION. Foreskin shape families
  `Foreskin_Fw1..5` and anus dilation keys (`Anus Dilate 1/2`,
  `Anus Dilate_SScor_L/R`, `DCK_Anus*`) exist.
- 184 deform bones total; 234 shape keys on the body. Vertex groups include
  all seven shaft segments, testicles, scrotum, root, `legsCrease`; materials
  include a `Jason Penis` slot. 25,728-vert `Pubic hair` is separately
  weighted to `pelvis.twk`.

## What to port/implement — architectural conclusions

1. **A small, explicit per-organ deformation hierarchy, not one blob/sleeve.**
   Genital control needs a bone-like chain with named anchors: genital root
   and pull, clitoris/glans, labia majora/minora sides, shaft segments,
   foreskin, glans tip, urethra, scrotum/testicular lobes and anus ring
   quadrants. For soft tissue, feed these as pinned control volumes/fibres in
   `foreplay-anatomy` rather than only one tet group per sleeve.
2. **A handful of high-level drivers plus distributive constraints.**
   `Genitalspull`/`AnusPull` (0.3 location, 1.0 rotation) and the decaying
   shaft rotation chain are a cheaper, more interpretable control contract
   than dozens of shape-key sliders. A normalized pose control can be spread
   by distance/chain index exactly as the examples do with COPY_ROTATION
   influences.
3. **Named, semantic shape libraries are a first-class part of the system.**
   The examples ship hundreds of keys; ours must not copy them, but must
   support a parametric local family (tumescence, labial spread, vestibule
   open, foreskin) on top of a rig. The VBD tet groups should produce those
   state changes through force/tissue volume, not bake in a single static
   silhouette. Sparse/local delta storage and stable names matter.
4. **Skin/clothing propagation is part of anatomy.** Their underwear,
   trousers, tank tops and other garments carry weights for genital/labial/
   clitoris/anus bones so clothes follow the region. Our current cloth is
   painted colors on the body; real garment attachment/surface-deform and
   clearance are a later requirement. At minimum, extend vertex groups and
   body-shape keys to the external People skin.
5. **The body phenotype pipeline is already built from large pose-corrective
   shape libraries.** Mandy/Vicki 557 keys, Nicole 2,040, James 193, Jason
   234. Our body-shape work later should therefore treat shape families
   (genital/clival anatomy, fat/muscle distribution, posture, face) as named
   parametric targets, with known scope and deterministic sparse deltas.
6. **Corrective smoothing + subdivision are part of the perceived realism.**
   Body meshes run Armature → Corrective Smooth → Subsurf (plus Displace masks
   in Mandy/Vicki); the illustrated quality is not purely vertex counts.
   Our external pelvic layer can use the same arrangement: minimal parametric
   mesh, corrective smoothing, silhouette-preserving subdivision, then
   materials.

## Immediate next steps for the pelvic full system

- Use those examples as a **control-schema checklist**: add explicit named
  control groups (not only `pelvic_bulbospongiosus_l/r` sleeves).
- Start with male chain (shaft segments → glans → urethra plus scrotum and
  testicles) and female labia/clitoral/anus ring controls, mapped to VBD
  groups and skin bindings.
- Add a pose-driver test suite mirroring their controls: pull genitals, open
  anus, spread labia, erectile/scale state, distal shaft bend; assert actual
  cavities and visible skin move.
- Do this clean-room; do not copy these meshes, weights, shape data or
  constraint graphs. Their provenance is not license-audited (some carry Daz
  rig markers, e.g. Jason's `DazUrl`/`DazFigure` custom props; there is no
  redistribution clearance). They are study references only.

## Clean-room/licence boundary

The files in `/Users/xmacbookm5/Projects/persona/metahuman/` are not added to
the repository. No geometry, vertex coordinates, weights, morph targets,
armatures, textures or scripts from them are imported. This note records
only object names and measured counts from a read-only inspection. Any
implementation in `foreplay-anatomy`/`foreplay-people` must remain original
Rust generated by us.
