# Standard Male & Female Mannequins, 6-Dialect Cross-Rig Retargeting, and Procedural Wardrobe Architecture

> **Track:** 15A (`Standard Mannequins & Cross-Rig Architect`)  
> **Runtime Crate:** `crates/foreplay-assets` (`MPL-2.0`, zero `GPL-3.0-only` dependencies, zero `unsafe`, zero `todo!()`)  
> **Primary Implementation:** [`crates/foreplay-assets/src/mannequins.rs`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/mannequins.rs)  
> **Crate Exports:** [`crates/foreplay-assets/src/lib.rs`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/lib.rs)

---

## 1. REA Provenance & Clean-Room Design Lineage

Foreplay's character pipeline unifies the production rig, retargeting, wardrobe, and material-repair lessons verified across the first-party 3JGames (`suprasurfer`, `xtricky`, `rosebud`) repositories:

| Source Module (Read-Only Reference) | Production Problem Solved | Clean-Room Foreplay Rust Upgrade (`foreplay-assets::mannequins`) |
| :--- | :--- | :--- |
| `suprasurfer/game/src/game/OwnSkin.js` | Characters with authored meshes/weights (`UE_MAP`, `MIXAMO_MAP`, `MHX_MAP`) failed or deformed when forced onto one rigid skeleton; needed bind-calibrated world-rotation offsets $O_j = W_{\text{src},b}^{-1} \cdot W_{\text{dst},j}$ plus unmapped bone preservation and 3->5 spine folding. | [`OwnSkinRetargeter`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/mannequins.rs) + [`RetargetedPose`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/mannequins.rs): generalizes `OwnSkin` across all 6 dialects, handles bidirectional `m <-> n` spine/neck chain folding & splitting, normalizes inputs defensively, and scales hip delta translation by `dst_leg_len / src_leg_len`. |
| `xtricky/src/locomotion/retarget.js`, `xtricky/src/characters/bone-map.js`, `xtricky/src/characters/anima-rig.js` | Homonym traps (`Mixamo` `LeftLeg` = calf vs. `Motifect` `LeftLeg` = thigh), Three.js `PropertyBinding.sanitizeNodeName` stripping `:` and `.` (`arm_stretchl`, `upper_armbendL`), ambiguous suffix collisions (`LeftLeg` vs. `LeftUpLeg`), and `-X`-facing `Anima44` exports missing toe leaves. | [`RigDialect`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/mannequins.rs), [`strip_bone_namespace`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/mannequins.rs), [`detect_rig_dialect`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/mannequins.rs), [`resolve_canonical_bone`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/mannequins.rs), and [`prepare_anima_root_correction`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/mannequins.rs) with `ANIMA_TOE_OFFSET_{LEFT,RIGHT}`. |
| `suprasurfer/src/cinema/actors/wardrobe.js` | Shared mannequin bodies needed distinct outfits/tints without cloning bespoke multi-MB `.glb` variations, using strongest-weight skin-region classification and anisotropic normal-lifted garment shells (`0.4 * off` on Y, `1.0 * off` on XZ). | [`BodyRegion`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/mannequins.rs), [`WardrobeLook`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/mannequins.rs), [`classify_skinned_vertex_regions`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/mannequins.rs), and [`extract_garment_shell_mesh`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/mannequins.rs). |
| `suprasurfer/game/src/game/riggedchars.js` (`repairSpecGloss`) | Legacy Sketchfab/Meshy characters authored with `KHR_materials_pbrSpecularGlossiness` rendered blank white when loaders only read `pbrMetallicRoughness`. | [`convert_spec_gloss_to_metallic_roughness`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/mannequins.rs), [`apply_spec_gloss_repair`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/mannequins.rs), and [`repair_spec_gloss_from_gltf_json`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/mannequins.rs). |

---

## 2. Canonical 54-Joint Humanoid & 8-Socket Standard

Foreplay standardizes on a canonical right-handed coordinate frame matching [`foreplay_assets::bvh`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/bvh.rs):
- **`+X`** = Anatomical Left (`LeftThigh` on `+X`, `RightThigh` on `-X`)
- **`+Y`** = World Up (soles on `y = 0`, crown at `y = height_meters`)
- **`+Z`** = Forward Facing Direction (`left × up = +X × +Y = +Z`)

### 2.1 `CanonicalBone` (54 Joints = 24 Core + 30 Fingers)
- **Axial Core (8):** `Pelvis`, `Spine01`, `Spine02`, `Spine03`, `Spine04`, `Neck`, `Neck02`, `Head`
- **Arms (8):** `{Left,Right}{Clavicle,UpperArm,LowerArm,Hand}`
- **Legs (8):** `{Left,Right}{Thigh,Calf,Foot,Toe}`
- **Fingers (30):** `{Left,Right}{Thumb,Index,Middle,Ring,Pinky}{1,2,3}`
- Every joint implements `parent()`, `body_region()`, `is_finger()`, `is_upper_body()`, `is_left()`, and `is_right()`, ordered parent-first in `CanonicalBone::ALL`.

### 2.2 `StandardSocket` (8 Gameplay & IK Attachment Points)
Each `StandardMannequinSpec` carries height-scaled `StandardSocketSpec` transforms for:
- `RightHandWeapon` (`RightHand`), `LeftHandProp` (`LeftHand`)
- `BackScabbard` (`Spine03`), `ChestHarness` (`Spine03`)
- `LeftHipHolster` (`Pelvis`), `HeadLookEyeCenter` (`Head`)
- `LeftFootContact` (`LeftFoot`), `RightFootContact` (`RightFoot`)

---

## 3. Built-In Standard Male & Female Character Presets

In compliance with `AGENTS.md` (zero multi-MB binary `.glb` blobs checked into git), `StandardCharacterId` registers external `res://characters/...` VFS paths resolved through [`ModOverlayVfs`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/mod_vfs.rs) + [`load_glb_or_gltf_bytes`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/glb.rs) AND generates exact anatomical procedural fallback skeletons (`build_procedural_bind_skeleton`) in both `BindStance::TPose` and `BindStance::APose45`:

| `StandardCharacterId` | Role | VFS Asset Path | Primary `RigDialect` | Bones | Height | Stance | Default Palette / Wardrobe |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| `AndreasXirtus` | **Primary Standard Male Hero** | `res://characters/andreas_xirtus.glb` | `Ue5Mannequin` | 25 | `1.82 m` | `APose45` | Graphene Slate `#20262e` + Ember `#e04a2a` (`WardrobeLook::andreas_graphene_default`) |
| `AndreasXirtusGraphene` | Male Hero (Mixamo-54 Variant) | `res://characters/andreas_graphene.glb` | `Mixamo` | 54 | `1.82 m` | `TPose` | Graphene Slate `#20262e` + Ember `#e04a2a` |
| `BlondeHipsterFemale` | **Primary Standard Female Heroine** | `res://characters/suprasurfer_blonde_hipster.glb` | `Mixamo` (+ `RigifyDef`, `MhxDaz`) | 54 | `1.71 m` | `TPose` | Blonde `#f3d27a`, Coral Jacket `#ff5e6c`, Turquoise Top `#26d0ce`, Indigo-Gold Shorts `#2c3e75` + `#ffd166` (`WardrobeLook::blonde_hipster_colorful`) |
| `IanCrossland` | Secondary Male Preset | `res://characters/ian_crossland.glb` | `Mixamo` | 54 | `1.82 m` | `TPose` | Olive Slate `#2a3a2e` + Gold `#d8b060` |
| `RosebudFemaleMhx` | Secondary Female Preset | `res://characters/white_woman_mhx.glb` | `MhxDaz` | 54 | `1.70 m` | `APose45` | Cream `#f4f1ea` + Magenta `#d2367a` |

---

## 4. 6-Dialect Bone Resolution & `OwnSkinRetargeter` Math

### 4.1 6-Dialect Disambiguation
`detect_rig_dialect` scores explicit dialect landmarks (`LeftShin` vs. `LeftUpLeg`, `DEF-` prefix without `.bend`, `.bend.`/`hand0`/`chest-1`, `_stretch`/`.x`/`c_index1`, `calf_l`/`ball_l`/`spine_05`), then `resolve_canonical_bone` strips `|` / `:` / `mixamorig` namespaces and resolves via exact per-dialect lookup tables rather than suffix substring matching. This guarantees:
- `Mixamo` `LeftUpLeg` -> `LeftThigh` and `LeftLeg` -> `LeftCalf`
- `Motifect` `LeftLeg` -> `LeftThigh` and `LeftShin` -> `LeftCalf`
- Twist and non-deforming bones (`upper_arm.twist.L`, `DEF-upper_arm.L.001`, `LeftHandThumb4`) return `None` so they preserve native local bind curvature without double rotation.

### 4.2 Bind-Calibrated Orientation Transfer & Foot-Slide Prevention
At bind calibration (`OwnSkinRetargeter::calibrate`):
1. Compute world bind rotations $W_{\text{src},b}$ and $W_{\text{dst},j}$ in topological parent-first order.
2. Map axial spine (`Spine01..04`) and neck (`Neck`, `Neck02`) chains across arbitrary segment counts:
   - `3 -> 5` (Mixamo/Anima to UE5) follows `OwnSkin.js`: `Spine -> [spine_01, spine_02]`, `Spine1 -> [spine_03]`, `Spine2 -> [spine_04, spine_05]`.
   - `5 -> 3` (UE5 to Mixamo/Anima) samples `[0, 2, 4]` so `Spine2` receives `spine_05`'s cumulative chest orientation.
3. Store constant world offset $O_j = W_{\text{src},b}^{-1} \cdot W_{\text{dst},j}$ for each mapped target bone.
4. Measure anatomical leg lengths $L = \|\text{thigh} - \text{calf}\| + \|\text{calf} - \text{foot}\|$ on both skeletons and store `leg_length_scale = L_dst / L_src`.

At runtime (`OwnSkinRetargeter::retarget_pose`):
- For every mapped joint $j$:
  $$W'_{\text{dst},j} = W'_{\text{src},b} \cdot O_j, \qquad q_{\text{local},j} = \operatorname{normalize}\left((W'_{\text{parent}(j)})^{-1} \cdot W'_{\text{dst},j}\right)$$
- For every unmapped twist, accessory, or extra finger phalanx bone, $q_{\text{local},j} = q_{\text{bind},j}$ and $W'_{\text{dst},j} = W'_{\text{parent}(j)} \cdot q_{\text{bind},j}$.
- Pelvis translation scales deltas proportionally:
  $$t_{\text{dst,hips}} = t_{\text{dst,bind}} + (t_{\text{src,hips}} - t_{\text{src,bind}}) \cdot \text{leg\_length\_scale}$$
  Eliminating foot-sliding when retargeting `1.82 m` Andreas clips onto the `1.71 m` Blonde Hipster Heroine (`scale = 1.71 / 1.82 ≈ 0.93956`).

### 4.3 `Anima44` Root Alignment (`prepare_anima_root_correction`)
When an `Anima44` source faces `-X` with its left hip on `+Z`:
- Construct body basis $\mathbf{B} = [\,\mathbf{l} \mid \mathbf{u} \mid \mathbf{l} \times \mathbf{u}\,]$ from `Neck - Pelvis` ($\mathbf{u}$) and projected `LeftThigh - RightThigh` ($\mathbf{l}$).
- Pre-multiply root local rotations by $q_{\text{square}} = \operatorname{Quat}(\mathbf{B})^{-1}$ (`+90°` about `+Y`), rotating the skeleton cleanly to `+Z` facing with `+X` left.
- Synthesize `toes_01.l` / `toes_01.r` helper leaves when missing (`ANIMA_TOE_OFFSET_LEFT` / `ANIMA_TOE_OFFSET_RIGHT`).

---

## 5. Procedural Wardrobe Shells, SpecGloss Repair & Locomotion Pipeline Integration

### 5.1 Procedural Garment Shells
`classify_skinned_vertex_regions` assigns each mesh vertex the `BodyRegion` of its highest skinning weight (`JOINTS_0` / `WEIGHTS_0`). `extract_garment_shell_mesh` keeps triangles whose three vertices all fall inside `target_regions`, compacts vertex buffers/indices cleanly, and offsets vertices along vertex normals by `(nx * off, ny * off * 0.4, nz * off)` so shorts, trousers, and cropped jackets never clip or balloon vertically.

### 5.2 `KHR_materials_pbrSpecularGlossiness` Material Repair
`convert_spec_gloss_to_metallic_roughness` repairs legacy Sketchfab/Meshy assets without turning skin/cloth into chrome when `specularFactor` defaults to `[1, 1, 1]`:
- Dielectric materials preserve `diffuse_factor` as `base_color_factor`, set `metallic_factor = 0.0`, and compute `roughness_factor = 1.0 - glossiness`.
- Dark-diffuse conductors (`diffuse_luma < 0.12 && spec_max > 0.25`) promote `specular_factor` into `base_color_factor` with metallic conversion.

### 5.3 Pipeline Integration with `foreplay-assets`, `foreplay-core`, and `foreplay-editor`
- **BVH Motion-Matching -> Any Standard Mannequin:** [`bvh::parse_bvh`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/bvh.rs) + [`bvh::evaluate_frame_world_transforms`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/bvh.rs) + [`bvh::extract_motion_matching_database_auto`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/bvh.rs) output canonical `Mixamo` 24-bone poses and ground-plane trajectory features (`+X=left, +Y=up, +Z=forward`), which [`OwnSkinRetargeter`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/mannequins.rs) maps directly onto `AndreasXirtus` (`Ue5Mannequin` 25-bone A-pose), `BlondeHipsterFemale` (`1.71 m`), `RosebudFemaleMhx` (`MhxDaz`), `Anima44`, or `RigifyDef` characters.
- **GLB Runtime Extraction:** [`glb::load_glb_or_gltf_bytes`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/glb.rs) feeds [`rig_bind_from_glb`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/mannequins.rs), preserving parent armature scales (e.g. `0.01` cm->m Mixamo armatures) and repairing legacy materials via [`repair_spec_gloss_from_gltf_json`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/mannequins.rs).
- **Locomotion, IK & Editor Viewport:** Downstream locomotion (`foreplay-core` `ik_motion` / `anim_tree` / `mover2`) drives the 54-joint [`CanonicalBone`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/mannequins.rs) and 8 [`StandardSocket`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/mannequins.rs) schema uniformly regardless of which character preset or user mod `.glb` is bound via [`ModOverlayVfs`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-assets/src/mod_vfs.rs).
