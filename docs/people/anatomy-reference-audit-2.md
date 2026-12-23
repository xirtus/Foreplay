# Pelvic anatomy references, round 2 — Blender measurements and the Rosebud attachment pipeline

**Date:** 2026-12-22. **Mode:** ENGINE R&D, read-only study.
**No reference geometry, weights, shape key data, rigs or scripts were copied.**
Every number below is a measured count, dimension, displacement magnitude or a
structural description. Licence clearance has not been established for any of
these local files; treat them as study references only.

## Method

- `/Users/xmacbookm5/Projects/persona/anatomy/` — Blender 5.2.0 LTS,
  `--background --disable-autoexec`, inspection scripts only; files never
  saved. Probe: object/mesh counts, modifier stack, shape-key names, vertex
  group names, armature bone names / deform flags / constraint types,
  per-shape-key displacement magnitude in millimetres.
- `/Users/xmacbookm5/Projects/j3games/rosebud` (not `…/Projects/rosebud`) —
  read `scripts/character-anatomy-shape.py` (162 lines),
  `scripts/character-donor-attachment.py` (63),
  `scripts/autorig-character.py` (766), parts of
  `scripts/convert-character.py`, `src/anim/penetration.js` (591), and the
  `GN_Tools_2.8.23.zip` README (streamed, not extracted to the repo).

## 1. Measured asset facts

| file | mesh | verts / polys | shape blocks | vertex groups | armature |
|---|---|---|---:|---:|---|
| `penis_simple_v2.2.blend` | `penis` | 1,808 / 1,776 | 9 (Basis + 8) | 297 | `character_rig`: 24 bones, 16 deform, 8 constraints (5 ACTION, 2 TRANSFORM, 1 LIMIT_SCALE) |
| `V_and_A_V1_hhlseWs.blend` | `Vulva and Anus` | 804 / 846 | 7 (Basis + 6) | 75 | `Vulva and Anus Armature`: 165 bones, 76 deform, 95 constraints (90 STRETCH_TO, 2 LIMIT_LOCATION, 2 DAMPED_TRACK, 1 TRANSFORM) |

Wiggy (`Wiggy_0.2.1.blend`) is a 117-object Geometry Nodes demo collection
(zone softness, preserve-volume cushion, self-collision lobes, squeeze, wind,
jelly). It is a parameter/method reference, not a body rig.

Both files carry more than one system: the `penis` mesh also has labia/vagina
vertex groups, and the vulva rig also names `Z Urethra` / anus / perineum
controls. They are composited anatomy armatures rather than minimal demos.

### Shape-state families (measured displacement, mm)

| `penis` key | max | mean | moved >0.1 mm |
|---|---:|---:|---:|
| `asymmetry` | 7.01 | 0.433 | 1347 |
| `foreskin_n33` | 23.23 | 3.190 | 1227 |
| `foreskin_33` | 47.94 | 1.294 | 306 |
| `foreskin_66` | 34.25 | 1.197 | 350 |
| `foreskin_f` | 399.64 | 81.533 | 1143 |
| `urethra_open` | 77.70 | 1.814 | 119 |
| `frenulum_thicker` | 8.43 | 0.089 | 38 |
| `Key 8` (unnamed) | 25.60 | 1.769 | 154 |

`foreskin_f` is an extreme outlier (399 mm max; likely a non-normalised
authoring shape) and must not be used as a target. `urethra_open` and the
three fractional foreskin keys are the useful named family.

| `Vulva and Anus` key | max | mean | moved >0.1 mm |
|---|---:|---:|---:|
| `Retract Labia` | 8.94 | 1.498 | 436 |
| `No Arousal` | 12.46 | 2.892 | 504 |
| `Pucker Anus` | 5.75 | 0.182 | 81 |
| `Open Vagina` | 20.64 | 7.343 | 683 |
| `Open Anus` | 16.40 | 1.793 | 339 |
| `Cervix Rest` | 1.10 | 0.011 | 8 |

Ranges (object/world, metres) — authoring units, **not** asserted realistic
adult norms: penis 0.1005 × 0.3894 × 0.1654; vulva+anus 0.0768 × 0.1447 ×
0.1336 (x, y, z). The files have no torso mesh, so torso compatibility cannot
be measured from bbox alone; the scripts define the scaling contract (below).

### Control topology worth noting / porting as schema

- **Penis chain is linear and deform-first:** `vagina_mstr_def` → `penis_1_def`
  → … → `penis_7_def`. The chain hangs off a root `vagina_mstr_def`, not
  directly off the pelvis. Separate `penis_urethra_def` (parent
  `penis_7_def`) with `_L` / `_R` children; `penis_urethra_open` is a
  non-deform control. `penis_target` also parents to `vagina_mstr_def`.
- **Foreskin uses non-deform driver bones with constraints, not just geometry:**
  `s_foreskin_add` (ACTION `penis_hardness` + LIMIT_SCALE),
  `s_foreskin_f`, `s_foreskin_33`, `s_foreskin_66`, `s_foreskin_n33` (each
  ACTION), `s_foreskin_anim` (two TRANSFORM constraints), `s_foreskin_distance`.
- **Vulva is a multi-level anchor/squetch rig**, not one bone per part:
  `Pubis Anchor` → `Z Clitoris`, `Z Clitoral Hood`, `Z Urethra`,
  `Z Labia Root.L/R.001..006`, `Z Labia Inner.L/R.001..006` (6 deform per
  side plus mirrored), `Z Labia Outer.l/r.001..004`, labia majora / minora
  anchors (non-deform), `Z Vagina Root` → `Z Vagina Canal.001/.002` with
  left/right 3-segment `Z Vaginal Canal.L/R.001..003` chains,
  `Z Vaginal Opening`, `Z Vagina Front/Back`, cervix body/opening,
  `Z Anus Root` → `Z Anus Front/Back` plus `Z Anus Squetch.L/R.001..004`,
  perineum front/back plus `Z Perineum Squetch.L/R.001..003`,
  `Z Perineum Anchor Front/Back`, `Z Perineum Root`, `Anus Driver`.
- **Constraint idiom:** 90 `STRETCH_TO` constraints on the labia/canal chains
  (a target-driven blend of stretch, not baked shape keys); 2 DAMPED_TRACK and
  1 TRANSFORM near `Z Urethra`; 2 LIMIT_LOCATION. These are the equivalent of
  the earlier Metahuman audit's distributed controls.
- **GN Tools (README):** chain softbody with pinned root, preserved segment
  lengths, bending stiffness, shape recovery; named parameters **Softness**
  (0..1), **Pose Attraction**, **Shape Stiffness**, **Shape Damping Ratio**,
  **Drag**, collision offset/radius, **Bone Restore** control. Wiggy demo
  parameter families: Edge Fade zones, Softness 0.12/0.22/0.32, Wobble 0.3/1,
  Damping 8, Sway 0.0/0.9, Gravity + Max Distance 0.02, Preserve Volume
  0/1, Self Collision off/on, Push Aside 0.05 / Cling 0.03 / Grip 0.7,
  Squeeze. Useful as a parameter checklist for our tet groups; **no add-on
  dependency should be added**.

## 2. Rosebud attachment / wrap / weighting pipeline (script-level)

### `character-donor-attachment.py` — donor → character

1. Select the donor's weighted attachment surface only: vertex groups matching
   `shaft|scrot|testicle`, keep vertices with weight > 0.05, delete the other
   vertices. The target body, UVs and joint weights are never replaced.
2. Torso frame fit: z = normalized `neck − hip`; x = normalized
   `thigh.bend.L − thigh.bend.R`; y = z × x; re-orthogonalise.
   `scale = |target torso| / |source torso|`,
   `rotate = frame(target) · frame(source)^T`,
   translation `target hip ← source hip`. This is the torso-compatible
   proportion rule (whole donor scaled by hip→neck length).
3. Copy only the labelled bones into the target, re-parent to matching
   target bone or `hip`; rename vertex groups with the bone aliases; **fold
   every non-anatomy donor weight into the target `hip` group** (sum), then
   bind the attachment to the target armature.

### `character-anatomy-shape.py` — replace a part with a shaped sculpt

- Longest-axis extraction, base end chosen by width near the ends; axis
  `t` normalised along the span; `baseCut = 0.04`, `sheath = 0.34`
  (fractions of the span), optional `sink = 0.02`.
- Alignment: character frame from torso and thigh vector; front determined by
  a vertex scan of the body (last front-facing surface point at root height)
  then pitch forward by (0.94 front, −0.34 up); sink into the body.
- Chain bones are re-spaced uniformly along `cut..1` (root holds `cut..sheath`).
- **Weights:** `u ≤ sheath` → root bone 1.0. Above sheath → blend two
  adjacent chain bones: `x = (u−sheath)/(1−sheath)·n − 0.5`,
  `k=floor(x)`, `f=frac(x)`; weight (1−f) to bone k, f to bone k+1 (root
  gets the sheath). The base-end cut removes the attachment base.
- Scale = `length / ((1−cut)·span)`, with `length = recipe.length * unit`,
  `unit = |torso| / 0.6` — i.e. a 0.6 m torso is the unit figure.

### `autorig-character.py` / `convert-character.py` — whole-rig weighting

- **Distant anatomy helpers must not drive body heat weights.** The author
  restricts automatic heat to an explicit list of primary trunk/limb bones
  (`hip, spine, chest, chest-1, neck, head, clavicle.L/R, upper_arm.bend.L/R,
  forearm.bend.L/R, hand0.L/R, thigh.bend.L/R, shin.L/R, foot.L/R`), because
  ear/brow/genital helpers "used to capture torso/arm vertices".
- A continuous connected-shell proxy is heat-solved, then weights transfer to
  the detailed mesh (POLYINTERP_NEAREST); remaining weight gaps filled by
  inverse-square k=3 nearest weighted vertices; normalize.
- After transfer: **vertices more than 4 cm from the reference surface on the
  male midline are bound rigidly to the pelvis** (not torn between thighs);
  weight smoothing along mesh edges; keep only the 4 strongest influences.
- `convert-character.py` canonical rig naming (for reference): shaft chain
  → `shaftRoot` + `shaft1..7`; `Vagina`; `Rectum`; `nudeBones` splits faces
  whose dominant weight (>0.3) is an anatomy bone into a separate
  `nudeonly_` mesh; `rig_shaft()` fallback for rigs whose shaft chain has no
  weights: exclude scrotum/testis-weighted verts, compute shaft radius as
  70th-percentile radial distance ×1.35 among vertices along the chain,
  ramp from −0.015 to +0.025 m along the base over 4 cm, then linear-blend
  the two nearest chain bones by segment t.

### `src/anim/penetration.js` — openings derived from skin, then distributed aim

- **Openings are found from skin weights, not bone pivots** ("the Vagina bone
  sits well behind her"). Per skinned mesh, sum weights >0.4 per vertex for
  bones matching `labia`, `^Vagina$`, `Rectum|anus`; thin each set to ≤80
  vertices; centroid.
- Entrance vs far end: sort by distance from `pelvis` bone in rest pose; the
  outer fifth (farthest) is the entrance, the inner fifth is the far end.
  Canal direction = toward − entrance. Bone-only fallback if no weights.
- `chainOf`: shaft chain is found structurally (longest run starting under a
  non-shaft parent), with names `shaftRoot/shaft1..7`. `fitShaft` shortens
  child bone offsets (not the last tip segment) to a visible length (no
  thickness change).
- **Distributed aim:** for each chain bone, compute current direction to next
  bone; rotate it toward a common deep point (`entrance + line·len`), then
  update world matrices. One aim target produces a gentle curve without
  independent per-bone rotations.
- Entry line = normalised blend of clip approach vector, current shaft axis
  and canal axis with per-kind weights (vaginal 0.3/0.35/0.35, anal
  0.2/0.4/0.4, oral 0.35/0.25/0.4) unless shaft and canal disagree >1.2 rad.
- `hangDirection`: body line (chest→hip), front component of shaft axis,
  gravity projected off the body front, fallback along body when supine,
  +0.12 forward. `hangScrotum` rotates the scrotum root so its first child
  points along hang direction.
- Depth caps: vaginal 0.17 m, anal 0.16, oral 0.10; `MIN_IN=0.015`; stroke
  generator overrides clip thrust. Useful numbers for compatibility gates.

## 3. Compare with our current pelvic slice

Current state (c4436e99): female 2,536 tets / 1,255 tet verts / 36 tissue
groups; male 2,128 tets / 1,059 tet verts / 38 groups. Our groups are
solver-visible tet tissue groups plus 8 canonical `MuscleGroup` proxy lofts
and a `ShaftControl` bend. Existing gates: canal 19.17 %, anal 18.71 %,
foreskin 4.74 %, scrotum 4.57 %, anus quadrants 1.74 %, external layer
max 9.39 mm / introitus ratio 0.8890.

| reference control | our closest group(s) | gap / next fix |
|---|---|---|
| `penis_1..7_def` + root `vagina_mstr_def` | `pelvic_shaft_01..05` + `pelvic_glans`, `ShaftControl` | 5 vs 7 segments; root is a tet group not a canonical root bone. Add 2 more shaft groups (6 + glans) and a root/target group; keep the existing 5-segment driver API stable. |
| `penis_urethra_def` + L/R | `pelvic_urethra_wall` only in the pelvis | no urethra along the shaft/glans; add `pelvic_urethra_shaft` + a `urethra_open` state instead of only dissection. |
| `s_foreskin_*` 33/66/n33/f control bones | single `pelvic_foreskin` group, 4.74 % gate | split foreskin by station into 3–4 fractional groups (`foreskin_33/66/n33`) and a hood/root; keep a normalized state driver. |
| `Z Clitoris`, `Z Clitoral Hood`, `Z Urethra` | `pelvic_clitoris_glans`, `pelvic_clitoris_hood` | no clitoral body/crura or corpora cavernosa clitoridis; add `pelvic_corpus_clitoridis_l/r` (anchored to pubis), split glans/hood along the axis. |
| labia `Z Labia Inner.L/R.001..006`, `Outer.001..004` chains | one `pelvic_labia_majora_l/r`, one `pelvic_labia_minora_l/r` group each | single group per side cannot bend or open locally. Split by station k (our tubes have 4 stations) into 3–4 sub-groups / add `pelvic_labia_minora_*_tip` etc. |
| `Z Vagina Canal.001/.002`, L/R canal chains, `Z Vagina Front/Back`, cervix body/opening, `Z Vaginal Opening` | `pelvic_canal_wall` 5×8 ring + sleeve + quadrants | no cervix, no front/back/lateral canal chains; add `pelvic_cervix`, `pelvic_canal_ant/posterior`. Our aperture gate only contracts. |
| `Z Anus Root/Front/Back` + `Z Anus Squetch.L/R.001..004`, perineum squetch | `pelvic_anal_canal_wall` + 4 `pelvic_anus_quadrant_*` | quadrant ring exists but only one axial level; add second/third axial levels ("squetch") and perineum anchor groups; current quadrant gate is only −1.74 %. |
| `Z Perineum Root`, `Z Perineum Squetch.*`, `Z Perineum Anchor*` | none | add perineal body/anchors (both sexes); the reference has 3 squetch per side + front/back. |
| `Z Vestibular Bulb` equivalents, corpora/spongiosum | `pelvic_vestibular_bulb_l/r`, shaft/glans groups | no separate `pelvic_corpus_cavernosum_l/r`, `pelvic_corpus_spongiosum`; male shaft tube is one tissue sleeve per segment. Add labels/separate proximal crura. |
| `Open Vagina` 20.6 mm max / 7.34 mean, `Open Anus` 16.4 / 1.79, `Retract Labia` 8.94, `Pucker Anus` 5.75, `No Arousal` 12.46 | none of these shape families exist; `PelvicState` is surface-only | add named state drivers on tet groups: `open_vagina`/`open_anus` as prescribed ring dilation (target areas from the Houdini study: introitus 89.898→275.311 mm², ×3.063), `retract_labia`, `pucker_anus`, `foreskin_*`, `urethra_open`. Reference mm magnitudes are useful order-of-magnitude gates, not a hard target. |
| weighted opening detection (`openingsOf`) | none; lumen rings are implicit in `lumen_skin` order | add `pelvic_openings(asset)` returning entrance centre, toward vector/axis, radius and ring IDs for introitus and anus from our ring vertices; use it in gates instead of index arithmetic `old_skin+40` etc. |
| torso-unit scaling (`unit = torso/0.6`, `scale = target_torso/source_torso`) | everything is `h = stature` and pubis landmark offsets | introduce `torso_unit = |neck−hip|/0.6` for our radii/lengths (applied to all pelvic structure sizes), or at least normalize size gates by torso length. This is the reference's torso-compatible rule. |
| hard coverage anchors (4 per group, weight 1.0) | bridge default `min_group_anchors=4`; our quadrant gate is 1.74 %, foreskin 4.74 % | use border/deep-ring-only anchors for small control groups; our earlier diagnosis showed the anchors (not fibres) cap small-ring contraction. This is our biggest gate-quality fix. |
| `rig_shaft` base ramp over 4 cm, exclude scrotum/testis weights; 4 strongest; weight-smooth | closest-tet `PelvicSkinCoupling` with distance fade 0.05 m, no per-bone weighting | add group-based weights for new controls (e.g. shaft chain ramp) and a per-level fade; avoid a single global 0.05 m fade across small structures. Also use exclusion masks like scrotum/testis to avoid cross-capture. |

## 4. Ordered, concrete next fixes (proposal, not implemented here)

1. **Openings API from the real rings** (cheap, high value): derive
   `pelvic_openings` from the lumen-skin ring order / vertex sets so gates and
   consumers stop hard-coding `old_skin + 40`; add resting centre, axis,
   ring radius, and a helper for opening area. This mirrors Rosebud's
   weight-derived opening detection without needing bones.
2. **Opening/dilation states** as real tet drivers: `open_vagina` /
   `open_anus` prescribed ring dilation (targets from the Houdini study:
   introitus area ×3.063; reference keys 20.6 mm / 16.4 mm max), plus
   `retract_labia`, `pucker_anus`, `no_arousal`, `foreskin_33/66/n33`,
   `urethra_open`. Today we only have contraction, bend and surface
   `PelvicState`; this is the largest missing functional family.
3. **Split existing multi-station groups into sub-controls** (no new geometry
   needed): labia majora/minora by station (3 sub-groups each side),
   clitoris glans/hood by station, anus quadrants × 2 axial levels,
   foreskin by 3 stations, shaft to 7 segments (add 2 groups from the same
   tube). Keep existing group ids/names for gates to remain stable.
4. **Add missing named erectile groups**: `pelvic_corpus_clitoridis_l/r`,
   `pelvic_corpus_cavernosum_l/r`, `pelvic_corpus_spongiosum`,
   `pelvic_cervix`, `pelvic_perineum_l/r`. Reference topology arms:
   clitoris + hood + urethra, cavity front/back, anus front/back +
   squetch chains.
5. **Anchor audit**: for small activation groups (quadrant ring, foreskin,
   scrotum) reduce hard coverage anchors to border/deep-ring only, then
   retune gates toward ≥5 %. This matches our earlier diagnosis and the
   reference's principle that only roots/tendon ends are pinned.
6. **Torso-unit scaling** instead of stature h for all new structures, then
   re-measure gate numbers (compare against reference torso unit without
   copying any mesh).
7. **Secondary softbody**: optional damping/wobble/inertia per tet group
   (parameters from GN Tools' Softness / Shape Damping / Drag / Pose
   Attraction names only), and collision queries between shaft/glans and
   canal. Do not add a GN Tools or Houdini dependency.

## Licence boundary

No reference data was imported. Nothing from `persona/anatomy` or
`j3games/rosebud` was written into the repository; no add-on, script or node
group was executed against our assets. No licence grant was verified, so treat
this as a measurements-only study note.
