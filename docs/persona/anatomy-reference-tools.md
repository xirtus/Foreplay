# Standalone anatomy reference tools — Blender audit

Reviewed 2026-12-20. **Reference only; local, license-unresolved.** These
files were inspected read-only in Blender 5.2.0 LTS (headless) and are not
added to the repository, imported into Foreplay, or treated as distributable
assets. See the wider [anatomy review](humanoit-anatomy-review.md).

Files under `/Users/xmacbookm5/Projects/persona/anatomy/`:

| file | bytes | sha256 |
| --- | ---: | --- |
| `V_and_A_V1_hhlseWs.blend` | 7,450,452 | `960877902dbdff38567720d64ba9a352fc151bc74e7f8b2d86e14207ee3ff56f` |
| `penis_simple_v2.2.blend` | 57,741,654 | `512d5f6f67884088cc84994ab5bbd178410fb5bc9334d6216174792ccf3c55c8` |

The names and byte sizes match the two public SmutBase listings discussed in
the main review. **No LICENSE, README, author receipt or download receipt is
present in `persona/anatomy`.** A filename match is not proof of a license.
Do not redistribute, vendor, or ship either file until the source URL,
author, downloaded revision, and permission terms are recorded. Treat both
as all-rights-reserved pending that clearance.

## A. Vulva and anus tool (`V_and_A_V1_hhlseWs.blend`)

### What is present

- One anatomy mesh, **`Vulva and Anus`**, **804 vertices / 846 polygons /
  1,568 triangles** (base cage before modifiers). One connected surface
  component; **38 boundary edges, 0 non-manifold edges**. It is an open
  attachment patch, not a closed standalone body. Two UV layers:
  `UV Genitals`, `UV Genitals Mirrored`. **No material slots are assigned** in
  the file (the Workbench captures below use a flat review colour).
- Modifiers: **Armature → `Vulva and Anus Armature`**, plus **Subdivision
  level 2 (viewport and render)**. The raw base is a low-density cage intended
  to be smoothed.
- World-space bounds (Blender metres): min `(-0.0384, -0.0693, 0.9090)`, max
  `(0.0384, 0.0754, 1.0426)` — about **7.68 × 14.47 × 13.36 cm**. It floats at
  adult pelvis height in the standalone scene; no body, pose, weight-transfer
  target, or fitting context is supplied.
- Unit system METRIC, scale 1.0, frame rate 24. The object is parented to the
  armature. The rig has **165 bones**, one root (`TRUE ROOT`), 76 marked
  deform. Bone-name categories are predominantly labia (70), anus (26),
  vagina (25), vulva-root/clitoral (8), pelvis anchors (2) plus helpers. There
  are **75 vertex groups** on the mesh.
- **95 pose constraints: 90 `STRETCH_TO`, 2 `LIMIT_LOCATION`, 2
  `DAMPED_TRACK`, 1 `TRANSFORM`.** This is a purpose-built soft-tissue rig:
  stretch-to targets move folds/rings over the base, with many anchor helpers.
  It is not a simple shape-key-only prop.
- **Shape keys (7 blocks):** `Basis`, `Retract Labia`, `No Arousal`,
  `Pucker Anus`, `Open Vagina`, `Open Anus`, `Cervix Rest`. All evaluated at
  0.0 in the inspected default state. Shape-key animation data exists.
- **`bpy.data.actions` (7 datablocks):** `Innie`, `Open Anus`, `Open Vagina`,
  `Opened`, `Puckered`, `Resting`, `Vulva and Anus ArmatureAction`. (A manual
  count of eight actions may include a non-datablock helper; Blender's direct
  enumeration here is seven.) These are available presets on top of the
  continuous controls, not separate mesh variants.

### Control quality against our requirement

- **Strong for female vulva/anus deformation.** The separation of shape
  presets (retract, pucker, open, resting) from a dense live rig of folds,
  rings and canal anchors is much richer than a single open/close morph. It
  demonstrates how a small patch can have local controls without remeshing
  the whole body.
- **But it is not a production body layer yet.** 165 bones and 90 stretch
  constraints are expensive and hard to retarget onto a different pelvis.
  The mesh is standalone and open (38 boundary edges), has no material, and
  was authored at one pelvis location/scale. It needs a robust attach/seam
  workflow, weight transfer, and a normalized control surface before any
  destination body can wear it.
- **Budget concern:** 804 vertices are carrying 75 vertex groups and a
  165-bone armature. A clean-room native version should use a much smaller
  deform subset (or compute folds procedurally from a handful of curves and
  targets) and hide control-only bones from export/runtime.

### Local neutral/open captures

I rendered two flat-colour Workbench closeups from the completed blend,
without changing or saving the source. Slider values are the named shape
keys; this is a deformation sanity check, not a beauty/material render:

- [vna-neutral.png](../../port_mounts/persona-anatomy-review/vna-neutral.png)
  — 640×640, all shape keys 0.0; silhouette with folded/retracted labia and
  closed orifices.
- [vna-open.png](../../port_mounts/persona-anatomy-review/vna-open.png) —
  `Retract Labia=1`, `Open Vagina=1`, `Open Anus=1`; the opening widens and
  the inner tissue/ring geometry becomes visible, with the surrounding outer
  labia pulled back.

Both are ignored captures under 0.9 MB total. They do not imply a functional
body attachment or finished materials. The Workbench render has no skin,
colour, or subsurface shading.

## B. Penis tool (`penis_simple_v2.2.blend`)

### What is present

- One anatomy mesh **`penis`**, **1,808 vertices / 1,776 polygons / 3,552
  triangles** (base cage). One component; **62 boundary edges, 0 non-manifold
  edges** — an open attach patch. Two UV maps (`UVMap`, `UV_body`). Material
  `Alyx_penis`.
- World bounds with its scene transform/scale: roughly **10.05 × 38.94 ×
  16.54 cm**, centre around Z≈0.86 m in the standalone file. Scene is metric,
  1.0 scale, 30 fps.
- **297 vertex groups** on the 1,808-vertex mesh. Most names are body groups
  from the donor body (`arm_*`, `breast_*`, `anal_*`, etc.) — the anatomy mesh
  carries a whole-body weight table and will need pruning/cleanup before use.
- One armature, **`character_rig`, 24 bones, 16 deform**, with seven parentless
  controls. Main chain: `vagina_mstr_def` → `penis_1_def` … `penis_7_def`;
  branches `penis_urethra_{open,def,def_L,def_R}`, `balls_1_def`,
  `balls_2_def`, `balls_ball_L/R`, and `penis_target`; foreskin controls
  `s_foreskin_{add,f,33,66,n33,anim,distance}`. Only 24 bones — much cheaper
  than the vulva rig.
- **8 pose constraints: 5 `ACTION`, 2 `TRANSFORM`, 1 `LIMIT_SCALE`.** The
  foreskin block uses action/transform drivers to slide a control chain.
- Modifiers in order: **Armature → `penis_seam` DATA_TRANSFER → Subdivision
  level 3 → Displace**. The data-transfer “seam” and displace setup are a
  body-fit concern; do not copy them blindly. Subdivision 3 takes the base
  3,552 triangles to roughly 64× that density at evaluation.
- **Shape keys (9 blocks):** `Basis`, `asymmetry` (default 1), `foreskin_n33`,
  `foreskin_33`, `foreskin_66`, `foreskin_f`, `urethra_open`,
  `frenulum_thicker` (default 1), `Key 8`. Some defaults are intentionally
  non-zero; `Key 8` is not descriptively named.
- **3 actions:** `zrig_eyelids_up_openclose.003` (frame range −10..10),
  `zrig_foreskin.003` (−50..50), `zrig_pen_hardness.003` (−5..5). The eyelid
  name suggests a reused template/rig naming; confirm before relying on it.
- The scene has the penis plus **8 auxiliary control-shape meshes** (29, 16,
  16, 32, 16, 16, 27 and 36 vertices; named `cs_gen_foreskin`, `cs_gen_open`,
  `cs_pen_rot`, `cs_pen_segment`, `cs_pen_segment_accessory`,
  `cs_pen_segment_accessory_parent`, `cs_pen_segment_base`, `cs_pen_target`).
  There are nine mesh objects total including the anatomy mesh.

### Control quality against our requirement

- **The richest local male soft-tissue reference.** Multiple shaft segments,
  urethral split branches, testicle bones, foreskin shape/action controls,
  asymmetry, urethra opening and frenulum thickness give a meaningful set of
  semantic controls beyond scale or a single erection morph. The three action
  ranges (eyelid, foreskin, hardness) are plausible as continuous drivers.
- **But it is a donor patch with utility baggage.** It is not attached to a
  body, has no material slot on the sole anatomy mesh except `Alyx_penis`,
  and carries 297 whole-body vertex groups, a data-transfer modifier and
  Displace seam. Its 62 boundary edges and high subdivision density make it a
  heavy, fit-specific asset. It is not a clean runtime-ready layer.

## What we can clean-room emulate (not copy)

1. **Separate semantic layer and simple local control chain.** Build our own
   small anatomical detail mesh or generated surface, attached to the pelvis
   with its own explicit bone set and a clear seam mask. Keep the base body
   unchanged; toggle/visibility should be independent from clothing.
2. **Meaningful named shape controls.** For the female layer: a small set of
   retract/pucker/open/rest-like controls and perhaps staged arousal states.
   For the male layer: asymmetry, foreskin coverage steps, urethra open,
   frenulum thickness, shaft curvature/hardness. Evaluate from normalized
   scalars, not raw sculpt deltas.
3. **A compact procedural chain.** A handful of shaft/branch deform bones
   (not a hundred helpers in the runtime), with analytic falloff along the
   chain and volume-preserving cross-section scaling. The 165-bone vulva rig
   is an existence proof, not a performance budget.
4. **Clean weights and attachment.** Normalize weights, limit to an explicit
   deform set, avoid donor-body vertex groups, and define a transferable seam
   band. Evaluate modifiers in a known order and bake only when lossy.
5. **Gates before adoption:** neutral and fully-open/puckered checks; boundary
   count after fitting; no interpenetration with the host body; no garment
   poke-through; stable normals under deformation; bounded triangle counts
   at LOD0–LOD2; license/provenance record. Reject any use of these local
   assets until the license is cleared.

## Provenance / license record still required

The two local blends are reference inputs only. The public SmutBase listing for
the vulva file says the creator permits reference/retopo/re-rig and monetized
use with credit for the base; the Auto-Dick listing asks for credit if the
included model is used. Those are creator statements on a page that currently
serves an Anubis anti-bot challenge, not an SPDX license or a recorded
download receipt. The local filenames match the public listing sizes, but the
license chain is **not independently verified**. No assets from this folder
were added to `fp-engine`; only the ignored renders and this report are new
review outputs.
