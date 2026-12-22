# Indexed DNA 2.8 reader and evaluator

`foreplay_persona::dna_v28` is a clean-room, pure-Rust reader for the indexed
OpenRigLogic DNA streams found inside MC Tina and other UE 5.8 MetaHuman
packages; `foreplay_persona::dna_v28_eval` evaluates the decoded behavior. Both
complement the layer-table validator in
[`dna_interchange`](../../crates/foreplay-persona/src/dna_interchange.rs) and
do not depend on the OpenRigLogic runtime.

## Usage

```sh
cargo run --locked -p foreplay-persona --example inspect_dna_v28 -- \
  port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna
cargo run --locked -p foreplay-persona --example inspect_dna_v28 -- \
  port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna --json
```

```rust
use foreplay_persona::{DnaV28Document, DnaV28Error};

fn inspect(bytes: &[u8]) -> Result<(), DnaV28Error> {
    let dna = DnaV28Document::parse(bytes)?;
    assert_eq!(dna.version, [2, 8]);
    for lod in dna.lod_summaries() {
        let _ = (lod.joint_count, lod.mesh_count, lod.vertex_position_count);
    }
    if let Some(behavior) = dna.behavior_summary() {
        let _ = (behavior.psd_count, behavior.joint_group_count);
    }
    Ok(())
}
```

`DnaV28Document::parse` accepts a slice beginning at the DNA signature (or an
enclosing buffer whose first bytes are the signature). Layer ranges come from
`DnaInterchangeIndex`; extra carrier bytes after the indexed stream are
tolerated. The decoder requires file version 2.8, `desc` 1.1 and `defn` 1.1;
`dsce` 1.0, `geom` 1.1 and `bhvr` 1.1 are decoded when present.

## What is decoded

### Descriptor, definition and extension (`desc`, `defn`, `dsce`)

- `DnaV28Descriptor`: name, raw archetype/gender/age IDs, metadata key/value
  pairs, translation/rotation units, coordinate-system axis IDs,
  `lod_count`, `max_lod`, `db_complexity`, `db_name`;
- `DnaV28DescriptorExt`: rotation sequence, per-axis signs and face winding
  order when `dsce` exists;
- `DnaV28Definition`: GUI control names, raw control names, joint names and
  parent indices, mesh names, blend-shape channel names, animated-map names,
  mesh-to-blend-shape mapping, cumulative joint hierarchy, neutral joint
  translations and rotations, and the four per-LOD index mappings
  (joints, meshes, blend-shape channels, animated maps). Every LOD list can be
  queried directly; `lod_summaries()` expands them and includes geometry totals
  when `geom` is present;
- `DnaV28LodMapping` stores `lods` (row per LOD) and `indices` rows, so LODs
  that share a row are preserved instead of being flattened.

### Full geometry payload (`geom`)

`DnaV28Geometry` now holds a `DnaV28MeshGeometry` per mesh (the old
`DnaV28MeshSummary` name is a backwards-compatible alias). Each mesh contains
the complete decoded raw payload, not just counts:

- `positions: Vec<[f32;3]>`, `texture_coordinates: Vec<[f32;2]>`,
  `normals: Vec<[f32;3]>`;
- `vertex_layouts: Vec<DnaV28VertexLayout { position_index,
  texture_coordinate_index, normal_index }>`;
- `faces: Vec<DnaV28Face { layout_indices }>`;
- `skin_weights: Vec<DnaV28VertexSkinWeights { weights, joint_indices }>`;
- `blend_shape_targets: Vec<DnaV28BlendShapeTarget { deltas, vertex_indices,
  blend_shape_channel_index }>`;
- declared byte size, counts, and `maximum_influence_per_vertex`.

`DnaV28Geometry::fingerprint()` hashes every decoded value in the same
category-wise order as the C++ OpenRigLogic probe. Both reference streams are
**bit-identical** to OpenRigLogic for every category (hash diff empty):

| Geometry element | Face total | Face hash | Body total | Body hash |
| --- | ---: | --- | ---: | --- |
| Positions | 68,744 | `448367052c12f275` | 42,390 | `adf63d57b6743f70` |
| Texture coordinates | 71,170 | `c1a5fa2e44ed8c33` | 46,115 | `1c7d8c68a48e1a1a` |
| Normals | 68,744 | `f63546fa281035a7` | 42,390 | `73a158f7e10f9fad` |
| Vertex layouts | 71,170 | `640dd86bcc5d2474` | 46,115 | `66347f2c697fe0e2` |
| Faces / indices | 65,820 / 260,488 | `da88a1948e1aace9` | 42,376 / 169,348 | `9b5e086ff8ed3752` |
| Skin-weight sets / values | 68,744 / 363,935 | `35a45f760977b1d4` | 42,390 / 226,426 | `c47930cffb3c0705` |
| Blend targets / deltas | 0 / 0 | empty hash | 0 / 0 | empty hash |

The maximum influences per vertex sum to 268 (face) and 32 (body). Face mesh 0
has 24,049 positions, 24,408 texture coordinates, 24,049 normals, 24,408 vertex
layouts, 24,002 faces, 96,008 face indices, 24,049 skin-weight sets, 169,759
weights and maximum influence 12. Body LOD0 has 30,455 positions, 32,334
texture coordinates and vertex layouts, 30,455 normals, 30,408 faces, 121,632
face indices, 30,455 skin-weight sets, 176,491 weights and maximum influence
12. The geometry fingerprint and per-mesh counts are asserted in the
real-reference test.

### Behavior raw arrays (`bhvr`)

`DnaV28Document::behavior` is `Some(DnaV28Behavior)` when the layer is present:

- `DnaV28Controls { psd_count, conditionals, psds }` with the literal
  `DnaV28ConditionalTable` arrays (`input_indices`, `output_indices`,
  `from_values`, `to_values`, `slope_values`, `cut_values`) and the sparse
  `DnaV28PsdMatrix { rows, columns, values }`;
- `DnaV28Joints { row_count, col_count, joint_groups }`, where each
  `DnaV28JointGroup` contains `lods`, `input_indices`, `output_indices`,
  `values` and `joint_indices`;
- `DnaV28BlendShapeChannels { lods, input_indices, output_indices }`;
- `DnaV28AnimatedMaps { lods, conditionals }`.

Names are the upstream raw field names. No extra semantics are assigned to
indices beyond what those layers store; evaluation lives in the companion
`dna_v28_eval` module. The derived upstream helpers such as joint-variable
attribute indices are not decoded.

## Reference measurements (MC Tina, UE 5.8 DNA 2.8)

The 11-layer streams at `port_mounts/persona-mc-tina-dna/` were read with both
this decoder and the MIT-licensed OpenRigLogic reference reader. Counts match.

| Measurement | Face | Body |
| --- | ---: | ---: |
| LODs | 8 | 4 |
| Joints | 870 | 342 |
| Raw controls | 263 | 176 |
| GUI controls | 174 | 0 |
| Blend-shape channels | 0 | 0 |
| Animated maps | 82 | 0 |
| Meshes across LODs | 50 | 4 |
| Total geometry positions | 33,845 at LOD0 | 30,455 at LOD0 |
| Total faces | 32,231 at LOD0 | 30,408 at LOD0 |
| PSD count (`controls.psd_count`) | 545 | 0 |
| PSD sparse rows / columns / values | 1,430 each | 0 |
| Joint matrix `row_count` / `col_count` | 7,830 / 814 | 3,078 / 390 |
| Joint groups | 122 | 72 |
| Joint-group LOD entries | 976 | 288 |
| Joint-group input indices | 16,836 | 214 |
| Joint-group output indices | 4,873 | 1,702 |
| Joint-group values | 945,107 | 6,034 |
| Joint-group joint indices | 870 | 234 |
| Blend-shape channel LOD entries | 8 | 0 |
| Animated-map LOD entries | 8 | 0 |
| Control conditional arrays | 259 each | 0 |
| Animated-map conditional arrays | 258 each | 0 |

Per-LOD face counts:

| LOD | Joints | Mesh sections | Positions | Faces | Animated maps |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 840 | 9 | 33,845 | 32,231 | 82 |
| 1 | 617 | 9 | 18,649 | 17,551 | 82 |
| 2 | 413 | 8 | 9,283 | 8,959 | 0 |
| 3 | 301 | 7 | 3,789 | 3,653 | 0 |
| 4 | 84 | 5 | 1,796 | 1,896 | 0 |
| 5 | 70 | 4 | 788 | 888 | 0 |
| 6 | 41 | 4 | 383 | 424 | 0 |
| 7 | 26 | 4 | 211 | 218 | 0 |

The descriptor reports `Archetype`, archetype/gender/age 5/1/24, metadata
`archetype=Eu`, cm / degrees, left/up/front, xyz, positive signs and CCW
winding. The body descriptor has an empty name, 0/2/0 and no metadata. Both use
DB complexity `A1`; DB names are `MH.6` and `MHB.1`.

Raw behavior spots also match upstream: first face PSD rows
`[263,263,264,264,267,267,267,268]` and columns `[0,2,1,3,0,2,4,1]`; face
animated-map LOD rows `[258,258,0,0,0,0,0,0]`; face conditional inputs begin
`[0,265,20,324,1,266,21,325]`. These are reference assertions in tests that
cleanly skip if the ignored reference files are absent.

## Evaluation bridge

`foreplay_persona::dna_v28_eval::DnaV28Evaluator::new(&document)` compiles the
decoded behavior into evaluation plans. `evaluate_lod(raw_controls, lod)` returns
`DnaV28Evaluation { lod, rbf_values, psd_values, joint_outputs,
blend_shape_outputs, animated_map_outputs, limitations }`. The stage entry point
`evaluate_psd(raw_controls, lod)` runs PSD-only with the RBF block zero, which is
also how it is checked against OpenRigLogic. `capabilities()` and
`control_layout()` report which stages and control blocks are available.

```sh
cargo run --locked -p foreplay-persona --example evaluate_dna_v28 -- \
  port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna --lod 0 --pose deterministic
```

Implemented clean-room stages:

- **RBF** from `rbfb` + `rbfe`: additive/interpolative solvers, Gaussian,
  exponential, linear, cubic and quintic weights, Euclidean/quaternion/swing/
  twist distances, automatic radius, target scales, normalization, cutoff and
  pose-output accumulation;
- **PSD**: control buffer layout, sparse PSD definitions, the zero-threshold
  column-defragmentation pass, LOD control registration, and multiplicative
  evaluation exactly as `PSDNetImpl::calculate`;
- **Animated maps**: conditional-table forward pass, including the factory's
  `from > to` swap and interval skipping;
- **Blend shapes**: the upstream `BlendShapesImpl::calculate` control-index
  copy. For each LOD it zero-fills the channel output and copies the first
  `blend_shape_channels.lods[lod]` inputs to their `output_indices` slots.
  Both MC Tina references have zero channel names: face carries 8 LOD counts
  (all zero) and body has an empty LOD array (upstream `BlendShapesNull`
  handling) and both return `blend_shape_outputs = Some(vec![])`.
  `capabilities.blend_shapes = true` means the stage is implemented, not that
  the document contains channels;
- **Joints**: BPCM joint-delta evaluation for the Euler-angle face path, after
  the same defragmentation; outputs are deltas and do not add the decoded
  neutral transforms. Quaternion rows are converted with all six upstream
  `tdm::rot_seq` Euler orders (`xyz, xzy, yxz, yzx, zxy, zyx`) from
  `dsce.rotation_sequence`, including the upstream per-axis signs; the xyz
  order and its oracle output are unchanged.

The reference face evaluator is checked stage-by-stage against OpenRigLogic via
[`persona_dna_v28_eval_probe.cpp`](../../scripts/persona_dna_v28_eval_probe.cpp):

- PSD stage-only arrays are **bit-exact** for deterministic poses across all 8
  LODs (FNV-1a64 hashes match; PSD per-LOD output counts 545,545,545,545,529,
  513,511,490 match).
- Animated maps for `jawOpen`, `eyeBlinkL`, `mouthCornerPullL` match full-array
  hashes and nonzero counts 2/4/10 at LOD0 and 0 at LOD7.
- Face joint outputs match full-array hashes and nonzero counts 3120/577/2155 at
  LOD0 and 89/29/55 at LOD7 for those controls; `jawOpen` is byte-for-byte
  equal over all 7,830 outputs.
- A deterministic pose after RBF+PSD differs from the FMA-contracted upstream
  library only at float-rounding scale: RBF max abs difference 7.8e-8, PSD
  5.4e-8 and joint outputs 2.67e-5, with counts and structure equal. This is
  attributed to upstream FMA contraction.
- Face RBF nonzero count is 15 for the deterministic pose (18 values), and
  body RBF matches 108 nonzero values within 6.31e-4 due to SwingAngle rounding.

The **Quaternion body path** and `twsw` (twist/swing) are now evaluated too.
The body streams decode 8 twist and 8 swing solvers, and the evaluator filters
joint groups by the decoded `jbmd` representation (BPCM gets translation/scale
plus Euler rotation rows; the quaternion builder gets quaternion rotation rows).
For the deterministic raw pose it returns all 3,078 body joint outputs with
oracle-matching nonzero counts **1232 / 549 / 40 / 40** across LOD0–LOD3. Named
`calf_l.qx = 1` and `upperarm_l.qx = 1` affect 29 and 39 components, matching
OpenRigLogic. Twist/swing is required: disabling it changes the deterministic
count to 1192 and the named counts to 29/36. Deterministic output differs from
the FMA-contracted upstream by at most 0.0131, but feeding upstream RBF values
into this joint path reduces the difference to 3.05e-5, isolating the remainder
to the known RBF rounding difference. The named `calf_l.qx` case is within
4.77e-7; `upperarm_l.qx` is within 9.08e-4.

Still not evaluated: ML layers. Both references carry `mlbh` (24 all-zero bytes)
and `mlbe` (20 all-zero bytes); the upstream reader reports 0 ML controls, 0
neural networks, 0 ML types/operation sets and 0 ML-joint arrays for both.
Those layers remain undecoded (their upstream schema includes neural-network
layers/activations and Gather/Scatter/MLP/WeightedSum operation graphs). The
evaluator and FK/LBS skinning bridge support all six Euler rotation orders;
unknown sequence IDs are rejected explicitly. Twist/swing for the face is
empty.

## FK/LBS skinning bridge

`foreplay_persona::dna_v28_skin::skin_dna_v28(&document, Option<&DnaV28Evaluation>, lod)`
combines decoded neutral joint transforms with the default 9-float joint output
layout and skins every mesh in the LOD. `DnaV28SkinnedGeometry { lod, meshes }`
returns, per mesh, posed positions in the mesh position order, layout-order
positions (`layout_positions`) and normalized inverse-transpose LBS normals.
`None` evaluation returns the neutral/bind pose. `to_preview_meters` applies the
reference exporter convention (mirror X for left/up/front, cm→m); the core API
keeps native DNA units and basis.

The 9-float per-joint layout is `[tx, ty, tz, rx, ry, rz, sx, sy, sz]`:
translation is `neutral_translation + delta`, scale is `1.0 + delta`, and
rotation is `quat(neutral_euler) * quat(delta_euler)` using the document’s rotation sequence and signs (all six sequences).
World transforms follow parent-first hierarchy; skin matrices are
`world * inverse(bind_world)` and vertices use weighted skin blends with rest
fallback when weights sum to zero.

The render gate uses `skin_dna_v28`, checks 33,845 face LOD0 vertices move under
`jawOpen` and 30,455 body vertices are produced for a deterministic body pose.
The skin oracle (`persona_dna_v28_skin_probe.cpp`) matched all 9 face LOD0
meshes for neutral, blink, smile and jaw-open poses within **4.77e-7–5.96e-7 m**
after preview-basis conversion (33,845 vertices / 101,535 floats per pose; hashes
not bit-identical because of float rounding). Normals have no upstream oracle;
they are checked finite and unit length.

Example:

```sh
cargo run --locked -p foreplay-persona --example skin_dna_v28 -- \
  port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna --lod 0 --pose jaw-open
```

Remaining: the skinning bridge is standalone; its own runtime adapter exists
in `dna_v28_runtime`/`dna_v28_ecs`, but the old `PersonaRigSolver` path is
separate. The preview-basis helper is specific to the reference exporter
convention.

## Owned runtime adapter

`foreplay_persona::dna_v28_runtime::DnaV28Character { pub document }` is the
borrow-free runtime entry point. It offers `from_bytes`, `from_document`,
`evaluate(raw, lod)`, `skin(raw, lod)`, `skin_neutral(lod)`,
`skin_optional(Option<&[f32]>, lod)` and
`evaluate_persona_output(raw, lod) -> Result<PersonaRigOutput, DnaV28EvalError>`.
It rebuilds the evaluator plans from its owned document per call (no
self-referential state or unsafe).

`evaluate_persona_output` copies native evaluator PSD values into a fresh
length-808 `PersonaRigOutput::psd_values` (zero-padded), maps each nine-float
joint output to `PersonaJointDelta9`, and leaves `blendshape_weights` empty.
Because legacy `PersonaJointDelta9` translations pair with `rest_positions_m`,
the adapter converts centimetre translation deltas to metres (`* 0.01`);
rotations stay in v2.8 default-evaluator Euler degrees and scales stay as
signed deltas. It does not remap v2.8 Euler order to the legacy ZYX helper
convention; use `DnaV28Character::skin` for exact v2.8 deformation.

### ECS system

`dna_v28_ecs::DnaV28Rig` is a Bevy `Component` holding
`Arc<DnaV28Character>`. Add it with `PersonaExpressionState`, `PersonaLodTier`,
`PersonaDirtyFlags` and `PersonaRigOutput`, then schedule
`evaluate_dirty_dna_v28_personas_system`. It maps Hero/Near/Crowd/Impostor
tiers to DNA LOD 0/1/2/3, skips entities whose `expression_dirty` is false,
evaluates `evaluate_persona_output` for dirty entities, replaces
`PersonaRigOutput` and clears only `expression_dirty`. On evaluation error the
old output is kept and `expression_dirty` remains set (skip/retry; no unwrap).
Face (263 raw controls) fits the legacy expression array; the body's 176
raw controls use the leading 176 slots positionally. The output is
field/unit-compatible with `PersonaRigOutput` (not a rewrite of legacy Euler
order semantics for exact skinning).

## Limits and next step

The reader now decodes all metadata layers, raw behavior, RBF, twist/swing and
joint-behavior metadata, plus the complete geometry payload (positions, UVs,
normals, layouts, faces, skin weights and blend targets). The evaluator
reproduces the face and body joint, blend-shape and animated-map stages as
described above (both references have zero blend-shape channels, so that
output is an empty vector) and supports the six upstream Euler rotation
orders. It still does **not** evaluate ML (zero in both references). FK/LBS
skinning and neutral/posed vertex generation are implemented
in `dna_v28_skin`, but they are not yet integrated into Persona's existing
synthetic `DnaReader`/`PersonaRigSolver` or the main animated scene. A first
matched-camera clay board exists; full shaded/groom/posed parity remains open.

The existing synthetic `DnaReader`/`PersonaRigSolver` remains separate. A later
milestone can attach this decoded data to the runtime or replace the synthetic
path once neutral-transform application, mesh assembly, and visual checks are
implemented.
