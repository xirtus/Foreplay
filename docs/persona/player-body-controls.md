# Play CharacterDocument body controls in Foreplay Player

Status: **implemented Player consumption slice**, 2026-12-20 (round 7; extended
round 8 for multi-mesh documents, round 9 for the prepared-field attachment
path, round 10 for contact measurement and a skin-weight fallback, round 11
for generalizing the prepared-field path to all skin-sharing attachments).
`foreplay-player` evaluates `CharacterDocument.body_controls`
against the same documented MHR v1.2.2 Full Body Starter rest base the Studio
preview uses, and applies the resulting rest positions to the portable
character's draw geometry.

## Data flow

1. `PortablePersonaScene::load` → `load_instance` reads the pinned document via
   the existing `CharacterDocument::read_scene_source_with_groom` (revision and
   source-receipt checks unchanged) and passes `document.body_controls()` into
   portable staging.
2. When `body_controls` is `Some(state)`, staging scans the pinned GLB through
   the MPL-2.0 module
   `foreplay_persona::body_controls_base::BodyControlBaseMesh::find_documented_mhr_starter`.
   It visits every primitive of every mesh and selects the one whose POSITION
   digest and triangle-index digest both match the canonical starter:
   `MHR_STARTER_POSITION_SHA256`
   (`c3a8ed7dae194804a3384fd59c900895658c0ab0f405b57934ff2137e5259640`) and
   `MHR_STARTER_INDICES_SHA256`
   (`b061ad310a82895683b6991a441f8a6231d407c50123cf300290ac4fb1589293`),
   over accessor-order f32 triples / u32 indices. This finds the body in the
   single-mesh `MHR Full Body Starter.glb` and in multi-mesh/multi-primitive
   GLBs such as `MHR Full Body Starter - Studio Shorts.glb` (body = mesh 0,
   primitive 0; three shorts primitives). `from_glb_bytes` remains the strict
   single-mesh/single-primitive constructor.
3. No canonical body primitive (or a non-matching mesh) fails closed with a
   message naming `body_controls` and `MHR Full Body Starter`. Nothing is
   applied to an unrelated mesh.
4. `BodyControlBaseMesh::evaluate(&state)` calls the existing
   `evaluate_body_controls` with `BodyMeasurements::default()` — the same base
   and reference anthropometry the Studio preview uses — and returns the
   evaluated rest vertices (19,455 vertices / 36,874 triangles / 110,622
   indices for the canonical body).
5. In `portable_persona::glb::stage_with_quality`:
   - the located canonical body primitive gets the exact evaluated vertices;
   - every other rendered primitive on the body node's skin (any GLB, no
     digest gate) is batched into the same prepared deformation field via
     `evaluate_body_controls_with_attachment`; its rest vertices are replaced
     by the field result (see below);
   - `BodyControlBaseMesh::skin_weighted_vertex_displacements` remains an
     exported fallback for a skin-sharing primitive outside that batch;
   - other primitives that do not share the body skin are left untouched (and
     still rendered).

   Replacement happens **before** morph-target deltas, node transforms and
   skinning. The neutral `rest` copy stays untouched so the actor center/height
   normalization does not cancel a stature change. A changed evaluation sets
   the existing `deformed` flag, which recomputes normals from the deformed
   triangles; a neutral evaluation leaves authored normals in place.
6. `PersonaInstance` exposes `body_controls: Option<BodyControlState>` and
   `body_control_summary: Option<PersonaBodyControlSummary>`
   (`moved_vertices`, `max_displacement_m`) for diagnostics.

### Prepared-field attachments (all skin-sharing primitives)

Every rendered attachment primitive on the canonical body node's skin now goes
through `foreplay_persona::body_controls::evaluate_body_controls_with_attachment`
in one batched call per load. Landmarks and fit bands come only from the body;
the attachment rest vertices (each skin-sharing primitive's POSITION order,
concatenated) are passed through the same prepared deformation field as the
body. There is no complete-file digest gate any more (round 11): the exact
Studio Shorts file and a JSON-only digest variant stage to **identical draws**,
which the digest-variant test asserts. All three material primitives retain
their original UVs, indices and shared skin. The attachment solver is
per-vertex independent, so batching distinct attachments equals evaluating
each separately. [Original Studio Shorts fixture](mhr-studio-shorts.md)

`BodyControlBaseMesh::skin_weighted_vertex_displacements(evaluation, targets,
target_skin_weights, body_skin_weights)` remains exported as the fallback for
a skin-sharing primitive outside that batch. It considers each target's 32
nearest canonical body rest vertices, keeps up to 8 with positive skin-weight
overlap (weighted `overlap / (distance² + 1e-6)`), and blends their
evaluated-minus-rest displacements; without overlap it falls back to nearest.
Its measured clearance beats plain nearest but it still leaves the +5 cm
crossings listed below, and it is no longer the primary generic path.

## Contact measurement (round 10)

The contact test measures every garment vertex against the closed body
triangle surface (all three shorts primitives, 4,578 vertex samples):

- `inside`: ray-parity test of the garment vertex against the body mesh;
- clearance: `TriMeshCollider3D::collide_sphere` nearest-surface distance in
  metres, signed by the parity test; `below_0.5mm` counts samples below
  `-0.5 mm`;
- `crossings`: garment triangle edges that pierce the body surface (ray cast
  over the body BVH), a proxy for triangle/triangle intersections that nearest
  vertex clearance can miss.

Measured on the real Studio Shorts GLB (fixture present):

| state | inside | below 0.5 mm | min clearance | median | edge crossings | max garment move |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| neutral | 0 | 0 | 4.926 mm | 6.975 mm | 0 | 0 mm |
| `BuildMuscleMass = 1.0` | 0 | 0 | 5.223 mm | 7.403 mm | 0 | 16.311 mm |
| `ProportionHeight = +5.0 cm` | 0 | 0 | 4.731 mm | 6.978 mm | 0 | 29.635 mm |

These are the prepared-field results, now shared by the exact Studio Shorts
bytes and its digest variant (the generic path; the digest variant asserts
identical draws and 0 inside / 0 crossings at +5 cm). The earlier (round 8)
nearest-rest-vertex transfer was the path that recorded contacts: at
`ProportionHeight = +5.0 cm` it gave min clearance 2.520 mm and 4 garment-edge
crossings (inside vertices 0). The prepared field removes those crossings and
keeps more clearance at all three states.

The weighted-anchor fallback was measured on the same fixture at
`ProportionHeight = +5.0 cm`: inside 0, min clearance 4.207 mm, 4 edge
crossings, max garment movement 29.643 mm — versus nearest's 2.520 mm and 4
crossings. Skin weights recover clearance (2.520 → 4.207 mm) but do **not**
clear the 4 crossings. Two other weight-aware candidates were rejected by
measurement: a per-joint least-squares affine skinning transfer produced 11
inside vertices at +5 cm (min -4.003 mm), and a local moving-least-squares
affine over skin-compatible anchors was no better (best min 3.208 mm with 4
crossings; regularized variants traded down to 0.303 mm clearance). The
prepared-field batch is therefore the generic path; weighted anchors remain
the exported fallback.

## Behavior contract

- `body_controls: None`: the new branch is skipped; the staging path is the
  old one, byte-for-byte. All earlier portable Persona tests still pass.
- `Some(BodyControlState::default())` (attached, all-neutral): the evaluator
  returns the rest vertices bit-for-bit, and the Player draw is identical to
  the document-absent draw (positions, normals, UVs and indices), including
  multi-mesh documents.
- `Some(non-default)`: evaluated vertices reach the draw positions. For
  `BuildMuscleMass = 1.0` on the starter the preview and Player agree on
  `moved_vertices = 19,455` and `max_displacement_m ≈ 0.026885187 m`
  (26.885 mm); the largest normalized Player-space position delta measured
  0.015569275 (≈ 26.885 mm / 1.7268 m starter height), and every vertex the
  base evaluation moves by > 1 mm moves in the Player draw while vertices the
  evaluation leaves fixed do not move.
- Multi-mesh: with the Studio Shorts GLB the scene renders **4 draws** — the
  19,455-vertex canonical body and three 1,526-vertex shorts primitives. The
  body applies the exact evaluation and all 19,455 body vertices move for
  `BuildMuscleMass = 1.0`. Shorts receive the body field evaluation before
  skinning. A `Forearm flex` clip still deforms the multi-mesh result.
- Existing paths compose: `persona_clip` playback still skins the evaluated
  rest positions (`AnimatedPart.local_positions`), and named morph controls
  from the document `controls` map or `persona_live_controls` (for example
  `face/blink_left`) still add their deltas on top. The `persona_take`,
  secondary-motion, groom and texture stages are unchanged.
- Revisions still pin their own state: the tests load revision 0 (absent),
  revision 1 (attached neutral) and revision 2 (muscle) from the same
  document and get their own geometry; `publish_controls` keeps the attached
  `body_controls` snapshot; `with_revised_body_controls`, `open`, source
  receipt validation and missing-revision errors are unchanged.

## Tests

Player-side tests are in
`crates/foreplay-player/src/portable_persona/body_controls_tests.rs`; shared
loader/evaluator/transfer tests are in
`crates/foreplay-persona/src/body_controls_base.rs`. Real-asset tests copy the
GLB into a temp fixture and skip with a printed message when the asset is
absent. Studio Shorts is looked up from `FOREPLAY_PERSONA_MHR_STARTER_SHORTS`
or as `MHR Full Body Starter - Studio Shorts.glb` beside the located starter.

```sh
# 7 passed (real MHR starter + Studio Shorts present); skip cleanly without them
cargo test -p foreplay-player --lib portable_persona::body_controls_tests

# 9 passed (includes loader, multi-mesh locate, nearest and skin-weighted transfer tests)
cargo test -p foreplay-persona --lib body_controls_base

# Regression gate: 20 passed, 0 failed, 1 existing ignored (GNM fixture)
cargo test -p foreplay-player --lib portable_persona

# Full persona library: 205 passed
cargo test -p foreplay-persona --lib
```

Explicit asset paths and verbose skip messages:

```sh
FOREPLAY_PERSONA_MHR_STARTER="/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Full Body Starter.glb" \
  cargo test -p foreplay-player --lib portable_persona::body_controls_tests -- --nocapture
```

Coverage:

1. `real_mhr_starter_body_controls_change_portable_player_rest_positions` —
   absent vs attached-neutral draw snapshots are equal; a non-default muscle
   state matches the preview summary, moves the vertices the evaluation moves,
   leaves fixed vertices unchanged, keeps indices/UVs, composes with a
   `Forearm flex` clip and a `face/blink_left` live morph control.
2. `real_mhr_starter_body_controls_preserve_controls_revisions_and_save_load`
   — `with_revised_body_controls`, `publish_body_controls`, `publish_controls`,
   `open`, pinned revisions 1/2, and a missing revision error.
3. `body_controls_on_a_non_starter_source_fail_closed_instead_of_being_ignored`
   — a triangle GLB with an attached state is rejected with the
   `body_controls` / `MHR Full Body Starter` message; without the field the
   same document still loads.
4. `real_studio_shorts_multi_mesh_body_controls_apply_to_the_canonical_body_plus_garments`
   — a multi-mesh Studio Shorts document loads/renders 4 draws without
   `body_controls`; attached neutral equals absent byte-for-byte; a muscle
   state moves the 19,455-vertex body and the 4,578 shorts vertices (all three
   primitives), keeps indices/UVs, and still composes with `Forearm flex`.
5. `real_studio_shorts_body_control_contact_clears_across_controls` — the
   contact table above: neutral, `BuildMuscleMass = 1.0` and
   `ProportionHeight = +5.0 cm` each report inside 0, below-0.5mm 0, min
   clearance > 4.5 mm, 0 garment-edge crossings and the measured movement;
   legacy nearest at +5 cm is measured as the crossing baseline.
6. `skin_weighted_anchor_fallback_improves_over_nearest_clearance` — on real
   shorts at +5 cm, the skin-weight weighted-anchor fallback has inside 0 and
   higher min clearance than nearest (4.207 mm vs 2.520 mm, not more crossings).
7. `digest_variant_studio_shorts_uses_the_same_generic_prepared_field_path`
   — a JSON-only digest variant stages **identical draws** to the exact Studio
   Shorts bytes (4 draws, body 19,455 vertices and garment primitives move)
   and measures 0 inside / 0 garment-edge crossings at +5 cm.
8. Shared tests: single-primitive parsing, neutral identity, non-default
   controls, asymmetric evaluation, malformed bases, canonical starter digests,
   `find_documented_mhr_starter` locating the canonical body in the Studio
   Shorts GLB (mesh 0 primitive 0) and returning none for an unrelated GLB,
   nearest-rest-vertex displacement matching brute force, and the skin-weighted
   transfer API (fallback to nearest without overlap, length validation).

## Limits

- Multi-mesh/multi-primitive GLBs are accepted **only when they contain a
  primitive whose POSITION and index digests are the canonical MHR v1.2.2
  Full Body Starter body**. A document whose source has no canonical body
  primitive still fails closed at scene load with a `body_controls` /
  `MHR Full Body Starter` error. `body_controls: None` documents are
  unaffected and still load any source.
- Body-control evaluation is **rest-pose only**, once per
  `PortablePersonaScene::load`. There is no per-frame body-control animation
  or hot update; publish a new document revision and reload the scene to
  change the state.
- Vertex order and topology of the canonical body must be the starter's.
  Body-control fields are not retargeted to arbitrary skeletons or meshes.
- All skin-sharing attachments now use the prepared field (no digest gate).
  This is still a rest-pose spatial field over the body-derived frame, not a
  seam/contact/cloth solver; the attachment does not contribute landmarks or
  fit bands. Other meshes that do not share the body skin remain unchanged.
  The exported weighted-anchor fallback still leaves 4 garment-edge crossings
  at +5 cm (min clearance 4.207 mm vs nearest 2.520 mm) and is not used while
  the primitive is included in the prepared-field batch.
- Contact numbers are sampled garment-vertex/edge measurements against the
  triangle mesh, not a continuous collision proof or cloth simulation.
- The GPL `foreplay-editor` `super_persona_preview.rs` (`MhrPreviewBase`) was
  left untouched. The shared MPL loader is the one the Player uses; moving the
  editor preview onto it is follow-up work.
- As in round 6, `SuperPersonaProgram`'s project-level `body_controls` is not
  synchronized with `CharacterDocument::body_controls`, and there is no
  Studio body tab. This slice only consumes the document field in Player.
- No new measurement or solver semantics were added to body-control
  evaluation: the evaluator remains `evaluate_body_controls` /
  `evaluate_body_controls_with_attachment`.
