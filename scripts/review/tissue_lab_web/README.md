# Persona jiggle lab — Three.js source

`main.js` is the source of `../static/tissue-lab.js`, the live browser lab for
the production Persona soft-tissue kernels. It is bundled with three.js r180
(MIT) and its `OrbitControls` and `RoomEnvironment` addons.

## Build

```sh
cd scripts/review/tissue_lab_web
npm install
node build.mjs
```

`build.mjs` writes `scripts/review/static/tissue-lab.js` (minified ES module,
about 550 kB). With an existing dependency directory instead of `npm install`:

```sh
ESBUILD_MODULE=/path/to/node_modules/esbuild/lib/main.js \
TISSUE_LAB_NODE_MODULES=/path/to/node_modules \
node build.mjs
```

The WebAssembly binary next to it comes from `../tissue_lab_wasm`; its README
has the build command. The real-body geometry comes from
`scripts/extract_tissue_lab_bodies.py` (reads the local MC Tina high-quality
tissue review GLB + profile and writes `../static/tissue-lab-tina.json.gz`).

## What the page does

* Loads `tissue-lab.wasm` from the same directory as the module
  (`new URL("./tissue-lab.wasm", import.meta.url)`).
* Builds the canonical 12-tet fan and the 4×4×4 and 6×6×6 conforming grids for
  the Block view. These are the same cages as
  `scripts/cook_persona_tissue_benchmark.py` (`grid_cage` and the fixture in
  `scripts/persona_tissue_reference.py`).
* Adds a Body selector: Block, Tina · breasts, Tina · glutes and the field-only Tina · thighs. Tina loads
  `tissue-lab-tina.json.gz` (four authored close-up cages, real skin triangles,
  rest-pose body/head meshes) and runs one tetrahedral state per active region
  (two independent wasm instances). The body context is the full rest-pose
  skinned Tina body mesh plus its head (~108k triangles) and shares the tissue
  skin material (the active cage uses a small polygon offset to avoid
  z-fighting). Tina clothing is static context only; the v4 garment solver is
  not in the browser lab.
* Tina · thighs is field-only (no tetra cage): two geometry-found upper-thigh seeds drive geodesic 24 cm skin sleeves (487 verts / 744 cm² per side, 974 / 1,488 in total) via `thigh-sites.js` + the Phase 4 `squishy-field.js` damped vertical jiggle mode; Bounce and Run (anti-phase legs) drive it. Descriptor = `{mask, weights, thickness, softness, frequency, damping}`. See `docs/persona/thigh-field.md`.
* Drives a spherical pinch finger (a point projection against a sphere) for
  the Pinch motion, on the block's +X face or on Tina's front-most skin point.
  Squeeze retracts the plate through the full 30 mm clearance plus 20% depth.
* Tina Bounce/Sway are localized: the body context and pinned rim never move.
  Per part, `tinaLocalWeights` gives each free surface point a smooth falloff
  from its distance to the nearest pinned vertex. `localTargetsAt` offsets
  only those free points (vertical for Bounce, world X for Sway) and passes the
  full target array through `tet_step_targets`. Motion level is scaled to the
  cage: `localSafe = 0.5 * max rim distance`, capped at 1.1× by the slider.
* Tina Press / Grip are whole-organ contact. `tinaContactFrame` derives the
  local frame from each cage: the press axis is the pinned-rim centroid → free
  surface centroid direction, e1/e2 span the perpendicular plane and all
  extents are measured on the free (movable) vertices. Press moves one
  local-frame half-space plane `contactDepth` (default 12 mm) inward from the
  free front-most point with the Rate pulse; Grip closes two opposed planes on
  the free e1 extents by the same total depth. `contactPlanesAt` produces the
  planes and `Engine.tetSetPlanes` hands them to the new `tet_set_planes` wasm
  export (point + normal, 6 f32 per plane), whose projection keeps dynamic
  tissue on the negative side with the same 1 µm slop as the block plate. The
  block path never calls it and its benchmark numbers are identical. A second
  export, `tet_set_spheres`, accepts extra sphere pads on the same contact
  path (the wasm verifier exercises two 35 mm pads).
* Drives the spring tier with `spring_step` (the production
  `SecondaryMotionState::step`) and the tetrahedral tier with `tet_step`
  (`TetrahedralTissueState::step_with_contact`). No physics is duplicated in
  JavaScript.
* Exports `mountTissueLab(root)` and auto-mounts every
  `[data-persona-tissue-lab]` element. `review.js` calls the same function when
  its sanitized reader shows the lab document.

The matched 4-second driver is generated in `MATCHED_DRIVER` from the same
closed-form ramps as `persona_tissue_reference.py`; there is no fetched fixture.
The garment panel uses the swept plane projection with the production 1 µm
inward slop. The matched driver and Squeeze both travel from the 0.15 m rest
plane to 0.8 × depth (0.096 m).

`verify_wasm.mjs` checks the geometry/driver identity, the published 12 / 384 /
1,296 / 2×8 implicit benchmark numbers, the 30 mm bounce, the sphere pinch,
the spring tier and the whole-organ Press / Grip local-frame contact (12 mm
compression, ≥90 % free cage vertices moved, ≥5 % silhouette growth, 0
rollbacks; plus a two-sphere pad grip). `scripts/verify_tissue_jiggle_lab.py` wraps it with the static
artifact, reader and Tina-bundle checks.

`window.__foreplayTissueLab` exposes the running lab object for verification.
