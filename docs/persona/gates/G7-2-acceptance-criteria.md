# G7-2 acceptance criteria — round 56 criterion clarification

**Status:** criterion clarification only. No gate state change: G7 remains FAIL
3 PASS / 1 FAIL (G7-2 FAIL) pending the evidence below. This note defines what
a G7-2 PASS submission must show; it is not a pass.

## Ruling on the two questions

1. **A predeclared, distance-scaled “no visible gap” comparison can suffice.**
   The spec does not require pixel identity across tiers; a distance-scaled
   metric is the right reading of “no visible gap”. The 512² near-field
   same-frame measurement is not the right denominator: compare at the actual
   screen size/FOV where each tier is used. The tolerance must be committed
   before capturing and applied symmetrically; a threshold selected after
   seeing results is not acceptable.
2. **A real alternate body or cloth mesh is NOT an absolute requirement.**
   G7-2 says the transitions must *preserve* identity, skin, groom and cloth
   with no visible gap; it does not say every subsystem must have a different
   draw set. Shared non-groom draws are acceptable if explicitly reported and
   proven invariant across tiers. At least one genuine tier-differentiated LOD
   must exist: the authored-groom budget (full → 1/2 → 1/4 → 0; measured
   68,005 → 34,002 → 17,001 → 0 curves) satisfies that. No impostor billboard,
   body mesh, or cloth LOD is required merely to check the box. The previous
   “smallest gap: add alternate body/cloth LOD” wording is therefore a
   preferred engineering route, not a textual gate prerequisite.

## Required evidence for a G7-2 PASS

### 1. Path and tier semantics

- Use the **generic file-backed published-revision loader**
  (`PortablePersonaScene::load`), never Fernbank-specific or synthetic pack
  shortcuts. Same scene revision/character digest/controls/cloth state.
- Exercise the actual Player distance tiers: `<6 m HeroLod0`, `6≤d<18 m NearLod1`,
  `18≤d<45 m CrowdLod2`, `d≥45 m ImpostorLod3` (exact canonical thresholds).
- Prove tier assignment (map NodeId→tier) at both sides of each boundary and
  prove the camera-driven update is the one that runs in the real frame path.

### 2. Real LOD delta and preservation

- Report what changes per tier: authored-groom budget and measured curves /
  packed segments / bytes (round54: 68,005 / 34,002 / 17,001 / 0 curves;
  segments 6,094,372 / 3,047,218 / 1,523,620 / 0; 50 / 25 / 0 %).
- State each other subsystem as **shared/unchanged** (body/skin/cloth/tissue
  draws), with the invariant proof: same source hashes/counts, same draw
  lists, same revision, controls, body-control and cloth playback state after
  each transition. Shared non-groom draws do not count as LOD reductions.
- Do not call tiers with no changing draw set an LOD; the groom ladder is the
  real delta now. Do not add a fake “decimation” claim for shared draws.

### 3. Predeclared distance-scaled no-visible-gap measurement

Commit a machine-readable tolerance contract **before** capture (e.g.
`G7-2-tolerance-contract.json`) containing at least:

- capture resolution = actual shipping viewport (or a declared scaled target
  with its scale factor); vertical FOV, camera height, lighting, pose/clip
  time, frame index, and seed;
- actual camera distances covering each tier's **worst case** and both sides
  of each boundary (e.g. 5.9/6.0/6.1, 17.9/18.0/18.1, 44.9/45.0/45.1 m) plus
  representative mid-tier distances;
- reference for each comparison: same frame, same camera, same revision/scene,
  previous higher tier (and optionally full-quality/hero reference);
- exact metric definitions and **numeric per-distance/per-tier thresholds**
  frozen before capture; thresholds cannot be tuned afterward.

Required measurements (report per tier and per boundary):

1. **full-character silhouette**: pixel area and IoU / symmetric difference
   against the previous tier (and vs hero at the same projected distance);
2. **uncovered gap/hole**: connected pixels outside the character mask inside
   the intended silhouette, or exposed interior hole pixels (count, area,
   largest connected component/bbox). Define an allowable anti-aliasing band
   explicitly; background/shape-level gaps above it fail;
3. **identity/skin/cloth preservation**: pixels outside the LOD-changing
   region (hair) must stay within the predeclared per-channel delta; the
   round54 observations are max 4/255 outside hair at Near/Crowd and 2/255 at
   Impostor — cite the threshold chosen, not a post-hoc tolerance;
4. **transition continuity**: cross each tier boundary in both directions in
   the actual frame path and measure the pop/delta between adjacent frames;
   a static same-frame comparison alone does not prove transition continuity;
5. **identity/feature preservation**: same character digest/revision, feature
   presence (eyes/teeth/body/cloth), no missing surfaces/seams; the tier must
   not alter the loaded state.
6. **cost** (existing): groom budget/segments/bytes or GPU time; capture time
   single-shot is descriptive, not a controlled benchmark.

A suggested default numeric contract if the team has no stronger one:
full-character silhouette IoU ≥ 0.99 vs previous tier at each tier's nearest
utility distance; zero connected uncovered gap > 2×2 pixels at the shipping
viewport and total uncovered hole area ≤ 0.05 % of the character mask; no
pixel >8/255 channel change outside the hair/LOD region; no boundary-crossing
frame-change cluster > 2×2 px. These are proposed defaults to be predeclared
and audited, not a spec number; the required thing is a defensible,
predeclared, same-metric threshold that makes “no visible gap” testable.

### 4. Visual path and fallback

- “No visible gap” must be measured on the **GPU path** with real Player
  content. The existing CPU `SoftwareFallback` fills the clear colour and does
  not rasterize Persona, so it cannot prove visual parity; report it only as
  the explicit fallback (`backend=SoftwareFallback`,
  `used_hardware_gpu=false`).
- Headless ticks default to HeroLod0 (no camera view); report that explicitly
  and do not use headless output as LOD visual evidence.

### 5. What would make G7-2 pass vs fail

- **PASS:** actual-distance GPU receipts satisfy the predeclared metric
  (silhouette/gap/preservation/transition) at all four tiers, tier assignment
  and genuine groom delta are shown, shared non-groom draws are honestly
  declared, and CPU/headless fallback is explicitly reported.
- **FAIL now:** only the 512² same-frame close view exists; hair mask IoU vs
  Hero is 0.904/0.818/0 (not compared at actual distances against a declared
  tolerance); there is no boundary-transition pop test, no declared tolerance,
  and no GPU no-visible-gap acceptance.
- No need to block on alternate body/cloth meshes or an impostor billboard if
  the above succeeds. If a tier's groom reduction instead makes an actual
  visible hole at its distance, retain a partial groom proxy/budget so the
  comparison passes — that choice is evidence-driven, not mandated.

## Round 57 — authoritative “shipping resolution / FOV / camera” sources

There is **no hard-coded 1920×1080 shipping constant** in the Player. Use the
real Player render path, not the square Studio preview:

- **Window size:** `crates/foreplay-player/src/main.rs` lines 874–887 choose
  the initial logical size: mounted scene profile **1280×720**, Oxide/trial
  1280×720, temple 1152×648, generic fallback 800×600. `WindowEvent::Resized`
  (lines 1202–1208) updates the presenter to the actual surface size. Record
  the observed rendered pixel width×height (and scale factor) in the contract.
  **A canonical deterministic G7-2 contract can use 1280×720** (mounted
  Player default), and may *also* declare 1920×1080 as a fixed target capture.
  Either is acceptable as a declared test target; do not call 1920×1080 the
  source default—it is not.
- **Camera/FOV:** `crates/foreplay-player/src/runtime.rs:1040–1066`
  (`PlayerRuntime::unified_scene_input(width,height)`) computes aspect from
  the passed width/height. It starts with `PerspectiveCamera3D(position
  (0,5,10), fov_y 60°, aspect)`, looks at origin, then uses the active scene's
  first `Camera3D` node: `position`, `target`, `fov` (default 60°, clamped
  15–120°). That `.fscn` camera is the authoritative G7-2 camera; record the
  actual Camera3D position/target/vertical-FOV. If no Camera3D exists,
  record the documented default. Tier distance = camera position after
  `look_at` to the instance placement origin.
- **Not authoritative:** `--persona-source` Studio preview uses
  `PREVIEW_SIZE=512` square (`foreplay-editor/src/persona_studio/source_intake.rs:49`),
  view angles Studio `[18,4]` / Front `[0,0]` / Profile `[90,0]` and its own
  bounds-based `render_persona_*_view_rgba` camera (not
  `PlayerRuntime::unified_scene_input`; see lines 2494–2510). Its 512² frame is
  a preview tile, not a shipping-resolution Player capture. Round56's
  `512×6/d` downscale is relative normalization only (no projection metadata);
  it is useful as a sanity check, not the required actual Player receipt.

## Round 57 pre-review of the round56 “proposed tolerance”

The round56 proposed rule (hair-mask IoU ≥ 0.98 **and** symdiff ≤ 1 % of mask
union at boundary screen size) is **not a qualifying predeclared contract**:
it is labelled after-the-measurement “proposed … NOT owner accepted”, has no
committed-before-capture timestamp, no camera/FOV metadata, and normalizes by
an assumed 6 m→512² mapping instead of actual Player projection. It also
anchors hair to Hero, effectively forbidding the intended groom reduction:
measured Hero→Near .904019, Near→Crowd .912888, Crowd→Impostor 0 all fail it.
Keep it as an informal sanity check only. Before the next capture, commit a
contract using the real camera/FOV/window above and both full-character and
gap metrics; choose budget/threshold honestly (if hair must remain near the
Hero silhouette, retain a partial groom proxy rather than 0 at Impostor).
