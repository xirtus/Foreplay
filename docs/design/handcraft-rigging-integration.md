# Handcraft integration into Foreplay's rigging stack

**2026-12-19 · integration report**

**Follow-up:** [MotionBricks review and Foreplay's rigging moonshot program](motionbricks-rigging-moonshots.md) places this hand pipeline in a wider body/hand/face architecture.

**Recommendation:** adopt Handcraft as a **versioned, offline-retargeted animation source**, not as a runtime. Land the 15-joint finger layer first on a character that actually has all 15 finger bones per hand. Retarget and mesh-fit it offline, store one profile per character, and apply it as a masked pose layer after arm IK. Treat Handcraft's full forearm/wrist/finger/prop performances as a second, separate path: a dedicated reference actor that owns one clock and its props. Do not import the Unreal plugin or ship the Three.js viewer/runtime.

The linked repository is [kevintngo/handcraft](https://github.com/kevintngo/handcraft). This report uses commit [`af2c578`](https://github.com/kevintngo/handcraft/tree/af2c578e6489afe88bf5dcc092a5da5cac11be68) (16 December 2026). It is MIT licensed. All paths and counts below refer to that commit.

## What Handcraft actually provides

| Part | What it contains | How Foreplay should use it |
| --- | --- | --- |
| `library/hands.glb` | 64 takes for both sides. The GLB has 256 clips: 64 × 2 hands × {15-joint finger layer, 1-joint wrist layer}. Clip timestamps are on the 60 Hz grid. That GLB is about 8.7 MB. | The primary source for the finger-overlay library. Bake it; do not load it at runtime. |
| `library/bindings.json` | Canonical 16-joint chain per hand: `hand_*` plus five digits × three phalanges. Names are `index_01_l` … `thumb_03_l`. Units are metres, rotations are local xyzw. | Supplies the source bone map and rest pose for the retarget profile. |
| `library/catalog.json` | 64 take records with side-specific clip IDs, loop flag, duration, source-frame events, contact windows and prop descriptors. Frame 0 is the first of `frames` samples; the last sample is at `(frames - 1) / 60`. | Import as metadata. Keep frame numbers as integers; derive seconds only for sampling. Use contact windows as timing cues, not as simulation truth. |
| `library/objects.json` | Per-take prop shapes and dimensions in millimetres, in the canonical wrist frame, plus rope/stylus paths and some two-piece props. | Convert to metres at import. Re-measure against the game prop before using a take in gameplay. |
| `retarget/adapter.js`, `retarget/fit.js` | A useful reference retarget implementation and a mesh-aware fitter. The adapter aligns rest frames and remaps local rotations; the fitter samples the target hand skin, estimates per-digit shaft radii and corrects inter-digit collisions. It does not fit the prop for you. | Port the maths into the offline Rust cook. Use the MIT JS as a golden oracle only. Never call JS from a frame loop. |
| `blender/Interactions.blend`, browser **Full interaction** exports | Forearm, wrist, fingers, props and compression together, at 60 fps. These are **not** in `library/hands.glb`. The Unreal `InteractionHands` asset uses the same idea but its `.uasset` files are not useful input for Foreplay. | Generate plain GLB source exports for selected takes, record their hashes, then import through the same pipeline. Do not ship `.uasset`, `.uproject` or Unreal-only content. |

Two details matter when implementing:

- The adapter consumes the 16-joint chain above. The GLB skin additionally contains `lowerarm_l`/`lowerarm_r` (17 joints per skin). Full interactions need that forearm control; the finger-layer manifest does not use it.
- `hands.glb` finger clips are rotations only. Full interactions also use local scale on distal finger bones to approximate fingertip compression. A cook format that stores only rotations will silently drop part of the load response.

Handcraft is baked animation, not a solver. It does not answer “where should the hand grab arbitrary object X?” from gameplay state. Its `events` and `contacts` describe timing in authored clips, and its reference audit checks contact against reference geometry only. Physical contact and grip success still belong to Foreplay's gameplay and physics.

I ran the repository's `npm test` at the pinned commit with Node v26.3.0: 15 tests passed. That covers the 64-take/256-clip contract, side symmetry, event alignment, retarget round-trips, browser/Python composition parity, contact windows and prop motion. These are upstream source tests, not evidence that any Foreplay target character is fitted.

## What Foreplay already has

The useful primitives are in the right places:

- [`CanonicalBone`](../../crates/foreplay-assets/src/mannequins.rs#L104-L159) already enumerates 54 humanoid bones: 24 body joints and 30 finger phalanges. The five digits × three phalanges × two hands in Handcraft fit this taxonomy; no second bone taxonomy is needed.
- [`RigSkeletonBind`](../../crates/foreplay-assets/src/mannequins.rs#L857-L964) holds rest local transforms and can evaluate world transforms. [`OwnSkinRetargeter`](../../crates/foreplay-assets/src/mannequins.rs#L2116-L2298) calibrates bind-pose rotation offsets and is tested with canonical finger names. Reuse its calibration ideas, not its public API as a hand pipeline.
- [`LoadedGlbAsset`](../../crates/foreplay-assets/src/glb.rs#L146-L228) already decodes joint hierarchy, skins, inverse binds, and translation/rotation/scale tracks.
- [`Skeleton3D`](../../crates/foreplay-core/src/anim_tree.rs#L16-L136) evaluates a hierarchical pose; [`SkeletonModifierStack`](../../crates/foreplay-core/src/skeleton_modifiers.rs#L25-L63) hosts ordered modifiers. [`FullBodyPbikSolver`](../../crates/foreplay-core/src/controlrig_deformer.rs#L272-L380) can position arms from effectors.
- [`AnimationClip`](../../crates/foreplay-core/src/animation.rs#L99-L125) has rotation and scale tracks. [`Skeleton3D::compute_skin_matrices`](../../crates/foreplay-core/src/anim_tree.rs#L129-L136) produces render skin matrices.

There are four gaps that should shape the plan, rather than being discovered halfway through implementation:

1. **A finger-capable target is mandatory.** [`StandardCharacterId::AndreasXirtus` is documented as a 25-bone skeleton](../../crates/foreplay-assets/src/mannequins.rs#L530-L539), and the Fernbank player rig is fixed at [`25` joints](../../crates/foreplay-assets/src/fernbank_player_rig.rs#L29-L34); the UE5 procedural dialect also generates zero finger joints ([`finger_count`](../../crates/foreplay-assets/src/mannequins.rs#L1207-L1210)). The 54-bone Mixamo presets are the realistic first targets. Adding fingers to a 25-bone mesh means new bones, weights and an updated skin, not just loading Handcraft clips.
2. **The generic `Skeleton3D` path is not yet a complete playback path.** `AnimationNodeBlend2` carries an exact-name bone mask and returns weights, but it is not a pose sampler in the files above ([`AnimationNodeBlend2`](../../crates/foreplay-core/src/anim_tree.rs#L165-L198)). [`step_skeleton_modifiers_system`](../../crates/foreplay-sim/src/engine_ecs.rs#L484-L535) advances root motion and the modifier stack; it does not sample clips into bones. A hand layer must be wired into the actual actor pose evaluator used for rendering, not just added to a `clips` map.
3. **`Skeleton3D` stores a rest-relative pose.** It computes `global = parent_global * rest_local * pose_local`. Handcraft's glTF rotation is the replacement local rotation. Set `pose_local = rest_local⁻¹ * target_local` (or bake that delta at cook time). Assigning the glTF quaternion straight to `pose_local` applies the rest rotation twice.
4. **`OwnSkinRetargeter` is rotation-only and resets unmapped bones to their native bind.** It has no target-mesh contact fit, no per-digit mask and no distal scale response. It can supply rotation-offset maths to the hand-profile builder, but it cannot be used as the layer evaluator.

`OwnSkinRetargeter` and `rig_bind_from_glb` also need an explicit Handcraft source identity. Do not rely on the existing fuzzy dialect-name detector for a production mapping: the profile should carry a validated, stable source-joint-to-target-bone map.

## Proposed integration

### 1. Freeze one source pack and keep it out of runtime code

Pin the commit, the files above and their SHA-256 values in a source manifest. Keep `LICENSE` and `NOTICE` with the borrowed data and record the addition in the asset provenance register. The pack can live under an engine asset source directory; it is an immutable upstream input, not the editable master. The editable master is Foreplay IR.

Take the glTF library and sidecar JSON first. If full interactions are needed, generate and hash a small, deliberate set of GLB exports from the MIT source (or Blender), then commit those exports and their provenance. Do not mirror the whole Unreal plugin. Three.js is only needed if the upstream tests/build are run; do not make it a runtime dependency or copy its files without carrying the notice.

### 2. Put the authored contract in Foreplay IR

Add one versioned hand-motion schema (suggested module: `foreplay-ir/src/hand_motion.rs`) for:

- take identity, side, loop flag, source frame count and the canonical finger/wrist clip references;
- contact windows and named events, with integer source frames preserved;
- prop descriptors for full interactions (shape/dimensions in metres, local frame, attachment mode);
- a layer descriptor referencing a take, side, enabled mask and optional wrist mode.

Editor UI, script bindings and MCP should select these stable IDs. They must not each parse Handcraft's JSON. The asset pipeline in `foreplay-assets` reads the vendor pack once, validates it and produces a content-addressed cooked `HandMotionBank`. Sampling this bank must not need JSON, a browser, a network request or Three.js.

### 3. Build one offline `HandRigProfile` per target

The profile is the bridge from Handcraft's source rig to a particular playable skeleton:

- **Map:** 16 target bone indices (`hand` + 15 phalanges), side and parent relationships. Reject missing, duplicate, cyclic or wrong-hierarchy chains.
- **Calibrate:** compare source and target rest frames, including the palm frame built from index/pinky spread. Store per-joint basis corrections. Reject reflected or non-uniform bind scale and matrix-form animated joints, as the source adapter does. Do not copy raw local quaternions between different rest poses.
- **Fit:** use target vertex positions and `JOINTS_0`/`WEIGHTS_0` to measure each digit's shape, then bake the finger collision corrections. Handcraft's `fit.js` only samples vertices whose dominant joint weight is at least 0.57, uses quantile-based radii and smooths per-digit adjustments over neighbouring frames. Reproduce that as deterministic Rust cook code and compare against the JS oracle at the same commit. Check the fitted clip against the actual prop separately. Do not run this in the tick.
- **Scale and signs:** output normalised target-local quaternions with a continuous sign, plus a separate distal-scale track when the take supplies compression. If the target supports neither finger local scale nor a corrective shape, drop the compression track explicitly and record the loss.
- **Invalidate:** key the profile by target skeleton, target hand mesh/skin, prop dimensions and fitter version. A changed hand proportion, prop thickness, grip orientation or skinning changes the fit. Rebuild the profile; do not reuse caches by bone name alone.

A useful rule: the source `retarget/adapter.js` plus `fit.js` are the reference implementation for **calibration**, while the engine consumes only the baked target-local tracks. That keeps runtime cheap and deterministic. The source test suite gives a target for identity and round-trip checks (it compares equivalent rotations to about 1.5 × 10⁻⁶ rad).

### 4. Add a hand layer with an explicit pose ordering

Add a `HandMotionLayer` / sampler in `foreplay-core` and invoke it from the one pose evaluator that actually feeds the target character's skinning. Proposed modes and ordering:

| Mode | Inputs owned | Where it runs |
| --- | --- | --- |
| **Fingers only (default)** | 15 finger local rotations, optional finger local scale | After arm IK or wrist placement. Never writes `lowerarm_*` or `hand_*`. |
| **Wrist target** | Fingers plus the separate 1-joint wrist channel | Wrist clip becomes the IK target (or directly writes the wrist only when no arm IK is active). IK is the single writer of the arm and wrist. |
| **Full interaction** | Lower arms, wrists, fingers, props and scale on one clock | A dedicated reference actor or authored sequence path. Do not blend it onto an arbitrary gameplay skeleton and expect its contact to survive. |

The layer should operate on bone indices baked from the profile, not substrings or exact-name masks. A digit mask means all three phalanges of that digit. Blend local rotations with shortest-arc slerp, normalise after interpolation, keep quaternion signs continuous, and make weight 0 a true no-op. A single writer rule applies to every joint: the base body, IK and the hand layer must not all write the wrist in the same tick.

Event scheduling is a separate output of the sampler: integer source frame → `frame / 60` seconds, adjusted for time scaling, delivered once per play passage. Events such as `Catch`, `Close`, `Touch` and `Release` may request a gameplay check or attach/detach action; they do not prove collision. Gameplay state should still come from the sim's own contact/interaction rules, not from a rendered finger pose.

### 5. Treat props and physics as a later, explicit handoff

Full interactions are synchronized animations. Play the hand clip and the prop transform from the same clock; bind the game prop mesh to the matched control node or sampled world transform. Import `objects.json` millimetres as metres and match the prop dimensions before trusting the finger fit.

For a ball or other live prop, keep the animated driver until the authored release, then disable it and let physics own the transform. Estimate the initial velocity from the last two world positions and their elapsed time; the source's `60 × (current − previous)` formula assumes its unscaled 60 fps samples. Do not keep applying the animation after the handoff. For a live rope, use the held sections as moving targets and let the rest simulate. The source's rope, stylus, lever and two-hand props are reference examples, not a general physics-grab solver.

## Delivery order

1. **Source ingest and proof (low risk).** Vendor/pin the files, add provenance, validate all 64 takes and 256 base clips, all side mappings, timestamps, events, contact ranges and unit conversions. Produce the cooked bank without touching runtime rendering. Exit: an automated asset check regenerates the same manifest from the pinned source.
2. **Finger overlay on one 54-bone preset.** Add the explicit Handcraft source profile, the offline calibration/fit cook, the `HandMotionLayer` and its hook in the real player pose path. Start with finger-only clips and no wrist override. Exit: at weight 0 the actor is unchanged; at weight 1 and 60 Hz the sampled finger deltas equal the baked profile; lowerarm/hand/body remain untouched; a fitted hand renders without visible interpenetration at the chosen prop dimensions.
3. **Full interaction reference playback.** Generate GLBs for a small set of single-hand prop takes from the pinned source, import prop paths and scale tracks, and play them on one dedicated reference actor. Exit: all channels and props agree on one clock and one deterministic timebase; the source-vs-port world transforms agree within tolerance.
4. **Gameplay coupling.** Add the release handoff and rope-target path for the takes that actually ship. Then expose take selection, digit masks, weight and event markers in the editor and MCP. Exit: replay from a fixed seed gives identical hand state/events after pausing, seeking and re-entering play; the golden renders and physics handoff pass.

Steps 3–4 are not prerequisites for the finger overlay. That separation keeps the first useful result small and avoids committing to Handcraft's reference prop geometry.

## Acceptance gates

| Gate | Pass criterion |
| --- | --- |
| **Source integrity** | Pinned commit and hashes recorded; 64 unique takes; 256 layer clips; 15 finger rotations and one wrist rotation for every base take; timestamps at `i / 60` within source tolerance; events/contacts inside the sample range. |
| **Retarget identity and mapping** | The source adapter's round-trip tests pass; a target that already matches the neutral rig reproduces the same rotations; an explicit map is required, and ambiguity/missing bones/reflected or non-uniform scale fail loudly. |
| **Layer isolation** | Weight 0 produces the same evaluated pose as no layer; finger-only weight 1 changes only the 15 selected phalanges (plus explicitly enabled scale tracks). Base fingers on masked-out digits remain unchanged. |
| **Timing and continuity** | Quarter-frame sampling is monotonic and slerps correctly; loop seams do not flip quaternion signs or replay a boundary event; time scaling moves event times with the clip; a rewind/reseek does not emit a stale one-shot event. |
| **Contact** | Run Handcraft's reference audit on the reference imports: its assertions require a maximum contact gap below 0.4 mm, penetration below 0.15 mm, and rope gap below 0.12 mm. For a new character/prop, record the same per-take metrics after fitting and set an explicit target-specific acceptance threshold before sign-off. |
| **Skeleton and skin** | Render the real target at 60 fps: no NaNs, unit quats, stable palm orientation, no mesh tearing at wrists, and no deformation of non-hand bones. Exercise at least one Mixamo 54-bone target and one non-Mixamo target with an explicit map. |
| **Determinism and cost** | No offline fit or asset parse in a frame; only the selected hand's channel count is sampled; identical seed/input/seek history yields identical pose hashes and cue delivery. Capture p95 cost on the real player. |
| **Prop handoff** | One clock before release; after release only physics writes the prop; measured initial velocity matches the last two samples and the handoff is deterministic under replay. |

These gates should live in `foreplay-verifier` and in the asset cook's `--check` path. A screenshot is not a substitute for the isolation, timing and replay checks.

## Main risks

- **New upstream.** Handcraft is a new repository. Pin it, keep checksums, treat its files as untrusted input, and re-run the import tests when updating. It is not a dependency to track at `main`.
- **Licensing hygiene.** MIT is compatible with the engine's MPL runtime boundary, but the copyright and permission notice must travel with copied data or ported code. The repository's `NOTICE` is specifically for Three.js; preserve it if any Three.js code or build path is used. No Unreal `.uasset` content is needed. Keep the runtime crates free of new incompatible dependencies.
- **Target variety.** The 25-bone Fernbank/Andreas path cannot show fingers. Prove the 54-bone route first and budget a skin/bone update separately if every hero must have the layer.
- **Reference geometry is not game geometry.** Handcraft's audit passes against its own shapes. Any change to hand proportions, prop thickness or grip orientation requires a new fit and contact audit.
- **Presentation versus authority.** Contact events and finger poses are not gameplay collision results. Keep them out of authoritative simulation and networking state.

## Source ledger

Handcraft, pinned at `af2c578e6489afe88bf5dcc092a5da5cac11be68`:

- [README and export entry points](https://github.com/kevintngo/handcraft/blob/af2c578e6489afe88bf5dcc092a5da5cac11be68/README.md) · [full-interaction notes](https://github.com/kevintngo/handcraft/blob/af2c578e6489afe88bf5dcc092a5da5cac11be68/library/interactions.md) · [bindings](https://github.com/kevintngo/handcraft/blob/af2c578e6489afe88bf5dcc092a5da5cac11be68/library/bindings.json) · [catalog](https://github.com/kevintngo/handcraft/blob/af2c578e6489afe88bf5dcc092a5da5cac11be68/library/catalog.json) · [objects](https://github.com/kevintngo/handcraft/blob/af2c578e6489afe88bf5dcc092a5da5cac11be68/library/objects.json)
- [retarget adapter](https://github.com/kevintngo/handcraft/blob/af2c578e6489afe88bf5dcc092a5da5cac11be68/retarget/adapter.js) · [mesh fitter](https://github.com/kevintngo/handcraft/blob/af2c578e6489afe88bf5dcc092a5da5cac11be68/retarget/fit.js) · [library tests](https://github.com/kevintngo/handcraft/blob/af2c578e6489afe88bf5dcc092a5da5cac11be68/tests/library.test.mjs) · [reference audit](https://github.com/kevintngo/handcraft/blob/af2c578e6489afe88bf5dcc092a5da5cac11be68/tools/audit.mjs)
- [LICENSE](https://github.com/kevintngo/handcraft/blob/af2c578e6489afe88bf5dcc092a5da5cac11be68/LICENSE) · [NOTICE](https://github.com/kevintngo/handcraft/blob/af2c578e6489afe88bf5dcc092a5da5cac11be68/NOTICE)

Foreplay anchors: [`anim_tree.rs`](../../crates/foreplay-core/src/anim_tree.rs) · [`animation.rs`](../../crates/foreplay-core/src/animation.rs) · [`controlrig_deformer.rs`](../../crates/foreplay-core/src/controlrig_deformer.rs) · [`mannequins.rs`](../../crates/foreplay-assets/src/mannequins.rs) · [`glb.rs`](../../crates/foreplay-assets/src/glb.rs) · [`engine_ecs.rs`](../../crates/foreplay-sim/src/engine_ecs.rs) · [`fernbank_player_rig.rs`](../../crates/foreplay-assets/src/fernbank_player_rig.rs)
