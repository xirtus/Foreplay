# Continuum persistent scene node — Wave M G4p

**Date:** 2026-12-22 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** Wave M **G4p**
(Continuum scene node: persistent scene node/cook-backed producer replaces the proof-only attach
API for the 100k recipe)
**Status:** **PASS — 11/11 checks** in [receipt.json](receipt.json).

The 100k IR Continuum recipe is now attached through a **persistent `IrScene` node** instead of
`PlayerRuntime::attach_continuum_particle_effect(...)`. The persisted scene file carries one
`ContinuumEffect3D` node whose `continuum_recipe` property is a `ResourcePath` reference to the
validated `foreplay.ir.continuum-recipe/v1` document; `PlayerRuntime::new` resolves it during
scene sync and owns the resulting `ContinuumParticleProducer`. The existing explicit attach API
is untouched.

```text
docs/design/continuum-scene-node-v1/continuum.ember_shell.scene_100k.fscn   (851 B, .fscn text)
  [node id="4:1" name="EmberShell" type="ContinuumEffect3D" parent="0:1"]
  continuum_enabled = true
  continuum_recipe = ResourcePath("res://docs/design/continuum-100k-runtime-v1/\
                                   continuum.ember_shell.runtime_100k.v1.json")
  continuum_render_radius_scale = 0.16
        │
        ▼  PlayerRuntime::new(IrScene)                    ← scene sync, no attach call
  sync_continuum_effect_from_scene
        │  resolve res:// against the asset root (= process cwd at PlayerRuntime::new)
        │  ContinuumParticleProducer::from_path  (IR validation + producer capability contract)
        │  apply continuum_enabled / continuum_render_radius_scale
        ▼
  PlayerRuntime.continuum_particles = Some(100k producer)   + continuum_scene_binding
        │
        ▼  PlayerRuntime::step_frame(1/60) → render_offscreen_unified_hdr(192,192)
  unified_scene_input → ContinuumParticleProducer::frame_input(camera_pos, tick)
        → UnifiedRenderFrameInput.particles = Some(resident seed)
        → cached UnifiedSceneRenderer → AdvancedParticlesGpuRunner::step_resident
```

`ContinuumEffect3D` is skipped by the player's draw-item loops (it is not a cube); the producer
is the only runtime effect. A scene with more than one `ContinuumEffect3D` node is an explicit
error (one `PlayerRuntime` owns one producer).

## What landed

| file | change |
|---|---|
| [crates/foreplay-ir/src/continuum_recipe.rs](../../../crates/foreplay-ir/src/continuum_recipe.rs) | **new**: `CONTINUUM_EFFECT_NODE_CLASS = "ContinuumEffect3D"`, `CONTINUUM_EFFECT_RECIPE_PROPERTY = "continuum_recipe"`, `CONTINUUM_EFFECT_ENABLED_PROPERTY = "continuum_enabled"`, `CONTINUUM_EFFECT_RENDER_RADIUS_SCALE_PROPERTY`, `ContinuumEffectRecipeSource { Path, Document }`, `ContinuumEffectNode::from_node` (validates inline recipes / bool / radius), `from_inline_recipe`, `to_ir_node`, `insert_command` → `EditorCommand::InsertNode`, plus 2 IR tests |
| [crates/foreplay-ir/src/lib.rs](../../../crates/foreplay-ir/src/lib.rs) | re-exports the new constants/types |
| [crates/foreplay-ir/src/catalog.rs](../../../crates/foreplay-ir/src/catalog.rs) | catalog entry `ContinuumEffect3D` (Node3D; docs reference the properties; default `continuum_enabled=true`, radius 1.0) |
| [crates/foreplay-player/src/continuum_scene.rs](../../../crates/foreplay-player/src/continuum_scene.rs) | **new**: `ContinuumSceneBinding`, `resolve_continuum_recipe_path`, `resolve_scene_continuum_effect` (fail-closed, one-producer contract), tests |
| [crates/foreplay-player/src/runtime.rs](../../../crates/foreplay-player/src/runtime.rs) | `PlayerRuntime::new` calls `sync_continuum_effect_from_scene()`; new `sync_continuum_effect_from_scene` / `…_at(asset_root)`, `continuum_scene_binding()`, `continuum_scene_error()`; `attach`/`detach` clear the binding; `ContinuumEffect3D` skipped in the three node loops; 3 runtime tests |
| [crates/foreplay-player/src/lib.rs](../../../crates/foreplay-player/src/lib.rs) | `pub mod continuum_scene` |
| [crates/foreplay-editor/src/continuum_scene_node.rs](../../../crates/foreplay-editor/src/continuum_scene_node.rs) | **new, smallest editor path**: `insert_continuum_effect_node(app, id, name, recipe_resource_path, enabled, radius)` → `app.execute_command(effect.insert_command(...))` (undoable), plus a test. No dedicated inspector/UI panel; edit the property with normal `EditorCommand::SetProperty` / `.fscn`. |
| [crates/foreplay-editor/src/lib.rs](../../../crates/foreplay-editor/src/lib.rs) | `pub mod continuum_scene_node` |
| [crates/foreplay-player/src/bin/continuum_scene_node_proof.rs](../../../crates/foreplay-player/src/bin/continuum_scene_node_proof.rs) | **new** proof binary: authors the scene in IR, writes `.fscn`, reloads it, runs the positive scene-enabled path, aligned off twin, the 100k-receipt replay, and an explicit-attach twin; writes receipt/manifest/PNGs |
| [continuum.ember_shell.scene_100k.fscn](continuum.ember_shell.scene_100k.fscn) | **new**: the persisted 851 B scene (the 4-node 100k proof scene + `ContinuumEffect3D`) |
| [docs/design/continuum-scene-node-v1/](.) | this README, [receipt.json](receipt.json), [manifest.json](manifest.json), 4 PNG captures |

No `foreplay-render`, particle shader, recipe schema, or existing proof binary was changed. The
existing `attach_continuum_particle_effect` API and its semantics are preserved.

## Persistent representation (IR)

`ContinuumEffect3D` is one ordinary `IrNode` (same idiom as `FloraTree3D`'s `flora_recipe`
property). Everything it needs is in its properties and round-trips through `.fscn`:

| property | type | meaning |
|---|---|---|
| `continuum_recipe` | `IrValue::ResourcePath` (or a path `String`) | `res://` project-root-relative or absolute path to a `foreplay.ir.continuum-recipe/v1` JSON document. An `IrValue::String` beginning with `{` is an **inline recipe document** (the `FloraRecipe` idiom). |
| `continuum_enabled` | `Bool`, optional | load the producer enabled. **Default `true`** for a `ContinuumEffect3D` node. |
| `continuum_render_radius_scale` | `F64`, optional | renderer-only billboard radius multiplier (finite, > 0); not an IR recipe field, never changes the recipe/seed digest. 100k uses `0.16`. |

Path resolution is deterministic and IO-free until the runtime: `res://foo` → `asset_root/foo`;
absolute stays absolute; other relative paths join `asset_root`. `PlayerRuntime::new` uses
`std::env::current_dir()` as the asset root (the normal "launched from project root"
convention); `sync_continuum_effect_from_scene_at(&asset_root)` takes an explicit root, and
`sync_continuum_effect_from_scene()` can be called again after replacing
`scene_tree.active_scene` (scene reload / editor handoff).

### Runtime semantics

* `PlayerRuntime::new(scene)` resolves the scene after constructing the runtime (one hook).
* **No node** → `None`; any explicitly attached producer is left untouched. If a producer came
  from an earlier scene sync and the node has since been removed, a resync drops it.
* **One valid node** → the runtime replaces `continuum_particles` with that producer, records a
  `ContinuumSceneBinding` (node id/name, authored reference, resolved path, recipe id, recipe
  sha256, seed sha256, enabled, radius) accessible from `continuum_scene_binding()`.
* **Malformed binding / missing file / invalid recipe / >1 effect node** → fail closed: no
  producer is attached (`continuum_particles = None`, binding `None`) and the message is stored
  in `continuum_scene_error()` (also printed as `Foreplay continuum scene effect: …`).
* An explicit `attach_continuum_particle_effect(...)` after sync still works and clears the
  scene binding (the explicit call is the authority); `set_continuum_particle_effect_enabled`
  toggles the scene-defined producer exactly as before.
* `ContinuumEffect3D` nodes are skipped by the legacy `render_rgba` loop, the unified
  `unified_scene_input` draw loop and the default-character-node filter.

This is scene-authored data + the same validated recipe document the 100k runtime proof used;
no new schema and no player-cooking step. A *cooked* `CookedArtifact` envelope
(`foreplay-export` manifest + payload) is **not** decoded by the player (see gaps).

## Proof — scene-defined producer active in the PlayerRuntime path

Receipt: [receipt.json](receipt.json) (11/11 checks, `status: "pass"`), machine hashes in
[manifest.json](manifest.json). Host: `Apple M5 (Metal)`, `hardware_accelerated=true`, 192×192,
24 steps at 1/60 s, recipe sha `8e8b1c6e…696e`, seed sha `05dd768c…1f5`.

The proof binary **never calls `attach_continuum_particle_effect`** for the scene-defined runs.
It authors the scene in `IrScene`, writes it to
[continuum.ember_shell.scene_100k.fscn](continuum.ember_shell.scene_100k.fscn), reloads it with
`IrScene::from_fscn_str`, and constructs `PlayerRuntime::new(persisted_scene)`.

| check | result |
|---|---|
| `scene_file_persists_effect_node_property` | `.fscn` has a `ContinuumEffect3D` node; `continuum_recipe = ResourcePath("res://docs/design/…/continuum.ember_shell.runtime_100k.v1.json")`, `continuum_enabled = true`, radius 0.16; binding decodes equal |
| `scene_node_resolved_at_runtime_new_without_attach_call` | binding `4:1 EmberShell`, enabled, radius 0.16, resolved absolute path = repo `docs/design/…/continuum.ember_shell.runtime_100k.v1.json` |
| `scene_recipe_is_the_validated_100k_ir_document` | id `continuum.ember_shell.runtime_100k.v1`, recipe sha `8e8b1c6e…`, seed sha `05dd768c…`, 100000 particles, trail 8, ribbon sections 6 |
| `disabled_scene_node_keeps_producer_but_emits_no_particles` | twin with `continuum_enabled = false`: producer present but disabled, `particles_output = false`, draw calls 2 |
| `scene_defined_effect_is_active_for_all_steps_in_the_runtime_path` | alive step 1 **100,000** → step 24 **47,420** (equals independent seed-lifetime predicate), draw calls **4**, triangles 24, `particles_output = true` |
| `hardware_adapter` | Apple M5 (Metal) IntegratedGpu |
| `scene_defined_effect_changes_pixels_against_aligned_off_control` | **19,847 / 36,864 px (53.84 %)** changed; mean abs Δ 0.869887; max 13.32875; on peak 13.3438 vs off 1.0 |
| `scene_defined_producer_reproduces_100k_attach_receipt_step_hashes` | all **24** scene-defined HDR step hashes equal the recorded [100k runtime receipt](../continuum-100k-runtime-v1/receipt.json) attach-API step rows; final RGBA8 equals `65608ef8…bd68` |
| `scene_defined_run_equals_explicit_attach_twin_every_step` | all 24 HDR + RGBA8 digests equal the same-tick `attach_continuum_particle_effect` twin |
| `scene_enabled_run_replays_deterministically` | fresh scene-enabled runtime matches all 24 HDR + RGBA8 digests |
| `scene_defined_run_seeds_once_and_steps_resident_state` | `particle_state_uploads 1` (6,400,000 B), `resident_seeds 1`, `trail_ring_uploads 1`, `counter_resets 1`, `uniform_uploads 24`, `resident_steps 24` |

Capture (scene-enabled run, step 24 / tick 24, 47,420 alive):
[on](capture-scene-on.png) hdr `936b2b62…61ec` rgba8 `baecced8…8937` ·
[off](capture-scene-off.png) hdr `b9443733…2317` rgba8 `3d37538c…4a0b` ·
[on − off](capture-scene-on-minus-off.png) ·
[step 01](capture-scene-step01.png) (100,000 alive, hdr `2d2bd4a2…d29a1`).
The on frame saturates at the centre because the 100k ember billboards are huge; the capture is
an existence/pixel-delta receipt, not an art-directed exposure (same as the 100k runtime proof).

### What the parity checks mean

* **vs the 100k runtime receipt** — a scene-defined producer with `continuum_enabled=false`,
  3 off warm-up frames then `set_continuum_particle_effect_enabled(true)`, 24 steps, produced
  the exact same 24 HDR digests (ticks 4..27) and final RGBA8 as the attach-API receipt. That
  is the direct "drop-in replacement" evidence: only the producer source changed (scene node),
  not pixels/state.
* **vs the explicit attach twin** — `PlayerRuntime::new(4-node base scene)` +
  `attach_continuum_particle_effect(from_path(recipe), radius 0.16, enabled)` running 24 frames
  from tick 1 equals the scene-enabled run (which never touches the API) on every step's
  HDR + RGBA8 hash.
* **aligned off control** — same `.fscn`, same 24 ticks, `continuum_enabled=false`: 53.84 % of
  pixels differ, so the scene node — not ambient scene state — is producing the visible effect.

## Commands (isolated target)

```bash
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine
export CARGO_TARGET_DIR=/tmp/foreplay-c02-scene-node-target

# proof (dev profile): writes receipt.json, manifest.json, .fscn + 4 PNGs into the out dir
cargo run -p foreplay-player --bin continuum_scene_node_proof -- \
    --out docs/design/continuum-scene-node-v1 --steps 24 --size 192

# IR tests
cargo test -p foreplay-ir --lib continuum_recipe          # 9 passed, 0 failed

# player tests (producer + scene binding + runtime scene-node tests)
cargo test -p foreplay-player --lib continuum             # 13 passed, 0 failed (472 filtered out)

# compile check
cargo check -p foreplay-player --bin continuum_scene_node_proof
```

Recorded results (same isolated target): proof **PASS 11/11**; foreplay-ir continuum recipe
**9 passed** (2 new); foreplay-player `continuum` filter **13 passed** (3 new runtime + 2 new
scene + 8 existing producer); proof compile check OK.

Editor-side test (not part of the proof receipt):

```bash
cargo test -p foreplay-editor --lib continuum_scene_node
```

Recorded: **1 passed, 0 failed** (271 filtered out; editor lib test compile incl. this module).
The editor helper only adds the `EditorCommand::InsertNode` call; the IR test already covers
the command's reversible round-trip.

## Gaps (explicit, not claimed)

* **No dedicated Editor UI / catalogue preset panel.** The editor path is the shared
  `EditorCommand::InsertNode` helper + normal property editing; the node type is in
  `builtin_node_catalog()`, but no custom inspector widget or "add Continuum effect" button was
  added. The 100k source recipe path is not in a per-project asset picker.
* **No cooked-envelope reader.** The player loads the authored
  `foreplay.ir.continuum-recipe/v1` JSON document (`from_path`) or inline JSON. A
  `foreplay-export` `CookedArtifact` (manifest + payload envelope) is not decoded here; the
  scene property is data-authored, not produced by `cook_artifact`.
* **`PlayerRuntime::new` asset root is the process cwd** (the normal project-root launch). For
  a scene loaded from a different directory, call
  `sync_continuum_effect_from_scene_at(&project_root)` after construction; the `.fscn` stores
  the project-root-relative `res://` reference.
* **One producer per runtime.** Multiple `ContinuumEffect3D` nodes fail closed with an explicit
  error; there is no per-node multi-effect list.
* **No GPU timing, 60 Hz, zero-copy, windowed or editor-viewport capture claims.** The captures
  here are `render_offscreen_unified_hdr` (BlockingCapture) 192×192; this slice only moves the
  producer's source from a proof call to a persistent scene node. C-02 remains not closed.
* Scene sync is a one-shot hook at `PlayerRuntime::new` plus the explicit resync methods; there
  is no per-frame hot-reload watcher of recipe files (a resync re-reads them).

## Reading

- [closure board, Wave M G4p](../continuum-tessera-closure-board.md)
- [100k runtime v1 (the attach-API receipt this parity-check reproduces)](../continuum-100k-runtime-v1/README.md)
- [C-02 closure dossier G1 (the proof-only attach gap this closes)](../continuum-c02-closure-v1/README.md)
- [Wave E IR consumer](../continuum-ir-recipe-consumer-v1/README.md)
- [Wave D production producer](../continuum-production-producer-v1/README.md)
