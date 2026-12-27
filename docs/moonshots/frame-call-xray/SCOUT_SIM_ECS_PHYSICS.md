# Scout 3 — CPU Sim, ECS, Physics, Persona & Editor-UI Frame-Call X-Ray

- **Target repo:** ``
- **Mode:** Strictly read-only static + upstream-source audit (zero edits to `crates/`, `Cargo.toml`, `scripts/`; zero `cargo build`/`cargo test` runs due to active WIP in `crates/`).
- **Upstream crate sources inspected** under `~/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/`:
  - `bevy_ecs-0.20.1`
  - `rapier3d-0.36.1` (+ `parry3d-0.31.1`)
  - `egui-wgpu-0.36.2` (+ diff vs `egui-wgpu-0.37.0`)
  - `epaint-0.36.2`
- **Substrate rule (`Cargo.toml:42`):** *"Bevy is an upgradable modular substrate, NEVER a fork."* Every finding splits cleanly into **(A) Caller-Side Optimization** vs **(B) Engine-Call Modification / Bypass** (native `fp-engine` bypass, workspace feature-flag change, or upstream PR candidate).

---

## Executive Summary

1. **Workspace-wide `enhanced-determinism` 4-way tax on Rapier 2D & 3D:** `Cargo.toml:58-59` forces `["enhanced-determinism", "serde-serialize"]` on ALL `rapier2d`/`rapier3d` builds. Upstream `rapier3d-0.36.1/Cargo.toml:73-76` + `parry3d-0.31.1/Cargo.toml:79-84` expand this to `simba/libm_force` + `glamx/libm` + `glamx/scalar-math` + `indexmap::IndexMap`, AND `rapier3d-0.36.1/src/lib.rs:19-21` hard-`compile_error!`s `simd8`. Meanwhile `parallel` is **off** even though Rapier 0.36.1's `par_chunks(256)` explicitly preserves deterministic chunk-ordered reduction (`solve.rs:289`).
2. **`foreplay-sim` archetype-churning exclusive tick + per-tick `QueryState::new`:** `step_causal_physics_world_system` (`crates/foreplay-sim/src/causal_ecs.rs:805-1115`) was introduced to bypass Bevy's 5-system schedule dispatch (comment at `causal_ecs.rs:1520-1526` reports `~44.6k -> ~75.8k ticks/s median`), **but it calls `world.remove_resource::<T>()` + `world.insert_resource(v)` and `world.query::<...>()` inside the 120 Hz loop**. Upstream `bevy_ecs-0.20.1/src/world/mod.rs:2136-2144` implements `remove_resource` via `EntityWorldMut::take::<R>()` (`world_mut.rs:1279-1326`), which runs `BundleRemover`, moves the resource entity across archetypes, and calls `self.world.flush()` on every tick.
3. **Per-frame full-CPU churn in `foreplay-persona` + `foreplay-editor`:**
   - `PersonaPlayerManager::update_resident` (`crates/foreplay-player/src/persona_runtime.rs:275-441`) allocates 3 `Vec`s and runs `sin`/`cos` for every vertex on CPU every frame even when `dirty.skin_dirty == false`; `PersonaClothRig::step_fixed` (`crates/foreplay-physics/src/persona_cloth.rs:62-70`) heap-allocates a `Vec<(Vec3, Vec3, f32)>` on every cloth slice.
   - `ForeplayEditorApp::render_ui_contents` (`crates/foreplay-editor/src/lib.rs:1126,1145`) rebuilds/applies theme `Visuals` + clones `egui::Style` and clones `egui::InputState` every frame. `tabs/hierarchy.rs:164,264-269` clones the entire `BTreeMap<NodeId, IrNode>` every frame AND recursively linear-scans it (`O(N^2)` + `Vec<NodeId>` alloc per node). `tabs/viewport_2d.rs:243` also clones `active_scene.nodes`.
   - `egui-wgpu-0.36.2/src/renderer.rs:475-545,647-745,914-1035` performs zero draw-state dedup (re-binds scissor, bind group, vertex/index buffer slices per `Primitive::Mesh`), calls `format!()` + `HashMap::remove/insert` + `device.create_texture/bind_group` on full updates (including `TextureHandle::set`), and reallocates `callbacks`/`user_cmd_bufs` + calls `queue.write_buffer_with` even on unchanged UI frames. Upgrading to `egui-wgpu-0.37.0` does **not** fix any of these (diff adds only `texture_flag_buffers` binding 2).

---

## Existing `foreplay-sim` Tick-Rate Baseline

No `cargo test` was executed (read-only audit). Recorded gates and measurements in repo:

| Harness | Location | Threshold / Recorded Baseline |
|---|---|---|
| Survival `SimWorld` throughput | `crates/foreplay-sim/tests/throughput.rs:16,227-233` | Asserts `>= 10,000 ticks/s` (12,000 ticks: 1 player, 16 chests, 8 benches, 32 build pieces). |
| Wave 14 Convergence gate | `crates/foreplay-sim/tests/convergence_perf_gate.rs:47` | `MIN_TICKS_PER_SEC = 10_000.0` across 6 domains (`SimWorld`, `combat_defense`, `narrative_orchestrator`, `social_economy`, `living_world`, `large_battle`). |
| `CausalEcsWorld` 1000-tick probe | `crates/foreplay-sim/tests/causal_ecs_tps_bench.rs:1-212`, `causal_ecs_alt_schedule_probe.rs:1-206` | Comment in `crates/foreplay-sim/src/causal_ecs.rs:1520-1526`: collapsing 5 systems → 1 exclusive system lifted median throughput from **`~44.6k -> ~75.8k ticks/s`** (identical FNV-1a digests). |

---

## Finding 1 — Rapier3D `enhanced-determinism` + `serde-serialize` + Missing `parallel`

### Evidence
- **`fp-engine`:**
  - `Cargo.toml:58-59`:
    - `rapier2d = { version = "0.36.1", features = ["enhanced-determinism", "serde-serialize"] }`
    - `rapier3d = { version = "0.36.1", features = ["enhanced-determinism", "serde-serialize"] }`
- **Upstream `rapier3d-0.36.1` & `parry3d-0.31.1`:**
  - `rapier3d-0.36.1/Cargo.toml:73-76`: `enhanced-determinism = ["simba/libm_force", "parry3d/enhanced-determinism"]`
  - `parry3d-0.31.1/Cargo.toml:79-84`: `enhanced-determinism = ["simba/libm_force", "indexmap", "glamx/libm", "glamx/scalar-math"]`
  - `rapier3d-0.36.1/src/lib.rs:19-21` & `parry3d-0.31.1/src/lib.rs:26-29`: `compile_error!("8-lanes SIMD cannot be enabled when the enhanced-determinism feature is also enabled...")`.
  - `parry3d-0.31.1/src/utils/hashmap.rs:53-63`: `enhanced-determinism` replaces `hashbrown::HashMap<K, V, foldhash::fast::FixedState>` with `indexmap::IndexMap<K, V, BuildHasherDefault<FxHasher32>>`. That hits `BroadPhaseBvh::pairs` (`rapier3d-0.36.1/src/geometry/broad_phase_bvh/mod.rs:34`) and every narrowphase/soft-contact scratch map (`soft_contacts_classify.rs:140,247,349`, `soft_contacts_volume.rs:396`, `soft_contact_chunks.rs:99`, `soft_contact_assembly_body_contacts.rs:212,220`, `staged_island_solver/init.rs:234`).
  - `rapier3d-0.36.1/src/utils/mod.rs:94-101`: `canonicalize_zero(x)` inserts extra `x + 0.0` ops across solver outputs.
  - `rapier3d-0.36.1/src/utils/mod.rs:179-182` & `geometry/narrow_phase/soft_contacts/soft_contacts_driver.rs:41-45`: `IndexMap::swap_remove` instead of `hashbrown::remove`.
  - `rapier3d-0.36.1/src/pipeline/physics_pipeline/substep.rs:331-340,400-409`: `IndexMap::drain(..)` vs `hashbrown::drain()`.
  - `rapier3d-0.36.1/src/pipeline/physics_pipeline/solve.rs:259-299` & `substep.rs:160-189`: `#[cfg(feature = "parallel")]` uses `par_chunks(256)` and **preserves determinism** (`solve.rs:289`: *"Chunks are collected in order, so the reduction stays deterministic."*). `fp-engine` never enables `parallel` or calls `PhysicsPipeline::set_thread_pool` (`mod.rs:271-288`).
  - Default solver knobs (`rapier3d-0.36.1/src/dynamics/integration_parameters.rs:414-424`): `num_solver_iterations: 4`, `num_internal_pgs_iterations: 1`, `normalized_allowed_linear_error: 0.005`, `max_ccd_substeps: 1`. (Note: `serde-serialize` itself mainly adds derives + `serde_arrays` compile overhead, not per-step runtime cost.)

### Split
- **(A) Caller-Side Optimization:**
  - Tune `IntegrationParameters` per tier (e.g., disable `max_ccd_substeps` when no fast projectiles exist; keep `FrictionModel::Simplified` default; ensure static/background props sleep aggressively).
  - Never expose `enhanced-determinism` to non-lockstep rendering/editor/ragdoll/debris spaces; keep determinism strictly where cross-ISA rollback/replay requires it.
- **(B) Engine-Call Modification / Bypass:**
  - **Workspace feature-flag change:** Make `enhanced-determinism` an opt-in Cargo feature on `foreplay-physics` (e.g., `deterministic-lockstep`) instead of unconditional in `Cargo.toml:58-59`. For local single-machine physics, enable `simd8` + `parallel` (with `PhysicsPipeline::set_thread_pool` wired to a shared pool), restoring hardware math, `glamx` SIMD, and `foldhash`+`hashbrown`.
  - **Native bypass:** Keep high-throughput particles/debris/cloth in `foreplay-physics/src/avbd` or SoA compute kernels rather than Rapier's `RigidBodySet`/`IndexMap` graph.
  - **Upstream PR candidate:** `parry3d`'s `enhanced-determinism` conflates `libm_force` + `scalar-math` with `IndexMap`; splitting `deterministic-order` (deterministic maps/iteration) from `cross-isa-math` (`libm_force` + `scalar-math`) would let same-ISA lockstep keep SIMD + hardware sqrt/trig.

---

## Finding 2 — `RapierSpace3D::step` Dirtying Modified Bodies + Per-Step Hotswap Copy

### Evidence
- **`fp-engine`:**
  - `crates/foreplay-physics/src/rapier_backend.rs:2365-2382,2416-2426`: On every step where any dynamic body overlaps an `Area`, `step()` calls:
    - `rb.set_gravity_scale(0.0, true)`, `rb.add_force(..., true)`, `rb.set_linvel(..., true)`, `rb.set_angvel(..., true)`, `set_linear_damping`, `set_angular_damping`
    - then immediately **restores** them after `physics_pipeline.step`: `rb.set_gravity_scale(base_gs, false)`, `rb.set_linear_damping(base_ld)`, `rb.set_angular_damping(base_ad)`, `rb.add_force(-added_force, false)`.
  - `crates/foreplay-physics/src/rapier_backend.rs:2192-2225`: Builds `body_entries` for **every dynamic body** in `node_to_body` (calling `co.compute_aabb()` + `co.shape().mass_properties(1.0).mass()` **every step** for every body!) and runs an `O(B * A)` nested loop (`rapier_backend.rs:2235-2283`) whenever `!self.areas.is_empty()` — bypassing `broad_phase`!
  - `crates/foreplay-physics/src/rapier_backend.rs:2400-2414`: Calls `physics_pipeline.step(...)` with `RapierPhysicsHooks3D` + `RapierEventCollector3D` (trait objects `&dyn PhysicsHooks`, `&dyn EventHandler`).
  - `crates/foreplay-physics/src/rapier_backend.rs:3262-3290`: `update_kinematic_frame_velocities` iterates all `node_to_body` (`BTreeMap`) and updates `prev_body_poses` / `kinematic_frame_velocities` (`HashMap`) every step.
  - `crates/foreplay-physics/src/rapier_backend.rs:4314-4323` (`RapierBackend3D::step`): Takes `self.space.write().unwrap()`, steps Rapier, then takes `self.world_state.write().unwrap()` and runs **`HotswapPhysicsBridge3D::swap_to_port_faithful(&space, &mut world)` on EVERY single step** even when no backend hotswap occurs!
- **Upstream `rapier3d-0.36.1`:**
  - `rapier3d-0.36.1/src/pipeline/physics_pipeline/substep.rs:367-396`: Any mutation registered in `bodies.take_modified()` runs `handle_user_changes_to_rigid_bodies` AND invalidates `ccd_solver.invalidate_fixed_targets_cache()` (`substep.rs:390-396`)!
  - `rapier3d-0.36.1/src/pipeline/physics_pipeline/substep.rs:414`: `joint_island_events` moves out and drops a `Vec` every step (minor compared to body-modification invalidation).

### Split
- **(A) Caller-Side Optimization:**
  - Cache collider volume/mass-properties on collider creation instead of calling `co.shape().mass_properties(1.0).mass()` per dynamic body per step (`rapier_backend.rs:2204`).
  - Query `narrow_phase.intersection_pair` / `broad_phase.tree` instead of `O(B * A)` area-vs-body scanning (`rapier_backend.rs:2235-2283`), and skip sleeping bodies (`!rb.is_sleeping()`).
  - Track `kinematic_handles: Vec<RigidBodyHandle>` directly instead of scanning the entire `node_to_body: BTreeMap` (`rapier_backend.rs:3263`).
  - Make `HotswapPhysicsBridge3D::swap_to_port_faithful` lazy (run only on `extract_state()` / backend switch, not every `RapierBackend3D::step` at `rapier_backend.rs:4321`).
  - Apply area gravity/damping via `apply_impulse` or custom persistent-override tracking instead of mutate-then-undo `set_gravity_scale` / `add_force` / `set_linvel` every step (prevents `bodies.take_modified()` invalidating `ccd_solver` fixed-target cache every step).
- **(B) Engine-Call Modification / Bypass:**
  - **Upstream PR candidate:** Rapier's `RigidBodySet` tracks a single coarse `modified` list regardless of whether only `gravity_scale`/damping changed; splitting `pose_modified` from `force_modified` prevents CCD fixed-target cache invalidation on force/damping writes (`substep.rs:390-396`).
  - **Native bypass:** Bypass `PhysicsServer` `RwLock<RapierSpace3D>` + `RwLock<PhysicsWorldState>` double-locking in hot single-owner simulation worlds.

---

## Finding 3 — `bevy_ecs-0.20.1`: Resource Archetype Thrash, Per-Tick `QueryState::new`, Single-Threaded `catch_unwind`, Unused `bevy_reflect`

### Evidence
- **`fp-engine`:**
  - `Cargo.toml:43`: `bevy_ecs = { version = "0.20.1", default-features = false, features = ["std", "bevy_reflect"] }` — **no `multi_threaded` feature**, and **`bevy_reflect` enabled globally** despite only 3 files in `crates/` deriving `Reflect` (`crates/foreplay-core/src/lib.rs:126-221`, `locomotion_crafter.rs:25,72`, `platformer_precision.rs:35,84`).
  - `crates/foreplay-sim/src/causal_ecs.rs:924,955,983,1022,1023,1054,1060,1103`: `step_causal_physics_world_system` calls `world.remove_resource::<T>()` + `world.insert_resource(v)` on `CausalWorldFieldResource`, `SimAvbdWorldResource`, `ResponsePaletteResource`, `SnowpackFieldResource`, and `SimEventQueue<PhysTalkCommand>` **every active tick**!
  - `crates/foreplay-sim/src/causal_ecs.rs:1024,1084,1106`: Calls `world.query::<...>()` (fresh `QueryState`) inside the 120 Hz loop.
  - `crates/foreplay-sim/src/lib.rs:271-306` & `388-412`: `SimWorld` chains all 8 `SimPhase` sets and all 6 bookkeeping systems (`step_sim_tweens_system`, `step_curve_followers_system`, `step_nav_crowd_system`, `step_skeleton_modifiers_system`, `step_causal_physics_world_system`, `step_fluid_coupled_system`) strictly sequentially, plus 18 chained advanced systems when `enable_advanced_systems()` is called.
  - `crates/foreplay-sim/src/inventory.rs:380-415` & `crafting.rs:279-317`: Uses `commands.entity(e).insert(DirtyInventory)` inside `process_inventory_commands` / `step_crafting`, forcing structural archetype moves (when `DirtyInventory` wasn't present) and a deferred-apply pass. (`inventory.rs:365-378` `resolve_entity` is O(1) on hit via `StableEntityIndex`, linear scan only on miss.)
  - `crates/foreplay-sim/src/digest.rs:223-355` & `engine_ecs.rs:582-655`: `compute_world_digest` / `compute_engine_world_digest` collect entities, sort, then execute random-access `world.get::<T>(entity)` for 5–8 component types per entity (instead of one archetypal query tuple!).
  - `crates/foreplay-sim/src/engine_ecs.rs:116-149,312-348`: `SimTween` stores `values: Vec<(String, TweenValue)>` with linear string scan `.find(|(k, _)| *k == prop)` and `sort_unstable_by` on `String` every update.
  - `crates/foreplay-sim/src/engine_ecs.rs:404-480`: `step_nav_crowd_system` executes `dst = sim_agent.agent.clone()` **for every agent every tick** even if unchanged, and re-iterates `query` 3 times on rebalance.
  - `crates/foreplay-sim/src/causal_ecs.rs:647-656`: `step_bspline_cloth_system` runs in the loop calling `wf.0.get_cell(coord)` and `pal.palette.get(...).evaluate(...)` per cloth every tick.
- **Upstream `bevy_ecs-0.20.1`:**
  - `bevy_ecs-0.20.1/src/world/mod.rs:2136-2144`: `World::remove_resource<R>` resolves `resource_entities.get(resource_id)` and calls `self.get_entity_mut(entity).expect(...).take::<R>()`.
  - `bevy_ecs-0.20.1/src/world/entity_access/world_mut.rs:1279-1326`: `EntityWorldMut::take<T>` calls `BundleRemover::new::<T>`, moves the entity out of its archetype table (`remover.remove(...)`), and calls **`self.world.flush()`**!
  - `bevy_ecs-0.20.1/src/world/mod.rs:2058-2075,3080-3103`: `World::insert_resource<R>` registers/looks up `component_id` and calls `insert_by_id_with_caller` with `InsertMode::Replace` and `RelationshipHookMode::Run`, moving the resource entity back into an archetype table!
  - `bevy_ecs-0.20.1/src/world/mod.rs:1864-1889`: `World::query::<D>()` allocates a fresh `QueryState::new(self)` (`src/query/state.rs:78-99`: `FixedBitSet` for `matched_tables`, `matched_archetypes`, `Vec<StorageId>`, `FilteredAccess`).
  - `bevy_ecs-0.20.1/src/schedule/schedule.rs:571-600`: `Schedule::run` calls `world.check_change_ticks()` (cheap O(1) guard against `CHECK_TICK_THRESHOLD = 518_400_000`, `src/world/mod.rs:3395`, `src/change_detection/mod.rs:21` — **NOT** a per-tick scan), `self.initialize(world)`, and `self.executor.run(...)`.
  - `bevy_ecs-0.20.1/src/schedule/executor/single_threaded.rs:55-216`: Loops over every system calling `FixedBitSet` checks, `evaluate_and_fold_conditions` wrapped in `std::panic::catch_unwind` (`lines 259-278`), `handle_unwind` (`catch_unwind` per system, `lines 147-153,280-296`), and `apply_deferred` under `catch_unwind` (`lines 193-216`). (Note: `CommandQueue` itself is a packed `Vec<MaybeUninit<u8>>`, `src/world/command_queue.rs:37-42`, NOT boxed trait objects.)
  - `bevy_ecs-0.20.1/src/schedule/executor/multi_threaded.rs:1-60`: Entire parallel executor is compiled out without `feature = "multi_threaded"`.

### Split
- **(A) Caller-Side Optimization:**
  - Replace ALL `world.remove_resource` + `world.insert_resource` pairs in `step_causal_physics_world_system` (`causal_ecs.rs:924-1115`) with `world.resource_scope(...)` (already used for `CausalWaterTransfers` at `causal_ecs.rs:909-915`!) — zero archetype moves, zero `world.flush()`.
  - Cache `QueryState` inside a `Local` / struct field (or use a typed `SystemState` held by `CausalEcsWorld` / `SimWorld`) instead of calling `world.query::<...>()` per tick.
  - Replace `commands.entity(e).insert(DirtyInventory)` with a `dirty: bool` field inside `SimInventory` (or rely on Bevy's built-in `Changed<SimInventory>` change tick, which `inventory.rs`/`crafting.rs` already bump via `Mut<SimInventory>`!).
  - Replace `SimTween::values: Vec<(String, TweenValue)>` with interned `u32`/enum property IDs (matching `ids.rs` philosophy) and remove `dst = sim_agent.agent.clone()` in `step_nav_crowd_system` using `Changed<SimNavCrowdAgent>` or dirty bitmask / in-place field copy.
  - Rewrite `compute_world_digest` (`digest.rs:223-355`) to iterate one archetypal `Query<(&StableSimId, Option<&SimInventory>, ...)>` instead of random `world.get::<T>(entity)` calls per entity.
- **(B) Engine-Call Modification / Bypass:**
  - **Workspace feature-flag change:** Consider gating `bevy_reflect` behind an editor/scripting feature instead of unconditionally in `Cargo.toml:43` (and confirm compile-time + binary-size delta).
  - **Native `foreplay-sim` fast path (no Bevy fork):** For headless 120 Hz fixed-step loops where `SimWorld` owns the entire deterministic tick, run a single direct `fn step_direct(&mut World)` dispatch over cached `SystemState`s (zero `Schedule::run`, zero `FixedBitSet` executor passes, zero per-system `catch_unwind`). Keep Bevy `Schedule` strictly for plugin/editor extensibility.
  - **Enable `multi_threaded` ONLY for embarrassingly parallel read/write-disjoint batches** (e.g., cloth patches, particle arrays, terrain chunk eval) where deterministic reduction order is guaranteed — never for order-sensitive `SimOutcome` event queues.

---

## Finding 4 — `foreplay-persona` & `persona_runtime.rs`: Per-Frame Vertex `sin`/`cos` + Heap Churn

### Evidence
- `crates/foreplay-player/src/persona_runtime.rs:275-441`:
  - `update_resident` calls `build_frame_dispatch(slot)` **every single frame**, even when `slot.dirty.skin_dirty == false` and `slot.physiology_active == false`!
  - `build_skin_optics_samples` (`persona_runtime.rs:423-441`) allocates `radii: Vec<f32>`, `thicknesses: Vec<f32>`, runs `phase.sin()` + `phase.cos()` **per vertex on the CPU**, and allocates a 3rd `Vec<SkinOpticsVertex>` in `pack_skin_optics_vertices(&radii, &thicknesses)`.
- `crates/foreplay-physics/src/persona_cloth.rs:62-70`:
  - `PersonaClothRig::step_fixed` allocates a fresh `capsule_tuples: Vec<(Vec3, Vec3, f32)>` on **every single cloth substep slice** (up to `dt / (1/60)` slices × every character).
- `crates/foreplay-persona/src/garment_cloth.rs:224-350`:
  - `step_xpbd_colored` (`lines 253-264`) and `step_xpbd` (`lines 297-350`) are scalar AoS (`Vec3` particles) constraint loops with per-constraint gather/scatter — no SIMD SoA packing, and `step_xpbd_colored` branches on `match cref.kind` inside the innermost loop.
- `crates/foreplay-persona/src/dna_v28_eval.rs:434-580`:
  - `evaluate_lod` (`lines 550-580`) allocates `controls`, `rbf_values`, `psd_values`, and `limitations: Vec<&str>` per dirty evaluation; `compute_rbf_into` (`lines 515-520`) allocates `input: Vec<f32>` and `output_weights: Vec<f32>` **per RBF solver**.
- `crates/foreplay-persona/src/rig_eval.rs:235-296`:
  - `evaluate_into` does zero-alloc steady-state evaluation (good!), **but** loops twice over `self.psd_entries` (`lines 247-260`) — once just to mark active rows `1.0`, then again to multiply.
  - `apply_facial_deltas_to_mesh` (`lines 366-434`) computes `Quat::from_euler(EulerRot::ZYX, ...)` + `normalize()` per joint **per vertex** inside `apply_joint_delta_to_point` instead of precomputing `[Mat3/Quat; joint_count]` once per rig!

### Split
- **(A) Caller-Side Optimization:**
  - Cache packed `Vec<SkinOpticsVertex>` on `PersonaResidentSlot` keyed by `(lod, identity_hash, physiology_epoch)`; rebuild only when `skin_dirty` or LOD changes (`persona_runtime.rs:364-441`).
  - Store `capsule_tuples: Vec<(Vec3, Vec3, f32)>` (or make `step_xpbd` accept `&[PersonaBodyCapsule]` / `&mut scratch`) inside `PersonaClothRig` (`persona_cloth.rs:62-70`).
  - Add reusable `DnaV28EvalScratch` (`controls`, `input`, `output_weights`) passed into `evaluate_lod_into` (`dna_v28_eval.rs:434-580`).
  - Precompute joint `(Quat, Vec3, Vec3)` transforms once in `apply_facial_deltas_to_mesh` before the vertex loop (`rig_eval.rs:366-434`), and collapse the two `psd_entries` loops using CSR row grouping or a `visited` stamp.
- **(B) Engine-Call Modification / Bypass:**
  - **Native bypass:** Move `build_skin_optics_samples` entirely to a vertex shader / GPU init buffer (it's a pure analytical function of `i / N`, `scatter_radius_mm`, and `identity_hash`!), and move `garment_cloth` `step_xpbd_colored` into a GPU compute / 4-wide SoA kernel (matching Round-70 G5 hair FTL-XPBD direction already noted in `foreplay-editor/Cargo.toml:51`).

---

## Finding 5 — `foreplay-editor` + `egui-wgpu-0.36.2` (and `0.37.0` Diff)

### Evidence
- **`fp-engine`:**
  - `crates/foreplay-editor/src/lib.rs:1126` → `theme.rs:121-260`: Calls `apply_theme(ui.ctx(), effective_theme)` **every frame**, building `Visuals::dark()`, calling `ctx.set_visuals(visuals)`, cloning `ctx.style_of(egui::Theme::Dark)`, and calling `ctx.set_style_of(...)` unconditionally!
  - `crates/foreplay-editor/src/lib.rs:1145`: `let input = ui.input(|i| i.clone());` clones the **entire `egui::InputState`** (events, keys, pointer history, dropped files) every frame just to read 5 keyboard shortcuts!
  - `crates/foreplay-editor/src/tabs/hierarchy.rs:164,264-269`: Clones the **entire `active_scene.nodes` `BTreeMap<NodeId, IrNode>`** (all node structs, property maps, strings, groups) every frame, then `render_node_recursive` executes `nodes.iter().filter(|(_, n)| n.parent == Some(node_id)).map(...).collect::<Vec<_>>()` per node — **`O(N^2)` scans + `N` heap `Vec` allocations every frame**! Also clones `selected_node` (`line 53`) and allocates `other_nodes: Vec<(NodeId, String)>` (`lines 114-121`) every frame even when the reparent combo box is closed!
  - `crates/foreplay-editor/src/tabs/viewport_2d.rs:243`: Clones `active_scene.nodes` every frame.
  - `crates/foreplay-editor/src/tabs/viewport_3d.rs:2769-2783,2888-2905,2966-2983`: Non-native-registered PBR & GPU-driven Tessera views call `existing.set(color_img, ...)` (which calls `epaint-0.36.2/src/texture_handle.rs:70-74`: **`ImageDelta::full`**, `pos: None`!). Meanwhile `tessera_eframe_host.rs:135-188` already proves the zero-copy `register_native_texture` route for `ViewMode3D::TesseraVisBuf`, **but `ViewMode3D::TesseraVisBufGpuDriven` (`viewport_3d.rs:2940-2985`) and `draw_pbr_agx_viewport` (`viewport_3d.rs:2752-2790`) still use CPU readback + `ImageDelta::full`**.
  - (Verified non-issue: `worldcraft/hud_chrome.rs:1510` and `worldcraft/inspector_card.rs:1402` are inside `#[test]`, not production UI.)
- **Upstream `egui-wgpu-0.36.2` (verified identical hot paths in `0.37.0`):**
  - `egui-wgpu-0.36.2/src/renderer.rs:475-545`: In `Renderer::render`, **every single `Primitive::Mesh`** calls `set_scissor_rect`, `set_bind_group(1, bind_group, &[])`, `set_index_buffer(buffer.slice(start..end))`, `set_vertex_buffer(0, buffer.slice(start..end))`, and `draw_indexed(0..len, 0, 0..1)` — **zero state deduplication** (doesn't cache last `scissor_rect` or last `texture_id`), and re-binds sub-slices of the same vertex/index buffers instead of binding once and using `first_index`/`base_vertex`!
  - `egui-wgpu-0.36.2/src/renderer.rs:647-745`: In `Renderer::update_texture`, **every** update heap-allocates `format!("egui_texid_{id:?}")` (`line 677`), removes+reinserts `self.textures` (`lines 684,741`), and whenever `image_delta.pos.is_none()` (every `TextureHandle::set`!), calls **`device.create_texture` + `texture.create_view` + `device.create_bind_group`** (`lines 702-732`) — destroying and recreating the entire GPU texture every frame!
  - `egui-wgpu-0.36.2/src/renderer.rs:821-855`: `register_native_texture_with_sampler_options` creates a new `wgpu::Sampler` and `format!()` label per call (no sampler cache, unlike `self.samplers` for managed textures).
  - `egui-wgpu-0.36.2/src/renderer.rs:914-1035`: `Renderer::update_buffers` allocates `callbacks: Vec` (`line 937`) and `user_cmd_bufs: Vec` (`line 1034`) every frame, and calls `queue.write_buffer_with` for the **entire** vertex and index buffer every frame (no hash/dirty skip for unchanged static UI frames).
  - `diff -u egui-wgpu-0.36.2/src/renderer.rs egui-wgpu-0.37.0/src/renderer.rs`: **0.37.0 does NOT fix any of the above** — it only adds `texture_flag_buffers: [wgpu::Buffer; NUM_TEXTURE_FLAGS]` (binding 2 per texture bind group) for `predictable_texture_filtering`.

### Split
- **(A) Caller-Side Optimization:**
  - Guard `apply_theme` (`lib.rs:1126`) behind `last_applied_theme != Some(effective_theme)`.
  - Replace `let input = ui.input(|i| i.clone());` (`lib.rs:1145`) with a targeted closure extracting only the 5 booleans + modifier flags.
  - Cache a flattened `SceneTreeCache { rev: u64, roots: Vec<NodeId>, children: HashMap<NodeId, Vec<NodeId>> }` keyed by scene revision/digest in `hierarchy.rs` (eliminates full `BTreeMap` clone AND `O(N^2)` recursion). Populate `other_nodes` inside the `ComboBox::show_ui` closure only when open. Borrow `&active_scene.nodes` in `viewport_2d.rs:243` (collect only draw commands if mutation is needed).
  - Extend `tessera_eframe_host::ensure_native_present_registration` zero-copy native `TextureId` presentation to `TesseraVisBufGpuDriven` (`viewport_3d.rs:2940`) and `draw_pbr_agx_viewport` (`viewport_3d.rs:2752`) — eliminates both CPU readback AND `egui-wgpu`'s `create_texture`+`create_bind_group` per-frame thrash!
- **(B) Engine-Call Modification / Bypass:**
  - **Upstream PR candidate (or bypass via `CallbackTrait`):** In `egui-wgpu`, (1) reuse existing GPU texture when `size == [width, height]` on `pos: None` full updates (skips `create_texture`/`create_bind_group`), (2) bind `self.vertex_buffer`/`self.index_buffer` once per `render()` and use `first_index`/`base_vertex` in `draw_indexed`, (3) dedup consecutive `scissor_rect` and `texture_id` bind groups, (4) reuse `callbacks`/`user_cmd_bufs` scratch `Vec`s, (5) skip `queue.write_buffer_with` when tessellated buffer hash is unchanged, and (6) remove `format!()` labels in release builds. (Skipping upgrade to `0.37.0` unless `predictable_texture_filtering` is required.)

---

## Minor Finding — `NavCrowdManager::step` & `foreplay-sim` Allocation Hygiene

- `crates/foreplay-core/src/nav_crowd.rs:825-905`: `NavCrowdManager::step` uses reusable `self.scratch` (good!), **but** loops over ALL `self.obstacles` twice per agent (`O(N * M)`, lines 869-905) with no spatial grid filter on obstacles. Fine for few obstacles; becomes quadratic at city crowd scale.
- `crates/foreplay-sim/src/causal_ecs.rs:1060-1115`: `step_snowpack_causal_system` path inside `step_causal_physics_world_system` allocates `spray_events: Vec::new()` every step even when empty, and calls `snowpack.pull_from_world_field(&wf.0)` unconditionally when chunks are non-empty.

---

## Top 8 Ranked Wild Bets / Moonshot Optimizations

Ranked by expected real-world impact ÷ engineering cost. Every bet includes a **tiny standalone falsification micro-benchmark** and an explicit **kill criterion**.

### 1. Decouple Rapier `enhanced-determinism` from Non-Lockstep Spaces + Enable `simd8` & `parallel`
- **Target:** `Cargo.toml:58-59`, `rapier3d-0.36.1/Cargo.toml:73-76`, `parry3d-0.31.1/Cargo.toml:79-84`, `parry3d-0.31.1/src/utils/hashmap.rs:53-63`.
- **Hypothesis:** Dropping `enhanced-determinism` (removing `libm_force`, `scalar-math`, and `IndexMap`) and enabling `simd8` + `parallel` (with `set_thread_pool`) yields **1.6x–4x** faster `PhysicsPipeline::step` on dynamic stacks/broadphase churn.
- **Falsification Micro-Benchmark:** Standalone binary stepping 1,000 tumbling boxes + 1 static trimesh for 600 ticks in `--release` under (a) current features `["enhanced-determinism", "serde-serialize"]`, (b) `["serde-serialize"]`, (c) `["serde-serialize", "simd8", "parallel"]` with `set_thread_pool`. Report median ms/step + broadphase/solver breakdown.
- **Kill Criterion:** Kill (c) if median step speedup over (a) is `< 1.35x`, or if non-lockstep tests require bit-identical cross-ISA digests (in which case split into two feature profiles: `lockstep-det` vs default `fast-local`).

### 2. Zero-Copy Native `TextureId` Present Across ALL Editor 3D Viewports (`PBR`, `TesseraVisBuf`, `TesseraVisBufGpuDriven`)
- **Target:** `crates/foreplay-editor/src/tabs/viewport_3d.rs:2752-2985`, `tessera_eframe_host.rs:135-188`, `egui-wgpu-0.36.2/src/renderer.rs:702-732`.
- **Hypothesis:** Extending `ensure_native_present_registration` eliminates `read_texture_rgba8`, `ImageDelta::full`, and per-frame `device.create_texture` + `create_bind_group` inside `egui-wgpu::Renderer::update_texture`, cutting editor UI frame CPU+GPU overhead by **2–8 ms/frame** at 1280×720+.
- **Falsification Micro-Benchmark:** Extend the headless `OffscreenUi` timing loop from `tessera_eframe_host.rs:299-361` to run 120 frames at 1280×720 comparing `ImageDelta::full` (`ctx.load_texture`/`existing.set`) vs `register_native_texture` in `--release`; measure wall ms/frame and `device.create_texture` count.
- **Kill Criterion:** Kill if frame time drops `< 0.5 ms/frame` at 1280×720 or if `tessera_gpu_driven_view` exposes no `wgpu::Texture` compatible with `Rgba8Unorm`.

### 3. Kill `remove_resource`/`insert_resource` + Per-Tick `QueryState::new` in `foreplay-sim`
- **Target:** `crates/foreplay-sim/src/causal_ecs.rs:924-1115`, `bevy_ecs-0.20.1/src/world/mod.rs:2136-2144`, `world_mut.rs:1279-1326`.
- **Hypothesis:** Switching to `world.resource_scope` + cached `SystemState`/struct-owned `QueryState` pushes `CausalEcsWorld` populated throughput (10 AVBD bodies + 4 cloth + 100 clusters + active WorldField) up **1.5x–3x** and removes 100% of per-tick archetype moves + `world.flush()`.
- **Falsification Micro-Benchmark:** Time 10,000 ticks of `populate_rich` (`causal_ecs_alt_schedule_probe.rs:134-199`) in `--release` before vs after replacing `remove_resource`/`insert_resource` with `resource_scope` and caching `QueryState`s; assert bit-exact FNV-1a digest match.
- **Kill Criterion:** Kill if populated median TPS improves `< 15%` or digest differs by even 1 bit.

### 4. Direct Fixed-Step Dispatch Bypassing `bevy_ecs::Schedule` in `SimWorld`
- **Target:** `crates/foreplay-sim/src/lib.rs:271-306,628-636`, `bevy_ecs-0.20.1/src/schedule/executor/single_threaded.rs:55-216`.
- **Hypothesis:** Calling a compiled `SimDirectRunner` holding pre-initialized `SystemState`s directly (no `FixedBitSet` executor passes, no per-system `catch_unwind`, no `apply_deferred` loops; dirty bool inside `SimInventory` instead of `Commands::insert(DirtyInventory)`) doubles `SimWorld` throughput (`throughput.rs`, `convergence_perf_gate.rs`) toward **150k–300k+ ticks/s** with zero Bevy fork.
- **Falsification Micro-Benchmark:** Run the exact `throughput.rs` 12,000-tick workload in `--release` comparing `schedule.run(&mut world)` vs a direct struct calling the 6 `SystemState`s in sequence; verify identical `digest()`.
- **Kill Criterion:** Kill if direct dispatch improves `throughput.rs` `< 25%` (meaning domain logic, not executor/unwind/commands, dominates).

### 5. Scene-Tree Revision Cache + Zero-Clone `render_ui_contents` in `foreplay-editor`
- **Target:** `crates/foreplay-editor/src/lib.rs:1126,1145`, `theme.rs:121-260`, `tabs/hierarchy.rs:164,264-269`, `tabs/viewport_2d.rs:243`.
- **Hypothesis:** Guarding `apply_theme`, dropping `ui.input(|i| i.clone())`, and replacing per-frame `active_scene.nodes.clone()` + `O(N^2)` recursion with a cached adjacency list drops editor CPU UI time on a 2,000-node scene by **> 10x** (from multi-ms frame spikes to `< 0.2 ms`).
- **Falsification Micro-Benchmark:** Populate `ForeplayEditorApp` with 2,000 nested `IrNode`s; run 300 headless frames via `run_headless_frame([1280.0, 720.0])` in `--release` before vs after; record p50/p99 ms/frame and allocation count (e.g., counting allocator wrapper).
- **Kill Criterion:** Kill any sub-change contributing `< 5%` of total frame time at N=2,000 nodes (or if scene-tree edit invalidation complicates `EditorCommand` invariance).

### 6. Eliminate CPU Per-Vertex `sin`/`cos` + Cloth Capsule Alloc in `persona_runtime.rs`
- **Target:** `crates/foreplay-player/src/persona_runtime.rs:275-441`, `crates/foreplay-physics/src/persona_cloth.rs:62-70`, `crates/foreplay-persona/src/dna_v28_eval.rs:434-580`, `rig_eval.rs:366-434`.
- **Hypothesis:** Caching `SkinOpticsVertex` per `(lod, physiology_epoch)`, removing `capsule_tuples` alloc, reusing `DnaV28EvalScratch`, and hoisting `joint_delta_quat` out of the vertex loop cuts `update_resident` CPU cost by **3x–15x** for crowds of 16–64 residents (zero allocs/frame steady-state).
- **Falsification Micro-Benchmark:** Run 1,000 frames of 16 `PersonaResidentSlot`s at `HeroLod0`/`NearLod1` (clean + alternating phoneme speech) in `--release`; measure median µs/frame and heap allocs/frame via a tiny counting global allocator.
- **Kill Criterion:** Kill any piece that fails to cut `>= 15%` of µs/frame or leaves non-zero steady-state allocs in clean frames.

### 7. Dirty-Gated Area Overrides + Lazy Hotswap Sync in `RapierSpace3D`
- **Target:** `crates/foreplay-physics/src/rapier_backend.rs:2192-2283,2365-2382,2416-2426,3262-3290,4314-4323`.
- **Hypothesis:** Caching collider volume, replacing `O(B * A)` area scans with broadphase/narrowphase pair lookups, avoiding mutate-then-undo `set_gravity_scale`/`add_force` (which triggers `ccd_solver.invalidate_fixed_targets_cache()` at `substep.rs:390-396`), and making `swap_to_port_faithful` lazy yields **2x–5x** speedup on scenes with 200+ dynamic bodies + 8+ water/wind/gravity `Area3D`s.
- **Falsification Micro-Benchmark:** Step 256 dynamic boxes overlapping 8 `Area3D` zones for 600 ticks in `--release` with `RapierBackend3D::step`, measuring median µs/step before vs after each change isolated.
- **Kill Criterion:** Kill broadphase-area query change if `O(B * A)` overhead is `< 10%` of total step time at 256 bodies / 8 areas; kill lazy-hotswap change only if an external reader mutates/reads `world_state` directly bypassing `extract_state()`.

### 8. Upstream `egui-wgpu` Batching & Texture Reuse (or Minimal Custom `egui` Pass in `foreplay-render`)
- **Target:** `egui-wgpu-0.36.2/src/renderer.rs:475-545,647-745,914-1035` (unchanged in `0.37.0`).
- **Hypothesis:** Binding the single vertex/index buffer once per render pass + `first_index`/`base_vertex`, deduping `scissor_rect` and `texture_id` bind groups, skipping unchanged `write_buffer_with` uploads, and reusing same-size textures on `pos: None` cuts editor UI command-buffer recording & driver overhead by **2x–5x** on widget-heavy docks (NodeGraph / Timeline / Inspector).
- **Falsification Micro-Benchmark:** Replay a recorded `Vec<epaint::ClippedPrimitive>` captured from a busy `StudioObsidian` frame (1,000+ primitives across dock panes) 1,000 times against stock `egui_wgpu::Renderer` vs a 150-line batched prototype using `first_index`/`base_vertex` + state dedup; measure CPU encode µs/frame + GPU pass timestamp delta.
- **Kill Criterion:** Kill custom renderer bypass if stock `egui_wgpu::Renderer::render + update_buffers` encode cost is `< 0.3 ms/frame` on Metal at 1440p; keep as an upstream PR candidate instead of maintaining local code.
