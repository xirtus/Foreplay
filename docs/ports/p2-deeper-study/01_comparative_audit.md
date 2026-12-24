# P2 Deeper-Study Comparative Audit: `Veloren`, `cyberpunk-vr-port`, `bevy-tnua`, `renew` vs. Foreplay

**Scope:** Clean-room architectural audit comparing four external open-source Rust/C++ game-tech codebases against Foreplay's existing subsystems (`world_director.rs`, `pbr_gi.rs` / `celestial.rs` / `wavefront_restir.rs`, `mover2.rs`, and `rollback.rs`). All temporary research clones were inspected and deleted after review.

---

## Executive Verdict

Foreplay **already leads** in several core areas—most notably `Copy` zero-allocation rollback kinematics (`mover2.rs`), lock-free `BTreeMap` multi-observer actor tiering with hysteresis (`world_director.rs`), native WGSL/CPU GI + AgX tonemapping (`pbr_gi.rs`, `celestial.rs`), and full `IrScene` speculative transactions (`rollback.rs`). Consequently, we reject heavyweight forks, D3D12 binary detouring, or ECS-coupled wrappers, and harvest **only** the genuine net-new architectural wins:

1. **From `Veloren` -> `foreplay-core::sector_loader::SpiralSectorStreamer` (Implemented):** Euclidean + view-cone forward-biased 2D `(cx, cz)` chunk priority streaming with cooperative cancellation on observer teleport, async job state machine (`Unloaded -> Queued -> Generating -> Ready -> Evicting`), and per-tick GPU upload budgeting.
2. **From `renew` -> `foreplay-core::sector_loader::{FixedQ47_16, FixedVec3}` (Implemented):** IEEE-float-free `Q47.16` fixed-point scalar/vector math (`i128` widening, symmetric round-to-nearest ties away from zero, `u128::isqrt` vector norms) for 100% cross-ISA deterministic lockstep, plus `(slot, generation)` presentation interpolation gating for future render bridging.
3. **From `cyberpunk-vr-port` -> Future `foreplay-render` (Deferred Win):** Off-center asymmetric projection NDC-shift correction (`P20`/`P21`) inside volumetric fog froxels, SSR, and cone AO rays, plus spherical eye-facing particles and cross-eye cascade/exposure lock when VR/stereo lands.
4. **From `bevy-tnua` -> Future `foreplay-physics::mover2` (Deferred Win):** `VelocityBoundary` knockback recovery barrier, `BlipReuseAvoidance` post-dismount cooldown, and `SimpleFallThroughPlatforms` ghost-platform tracking.

---

## 1. `Veloren` (`common/` & `world/`) vs. Foreplay `world_director.rs`

### What Was Inspected
- `common/src/spiral.rs`: `Spiral2d` rectangular ring/circle iterator (`with_radius`, `with_edge_radius`, `with_ring`).
- `common/src/region.rs`: `RegionMap` with `TETHER_LENGTH = 16` block hysteresis, `REGION_LOG2 = 9` (`512`-block regions), `IndexMap<Vec2<i32>, Region>`, and `BitSet` tracking.
- `common/src/terrain/chonk.rs` & `common/src/terrain/mod.rs`: `Chonk<V, S, M>` vertical sparse sub-chunk compression (`defragment()` stripping homogeneous `below`/`above` layers) and `CoordinateConversions` (`div_euclid` world-to-chunk mapping).
- `common/src/rtsim.rs`: `RtSimController`, `NpcActivity`, `Personality`, `Dialogue<const IS_VALIDATED: bool>` abstract off-screen world simulation.
- `world/src/lib.rs`: `World::generate_chunk` accepting `mut should_continue: impl FnMut() -> bool` for cooperative mid-generation cancellation.

### Where Foreplay (`world_director.rs`) Already Wins
- **Multi-Observer + Frustum Hysteresis:** Foreplay's `WorldDirector` (`crates/foreplay-core/src/world_director.rs`) evaluates minimum effective distance across arbitrary `DirectorObserver` slices with `priority_weight`, `out_of_frustum_distance_scale` (`1.45x`), and strict `promote_radius < demote_radius` `TierHysteresisBand`s across 4 tiers (`Tier0FullActive` through `Tier3BackgroundSim`). Veloren's `RegionMap` uses a coarse global `512`-block `Region` grid with a single `TETHER_LENGTH = 16` tether (`region.rs` TODO explicitly notes lack of per-client small view distances).
- **Zero-Lock Deterministic Ordering & Budgets:** Foreplay stores actors in a deterministic `BTreeMap<DirectedActorId, DirectedActor>`, caps per-tick churn via `max_promotions_per_tick` / `max_demotions_per_tick`, staggers updates deterministically (`(current_tick + id.0) % interval == 0`), and supports full non-destructive `WorldDirectorSnapshot` save/restore preserving `persistent_state` and `BackgroundSchedule` waypoints.
- **No `specs` / `hashbrown` Nondeterminism:** Veloren's `common` relies on `specs` bitsets and `hashbrown::HashMap` with `World::tick` stubbed as `TODO` in `world/src/lib.rs`.

### Genuine Net-New Wins Harvested from Veloren
1. **2D Spatial Terrain/Sector Spiral Streaming (`Spiral2d` + Euclidean/View-Cone Prioritization):** `WorldDirector` manages *actors*, not *spatial terrain sectors*. Foreplay lacked a dedicated `(cx, cz)` chunk streaming queue around multiple observers.
2. **Cooperative Generation Cancellation (`should_continue`):** When an observer teleports away while a chunk is still `Queued` or `Generating`, Veloren aborts wasted work early instead of blocking the pipeline or committing stale sectors.
3. **Sparse Vertical Sub-Chunk Defragmentation (`Chonk::defragment`):** Useful future memory optimization for Foreplay voxel/terrain chunk storage—omitting homogeneous air/bedrock sub-chunks via `z_offset` + `below`/`above` sentinels.

**Action Taken:** Implemented `SpiralSectorStreamer` in `crates/foreplay-core/src/sector_loader.rs` combining multi-observer Euclidean + view-cone forward-biased priority ordering, explicit `Unloaded -> Queued -> Generating -> Ready -> Evicting` lifecycle, teleport cancellation, and a per-tick `max_gpu_uploads_per_tick` cap.

---

## 2. `cyberpunk-vr-port` (`src/Render/`, `src/Stereo/`, `src/Shaders/`, `rust/crates/cvr-*`) vs. Foreplay `pbr_gi.rs` / `noir_atmosphere.rs`

### What Was Inspected
- `src/Stereo/AsymProjection.cpp` & `rust/crates/cvr-camera/src/projection.rs`: Asymmetric off-center frustum projection (`P20`/`P21` NDC shift), `RuntimeFovCorrection` de-canting, and `PipelinePrediction` lead filtering.
- `src/Render/HiddenAreaShaders.cpp` & `src/Render/SsrWideMerge.cpp`: Root-cause fixes for volumetric fog froxel ray shear, SSR march origin drift, cone AO space shear, billboard particle roll, and cross-eye wide-merge (`kShadowMask`, `kConeAo`).
- `src/Stereo/Grading.cpp` & `src/Render/MonoCascades.cpp`: Per-eye color grading/auto-exposure lock (`OpticsGradeMirror`) and sun shadow cascade union (`AsymCascadeUnion`).
- `src/Shaders/vision_highlight_cs.hlsl`: Depth-Laplacian silhouette highlight pass (`VRP_WHITE_GROW`) decoupled from stencil radius scaling.
- `src/Render/NeuralRender.cpp` & `src/Render/FoveatedDlss.cpp`: SDR-proxy tonemapped neural rendering hook and fixed/foveated upscaler gating.

### Where Foreplay (`pbr_gi.rs` / `celestial.rs` / `wavefront_restir.rs`) Already Wins
- **Clean Native Engine Pipeline (No Binary Detours or DXIL Patching):** Foreplay owns its full stack in Rust + WGSL (`wgpu`, `pbr_gi.rs`, `gpu_gi_compute.rs`, `wavefront_restir.rs`, `celestial.rs`, `meshlet.rs`). `cyberpunk-vr-port` is overwhelmingly a heroic D3D12/DXIL bytecode patch + MinHook detour harness around a closed-source game binary (`RED4ext` / `XINPUT9_1_0.dll` injection).
- **True Multi-Bounce GI, Noir Volumetric Atmosphere & AgX Filmic Tonemapping:** `pbr_gi.rs` already provides Cook-Torrance GGX + Lambertian PBR, `RadianceCascade2D`, 3D `VoxelGiGrid`, reference AgX filmic tonemapping (`agx_tonemap_srgb`), and selection-outline post-processing; `celestial.rs` provides analytical sun/moon ephemeris and Rayleigh/Mie sky; and `noir_atmosphere.rs` already implements `NoirQualityTier` / `NoirDetailRangeCuller` with hysteresis + Bayer dithered LOD, exponential height fog (`eval_noir_height_fog`), wet puddle ripples (`eval_wet_puddle_ripple`), Henyey-Greenstein searchlight rain beams (`eval_searchlight_rain_beam`), and `NOIR_CYBER_ATMOSPHERE_WGSL`.

### Genuine Net-New Wins to Harvest (Future `foreplay-render` Stereo/Atmosphere)
1. **Off-Center NDC Shift (`P20`/`P21`) in Volumetric Froxels, SSR & Cone AO:** Whenever Foreplay adds VR stereo (`AsymProjection`) atop `noir_atmosphere.rs` or `pbr_gi.rs`, froxel/atmosphere ray reconstruction and SSR raymarching MUST subtract projection center shift `(ndc.xy - shift.xy)` (excluding TAA jitter) before scaling by `tan(fov)`. Ignoring this causes ~14° volumetric fog smear and ~116 px SSR ray-start divergence in asymmetric headsets.
2. **Spherical Eye-Position Billboards:** Particle shaders (`Particle3D`) should orient toward `normalize(eye_pos - particle_pos)` rather than `-camera_forward`, preventing head-roll/head-turn sprite swimming.
3. **Stereo Cascade Union & Exposure/Grading Lock:** Dual-eye rendering must fit directional shadow cascades to the union of both eye frusta and share auto-exposure metering / LUT grading across eyes so left/right brightness never diverges.
4. **Screen-Space Wide-Merge & Highlight Grow Separation:** Inner-edge contact shadow/SSR loss in stereo can be reconciled via cross-eye reprojection merge, and selection highlights should grow the outer border independently of depth-Laplacian edge detection (`vision_highlight_cs.hlsl`).

---

## 3. `bevy-tnua` (`src/` & `physics-integration-layer/`) vs. Foreplay `mover2.rs`

### What Was Inspected
- `src/basis_action_traits.rs`: `TnuaScheme`, `TnuaBasis`, `TnuaAction`, and `TnuaActionLifecycleStatus` (`Initiated`, `StillFed`, `NoLongerFed`, `CancelledFrom`, `CancelledInto`).
- `src/builtins/walk.rs` & `src/builtins/jump.rs`: Floating capsule spring (`float_height`, `cling_distance`, `spring_strength`, `spring_dampening`), `coyote_time`, and segmented jump gravity (`takeoff_extra_gravity`, `peak_prevention_extra_gravity`, `shorten_extra_gravity`, `upslope_extra_gravity`, `input_buffer_time`).
- `src/util/velocity_boundary.rs`: `VelocityBoundary` directional knockback recovery barrier (`frontier`, `no_push_timer`, `barrier_strength_diminishing`).
- `src/radar_lens.rs` & `src/control_helpers/{blip_reuse_avoidance.rs, simple_fall_through_platforms.rs}`: `TnuaRadarLens` / `TnuaBlipLens` spatial probing (`flat_wall_score`, `probe_extent_from_closest_point`), `TnuaBlipReuseAvoidance`, and `TnuaSimpleFallThroughPlatformsHelper`.

### Where Foreplay (`mover2.rs`) Already Wins
- **Zero-Allocation `Copy` Bit-Exact Rollback:** Foreplay's `MoverController` (`crates/foreplay-physics/src/mover2.rs`) keeps `MoverSyncState` and `MoverAuxState` strictly `Copy`, zero-alloc (`MAX_LAYERED_MOVES = 16`, `MAX_MOVER_EVENTS = 16`), and FNV-1a bit-hashed (`vec3_bit_eq`). `bevy-tnua` stores heap `Timer`s, `HashMap`/`HashSet`s, `OnceCell` caches, and Bevy ECS `Commands`/`Entity` handles directly inside action state/helpers, making zero-copy rollback snapshots impractical.
- **Mid-Tick Time-Refunding Substep State Machine:** Foreplay's `TransitionEval::Transition { next_mode, remaining_ms }` immediately refunds leftover `substep_ms` within the same tick (e.g., landing mid-frame executes walking friction/acceleration on the remaining frame slice). `bevy-tnua` applies a single basis + single active action motor per physics tick without mid-tick mode time refund.
- **Composable `LayeredMoveStack` + `AnimNextTraitStack` + `RailGrind`:** Foreplay already supports simultaneous multi-move `MixMode::{Additive, Override, OverrideVertical}` arbitration (`JumpImpulse`, `LaunchVelocity`, `RootMotionWarp`, `DashBurst`, `KnockbackDecay`), built-in `Sliding`/`RailGrind`/`Swimming`/`Flying`, and `AnimNextTraitStack` pose trait evaluation—whereas `bevy-tnua` allows only one `TnuaAction` at a time and leaves rail grinding and animation blending to user code.

### Genuine Net-New Wins to Harvest (Future `mover2.rs` / `parkour_climb.rs` Polish)
1. **`VelocityBoundary` Knockback Push-Back Barrier:** Superior to plain `KnockbackDecay` when a player holds movement input against an explosion/hit—clamps counter-acceleration inside `[base, frontier]` until `no_push_timer` expires or momentum clears the barrier.
2. **`BlipReuseAvoidance` Latch Cooldown:** Prevents immediately re-grabbing a ladder, ledge, or grind rail on the frame right after releasing/dropping from it, until the collider exits the proximity sensor.
3. **`SimpleFallThroughPlatforms` Ghost-Platform State:** Cleanly tracks `currently_falling_through` platform IDs so dropping through one-way floors does not prematurely re-collide mid-body.
4. **Segmented Jump Gravity Curves:** `takeoff_extra_gravity` + `peak_prevention_extra_gravity` + `shorten_extra_gravity` gives snappier platformer apex control than constant gravity alone.

---

## 4. `renew` (`crates/fixed/`, `crates/snapshot/`, `crates/replay/`) vs. Foreplay `rollback.rs`

### What Was Inspected
- `crates/fixed/src/{scalar.rs, vector.rs, wide.rs, saturation.rs, angle.rs}`: `Fixed(i64)` in `Q47.16`, `Wide(i128)` in `Q95.32`, `Vec2`/`Vec3`, symmetric `round_shift`/`round_div_i128` (ties away from zero), `u128::isqrt`, `normalising_shift`, `floor_int` (`div_euclid`), and thread-local `Saturations` alarm counter.
- `crates/snapshot/src/lib.rs`: `(slot, generation)` keyed `Snapshots::frame` interpolation returning `Fate::{Living, Newborn, Dying}` with bit-exact `Alpha::ZERO` short-circuiting.
- `README.md` & `crates/replay/src/`: Integer-nanosecond fixed timestep, deterministic-order storage, and 5-target CI digest parity verification (`windows`, `linux`, `macos`, `android`, `ios`).

### Where Foreplay (`rollback.rs`) Already Wins
- **Full SceneGraph Speculative Transactions:** Foreplay's `SpeculativeFrameBuffer` (`crates/foreplay-core/src/rollback.rs`) snapshots complete `IrScene` + `PackedSceneRegistry` `SceneTree`s, computes canonical FNV-1a hashes across `BTreeMap` nodes, sorted `SignalConnection`s, and `feel_overrides`, and supports `begin_transaction()` / `commit()` / `rollback_to_tick()` with automatic future-frame invalidation (`split_off`). `renew` targets low-level fixed-buffer simulation loops without a Godot-parity scene/signal IR.
- **Canonicalized Float Hashing:** `DeterministicStateHasher::write_f64` already canonicalizes `NaN` and `-0.0` before hashing.

### Genuine Net-New Wins Harvested from `renew`
1. **IEEE-Float-Free `Q47.16` Arithmetic (`FixedQ47_16`, `FixedVec3`):** Canonicalizing `NaN`/`-0.0` during hashing cannot prevent `x86_64` vs `aarch64` FMA/transcendental drift during simulation. `Q47.16` provides `±1.4 × 10¹⁴` representable range, `±1.2 × 10⁷` *squarable* physics range (256x `Q32.32`), `2⁻¹⁶` resolution, exact `Eq`/`Ord`/`Hash`, and `u128::isqrt` norms—eliminating float non-determinism entirely for lockstep simulation.
2. **Symmetric Rounding + Deferred-Narrowing `i128` Dot/Length:** Arithmetic right shift (`>> 16`) breaks left/right symmetry under negation; symmetric ties-away-from-zero rounding and `i128` full-width `dot`/`length_squared` prevent both directional bias and premature squaring overflow.
3. **Generational Presentation Interpolation (`(slot, generation)` Gate, Future Render Win):** Blending across recycled ECS entity indices causes ghost streaking across the world; gating render interpolation on `(slot, generation)` cleanly separates `Living`, `Newborn`, and `Dying` visual proxies.

**Action Taken:** Implemented `FixedQ47_16` and `FixedVec3` in `crates/foreplay-core/src/sector_loader.rs` with `from_f64`, `to_f64`, `from_int`, `from_ratio`, `checked_add`/`sub`/`mul`/`div`, `saturating_add`/`sub`/`mul`/`div`, `sqrt` (`u128::isqrt`), `dot`, `length_squared_i128`, and `length`.

---

## Summary Decision Matrix

| External Repo | Foreplay Module | Foreplay Already Wins On | Net-New Win | Status |
|---|---|---|---|---|
| **Veloren** | `world_director.rs` | Multi-observer actor tiers, frustum scaling, hysteresis bands, `BTreeMap` determinism, snapshots | `SpiralSectorStreamer` 2D chunk priority queue, view-cone bias, teleport cancellation, GPU upload cap | **Implemented** (`sector_loader.rs`) |
| **cyberpunk-vr-port** | `pbr_gi.rs` / `noir_atmosphere.rs` | Native WGSL/CPU PBR+GI, AgX tonemapping, `NoirAtmosphereConfig` height fog/rain beams/quality culler, zero binary hooks | Off-center `P20`/`P21` shift in froxel fog/SSR/AO, eye-facing billboards, stereo cascade union & exposure lock | **Deferred** (when VR / stereo lands) |
| **bevy-tnua** | `mover2.rs` | `Copy` zero-alloc rollback, mid-tick time-refunding substeps, `LayeredMoveStack`, `RailGrind`, `AnimNextTraitStack` | `VelocityBoundary`, `BlipReuseAvoidance`, `SimpleFallThroughPlatforms`, segmented jump gravity | **Deferred** (future `mover2` / `parkour_climb` polish) |
| **renew** | `rollback.rs` | Full `IrScene` `SceneTree` snapshots, FNV-1a scene hashing, speculative `begin_transaction`/`rollback_to_tick` | `FixedQ47_16` & `FixedVec3` cross-ISA float-free math (`i128` mul/div, `u128::isqrt`), `(slot, generation)` blend gate | **`Q47.16` Implemented** (`sector_loader.rs`); blend gate **Deferred** |
