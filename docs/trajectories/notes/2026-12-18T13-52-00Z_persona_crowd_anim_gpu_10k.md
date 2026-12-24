# 2026-12-18T13-52-00Z_persona_crowd_anim_gpu_10k

- **Timestamp:** `2026-12-18T13:52:00Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-foreplay-render`
- **Verifier:** `PASS` via `cargo test -p foreplay-render --lib persona_crowd_anim_gpu && cargo clippy -p foreplay-render --lib --tests` (repaired=True)

## Task
Implement 10,000-NPC GPU PgaMotor3D Compute Inertializer + FourierHermiteGait448 in crates/foreplay-render/src/persona_crowd_anim_gpu.rs and export in lib.rs.

## Context
Repo: deluxeSoftware/fp-engine, crate: foreplay-render (MPL-2.0, #![forbid(unsafe_code)], wgpu 30.0.2 on Apple Metal)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspected PgaMotor3D and FourierHermiteGait448 in foreplay-core::persona_anim_rig, foreplay-render Cargo dependencies, and gpu_scratch compute/pool helpers. Moved foreplay-core (MPL-2.0) to [dependencies] of foreplay-render with no dependency cycle.
**Action:**
```
read_file(foreplay-core/src/persona_anim_rig.rs, foreplay-render/Cargo.toml, foreplay-render/src/gpu_scratch.rs)
```
**Observation:**
```
PgaMotor3D is 32 B Pod, FourierHermiteGait448 is 448 B (112 f32s = 7x16), and gpu_scratch provides GpuBufferPool and read_mapped_pod.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Authored persona_crowd_anim_gpu.rs with 16-byte CrowdAnimDispatchUniforms, 48-byte CrowdNpcStateGpu, WGSL cs_crowd_pga_eval_and_inertialize (@workgroup_size(64)) doing 4-harmonic Chebyshev evaluation, antipodal PgaMotor3D blending, Study-manifold normalization, and exp(-decay * dt) inertialization, plus PersonaCrowdAnimGpuPipeline.
**Action:**
```
write_file(crates/foreplay-render/src/persona_crowd_anim_gpu.rs) && edit_file(crates/foreplay-render/Cargo.toml, crates/foreplay-render/src/lib.rs)
```
**Observation:**
```
cargo test -p foreplay-render --lib persona_crowd_anim_gpu passed 3/3 tests on Apple Metal; cargo clippy flagged clippy::too_many_arguments (8/7) on dispatch_crowd_joints and step_crowd_inertialized.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Introduced CrowdAnimStepDesc to pack joints_per_npc, dt, and time_s cleanly (eliminating too_many_arguments without suppressions) and added a 7-limb CPU-vs-GPU parity check against FourierHermiteGait448::synthesize_motors.
**Action:**
```
edit_file(crates/foreplay-render/src/persona_crowd_anim_gpu.rs, crates/foreplay-render/src/lib.rs) && cargo test -p foreplay-render --lib persona_crowd_anim_gpu && cargo clippy -p foreplay-render --lib --tests
```
**Observation:**
```
3 passed, 0 failed in 0.75s; 0 clippy warnings in persona_crowd_anim_gpu.rs and lib.rs.
```

## Verifier Notes
All 3 unit tests including 10,000-NPC live Metal GPU dispatch (Study residual < 1e-4), 7-limb FourierHermiteGait448 parity, and exponential inertializer convergence pass with 0 clippy warnings in persona_crowd_anim_gpu.rs.
