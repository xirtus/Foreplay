# 2026-12-18T20-07-00Z_persona_key_shadow_srmf

- **Timestamp:** `2026-12-18T20:07:00Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-fp-engine-wgpu-render`
- **Verifier:** `FAIL` via `cargo test -p foreplay-render --lib persona_gpu` (repaired=True)

## Task
Add 2048x2048 key-light PCF shadow mapping (Pass 0 over opaque, cutout, and R2-dithered hair cards), SRMF texture support (Specular/Roughness/Micro-Cavity/Flush), and is_eye routing (Pass 2c fs_persona_mesh_eye) to foreplay-render::persona_gpu.

## Context
Repo: fp-engine, crates: foreplay-render (MPL-2.0), foreplay-editor (GPL-3.0-only)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Audit all PersonaMeshInput and PersonaCharacterSubmesh callers via rg before editing. Keep t_shadow_map/s_shadow_cmp in @group(1) and move t_hdr_input/s_hdr_linear to @group(2) so Pass 0 shadow pipelines use only @group(0) without any simultaneous Depth32Float read/write attachment hazard. Keep PERSONA_HAIR_CARD_WGSL @group(0) bindings unchanged for naga/test compatibility by factoring eval_hair_card_vs and adding vs_persona_hair_card_shadow + fs_persona_hair_card_shadow.
**Action:**
```
rg PersonaMeshInput/PersonaCharacterSubmesh + read persona_gpu.rs + read snapshot_persona.rs + read fluid_particles_gpu.rs
```
**Observation:**
```
Only persona_gpu.rs and 4 literals in snapshot_persona.rs construct PersonaMeshInput/PersonaCharacterSubmesh. fluid_particles_gpu.rs confirms wgpu 30 texture_depth_2d + sampler_comparison + textureSampleCompareLevel.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Implement PERSONA_SHADOW_MAP_SIZE=2048, srmf_rgba on PersonaMeshInput, is_eye on PersonaCharacterSubmesh, extended PersonaMeshFrameUniforms (light_view_proj, shadow_params, has_srmf_tex, is_eye), Pass 0 shadow map (opaque depth-only + cutout + hair-card R2-dithered shadow pipelines), 16-tap rotated Poisson PCF kernel with normal-offset bias, neutral [128,150,255,128] SRMF fallback modulating f0/spec_gain, rough_base/rough_oil, cavity diffuse/ambient/specular AO, and vascular flush, plus Pass 2c unblurred corneal eye shader fs_persona_mesh_eye. Add unit tests for shadow occlusion (including hair card shadow) and SRMF roughness/cavity/flush + is_eye routing.
**Action:**
```
edit_file(persona_gpu.rs, snapshot_persona.rs) && cargo test -p foreplay-render --lib persona_gpu
```
**Observation:**
```
task-54 failed: persona_gpu.rs had 2 deprecation warnings (Mat4::look_at_rh, Mat4::orthographic_rh) and 1 closure lifetime error in make_scene; unrelated WIP errors in persona_frame_graph.rs and sexos_gpu.rs.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Replace deprecated bevy_math Mat4::look_at_rh and Mat4::orthographic_rh with warning-free pure-math look_at_rh_mat4 and orthographic_rh_01_mat4 ([0,1] RH clip depth), and fix make_scene lifetime by executing the render inside the closure and cloning the hair test scene array. Re-run tests and static WGSL/struct consistency checks.
**Action:**
```
edit_file(persona_gpu.rs) && cargo test -p foreplay-render --lib persona_gpu && python3 static WGSL check
```
**Observation:**
```
task-62 and task-70 both reported ZERO errors and ZERO warnings in persona_gpu.rs, but foreplay-render could not finish compiling due to concurrent WIP edits in unrelated files (cwbvh_batch_ray.rs, gpu_visbuf_3dgs_sr.rs, lumen_zero.rs, rays_house/*, wgpu_backend.rs, bobbin_jit.rs). Static Python check confirmed 14/14 PersonaMeshFrameUniforms fields match WGSL, 19/19 eval_studio_light call arity, and balanced braces/parens in both WGSL shaders.
```

## Verifier Notes
persona_gpu.rs itself has 0 errors and 0 warnings across task-62 and task-70; crate-level test/clippy blocked by concurrent WIP errors in unrelated foreplay-render modules (cwbvh_batch_ray.rs, gpu_visbuf_3dgs_sr.rs, lumen_zero.rs, rays_house/*, wgpu_backend.rs, bobbin_jit.rs). Re-run cargo test/clippy once those stabilize.
