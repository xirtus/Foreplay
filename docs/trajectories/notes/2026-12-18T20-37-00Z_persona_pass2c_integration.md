# 2026-12-18T20-37-00Z_persona_pass2c_integration

- **Timestamp:** `2026-12-18T20:37:00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgpu-foreplay-render`
- **Verifier:** `PASS` via `cargo test -p foreplay-persona --lib && cargo check -p foreplay-render --lib && cargo test -p foreplay-render --lib persona_gpu::tests::` (repaired=True)

## Task
Re-export MhpkgParityReport and audit_mhpkg_manifest_and_filelist from foreplay-persona, add hero_strands/hero_hair_voxel_grid to PersonaGpuFrameDispatch, and wire PersonaEyeGpuPass and PersonaHeroStrandPass into Pass 2c of render_persona_scene_offscreen_rgba.

## Context
Repo: deluxeSoftware/fp-engine, crates: foreplay-persona, foreplay-render (MPL-2.0, zero unsafe, zero todo!())

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect persona lib.rs, persona_gpu.rs, persona_skin_eye_gpu.rs, and persona_hair_gpu.rs before editing. Notice PersonaEyeGpuPass::vs_persona_eye_mesh transforms in.position by u_eye.model and computes p_unit from in.local_pos, so character-world vertices must be normalized to eye-local space.
**Action:**
```
read_file & rg across foreplay-persona and foreplay-render
```
**Observation:**
```
Found vs_persona_eye_mesh expects eye-local coordinates, vs_persona_mesh/shadow shaders already multiply by u_frame.model, and HeroStrandUniformsGpu lacks a dedicated base_color field (tint is per-segment).
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Normalize is_eye submesh vertices to (p - eye_center) / eye_radius and share PersonaEyeUniforms::model_matrix(eye_center, eye_radius, Quat::IDENTITY) across Pass 0, Pass 1, and Pass 2c for bit-exact LessEqual depth matching with zero change to persona_skin_eye_gpu.rs. Pass None for t_eye_albedo when albedo_rgba is absent so the 1x1 transparent fallback keeps procedural shading. Instantiate PersonaHeroStrandPass per entry with non-empty hero_strands, apply hair_sheen.base_color to default-white Vec3::ONE strand tints, upload optional HairVolumeVoxelGrid, and draw inside Pass 2c before Pass 3 ACES.
**Action:**
```
edit_file(crates/foreplay-persona/src/lib.rs, crates/foreplay-render/src/persona_gpu.rs)
```
**Observation:**
```
Re-exported MhpkgParityReport and audit_mhpkg_manifest_and_filelist; wired PersonaEyeGpuPass and PersonaHeroStrandPass; removed unused eye_submesh_pipe.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Run foreplay-persona tests and foreplay-render check, then add a Pass 2c test exercising off-center eye + hero strands + voxel grid.
**Action:**
```
cargo test -p foreplay-persona --lib && cargo check -p foreplay-render --lib
```
**Observation:**
```
foreplay-persona: 67 passed, 0 failed. foreplay-render check succeeded with 0 errors and 0 warnings in persona_gpu.rs (4 unrelated warnings in wavefront_restir, cwbvh_batch_ray, hybrid_rt_gi, lumen_zero).
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Initial test moved non-Copy PersonaCharacterSubmesh; bind slice `let subs = [sub];` and re-run persona_gpu tests.
**Action:**
```
edit_file(persona_gpu.rs) && cargo test -p foreplay-render --lib persona_gpu::tests::
```
**Observation:**
```
test result: ok. 14 passed; 0 failed; 0 ignored; 551 filtered out; finished in 5.09s (0 warnings in persona_gpu.rs).
```

## Verifier Notes
Clean pass; test borrow/move fix repaired in turn 4. Both PersonaEyeGpuPass and PersonaHeroStrandPass verified on macOS Metal hardware.
