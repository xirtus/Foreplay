# 2026-12-17T17-54-00Z_voyager_vfx_soft_depth_and_artifact_elimination

- **Timestamp:** `2026-12-17T17:54:00Z`
- **Teacher:** `google/google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgpu-vfx-rendering`
- **Verifier:** `PASS` via `rustc --edition 2024 --test -W missing-debug-implementations -D warnings crates/foreplay-player/src/voyager_vfx.rs` (repaired=False)

## Task
Upgrade crates/foreplay-player/src/voyager_vfx.rs to add @group(0) @binding(7) soft-particle scene depth fade (ensure_depth_target + copy_scene_depth + 1x1 Depth32Float 1.0 fallback), eliminate SubUV mip bleed and square billboard borders, fix FlamePlume/PyroExplosion/SparkEmber/ElectricArc artifacts, add spawn_muzzle_flash/spawn_bullet_impact/spawn_shockwave_ring + VfxKind::ShockwaveRing, and pass rustc --edition 2024 --test -W missing-debug-implementations -D warnings.

## Context
Repo: fp-engine, crate: foreplay-player, file: crates/foreplay-player/src/voyager_vfx.rs (#![forbid(unsafe_code)], wgpu 30, bevy_math, without modifying voyager_fps.rs).

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect voyager_vfx.rs, voyager_fps.rs VFX call sites/projection math, and PNG archive dimensions to preserve the 6-arg upload_and_draw contract and derive exact [0, 1] RH depth linearization (near=0.06, far=320.0).
**Action:**
```
read_file(voyager_vfx.rs, 1..2629) && read_file(voyager_fps.rs, mat4_perspective_rh + upload_and_draw) && python3 PNG header check
```
**Observation:**
```
mat4_perspective_rh maps [near, far] to NDC [0, 1] via z_far / (z_near - z_far), yielding linearize_depth(ndc_z) = (near * far) / (far - ndc_z * (far - near)). The 6x6 Fire atlas (1024x1024) has non-integer 170.67px cells and 8x8 Smoke/Explosion atlases are 1024x1024.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Add VFX_FLAG_PLASMA and VFX_FLAG_SHOCKWAVE, VfxKind::ShockwaveRing, VfxParticle.is_plasma, framerate-independent dt accumulators in spawn_flamethrower_burst, 10 overlapping explosion lobes + 1 ShockwaveRing in spawn_explosion, and spawn_muzzle_flash/spawn_bullet_impact/spawn_shockwave_ring.
**Action:**
```
edit_file(crates/foreplay-player/src/voyager_vfx.rs) for constants, VfxKind, VfxParticle, and VoyagerVfxSim methods
```
**Observation:**
```
Applied simulation and instance flag upgrades cleanly; resolved an initial overlapping-target edit batch cleanly before applying.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Upgrade VOYAGER_VFX_WGSL and VoyagerVfxGpu: bind 1x1 Depth32Float 1.0 fallback (cleared via RenderPass) at @group(0) @binding(7), add ensure_depth_target/copy_scene_depth, cap SubUV atlases to mip_level_count=1 with [0.03, 0.97] cell clamp, apply radial_edge_mask + soft_particle_fade in fs_alpha and fs_additive, use uniform-flow dpdx/dpdy before fract() on ElectricArc, procedural RendStar 4-rayed stars for SparkEmber, plasma_fire_ramp for VFX_FLAG_PLASMA, and domain-warped FBM erosion with 2.2 HDR peak.
**Action:**
```
edit_file(crates/foreplay-player/src/voyager_vfx.rs) for GpuVfxInstance, WGSL, VoyagerVfxGpu, and unit tests
```
**Observation:**
```
Clamping depth texel coords to textureDimensions - 1 ensures the 1x1 Depth32Float fallback yields 1.0 safely without out-of-bounds textureLoad zeros.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Verify voyager_vfx.rs standalone with strict edition 2024 lints and verify untouched voyager_fps.rs still type-checks against the updated API.
**Action:**
```
rustc --edition 2024 --test -W missing-debug-implementations -D warnings crates/foreplay-player/src/voyager_vfx.rs && rustc --emit=metadata voyager_fps.rs
```
**Observation:**
```
rustc --test built with 0 warnings and passed 6/6 tests in 1.96s (including wgpu Metal validation with 5 loaded archive PNGs and ensure_depth_target + copy_scene_depth); voyager_fps.rs metadata check exited 0 with 0 errors.
```

## Verifier Notes
All 6 unit tests passed (0 failed, 0 warnings), and voyager_fps.rs type-checked cleanly against the updated module without modification.
