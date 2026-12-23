# 2026-12-18T11-23-00Z_oxide_mst_vfx_pass

- **Timestamp:** `2026-12-18T11:23:00Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgpu-vfx`
- **Verifier:** `PASS` via `rustc --edition=2024 --test crates/foreplay-player/tests/oxide_vfx_wave1_verify.rs -L dependency=target/debug/deps --extern bevy_math=... --extern bytemuck=... --extern pollster=... --extern wgpu=... -W missing_debug_implementations -D warnings -o /tmp/oxide_vfx_wave1_verify && /tmp/oxide_vfx_wave1_verify --nocapture` (repaired=True)

## Task
Create crates/foreplay-player/src/oxide_mst/vfx.rs (#![forbid(unsafe_code)], MPL-2.0, wgpu 30, zero trademarks) implementing OxideVfxKind, OxideVfxSystem (fixed 2048 ring buffer, zero per-frame allocs), and OxideVfxPass (WGSL additive billboard shader with soft radial falloff and LessEqual read-only depth test) with unit + Metal GPU validation tests, without editing oxide_mst_view.rs.

## Context
Repo: deluxeSoftware/fp-engine (dirty shared worktree with concurrent Wave 1 oxide_mst agents). Target crate: foreplay-player, wgpu 30.0.2, bevy_math 0.20.1, edition 2024.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect oxide_mst_view.rs, water.rs, fernbank_vfx_pass.rs, voyager_vfx.rs, and port_mounts/port-archives/hyper-mst/scene/niagara_specs.json to verify HDR_FORMAT (Rgba16Float), DEPTH_FORMAT (Depth32Float), Y-up meter camera conventions, wgpu 30 descriptor syntax, and extracted particle thermal/ballistic parameters before designing the module.
**Action:**
```
read_file(oxide_mst_view.rs, voyager_vfx.rs, niagara_specs.json) && check active workspace files
```
**Observation:**
```
Confirmed oxide_mst_view.rs uses Rgba16Float + Depth32Float and runs WaterPass between Pass 2 and AgX Pass 3; sibling Wave 1 agents created oxide_mst/mod.rs (referencing uncompiled combat_ui.rs) and weapons.rs concurrently.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Design OxideVfxKind (7 variants), OxideVfxSystem (Box<[OxideParticle]> fixed 2048-slot ring buffer with emit_burst, emit_continuous, substepped step(dt)), and OxideVfxPass (wgpu 30 pre-allocated instance buffer + staging Vec, additive SrcAlpha/One blend, LessEqual depth compare with depth_write_enabled=false, and self-contained OXIDE_VFX_WGSL procedural soft radial falloff shader). Verify via standalone rustc --edition=2024 --test against pre-built target/debug/deps rlibs without colliding on sibling combat_ui.rs E0503 or touching oxide_mst_view.rs.
**Action:**
```
write_file(crates/foreplay-player/src/oxide_mst/vfx.rs) && rustc --edition=2024 --test -W missing_debug_implementations -D warnings
```
**Observation:**
```
Initial compile caught deprecated bevy_math::Mat4::look_at_rh under -D warnings; fixed to Mat4::from_translation(-eye). First Metal test run passed 4 unit tests and caught WGSL reserved keyword 'meta' in InstanceIn (@location(3) meta: vec4u).
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Rename WGSL vertex attribute 'meta' -> 'vfx_meta', recompile with -W missing_debug_implementations -D warnings, re-run all 5 unit + Metal GPU validation tests (covering Rgba16Float, Rgba8Unorm pixel readback, LessEqual depth occlusion, ring wrap, and empty render), verify zero trademarks, and remove temporary test harness.
**Action:**
```
edit_file(vfx.rs) && rustc --edition=2024 --test ... && /tmp/oxide_vfx_wave1_verify --nocapture && rg -in trademark audit
```
**Observation:**
```
All 5 tests passed (5 passed; 0 failed) on Metal with zero warnings and zero wgpu validation errors; trademark audit found 0 matches.
```

## Verifier Notes
Compiled vfx.rs directly via temporary #[path] test wrapper because sibling Wave 1 combat_ui.rs currently has E0503 in foreplay-player --lib; temporary wrapper removed after pass. Verified 5/5 tests on Apple Metal including Rgba16Float, Rgba8Unorm readback, and LessEqual depth occlusion.
