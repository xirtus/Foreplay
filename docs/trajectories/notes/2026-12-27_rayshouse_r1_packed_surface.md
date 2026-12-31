# Trajectory Note: Rays House R1 — `PackedRaysHouseSurface` (64 → 32 B/px)

- **Date:** 2026-12-27
- **Repo / Branch:** `xirtus/Foreplay` (`gemini/rayshouse-r1-packed-surface`, off `origin/master` `9c8bb68e0`)
- **Files:** `crates/foreplay-render/src/rays_house/packed_surface.rs`, `crates/foreplay-render/src/rays_house/mod.rs`

## Task & Context
`RaysHouseSurface` is 64 B/px (`126.5625 MiB` @ 1080p = 98.9% of Metal/WebGPU's 128 MiB storage buffer binding cap; `225.00 MiB` @ 1440p; `506.25 MiB` @ 4K). On `origin/master`, `FixedBindingTable` (`#925`) and `PackedPrevSurface16` (`#785`) were already landed, and the 5 archival `WRAPPER_ONLY` Soma modules were already absent (only on `origin/backup/gemini-rayshouse-wave7-2026-12-26`).

## Design & Reasoning
- Chose a self-contained 32 B/px (`8 × u32`, `align = 4`) layout (`PackedRaysHouseSurface`) reusing `crate::gaussian_causal_splats::{pack_f16x2, unpack_f16x2, pack_oct_normal_snorm16x2, unpack_oct_normal_snorm16x2}`:
  - `pos: [f32; 3]` (12 B): exact IEEE-754 world coords (rejected `f16` pos due to 0.5 m ulp at 1 km).
  - `depth_f16_instance_u16: u32` (4 B): `f16` depth (preserves `< 0.0` miss sentinel, 0.049% rel. err) + `u16` `instance_id` (`0..=65535`).
  - `normal_oct: u32` (4 B): octahedral `snorm16x2` (`<= 0.00015` component err).
  - `albedo_rgb9e5: u32` (4 B): Khronos `RGB9E5` shared-exponent linear HDR (`[0, 65408]`, `<= 2^-10 = 0.000977` error in `[0, 1]`).
  - `motion_f16x2: u32` (4 B): `f16x2` pixel motion vectors.
  - `rough_metal_flags: u32` (4 B): `unorm10` roughness, `unorm10` metallic (`<= 0.000489` err), exact 12-bit flags mask (`0x0FFF`, covering `INSTANCE_FLAG_*` bits `0..=4` and `SURFACE_FLAG_*` bits `8..=11`).
- Footprints: 1080p `126.5625 → 63.2812 MiB` (2.0× smaller), 1440p `225.00 → 112.50 MiB` (fits `< 128 MiB`), 4K `506.25 → 253.125 MiB` (single-binding 4K `< 128 MiB` requires follow-up 16 B/px SoA split = `126.5625 MiB`).

## Errors & Repairs (`repaired: true`)
1. First test run (`task-193`, 7m27s): `rgb9e5_preserves_ldr_precision_and_hdr_range` failed at `[0.0, 0.0, 0.0]` vs `[0.0, 0.0, 65408.0]` because `finite_or_zero` zeroed `+f32::INFINITY` before `.clamp(0.0, RGB9E5_MAX)`. Replaced with `clamp_rgb9e5` (only `NaN` maps to `0.0`; `+inf` clamps to `RGB9E5_MAX`).
2. Second test run (`task-200`, 1m23s): HDR assertion failed with `rel err 0.008 at 4000` for `[32000, 16000, 4000]` because `RGB9E5` shares its exponent from `max_c = 32000` (step `64`, half-step `32`: `32/32000 = 0.001 <= 0.0015`, while `32/4000 = 0.008`). Corrected the test assertion to measure relative to `max_c` (`hdr`, tighter bound `<= 0.0015`).

## Verifier Gate
- Command: `CARGO_TARGET_DIR=/tmp/target-r1 CARGO_BUILD_JOBS=2 cargo test --release -p foreplay-render --lib rays_house::packed_surface::tests`
- Result: **`passed: true`** (`3 passed; 0 failed; 0 ignored; 0 measured; 801 filtered out; finished in 0.00s`)
