# 2026-12-17T16-36-00Z_real_waterfall_multiphase_architecture_report

- **Timestamp:** `2026-12-17T16-36-00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=medium`)
- **Domain:** `rust_gpu_fluid_architecture_research`
- **Verifier:** `PASS` via `research_and_codebase_audit_grounded` (repaired=False)

## Task
Diagnose low-angle live waterfall failures (corrugated 2.5D cliff sheet + thick milk-cloud splats) and design a first-principles, real-photography-based multiphase waterfall physics & rendering architecture beyond FluidFlux.

## Context
fp-engine (crates/foreplay-render/src/fluid_{flip,ssfr,particles,spray_volume,flux_exact}_gpu.rs) on Apple Silicon Metal / wgpu.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Audit user low-angle capture looking straight up beneath the waterfall, research Chanson plunging-nappe hydraulics, Weber-number breakup, Truong-Yuksel narrow-range anisotropic SSFR, Ihmsen whitewater, and Mie/refraction waterfall optics, and audit existing foreplay-render GPU fluid modules.
**Action:**
```
search_web (AAA waterfall physics, Chanson/Weber breakup, anisotropic SSFR, waterfall Mie optics) + inspect fluid_flip_gpu.rs, fluid_ssfr_gpu.rs, and fluid_flux_v2.rs FLIP/SSFR wiring
```
**Observation:**
```
Confirmed two root structural defects: (1) 2.5D SWE heightfields cannot detach into free-fall air over cliffs, causing stair-stepped corrugated chevrons; (2) collapsing all waterfall optics into smooth Gaussian thickness splats produces opaque milk. Discovered foreplay-render already has 3,573-line FluidFlipGpu and 1,881-line FluidSsfrGpu currently boxed into a tiny plunge-pool patch instead of carrying the 3D free-fall core.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Synthesize a clean-sheet 5-Phase Real-World Multiphase Waterfall Architecture (~3.5 ms total Metal budget): hard 2.5D SWE lip cutoff, Phase A Anisotropic Glassy SSFR core (IOR 1.333 refracting wet rock), Phase B porous high-contrast self-shadowed aerated water-bomb clusters (Weber breakup + aeration alpha_air), Phase C 1-2.5px 1/120s motion-blurred GGX/Mie micro-droplet glints, Phase D 2D entrained-air downdraft + low-tau (<=0.50) volumetric mist (right-sizing Claude FluidSprayVolume), and Phase E darkened glossy wet cliff rock (albedo x0.36, roughness 0.08), backed by a 4-angle photographic verification gate.
**Action:**
```
write_file real_waterfall_physics_architecture.md
```
**Observation:**
```
Published executable architectural design report artifact ready for user review without touching working-tree source code while Claude runs its pass.
```
