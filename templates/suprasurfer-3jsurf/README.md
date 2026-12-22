# Foreplay Tier 0 Vertical Slice: `suprasurfer` / `3jsurftricky`

> **Zero Binary Asset Duplication:** This template contains **only** clean-room configuration, `FeelSpec` tuning, and migration instructions. External `.glb` models, `.bvh` clips, and audio banks stream on demand from chunked `.fpck` archives (`foreplay-export::archive::FpckArchive`) without copying gigabytes of source assets into the Foreplay repo.

This vertical slice validates Foreplay's **2-Step 3JGames -> Foreplay Migration Pipeline** using the compact `3jsurftricky` surf-physics core paired with `suprasurfer`'s sculpted `PerfectWave` barrel and Solonenko & Mobley (2015) Jerlov coastal water optics.

---

## Step 1: Instant 1:1 Parity (`foreplay-threejs` 0.186 WebGPU/TSL + `QuickJsComponentRunner`)

1. **Three.js `^0.186.0` WebGPU + TSL Compilation (`foreplay-threejs`):**
   - `foreplay-threejs` pins `"three": "^0.186.0"` and `"@types/three": "^0.186.0"` in generated `package.json`.
   - Any scene containing `WaterSurface3D`, `OceanWater3D`, `PerfectWave3D`, or nodes tagged with `material_kind = "water"` / `shader_backend = "tsl"` automatically emits `src/tsl_materials.ts` using `three/webgpu` (`WebGPURenderer`, `MeshPhysicalNodeMaterial`, `MeshStandardNodeMaterial`) and `three/tsl` (`Fn`, `uniform`, `positionLocal`, `normalLocal`, `color`, `mix`, `float`), with automatic `WebGLRenderer` fallback when `navigator.gpu` is unavailable.
2. **Verbatim Gameplay Logic (`QuickJsComponentRunner`):**
   - Run `3jsurftricky`'s `WaveField.js` + `mech.js` (5-ray suspension, drift-carve velocity alignment, air-trick spin & clean-landing kick) and `suprasurfer`'s `PerfectWave` / `TubeRider` / `BalanceMeter` directly inside `foreplay-script::QuickJsComponentRunner`.
   - Live-tune all wave, barrel, trick, and optical parameters via `surf_feel_spec.json` (`FeelSpec` DevHUD + `window.__FOREPLAY_FEEL__`).

```rust
use foreplay_threejs::{
    ThreeJsExportOptions, ThreeToneMapping, compile_ir_to_threejs_project,
};
use std::collections::BTreeMap;

let opts = ThreeJsExportOptions {
    project_name: "Suprasurfer 3JSurf".into(),
    use_webgpu_renderer: true,
    include_feel_dev_hud: true,
    include_atlas_json: true,
    tone_mapping: ThreeToneMapping::AgX,
};

// Generates package.json (^0.186.0), src/tsl_materials.ts (three/webgpu + three/tsl),
// src/scene.ts, src/feel.ts, src/main.ts, and src/atlas.json.
let bundle = compile_ir_to_threejs_project(&scene, &BTreeMap::new(), &BTreeMap::new(), &opts)?;
```

---

## Step 2: Native Rust + WGSL Graduation & `<= 128 KB` WASM/WebGPU Export

Once Step 1 parity is verified against `surf_feel_spec.json`, subsystems graduate incrementally from JS/TSL to native `MPL-2.0` Rust + WGSL:

| Subsystem | Step 1 (Three.js 0.186 + QuickJS) | Step 2 (Native Foreplay `MPL-2.0`) |
| :--- | :--- | :--- |
| **Ocean & Barrel Water** | `three/webgpu` + `three/tsl` `src/tsl_materials.ts` (`PerfectWave3D`) | `foreplay-render::water` (clean-room 3-cascade JONSWAP WGSL compute FFT, rank-2 separable Tessendorf iWave wake, 6-slot `WaterImpactField`, Jerlov `1C`/`3C` submerged-ray optics) |
| **Wave-Carve & Trick Combos** | `QuickJsComponentRunner` (`mech.js` + `TubeRider.js` + `BalanceMeter.js`) | `foreplay-physics::skate` + board suspension (5-ray analytic `h(x,z,t)` query, drift-carve velocity lag, air-trick spins, combo multiplier & repeat-decay, clean-landing boost) |
| **WebGPU Micro-Export** | Vite + TypeScript bundle (`three ^0.186.0`) | `foreplay-export::wasm_webgpu` — compiled Rust/WASM gameplay + engine runtime core targeting **`<= 128 KB`** (`\0asm` + `FPCKWASM` scene/feel manifest), with `.glb` meshlets, KTX2 textures, and baked skeletal clips streamed from external `.fpck` packs |

---

## Files in This Template

- [`README.md`](./README.md) — 2-step migration guide from `3jsurftricky` / `suprasurfer` to native Foreplay Rust + WGSL.
- [`surf_feel_spec.json`](./surf_feel_spec.json) — Complete `FeelSpec` parameter sheet for wave-carving physics, barrel tube geometry & rider positioning, air-trick spins, and Solonenko & Mobley (2015) Jerlov `1C`/`3C` water optics.
