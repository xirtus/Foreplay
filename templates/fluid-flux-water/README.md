# Foreplay FluidFlux Water — Clean-Room Shallow-Water, Coastline & Underwater Meniscus Template (`Tier 0` Scaffold)

> **Instant AAA Upgrade (`neptune v0.2.0`):** For 1-line plug-and-play AAA water, two-way waterfalls, infinite hexagonal CDLOD oceans, 42°/52° mist rainbows, 3D APIC/FLIP + SSFR, and 64-byte spatial audio telemetry, see [`templates/neptune-aaa-starter/`](../neptune-aaa-starter/README.md) (`foreplay_render::NeptunePlugin`).

A clean-room, **`MPL-2.0`** FluidFlux-class water simulation and rendering template powered by **`foreplay-render::water`** (backed by [`neptune v0.2.0`](https://github.com/xirtus/neptune)), synthesizing staggered-flux shallow-water domains, continuous source/sink and spline-directed river emitters, dynamic obstacle deflection, coarse-to-fine nested domain borders, Jerlov Beer-Lambert optics, half-submerged camera waterline meniscus + chromatic caustics (`UNIVERSAL_WATER_WGSL`), and multi-probe rigid-body buoyancy.

> **Zero Binary Asset Duplication:** This Tier 0 scaffold contains pure JSON/Markdown tuning and configuration schemas only — zero `.uasset`, `.umap`, or proprietary textures/meshes from `Fluid Flux-196c70cd` are copied into git. See the full [FluidFlux Stage A+C Audit](../../docs/ports/fluid-flux/01_feature_audit.md).

---

## 1. Architecture Overview

| Subsystem | Symbol (`foreplay-render::water`, `MPL-2.0`) | Key Capabilities |
| :--- | :--- | :--- |
| **Ocean Wave Cascades** | `OceanWaveField`, `WaterCascadeConfig` | 3-cascade JONSWAP/Gerstner ocean waves with 1:1 CPU & WGSL (`eval_ocean_surface`) analytical displacement, normal, Jacobian, crest foam, and orbital velocity |
| **Interactive Impulse Wakes** | `WaterImpactField`, `WaterImpact` | 6-slot ring-buffered wake/splash/barrel ripples shared between CPU physics and WGSL (`eval_impact_field`) |
| **Shallow-Water Solver** | `ShallowWaterGrid` | Conservative staggered face-flux SWE solver with CFL-clamped sub-stepping, dry-bed outflow limiter, shoreline foam, and exact mass conservation |
| **Volume & Spline Emitters** | `FluxSourceEmitter`, `RiverSplineEmitter` | `Circle` / `Rect` / `Fill` continuous sources, sinks, and elevation-maintaining vessels plus 3D piecewise-linear spline rivers with tangent downstream momentum |
| **Static & Dynamic Obstacles** | `FluxObstacleMask` | Solid wall no-penetration barriers, submerged terrain/reef height overrides, moving rigid-body bow/wake velocity deflection, and perimeter splash foam inside `ShallowWaterGrid::step` |
| **Nested Multi-Domain Coupling** | `MultiDomainFluxBorder` | Two-way coarse-to-fine sponge border relaxation (`BS_FluxRectBlend` edge masks) and fine-to-coarse interior downsampling with C1 blended surface sampling |
| **Jerlov Water Optics** | `JerlovWaterOptics`, `JerlovWaterType` | `OceanicI`, `Coastal1C`, `Coastal3C`, `Coastal5C`, continuous `from_turbidity(t)`, RGB Beer-Lambert extinction, Petzold (`g = 0.924`) & Schlick-HG phase functions, Schlick Fresnel |
| **Meniscus & Chromatic Caustics** | `UnderwaterMeniscusAndCaustics` | 1:1 CPU & WGSL (`eval_waterline_meniscus`, `eval_chromatic_caustics`, `apply_underwater_meniscus_post`) waterline refraction, TIR rim darkening, RGB chromatic aberration, and foam-shadowed seabed caustics |
| **Multi-Probe Buoyancy** | `BuoyancySolver`, `BuoyancyProbe` | Surfboard (`4`-probe) and boat hull (`6`-probe) Archimedes lift + orbital-velocity hydrodynamic drag coupled to `OceanWaveField` + `ShallowWaterGrid` + `WaterImpactField` |

---

## 2. Data & Tuning Schema (`fluid_flux_tuning.json`)

`fluid_flux_tuning.json` provides ready-to-load `FeelSpec` overrides and starter domain/emitter/optics presets for:
- **Simulation Domains (`simulation_domains`):** Outer `2.0 m` coarse basin coupled via `MultiDomainFluxBorder` (`border_cells = 3`, `relaxation_rate = 18.0`) to an inner `0.5 m` high-detail hero grid.
- **Emitters & River Splines (`emitters_and_splines`):** Alpine river spline (`RiverSplineEmitter`), waterfall headwater weir (`Rect`), and drain sink (`Circle`).
- **Obstacle Deflection (`obstacle_deflection`):** `FluxObstacleMask` restitution (`0.35`) and splash foam gain (`0.65`).
- **Meniscus & Caustics (`underwater_meniscus_and_caustics`):** Half-submerged waterline thickness (`0.035 m`), refraction (`0.045`), TIR darkening (`0.42`), chromatic aberration (`0.012`), and RGB caustic dispersion (`0.065`).
- **Jerlov & Buoyancy Presets:** Parameter sets for `OceanicI`, `Coastal1C`, `Coastal3C`, `Coastal5C`, `surfboard`, and `boat_hull`.

---

## 3. Quickstart Verification

```bash
cargo test -p foreplay-render && cargo clippy -p foreplay-render --all-targets -- -D warnings
```
