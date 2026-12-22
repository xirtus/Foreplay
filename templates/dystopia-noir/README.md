# Foreplay `DYSTOPIA // CODE NULL` — Cyberpunk Noir Island Patrol (`Tier 0` Scaffold)

A clean-room **`MPL-2.0`** cyberpunk noir patrol, wet-asphalt atmosphere, and procedural island city template synthesizing the live **`DYSTOPIA // CODE NULL`** (`dystopia-noir.netlify.app`) WebGPU architecture and **`cybercity-main`** reference pipeline onto Foreplay's native crates (`foreplay-render::noir_atmosphere`, `foreplay-physics`, `foreplay-ai`, `foreplay-abilities`, `foreplay-ir`).

> **Zero Binary Asset Duplication:** All vehicle hulls, drone meshes, facade modules, and procedural city districts reference capability paths (`res://...`) streamed asynchronously from external `.fpck` packs (`foreplay-export::archive::FpckArchive`) while keeping the compiled Rust/WASM engine runtime **<= 128 KB**.

---

## 1. Core Subsystems

### 1.1 Procedural Island City & Cable-Stayed Bridge (`CityLayout` + `island` + `islandBridge`)
- **Orthogonal Core & Polar Sectors:** `7×7` playable downtown grid (`pitch = 86.0 m`, `blockSize = 70.0 m`, `roadW = 16.0 m`, `sidewalkW = 5.0 m`, `curbH = 0.15 m`) expanding across `5` fringe rings and `8` procedural districts (`downtown`, `spires`, `interchange`, `market`, `freight`, `stacks`, `canal`, `harbour`) inside an $L_4$ superellipse coastline (`COAST_R = 3520 m`).
- **Two-Level Elevated Corridors & Causeway:** Low (`9.6 m`) and high (`15.2 m`) interchange guideways plus a `5200 m` eastbound cable-stayed bridge (`h_max = 35.6 m` at `s = 950 m`) with `9` bilateral harp cables per tower.

### 1.2 Dual-Craft Gameplay Loop (`SABLE` Spinner + `KITE` Drone)
- **`SABLE` Patrol Spinner (`1500 kg` Hover Physics):** `0.85 m` hover cushion (`spring = 34`, `damper = 5.5`), `44.0 m/s` cruise / `62.0 m/s` boost, toggleable `220 m` volumetric searchlight (`RainBeam`), siren strobes, and dorsal drone dock (`7.0 HP/s` repair).
- **`KITE` Deployable Drone (`0.55 m` Radius):** `15.0 m/s` cruise / `31.0 m/s` boost, `250 m` ceiling, `100` shield (`28/s` regen after `3.2 s`), **Autocannon** (`12 Hz`), **TEMPEST** arc beam (`150 DPS`), **THUNDERCLAP** scatter (`10 × 15 dmg`), **3** homing missiles, and 5-phase sphere-sweep recall (`arcFly`).
- **10 Precinct Calls & 10 Bosses:** `MULE`, `GOLDEN CARP`, `DREDGE`, `HOOK`, `MAGPIE`, `HIVE`, `SIGNALMAN`, `WARDEN`, `BULLHEAD`, and `FERRYMAN` across `ROOKIE`, `OFFICER`, and `VETERAN` scaling.

### 1.3 Cyberpunk Noir Atmosphere & Quality Tiers (`foreplay-render::noir_atmosphere`)
- **Quality Ladder (`NoirQualityTier`):** `Ultra`, `High`, `Medium`, `Low`, and `BatterySaver` presets scaling `building_detail_m`, `neon_sign_m`, `rain_particle_count` (`24,000 -> 2,500`), `volumetric_beam_samples`, and `wet_ssr_enabled`.
- **Hysteresis Culling (`NoirDetailRangeCuller`):** `12 m` enter/exit hysteresis band + `20 m` Bayer-dithered fade preventing boundary pop-flicker.
- **CPU/WGSL Parity Shaders (`NOIR_CYBER_ATMOSPHERE_WGSL`):** Analytic exponential height fog + street low mist (`eval_noir_height_fog`), 3-layer expanding puddle ripple rings (`eval_wet_puddle_ripple`), and volumetric searchlight `RainBeam` scatter (`eval_searchlight_rain_beam`).

---

## 2. Files in This Template

- [`README.md`](./README.md) — Architecture overview for procedural island sectors, `SABLE` + `KITE` mechanics, and `NoirAtmosphereConfig`.
- [`dystopia_noir_tuning.json`](./dystopia_noir_tuning.json) — City grid math, `NoirQualityTier` budgets, `NoirFeelSpec` overrides, `SABLE`/`KITE` flight & weapon specs, and the 10-call/10-boss campaign table.
- [`code_null_city.fscn`](./code_null_city.fscn) — Canonical Foreplay IR scene (`CodeNullIsland`) uniting `SablePatrolSpinner`, `KiteCombatDrone`, `NoirRainAtmosphere`, `SableSearchlight`, and district/bridge anchors.

---

## 3. Quickstart Verification

```bash
python3 -m json.tool templates/dystopia-noir/dystopia_noir_tuning.json > /dev/null
cargo test -p foreplay-render
cargo clippy -p foreplay-render --all-targets -- -D warnings
```
