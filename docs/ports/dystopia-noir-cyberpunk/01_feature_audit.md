# Stage A + Stage C REA & Optimization Report: `DYSTOPIA // CODE NULL` (`dystopia-noir`) → Foreplay

> **Scope & Evidence Boundary:** Read-only Reverse Engineering Anything (REA) inspection of the live deployed Rolldown/Vite WebGPU build at `https://dystopia-noir.netlify.app/` (`93` preloaded ESM chunks + `patrolGame-Dxtr0u3B.js`, `patrolApi-CwuZG6dK.js`, `shadowPin-Cw4yaChW.js`, `bossGame-BYySSUek.js`, `index-v5QaTbf1.js`, transiently inspected in `/tmp/foreplay-research/dystopia-noir/` and subsequently purged) cross-referenced against the companion source repository `/Users/xmacbookm5/Projects/j3games/cybercity-main/` (`vite 8.3.2`, `three 0.186.1`, `@dimforge/rapier3d-compat 0.20.0`).
> **Target Engine:** Foreplay (`/Users/xmacbookm5/Projects/sexlife/Foreplay`) — `MPL-2.0` native runtime (`foreplay-render`, `foreplay-physics`, `foreplay-core`, `foreplay-ai`, `foreplay-abilities`) + dual native & `<= 128 KB` WASM/WebGPU core export (`foreplay-export::wasm_webgpu`).

---

## 1. Executive Architecture Summary

`DYSTOPIA // CODE NULL` is a WebGPU + Three.js Shading Language (`three/webgpu` + `three/tsl`) + Rapier3D (`@dimforge/rapier3d-compat`) cyberpunk noir patrol game set on a procedural rain-soaked island metropolis (*Port Calder / Vesper Precinct*). Booting the root URL automatically injects `?patrol&guns` (`LAUNCH_DEFAULT_PATROL = true` in `index.html`), launching the 10-call / 10-boss Precinct Seven campaign (`/?freeroam` disables patrol framing for free-roam exploration).

| Dimension | `dystopia-noir.netlify.app` (Live WebGPU Build) | `cybercity-main` (Companion Reference Source) | Foreplay Target Subsystem (`MPL-2.0`) |
| :--- | :--- | :--- | :--- |
| **Renderer & Shading** | `Three.WebGPURenderer` + `three/tsl` (`ClusteredLighting` 1024 cap, `LightHazeNode`, `Cme` searchlight cone, `m9e` rain streaks, `wet4` ground) | `Three.WebGPURenderer` + `PostFX` (`RenderPipeline`, MRT `output`/`normal`/`metalrough`/`velocity`, half-res `SSRNode` + 7-tap vertical streak, `TRAANode`, `BloomNode`, hue-preserving AgX) | `foreplay-render::noir_atmosphere` (`NOIR_CYBER_ATMOSPHERE_WGSL`, `NoirQualityTier`, `NoirDetailRangeCuller`) + `wgpu_backend` |
| **World Layout** | `7×7` playable downtown grid (`pitch = 86 m`, `blockSize = 70 m`, `roadW = 16 m`) + `5`-ring fringe + `L4` superellipse island (`COAST_R = 3520 m`) + `5200 m` cable-stayed bridge + `8` districts | Single avenue (`roadHalfWidth = 6 m`) + `3` cross streets + elevated rail (`z = -140`) + expressway (`z = -240`) + eastern river + `140` skyline mega-towers | `foreplay-ir` (`code_null_city.fscn`) + streaming `4×4`-block (`344 m`) macro-chunks |
| **Gameplay Loop** | Fly `SABLE` hover spinner (`1500 kg`, `44/62 m/s`), deploy/fly `KITE` drone (`15/31 m/s`, Tempest arc beam, Thunderclap scatter, homing missiles), 10 calls + 10 multi-phase bosses | First-person/drive prototype (`src/player/controller.js`, `src/vehicles/drive.js`, `src/systems/audio/synth.worker.js`) | `foreplay-physics` + `foreplay-abilities` (`GAS`) + `foreplay-ai` |
| **JS/WebGPU Bottlenecks** | Main-thread `LightField` clustering, `Array.sort` GC pressure (patched via `shadowPin.js`), `O(N)` scene traversal (patched via `staticRoots.js`), shader precompile stalls (`qualityTiers.js` crash ladder), `5.3 MB` monolith bundle | Unbundled TSL compilation stalls (`compileAsync`), high `SSR`/`Rain` fillrate (`327,680` drops + `32,768` splashes) | Zero-GC Rust ECS + precompiled naga/WGSL pipelines + Rayon/WebWorker chunk meshing + `<= 128 KB` WASM core + `.fpck` streaming |

---

## 2. Procedural Island, Bridge, Block & Corridor Layout Math

Observed directly in `CityLayout-BT1dVfTK.js`, `blocks-CdtlHvZn.js`, `island-GIHCtBx_.js`, `islandBridge-2jI1kPIp.js`, `corridor-DrtN1v6_.js`, and `ground-0E_J4E2w.js`:

### 2.1 City Grid & Deterministic Hash Backbone (`CityLayout-BT1dVfTK.js`)
- **Metric Constants:**
  - Playable core: `blocksX = 7`, `blocksZ = 7`, `bgRings = 5`.
  - Block pitch: `pitch = 86.0 m`, buildable lot `blockSize = 70.0 m`, street width `roadW = 16.0 m`, sidewalk width `sidewalkW = 5.0 m`, curb height `curbH = 0.15 m`.
  - Grid origin: `n = -(blocksX * pitch - roadW) / 2 = -(7 * 86 - 16) / 2 = -293.0 m`. Thus playable downtown spans `[-293, +293] m` in X and Z; avenue centerlines sit at `g(e) = -293 + e * 86 + 70 + 8 = -215 + 86 * e`.
  - **Macro-Chunk Streaming Grid:** Blocks group into `4×4` superchunks (`ci = floor(i / 4)`, `cj = floor(j / 4)`), each `344 m × 344 m`.
- **Stateless Deterministic PRNG (`u(salt, i, j)`):**
  Uses a 32-bit XXH32-style avalanche (`imul(e, 668265261) ^ imul(t, 374761393) ^ imul(n, 2654435761)` followed by `2246822507` / `3266489909` xorshift-multiplies) seeded with `s = 1337` XORed with explicit subsystem salts:
  `massing = 1835103091`, `facade = 1717658465`, `signs = 1936287598`, `props = 1886547824`, `roofs = 1919905638`, `cables = 1667326572`, `drips = 1685219696`, `lights = 1818850405`.

### 2.2 District Sectorization (`blocks-CdtlHvZn.js::ho(i, j)`)
Every cell `(i, j)` resolves deterministically without global state:
1. Inside `0 <= i, j < 7` → **`downtown`** (core Precinct Seven & Kowalski's).
2. Radial distance from origin `r = hypot(cx, cz) + (vnoise(i/6, j/6, 29155) - 0.5) * 360 < 1100 m` → **`fringe`**.
3. Outside island shoreline `islandSea(i, j)` → **`outskirts`** / sea / bridge corridor.
4. Otherwise mapped by jittered polar bearing `θ = atan2(cx, -cz) * 180/π` (`+ noise * 24°` wrapped to `[0, 360)`):
   - `[300°, 360°) ∪ [0°, 30°)` → **`spires`** (*The Spires* — high-altitude arcology towers, `400+ m` skybridges).
   - `[30°, 70°)` → **`interchange`** (*Interchange & Union Terminal* — multi-tier elevated rail corridors).
   - `[70°, 115°)` → **`market`** (*Kabuki Neon Market* — dense holographic/neon signage `#FF2E88`, `#19D3E6`).
   - `[115°, 160°)` → **`freight`** (*Southern Freight* — railyards, catenary tracks, coaling towers).
   - `[160°, 205°)` → **`stacks`** (*The Stacks* — stacked modular housing tiers & cranes).
   - `[205°, 245°)` → **`canal`** (*Canal Ward* — sunken flooded canals `y < -1 m` under street-level bridges).
   - `[245°, 300°)` → **`harbour`** (*Black Harbour* — gantry cranes, customs berths, beached tanker).

### 2.3 Superellipse Island, Coastline & Causeway Bridge (`island-GIHCtBx_.js`, `islandBridge-2jI1kPIp.js`)
- **Superellipse Metric:** Island footprint uses the $L_4$ norm `n6(x, z) = (x^4 + z^4)^{1/4}` (`Math.sqrt(Math.sqrt(x^4 + z^4))`), creating a natural squircle silhouette aligned to the orthogonal street grid.
- **Coast & Belt Radii:**
  - `COAST_R = 3520 m`, `BELT_R = 2850 m`, `ISLAND_BOUND_R = 4250 m`, `BELT_MIN = 430 m`, `BELT_WOB = 150 m`, `BEACH_REACH = 44 m`.
  - Multi-harmonic angular coastline modulation (`coastR(θ)`):
    $$R_{\text{coast}}(\theta) = 3520 + 660\,(v_6(\theta)-\tfrac{1}{2}) + 280\,(v_{17}(\theta)-\tfrac{1}{2}) + 110\,(v_{41}(\theta)-\tfrac{1}{2})$$
  - Shoreline zone classifier `shoreAt(θ)` selects `promenade`, `rocks`, `marina`, `beach`, or `seawall`; beach bathymetry drops quadratically `y(d) = -0.1 - 0.006 d - 0.0017 d^2` with smoothstep-masked Perlin ripple.
- **Cable-Stayed Island Bridge (`islandBridge-2jI1kPIp.js`):**
  - Extends east along row `BRIDGE_J = -3` (`z = -473 m`, road half-width `8.0 m`, outer parapet `9.4 m`, span `0..5200 m`).
  - Vertical profile `h(s)` uses a **Fritsch-Carlson monotone cubic Hermite spline** across control stations `[-40, 0] -> [0, 0] -> [40, 0] -> [660, 31] -> [760, 34.2] -> [950, 35.6] -> [1140, 34.2] -> [1240, 31.6] -> [1760, 12] -> [5300, 12]` (peaking at `35.6 m` at mid-span `s = 950 m` between twin towers at `s = 760 m` and `s = 1140 m`).
  - Each tower supports `9` bilateral harp cables (`±26 .. ±186 m` in `20 m` increments, tower anchor heights `114 + k * 3.6 m`), which double as live physics collision capsules (`r_SABLE = 2.4 m`, `r_KITE = 0.9 m`, `15` impact dmg) in Mission 9.

### 2.4 Elevated Guideway Corridors & Climate Grid (`corridor-DrtN1v6_.js`, `ground-0E_J4E2w.js`)
- **Two-Level Deck Network:** Runs low decks (`g = 9.6 m`) on `x`-corridors where `j mod 3 == 0` (min `3` consecutive `interchange` blocks) and high decks (`15.2 m`) on `z`-corridors where `i mod 3 == 2` (min `4` blocks).
- **Smooth Ramp Transitions:** Integrated piecewise-linear trapezoid kernel `P(30, 7, 9.6)` / `P(20, 4, 5.6)` guarantees $C^1$-smooth vertical acceleration across `70 m` ramp blocks.
- **Packed `128×768` City Ground/Climate Atlas (`ground-0E_J4E2w.js`):** Encodes `128×128` grid blocks (`-64..+63`) across `6` RGBA slices (`clim`, `grit`, `road`, `pad`, `corA`, `corB`) for zero-branch GPU lookup of surface type (`asphalt`, `setts`, `panels`), sidewalk slab/paver style, moss/weed moisture weights, and district grit (`[dry, damp, oil, dust]`).

---

## 3. `SABLE` Patrol Spinner & `KITE` Drone Gameplay Loop

Observed in `index-v5QaTbf1.js`, `patrolGame-Dxtr0u3B.js`, and `patrolApi-CwuZG6dK.js`:

### 3.1 Dual-Craft Mechanics (`SABLE` Spinner + `KITE` Drone)
- **`SABLE` (Precinct Patrol Spinner — `Est.police`):**
  - Physics: Dynamic Rapier rigidbody cuboid (`mass = 1500 kg`, `hoverHeight = 0.85 m`, `spring = 34`, `damper = 5.5`, `accel = 26 m/s²`, `maxSpeed = 44 m/s`, `boostSpeed = 62 m/s`, `turnRate = 2.4 rad/s`, `grip = 7.0`, `linearDamping = 0.15`, `angularDamping = 3.0`, CCD enabled).
  - Tactical Systems: Toggleable 4-corner hover/flight envelope, siren (`[R]`, dual red/blue strobe lights), volumetric searchlight (`[L]`, `220 m` static raycast length, `420` point-light bounce intensity within `180 m`), and dorsal dock latch (`dockLocal`) for launching/recovering `KITE` while regenerating drone hull (`7 HP/s`).
  - Camera Rigs: Seamless interpolated handoffs (`0.45–1.0 s`) across `vehicle` chase, `cockpit` FP HUD (`cockpitFP`), `dock` clamp view, `turret`, `drone` follow, and `kite` optical lens DoF (`fStop = 2.0`).
- **`KITE` (Deployable Tactical Combat Drone — `MV`):**
  - Flight Envelope: `radius = 0.55 m`, cruise `15.0 m/s`, boost `31.0 m/s`, climb `9.0 / 18.0 m/s`, `accel = 4.2 / 6.5 m/s²`, `ceiling = 250 m`, `shield = 100` (`28/s` regen after `3.2 s` delay), `hull = 100`, `dockRange = 9.0 m`, `dockTime = 0.6 s`.
  - Weapons:
    1. **Autocannon:** `12 Hz`, `10 dmg`, `220 m` range, `0.011 rad` spread, `0.03` heat/shot, `0.55/s` cooling.
    2. **`TEMPEST` Arc Beam:** Continuous electric arc (`85` weapon def / `150 DPS` drone channel, `26–70 m` range, `0.42/s` heat), exposes holograms/decoys (`tempestOn`) and melts boss shields/parts.
    3. **`THUNDERCLAP` Scatter:** `10` pellets × `15 dmg` (`60 m` range, `0.78 s` cooldown, `5` mag).
    4. **Homing Missiles:** `3` charges (`5.0 s` recharge), `0.24 rad` lock cone, `150 m` range, `0.35 s` lock time.
  - Autonomous Recall (`arcFly`): 5-phase pathing (`exit` → `climb` → `cruise` → `descend` → `out` → `final`) using forward sphere-sweeps probing yaw offsets `[0, ±0.6, ±1.2] rad` with a `5 s` stuck-timer fallback (`phaseJump` teleport + spark burst).

### 3.2 Ten-Call / Ten-Boss Campaign State Machine (`Bi` in `patrolGame-Dxtr0u3B.js`)
Each mission executes: `idle` → `dispatch` (precinct radio brief + marker) → `chase` (suspect lifts off, escort crew spawns) → `downed` / `loot` (magnetic recovery or `KITE` canal-surface pickup via `lootKite`) → `carry` / `returned` → `boss` encounter → `reward` (`+25` SABLE Armour I–IV, KITE Armour, or `+12%` weapon damage). Difficulty scales damage taken `[0.7, 1.0, 1.3]` and boss hull `[0.85, 1.0, 1.15]` across `ROOKIE`, `OFFICER`, and `VETERAN`.

| # | Title & District (`Hour`) | Initial Dispatch Call & Crew | Boss (`Hull` / `Power`) | Signature Mechanics & Environmental Rules |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **THE VAULT NOBODY OWNS** · *Old Downtown* (`02:00`) | Kowalski's Grey Van (`300` hull) | **`MULE`** (`1570` / `140`) | Armoured hauler; roof turret pins SABLE (`hold: 60 s`) → requires flanking with KITE; `4` plates + `2` pods. |
| **2** | **LUCKY STRIKE** · *Kabuki Neon Market* (`02:40`) | Lucky Carp Petrel Taxi + `2` decoys + `2` skiffs | **`GOLDEN CARP`** (`2050` / `230`) | `4` holographic carp copies (`holo: true`); KITE scan/Tempest reveals real coach; goes dark in Phase 2. |
| **3** | **THE FLOOD FUND** · *Canal Ward* (`03:20`) | St. Brandan's dark Skiff (`170`) + `2` decoys | **`DREDGE`** (`2920` / `280`) | Suspect dives into flooded canals under bridges (`SABLE` blocked → `KITE` pursues + `lootKite` floats in canal). |
| **4** | **CUSTOMS** · *Black Harbour* (`04:00`) | Harbour Master Van (`360`) + `BRICK` hauler (`500`) | **`HOOK`** (`2990` / `340`) | Suspect hides dark in stacks (`searchlight` reveals); skycrane swings shipping container shield + hides in gantries. |
| **5** | **THE LAST MAIL** · *The Interchange* (`04:30`) | Union Terminal roof vans (`360` × 2) | **`MAGPIE`** (`2100` / `390`) | Passenger train protection rule (`Ci`: stay clear of Union trains); heavy VTOL slings mail car along elevated guideway. |
| **6** | **TIER SIX** · *The Stacks* (`05:00`) | Stack 14 Box Truck (`1600`) + `4` skiffs | **`HIVE`** (`5150` / `450`) | Refrigerated drone carrier venting `WASP` swarm (`25` hull); attempts `10 s` clamp dock at Stacker crane unless staggered. |
| **7** | **SIGNAL RED** · *Southern Freight* (`05:20`) | Roundhouse Van (`1040`) + `JAMMER` dish (`200`) | **`SIGNALMAN`** (`6720` / `480`) | `120 m` radar jammer field; uses coaling tower for cover; `3` mast emitters. |
| **8** | **THE SEAL** · *The Spires* (`05:40`) | Registry Limo (`1040`) + `3` `CUTTER` escorts | **`WARDEN`** (`5600` / `510`) | Regenerating `300 HP` shield (`40/s`, `4 s` delay); ascends to `y = 240 m` above cloud deck before plunging back through overcast. |
| **9** | **THE CROSSING** · *Precinct 7 / Bridge* (`05:50`) | Precinct Evidence Van (`675`) + `2` `BRICK` escorts | **`BULLHEAD`** (`8800` / `850`) | Race to bridge before mainland tower (`s = 1140 m`); `3` flak trailers (`250` hull); harp cable collision hazard (`15 dmg`). |
| **10** | **THE FERRYMAN** · *Black Harbour / Sea* (`05:55`) | Refinery Fuel Tender (`790`) + `2` gunships (`600`) | **`FERRYMAN`** (`7180` / `1100`) | 3-phase flying welded ferry + `4` `WASP` waves + broadside/missiles/turrets; pin phase (`lantern` heart) over open ocean. |

---

## 4. `perfCuts` / `qualityTiers` / `detailRange` / `attrUpload` / `staticRoots` Strategies

The WebGPU JS codebase fights severe browser-runtime bottlenecks (V8 GC pauses, Three.js scene-graph matrix walks, WebGPU bind-group invalidations, and driver shader-compile crashes) via an intricate suite of runtime workarounds:

### 4.1 `qualityTiers-DN-TukAQ.js` & Crash-Recovery Boot Ladder
1. **Adapter Capability Inspection (`c()`, `u()`):** Queries `navigator.gpu.requestAdapter()` info and limits. Downgrades to `low` on software adapters (`swiftshader`/`llvmpipe`/`warp`) or iGPUs with `< 8 GB` RAM, `<= 4` cores, `maxTextureDimension2D < 8192`, or `maxStorageBufferBindingSize < 128 MB`; downgrades discrete Fermi/Kepler/Maxwell/GCN1-3 or iGPUs to `medium`.
2. **Crash-Recovery Ladder (`localStorage`):** Writes `dystopia.quality.boot = tier` before WebGPU init and clears it on `bootEnd` (`h()`). If a tab OOMs or GPU-resets during shader compile, the next load promotes `boot` to `dystopia.quality.fail` and automatically steps one rung down (`epic -> ultra -> high -> medium -> low`).
3. **5-Tier Quality Budget Matrix (`_u` + `sle` + `cle` in `index-v5QaTbf1.js`):**

| Parameter | `low` | `medium` | `high` *(default)* | `ultra` | `epic` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `renderScale` *(capped at 8.29 MP)* | `0.50` | `0.60` | `0.82` | `1.00` | `1.50` |
| `maxPixelRatio` / `maxOutputPixels` | `1.0` / `1.166M` | `1.0` / — | `1.0` / — | `1.5` / — | `1.5` / — |
| `shadowMapSize` | `1024` | `2048` | `2048` | `4096` | `4096` |
| `ssr` / `ssrQuality` / `ssrDistance` | `off` (`0.30` / `40 m`) | `on` (`0.256` / `38.4 m`) | `on` (`0.38` / `58 m`) | `on` (`0.60` / `85 m`) | `on` (`0.85` / `120 m`) |
| `ao` / `aoScale` / `aoSamples` | `off` (`0.5` / `8`) | `off` (`0.5` / `10`) | `on` (`0.5` / `12`) | `on` (`1.0` / `12`) | `on` (`1.0` / `16`) |
| `haze` / `hazeLights` / `hazeScale` | `off` (`0` / `0.25`) | `on` (`12` / `0.25`) | `on` (`24` / `0.50`) | `on` (`40` / `0.50`) | `on` (`56` / `0.40`) |
| `coneSteps` (Godrays) | `3` *(off)* | `4` | `6` | `10` | `14` |
| `rainCount` / `fxScale` / `fxCount` | `6,000` / `0.5` / `0.5` | `10,000` / `0.6` / `0.75` | `16,000` / `0.82` / `1.0` | `24,000` / `1.0` / `1.0` | `24,000` / `1.5` / `1.0` |
| `reliefFar` / `reliefSteps` / `anisotropy` | `8 m` / `8` / `4×` | `12 m` / `10` / `8×` | `15 m` / `12` / `8×` | `28 m` / `20` / `16×` | `40 m` / `32` / `16×` |
| `detailRange` default clamp | `1.0` | `1.5` | `2.0` | `2.0` | `2.0` |

### 4.2 `detailRange-DZhxepgq.js` & Stochastic Shader Dithered Culling
- Clamps user slider `detailRange ∈ [1.0, 3.0]` (`low -> 1.0`, `medium -> 1.5`, default `2.0`).
- In `materials-C-Z6PTnM.js::ze(dist, lod)`, building props, shopfronts, trees, lamp posts, and traffic compute camera-relative effective cutoff `reach_eff = min(base_reach * detailRange, max(base_reach, 680 m))` and evaluate screen-space Bayer-hashed dithered opacity across a `band = 20 m` fadeout (`lodBand = 8 m` for LOD crossfade) so geometry dissolves cleanly without popping.

### 4.3 `attrUpload`, `staticRoots`, `fxCull`, `shadowPin`, `perfCuts` & `LightField`
- **`perfCuts-BhIE_sO4.js`:** Runtime kill-switch URL `?perfoff=all|<cut>` gating individual micro-optimizations (`qtiers`, `gc_lsort187`, etc.).
- **`attrUpload-D5vv3DpX.js`:** Upgrades dynamic attributes to `DynamicDrawUsage`, collapses `>= 24` dirty sub-ranges into a single full upload, and hashes `Uint32Array` buffer views in a `WeakMap` to skip identical GPU buffer copies (`s.unchanged++`).
- **`staticRoots-CgIp9KJX.js`:** Sets `matrixAutoUpdate = false` on massive static city hierarchies and monkey-patches `Object3D.prototype.{add, attach, updateWorldMatrix}` so only freshly attached subtrees flush `matrixWorldNeedsUpdate = true` before render, eliminating `O(50k)` matrix tree traversals per frame.
- **`fxCull-CfNilafJ.js`:** Per-frame pre-render bounding-sphere frustum culling (`0.004 * fov` pixel-padding expansion), outdoor hide when inside interiors, and `geometry.instanceCount` pool clamping (`poolSkipped`).
- **`shadowPin-Cw4yaChW.js`:** Replaces `Array.prototype.sort` inside Three.js `ClusteredLighting.updateLightsTexture` with a zero-allocation insertion sort over pooled `Int32Array` permutation buffers, preventing per-frame V8 array allocations; also caches storage-buffer/texture generations to avoid bind-group churn.
- **`rainBeams.js::LightField`:** Maintains a `256×256` spatial hash grid (`64 m` cell size = `16,384 m` world span) over `Int32Array` linked lists, dynamically binding up to `720` point lights + `64` haze lights into Three.js's `1024` clustered-light hard limit via `2 m` histogram radius auto-shrinking (`60..600 m`) and smoothstep crossfades.

---

## 5. Noir Rain, Searchlight `rainBeams`, Height Haze & Wet-Asphalt Shader Equations

### 5.1 Exponential Height-Layered Cyber-Haze + Low Mist (`Sky-ClfOhFOR.js`, `haze-DEFQl00J.js`)
- **Noir Preset Palette (`$.noir`):** Zenith `(0.002, 0.002, 0.0025)`, Horizon `(0.050, 0.050, 0.056)`, Cloud Lit `(0.070, 0.070, 0.078)`, Fog Albedo `(0.022, 0.022, 0.026)`, `fogDensity = 0.0024 m⁻¹`, `sunColor = (0.82, 0.86, 1.0)`, `sunIntensity = 1.7`, `windowGlow = 2.4`, `glint = 0.97`.
- **Analytic Exponential Height Fog Integral (`Sky-ClfOhFOR.js`):**
  Given ray origin $y_0 = \text{cam.y}$, endpoint $y_1 = P.y$, ray distance $d = \|P - \text{cam}\|$, and falloff $b = \text{fogHeightFalloff}$:
  $$\Delta y = y_1 - y_0, \qquad x = b\,\Delta y, \qquad f(x) = \begin{cases} \dfrac{1 - e^{-x}}{x}, & |x| > 10^{-4} \\[6pt] 1, & |x| \le 10^{-4} \end{cases}$$
  $$\tau_{\text{height}} = \rho_0\,e^{-b\,y_0}\,d\,f(b\,\Delta y)$$
  Plus a street-level low-mist bank ($\text{lowMist} = (\text{density}, y_{\text{base}}, h_{\text{scale}}, \text{noiseMix})$) evaluated via the same exact analytic integral above $\max(0, y - y_{\text{base}})$, modulated by animated macro-noise, clamped to transmittance $1 - e^{-\tau} \le 0.985$.
- **Volumetric Point-Light Haze (`haze-DEFQl00J.js::LightHazeNode`):**
  For each top-$N$ (`12..56`) visible light $(L, R)$ along ray $(\mathbf{o}, \hat{\mathbf{d}})$:
  1. Closest approach $c = (\mathbf{L} - \mathbf{o}) \cdot \hat{\mathbf{d}}$, perpendicular offset squared $u_\perp^2 = \|\mathbf{L} - \mathbf{o}\|^2 - c^2$.
  2. Segment $[t_0, t_1] = [\max(0, c - \sqrt{R^2 - u_\perp^2}),\,\min(d, c + \sqrt{R^2 - u_\perp^2})]$.
  3. Analytic scattering integral across $a = \sqrt{u_\perp^2 + 0.09}$:
     $$S = \max\!\left(0,\; \frac{\operatorname{atan}((t_1-c)/a) - \operatorname{atan}((t_0-c)/a)}{a} - \frac{t_1 - t_0}{R^2} + g_{\text{aniso}}\left(\frac{1}{r_1} + \frac{r_1}{R^2} - \frac{1}{r_0} - \frac{r_0}{R^2}\right)\right)$$
  4. Weighted by 3D scrolling Perlin `HazeNoise3D`, mist floor decay $\text{mistFloor} + (1 - \text{mistFloor}) e^{-\max(y - 0.4, 0)/H_{\text{mist}}}$, and Beer-Lambert extinction $e^{-\kappa t_{\text{mid}}}$, followed by Reinhard shoulder compression and depth-aware bilateral upsampling.

### 5.2 Volumetric Searchlight `RainBeam` Cone & Vogel PCF Shadow (`index-v5QaTbf1.js::Cme` & `nQe`)
- **Cone Geometry & Angular Profile:**
  For world point $\mathbf{P}$, spotlight apex $\mathbf{A}$, unit axis $\hat{\mathbf{D}}$, half-cone tangent $\tan\theta$, range $L$:
  - Vector $\mathbf{e} = \mathbf{P} - \mathbf{A}$, distance $t = \|\mathbf{e}\|$, $\hat{\mathbf{n}} = -\mathbf{e}/t$, cosine $\mu = \hat{\mathbf{n}} \cdot \hat{\mathbf{D}}$.
  - Normalized radial coordinate $r = \dfrac{\sqrt{\max(0, 1 - \mu^2)}}{\max(\mu, 0.001)\cdot \tan\theta}$.
  - Dual-lobe radial profile + caustic edge rim:
    $$M(r) = \operatorname{mix}(p_x, 1, e^{-p_y r^2})\,\operatorname{smoothstep}(1.12, 0.72, r)\,\left(1 + 0.025\cos(17 r)\operatorname{smoothstep}(1, 0.3, r)\right) + 0.04\operatorname{smoothstep}(1.7, 0.95, r)$$
  - Range cutoff $(1 - (t/L)^4)^2$, inverse-square attenuation $\min(1/(t + 0.07\tan\theta)^2, \text{cap})$, and `8`-tap golden-angle (`2.399963 rad`) Vogel disk PCF shadow test.
  - **Animated Rain Streaks Inside the Beam (`nQe` & `lightShaft.js`):**
    Samples cylindrical angle $\operatorname{atan2}(x, z)$ and scrolled height $y \cdot 0.22 + 2.6 t + 7 h_{\text{rand}}$ to carve bright falling rain filaments modulated by `rain_intensity` (`1.3×`) before multiplying by Fog transmittance $e^{-\rho_{\text{fog}}(d_{\text{cam}} + t)}$.

### 5.3 Procedural Rain Streaks & Wet-Asphalt Puddles / Reflections (`ground-0E_J4E2w.js`, `wet.js`, `rainField-C0YLfc7b.js`, `drops-kPdDQuzZ.js`)
- **Multi-Layer Puddle Ripples (`ground.js::en` + `wet.js::rainRipples`):**
  Evaluates $K \in \{2, 3\}$ spatial frequencies $s_k \in [3.3, 4.7, 6.3]\,\text{m}^{-1}$ (or $K=4$ cells $[0.42, 0.37, 0.51, 0.31]\,\text{m}$ in `cybercity/wet.js`):
  For cell $\mathbf{q} = \mathbf{P}_{xz} \cdot s_k + \mathbf{o}_k$, cell ID $\mathbf{id} = \lfloor \mathbf{q} \rfloor$, jittered center $\mathbf{c} = (\text{hash}_{xy}(\mathbf{id}) - 0.5)\cdot 0.5$, drop phase $\phi = \operatorname{fract}(t \cdot (0.9 + 0.23 k) + 9 \cdot \text{hash}_z)$, active gate $a = \operatorname{step}(\text{hash}_{\text{life}}, \text{rain})$, expanding ring radius $r = 0.42\,\phi$, ring delta $\delta = \|\Delta \mathbf{p}\| - r$:
  $$\nabla h(\mathbf{P}_{xz}, t) = \sum_{k=0}^{K-1} a_k\,\frac{\Delta \mathbf{p}}{\|\Delta \mathbf{p}\| + 10^{-4}}\,\cos(70\,\delta)\,\operatorname{smoothstep}(0.07, 0, |\delta|)\,(1 - \phi)^2$$
- **Wet Surface BRDF & Neon SSR (`wetLayer` + `PostFX.js`):**
  - Porous albedo darkening: $\mathbf{a}_{\text{wet}} = \mathbf{a} \cdot \operatorname{mix}(1, \operatorname{mix}(0.88, 0.42, \text{porosity}), w)$, further darkened to $0.5\times$ inside puddles.
  - Roughness collapse: $r_{\text{wet}} = \operatorname{mix}(r, \operatorname{clamp}(0.2\,r + 0.035, 0.02, 0.5), w)$ dropping to $r = 0.012\text{--}0.03$ inside puddles with micro-roughness noise breakup so neon signs streak vertically (`7`-tap vertical SSR jitter blur in `PostFX.js`) instead of reflecting as flat mirrors.
  - Schlick Fresnel on wet dielectric film ($F_0 = 0.02$): $F = F_0 + (1 - F_0)(1 - (\mathbf{N}\cdot\mathbf{V}))^5$, boosting grazing neon sky/sign reflections.
- **3-Layer GPU Rain Streaks (`rainField` + `m9e`):**
  Near, Mid, and Fine camera-following wrap boxes (`Io.windOfs` + `camFwd` lead), rotor-wash radial blast around `SABLE`/`KITE` (`Io.wash`), paged `3200×3200` + `RainShelterPages` half-float occlusion heightmap keeping interiors/underpasses dry, and top-24 clustered point-light forward-backscatter lighting (`pow(max(dot(l, v), 0), 8)*2.6 + 0.25*dot + 0.22`) plus chromatic rainbow droplet glint (`exp(-((dot - t)/0.014)^2)`).

---

## 6. Native Rust + WGSL Optimization Architecture (Beating JS/WebGPU in Foreplay)

Moving `DYSTOPIA // CODE NULL` from JS/Three.js (`index-v5QaTbf1.js` 5.3 MB) onto Foreplay's native `MPL-2.0` Rust + hardware `wgpu` / WGSL pipeline eliminates every major runtime bottleneck identified in §4:

| Bottleneck in Live WebGPU JS Build | Root Cause in Three.js / V8 | Foreplay Native Rust + WGSL Solution | Measured / Architectural Gain |
| :--- | :--- | :--- | :--- |
| **GC & `Array.sort` Stalls** (`shadowPin.js`) | Per-frame JS closures, `Float64Array` temps, `ClusteredLighting._lightSortOrder.sort()` allocating V8 objects | Flat `Vec` / generational arena (`foreplay-ir`, `foreplay-core`) + radix/insertion sort on contiguous `[u32; N]` keys (`NoirDetailRangeCuller` + `LightField`) | **0 heap allocations / 0 GC pauses** per frame |
| **Scene-Graph Walk** (`staticRoots.js`) | `O(50k)` recursive `Object3D.updateMatrixWorld()` traversal every tick | Flat ECS transforms (`bevy_ecs` chunks) + GPU indirect culling (`foreplay-render::meshlet::GpuMeshletCuller`) | Static city blocks stay resident in GPU indirect buffers (**O(1) CPU submit**) |
| **Main-Thread Generation & Upload** (`attrUpload.js`) | JS `go(i,j)` building extrusion + `Uint32Array` upload hashing on main thread | Multi-threaded Rayon / `foreplay-core` task-pool streaming across `344 m` (`4×4` block) macro-chunks (`CityLayout` stateless hash) | Zero frame drops while boosting at `62 m/s` across districts |
| **Driver Compile Crashes & TSL Overhead** (`qualityTiers.js`) | Runtime TSL-to-WGSL transpilation & `compileAsync` spikes requiring crash-recovery ladder | Pre-validated static WGSL pipelines (`NOIR_CYBER_ATMOSPHERE_WGSL` verified by `wgpu`/naga at CI & boot) + `NoirQualityTier` uniform scaling | Deterministic first-frame readiness; zero runtime shader compilation stalls |
| **5.3 MB JS Monolith Download** | Bundled Three.js + Rapier WASM + inline procedural tables/copy | Dual native (`SexOS` / macOS / Linux / Windows) + `foreplay-export::wasm_webgpu` **`<= 128 KB` `.wasm` core** with chunked `.fpck` async asset streaming | **> 40× smaller core executable**, instant boot |

---

## 7. Foreplay Mapping & Verification Plan

1. **Stage B / C Code Artifacts Created:**
   - `crates/foreplay-render/src/noir_atmosphere.rs` (`MPL-2.0`): `NoirQualityTier` (`Ultra`, `High`, `Medium`, `Low`, `BatterySaver`), `NoirDetailRangeCuller` (with distance hysteresis + Bayer-dither fade), `NoirAtmosphereConfig`, `NoirFeelSpec::to_feel_spec_knobs()`, CPU/WGSL-parity evaluators (`eval_noir_height_fog`, `eval_wet_puddle_ripple`, `eval_searchlight_rain_beam`), and naga-validated `NOIR_CYBER_ATMOSPHERE_WGSL` compute + fragment shaders.
   - `templates/dystopia-noir/{README.md, dystopia_noir_tuning.json, code_null_city.fscn}`: Canonical Tier 0 Foreplay IR scene & tuning contract.
2. **Verification Gates:**
   - `cargo test -p foreplay-render` (CPU/WGSL numerical parity, hysteresis culler state stability, FeelSpec knob ranges, and live `wgpu` error-scope WGSL compilation of `NOIR_CYBER_ATMOSPHERE_WGSL`).
   - `cargo clippy -p foreplay-render --all-targets -- -D warnings`.
   - `python3 -m json.tool templates/dystopia-noir/dystopia_noir_tuning.json > /dev/null` and `IrScene::from_fscn_str` roundtrip check on `code_null_city.fscn`.
