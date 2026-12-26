# Persona + Instinct + Physiology Sim — `BASE_CAMP` Baseline

- **Date:** 2026-12-26
- **Repo / Commit:** `xirtus/Foreplay` (`origin/master` @ `624f2b53`)
- **Sibling Repo:** `xirtus/genny` (`genny-v5` @ `056f0f9`, `GPL-3.0-only`)
- **Hardware / Toolchain:** Apple M5 (10 cores, 16 GiB RAM), `rustc 1.99.0-nightly (0e29c21d9 2026-07-21)`
- **Target Cache Used:** `CARGO_TARGET_DIR=/tmp/moonshot-pi-base` (deleted after measurement)

---

## 1. Release Test Verification

Both baseline test suites passed in `--release` with zero source edits:

| Crate | Command | Result |
|---|---|---|
| `foreplay-motion` (`MPL-2.0`) | `cargo test -p foreplay-motion --release -- instinct:: rig_instinct:: face_instinct:: face_dynamics::` | **20 passed, 0 failed** (0.30s) |
| `foreplay-physiology` (`GPL-3.0-only`, `skin,people`) | `cargo test -p foreplay-physiology --release --features "skin,people"` | **25 passed, 0 failed** (4 unit, 6 `pelvis_plugin`, 1 `people`, 14 `reference`, 1 doctest) |

---

## 2. Measured `--release` Latency & Exact Heap Allocations

Measured via a standalone counting-`GlobalAlloc` harness (`pi-bench`, `std::hint::black_box`, 100-call alloc sampling, 2k–20k timing iterations after 500–2k warmup iterations). Note: `InstinctBus::route_checked + predict (h=64)` ran warmer than standalone `RigInstinct::predict (h=64)` due to M5 P-core frequency ramp; `mean` and exact `allocs/call` confirm the true overhead.

| Hot Call | p50 (ns) | p99 (ns) | Mean (ns) | Allocs/call | Bytes/call | Notes |
|---|---:|---:|---:|---:|---:|---|
| `Instinct::answer` (`18→128→128→132`) | **9,209** | 119,000 | 18,362.7 | **4.00** | **1,624.0** | `Vec<f32>` per layer + input normalize; computes unused `bend(s).1` derivative |
| `Instinct::pose` (`18→128→128→132`, 2×+slerp) | **39,958** | 281,667 | 44,844.3 | **8.00** | **3,248.0** | Calls `answer` twice (straight + mirror) + linear `sk.names.iter().position(...)` 22× |
| `RigInstinct::predict` (`24→64→64→126`) | **5,958** | 33,375 | 6,541.4 | **6.00** | **1,656.0** | `ask` (`Vec`) + `answer` (4 `Vec`s) + output `Vec` |
| `RigInstinct::predict` (`24→128→128→126`) | **9,334** | 109,583 | 18,568.4 | **6.00** | **2,168.0** | Same 6 allocs, larger hidden buffers |
| `InstinctBus::route_checked` (`hash=Some`) | **1,208** | 4,750 | 1,504.1 | **1.00** | **13.0** | Hidden heap alloc! `schema_hash()` recomputes FNV-1a over strings & allocates `rig_class.as_label() -> String` (`"biped_anatomy"`, 13 B) every call |
| `InstinctBus::route_checked + predict` (`h=64`) | **3,834** | 22,000 | 6,188.8 | **7.00** | **1,669.0** | 1 (route) + 6 (predict) heap allocs |
| `InstinctBus::route_checked + predict` (`h=128`) | **10,250** | 71,833 | 17,004.5 | **7.00** | **2,181.0** | 1 (route) + 6 (predict) heap allocs |
| *StackRef zero-alloc 14×9 (`h=64`)* | **1,500** | 12,083 | 2,329.7 | **0.00** | **0.0** | Headroom probe (stack `[f32; 256]`, SiLU no-grad, 14 pos-X slots only = 9× fewer final MACs) |
| *StackRef zero-alloc 14×9 (`h=128`)* | **5,500** | 39,792 | 8,377.2 | **0.00** | **0.0** | ~1.7× lower p50 / ~2.2× lower mean before SIMD or cached hash |
| `FaceInstinct::predict` (`16→48→65`) | **666** | 7,375 | 1,122.4 | **0.00** | **0.0** | Already stack-allocated |
| `FaceInstinct::step_checked` (`dt=1/60s`) | **791** | 7,416 | 1,412.0 | **0.00** | **0.0** | Already stack-allocated |
| `FaceMicroLife::apply` (`dt=1/60s`) | **83** | 208 | 96.6 | **0.00** | **0.0** | Already zero-alloc steady-state |
| `Physiology::advance` (`1/60s` rest) | **1,500** | 10,833 | 2,118.1 | **0.00** | **0.0** | Pure value/stack state |
| `Physiology::advance` (`1/60s` run 3.2 m/s) | **1,500** | 9,458 | 1,605.1 | **0.00** | **0.0** | Pure value/stack state |
| `Physiology::advance` (`1.0s` run, 10 substeps) | **14,875** | 114,875 | 17,492.5 | **0.00** | **0.0** | ~1.49 µs/substep |
| `LivingBody::step` (`1/60s` run 3.2 m/s) | **2,542** | 20,666 | 2,821.9 | **0.00** | **0.0** | `Physiology` + `foreplay-skin::Vitals` |
| `LivingBody::step` (`1.0s` run, 10 substeps) | **18,917** | 54,042 | 17,303.7 | **0.00** | **0.0** | ~1.89 µs/substep |

### Key Bottlenecks & Bugs Uncovered
1. **Hidden heap alloc inside `InstinctBus::route_checked`:** `RigInstinct::check_route` (`rig_instinct.rs:467`) calls `self.schema.schema_hash()`, which re-hashes every tip/channel string and allocates `rig_class.as_label() -> String` (13 B for `"biped_anatomy"`) on **every single call**. Caching `schema_hash: u64` on `RigSchema`/`RigInstinct` eliminates both the alloc and the ~1.2 µs overhead.
2. **Per-layer heap churn in `Instinct` & `RigInstinct`:** `answer()` allocates a fresh `Vec<f32>` per layer and calls `bend(s).0` (computing unused sigmoid derivative `bend(s).1` on inference). `Instinct::pose()` calls `answer()` twice (`8` allocs, `3,248 B`, `40 µs` p50) and scans `sk.names` linearly for all 22 joints. `RigInstinct::predict()` allocates `6` `Vec`s (`1.6–2.2 KiB`) per call.
3. **1,000-agent crowd math at 120 Hz (8.33 ms frame budget):**
   - Current `Instinct::pose` × 1,000 agents ≈ **40–45 ms** (>5× frame budget, 8,000 heap allocs/frame!).
   - Current `RigInstinct` (`h=128`) × 1,000 agents ≈ **10–17 ms** (7,000 heap allocs/frame!).
   - Current `FaceInstinct` + `FaceMicroLife` × 1,000 agents ≈ **0.88 ms** (0 allocs — already crowd-ready!).
   - Current `Physiology::advance` × 1,000 agents ≈ **1.5–1.6 ms** (0 allocs; `LivingBody::step` ≈ **2.5–2.8 ms**).

---

## 3. Live Wiring Audit (`foreplay-editor`, `foreplay-sim`, `foreplay-player`, `foreplay-persona`)

### What `SuperPersonaInstinctState` (`foreplay-editor/src/super_persona_instinct.rs`) Actually Drives Today
**Verdict: Load / mute / inspect UI only — NOT wired to character deformation, training, or physiology.**
- Loads `.fipack` (`FPACK01`/`FPACK02`) from disk/bytes, toggles bus mute flags, and gates `/rig/biped/anatomy` behind `anatomy_plugin_enabled`.
- **Never** drives the live 3D Persona character skeleton (`Instinct::fill`, `Instinct::advise`, and `RigInstinct::apply_checked` have **0 call sites** in `foreplay-editor`).
- **Never** trains `.fipack` packs from a folder (zero integration with `foreplay-rehearsal::pack::{scan_and_fit, train_and_export}` in `foreplay-editor`).
- **Never** couples fatigue, HR, breathing phase, or fear from `SuperPersonaPhysiologyDriver` into Instinct or `FaceInstinct`.
- **Only** call site of `predict_bus_checked` in all of `foreplay-editor` (`persona_studio.rs:2038, 2540, 2556`) queries `/rig/biped/anatomy` with **hardcoded dummy pose `(Vec3::ZERO, Quat::IDENTITY)` and empty tips `&[]`**, only when `regional_plugin_enabled` is checked!

### Duplicate & Dead Physiology Wiring in `foreplay-editor`
- `SuperPersonaSession` (`super_persona_session.rs:151`) owns a `physiology: SuperPersonaPhysiologyDriver` whose wrappers (`step_physiology`, `physiology_summary`, `physiology_skin_complexion`) have **0 callers** anywhere in `foreplay-editor`.
- `PersonaStudioPanel` (`persona_studio.rs:667`) owns a **second, disconnected** `super_persona_physiology: SuperPersonaPhysiologyDriver`.
- `apply_to_skin_complexion()` (`super_persona_physiology.rs:303`) is **never called** by Studio preview rendering — HR, flush, sweat, veins, and core temp never modulate rendered skin maps!
- `step_with_muscle_rig()` (`super_persona_physiology.rs:267`) is only called inside its own unit test.

### Unwired Sibling Modules Across Engine Crates
- `foreplay-persona/src/face_instinct_bridge.rs` (`LivingPersonaFace` bridging `FaceInstinct` + `FaceJepa` + `EgmFaceConstraints` + `SomaFaceCraft` + `SpeechVisemeDriver` onto `foreplay-people::{FaceMuscles, RestingFace}`) has **0 callers** in `foreplay-editor`, `foreplay-player`, or `foreplay-sim`.
- `foreplay-sim` (`MPL-2.0`) has **zero** dependency on `foreplay-motion`, `foreplay-skin`, `foreplay-people`, or `foreplay-persona`.
- `foreplay-player` (`MPL-2.0`) only uses `foreplay_motion::{body, own, riding, balance, combat, database}` in `threadline_film` and `oxide_mst_view` — zero `Instinct`, `RigInstinct`, `InstinctBus`, `InstinctPack`, `FaceInstinct`, `LivingPersonaFace`, or `foreplay_skin::Vitals`.

---

## 4. Exact License Boundary & Dependency Graph

| Crate | SPDX License | Key Internal Deps | Boundary Rule for Wave C |
|---|---|---|---|
| `foreplay-motion` | `MPL-2.0` | `bevy_math` (dev: `anatomy`, `people`) | **Core runtime stays `MPL-2.0`.** Never import `foreplay-physiology` or `genny-v5`. |
| `foreplay-skin` | `MPL-2.0` | *(none)* | **MPL-safe vitals layer** (`Vitals`, `Drive`, `Surroundings`) usable by `foreplay-sim` & `foreplay-player`. |
| `foreplay-anatomy` | `MPL-2.0` | `bytemuck` | MPL-safe. |
| `foreplay-rehearsal` | `MPL-2.0` | `foreplay-motion`, `foreplay-core`, `rayon`, `serde` | MPL-safe trainer CLI/lib (already has `scan_and_fit` + `train_and_export`!). |
| `foreplay-people` | `MPL-2.0 AND Apache-2.0 AND CC-BY-4.0` | `motion`, `anatomy`, `skin`, `drape` | MPL-compatible. |
| `foreplay-persona` | `MPL-2.0` | `core`, `motion`, `people`, `skin`, `eyes`, `bevy_ecs` | Houses `face_instinct_bridge.rs`. Must stay `MPL-2.0`. |
| `super-persona` | `MPL-2.0` | `foreplay-assets`, `foreplay-persona`, … | Must stay `MPL-2.0`. |
| `foreplay-sim` | `MPL-2.0` | `ir`, `core`, `abilities`, `ai`, `physics`, `rpg`, `bevy_ecs`, `oxide-mst` | **NEVER depend on `foreplay-physiology`!** Couple via `foreplay-skin` / pure-data trait/vitals structs in `MPL-2.0`. |
| `foreplay-player` | `MPL-2.0` | `ir`, `assets`, `persona`, `super-persona`, `motion`, `sim`, … | **NEVER depend on `foreplay-physiology`!** |
| **`foreplay-physiology`** | **`GPL-3.0-only`** | optional `foreplay-skin`, optional `foreplay-people` | Today depended on **only** by `foreplay-editor/Cargo.toml:31`. Keep strictly above the `MPL-2.0` line. |
| **`foreplay-editor`** | **`GPL-3.0-only`** | `foreplay-physiology`, `foreplay-motion`, `foreplay-persona`, `foreplay-player`, … | Safe host for `LivingBody` / `FlexingBody` / `RegionalPlugin` / `super_persona_*`. |
| **`genny-v5`** (sibling repo) | **`GPL-3.0-only`** | `foreplay-motion`, `foreplay-physiology`, `foreplay-skin`, `foreplay-anatomy`, `genny-pelvis` | **DO NOT copy `GPL-3.0-only` source into `MPL-2.0` crates!** Clean-room reimplement generic stack-alloc MLP / cached-hash / deterministic pack header ideas in `foreplay-motion` / `foreplay-rehearsal`. |

---

## 5. Stop-Loss Performance & Quality Budget

Targets for Wave C (verified on Apple M5 `--release` with counting `GlobalAlloc`):

| Metric | Baseline | Wave C Target | Hard Stop-Loss |
|---|---:|---:|---:|
| `InstinctBus::route_checked` (cached hash) | 1,208 ns, 1 alloc (13 B) | **<= 50 ns, 0 allocs** | Reject if > 0 allocs or > 150 ns |
| `RigInstinct::predict_into` / `answer_into` (`h=64`) | 5,958 ns, 6 allocs (1,656 B) | **<= 1,800 ns, 0 allocs** | Reject if > 0 allocs or > 3,000 ns |
| `RigInstinct::predict_into` / `answer_into` (`h=128`) | 9,334 ns, 6 allocs (2,168 B) | **<= 5,500 ns, 0 allocs** | Reject if > 0 allocs or > 7,000 ns |
| `Instinct::pose_into` (`h=128`, 2×+slerp) | 39,958 ns, 8 allocs (3,248 B) | **<= 15,000 ns, 0 allocs** | Reject if > 0 allocs or > 25,000 ns |
| `FaceInstinct::step_checked` + `FaceMicroLife::apply` | 874 ns, 0 allocs | **<= 900 ns, 0 allocs** | No regression > 10% |
| `Physiology::advance` (`1/60s`) | 1,500 ns, 0 allocs | **<= 1,650 ns, 0 allocs** | No regression > 10% or drift on `tests/reference.rs` |
| `FPACK02` bit-exact determinism | Wall-clock `utc_now_iso8601()` in `foreplay-rehearsal` | **Optional deterministic `created_utc` + identical FNV-1a** | Zero format break with existing `FPACK01`/`FPACK02` |
| `MPL-2.0` boundary check | Clean (`foreplay-editor` only GPL consumer) | **Clean (0 GPL edges into MPL crates)** | Instant fail if `cargo metadata` shows GPL edge in `sim`/`player`/`motion`/`persona` |
| Live Studio wiring | Load/mute/dummy `(ZERO, ID, &[])` only | Real pose+tips → Instinct → skeleton/preview + single `SuperPersonaPhysiologyDriver` + skin flush/sweat wired + `LivingPersonaFace` driven from vitals | Fail if any duplicate state or uncalled skin hook remains |
