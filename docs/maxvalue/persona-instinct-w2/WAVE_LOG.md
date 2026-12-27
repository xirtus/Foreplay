# MaxValue Wave Log — `persona-instinct-w2`

## Wave 2 Summary
- **Repo:** `xirtus/Foreplay` (`origin/master` @ `23471fa3`)
- **Branch:** `antigravity/maxvalue-w2-living-engine`
- **Gate 3 Fresh `Ashizukai` `GAP_AUDITOR` Verdict:** **GO (`0 P0`, `0 P1`, all 6 independent release verification gates PASSED)**
- **License Fence (`MPL-2.0` vs `GPL-3.0-only`):** **PASS** — only `Cargo.toml` edit is `foreplay-player` (`MPL-2.0`) -> `foreplay-skin` (`MPL-2.0`, zero deps). Zero new GPL edges. Zero added production `unsafe`.

## Verified `BEFORE -> AFTER` Deltas (Independently Re-Measured in Gate 3)

| Item | Crate (`License`) | Metric | BEFORE | AFTER (Gate 3 Verified) | Delta / Gate |
| --- | --- | --- | --- | --- | --- |
| `MV-4` (`8caf4521`) | `foreplay-motion` (`MPL-2.0`) | `CrowdVitalsSoA` 1,024 agents (`step_all`) | N/A (per-agent scalar only) | **`6.304 µs` p50** (`6.271 µs` min, `0` allocs) | `15.8×` under `100 µs` budget |
| `MV-4` (`8caf4521`) | `foreplay-motion` (`MPL-2.0`) | 1,024 mixed 4-species living crowd (`512 Biped + 256 Quadruped + 128 Avian + 128 Arachnid`, vitals + face + `RigClass` isolation) | Single-species biped crowd only | **`333.084 µs` p50** (`0.33 ms`, `0` allocs, strict `RigError::ClassMismatch`) | `4.5×` under `1.5 ms` budget |
| `MV-5` (`a0096b7e`) | `foreplay-persona` (`MPL-2.0`) | Clean-room 8-band (`420..680 nm`) spectral skin optics (`HbO2`/`Hb` cyanosis, Fitz I–VI Burley MFP) | Fixed RGB tint heuristics | **`< 200 ns/call`**, `R > G >= B > 0` across Fitz I–VI, `CI > 0.25` at `SpO2=0.80`, `CI < 0.05` on healthy exertion | **5/5** release tests (`464/464` lib) |
| `MV-3` (`5d10a471`) | `foreplay-player` (`MPL-2.0`) | `LivingPlayerActor` + `PlayerLivingRuntime` unifying `SimLivingSnapshot`, `InstinctBus`, `CrowdInstinctBank`, `CrowdVitalsSoA`, `LivingPersonaFace`, `SpectralSkinEvaluation` | Disconnected subsystems in player | Single zero-alloc bus path + 4-species crowd runtime + default-muted `/rig/biped/anatomy` + metadata `schema_hash` verification | **3/3** release tests (`0` new GPL deps) |
| `MV-2` (`bfc75ae4`) | `foreplay-editor` (`GPL-3.0-only`) | `SuperPersonaSession::default()` cold main-thread latency (`G8` twin crack) | `~468 ms` blocking `OnceLock` | **`11 µs` (`0.011 ms`)** non-blocking background starter + `poll_face_starter()` | **`~42,500×` faster** (`22/22` session tests) |
| `MV-2` (`bfc75ae4`) | `foreplay-editor` (`GPL-3.0-only`) | `StudioPelvicCage` Catmull-Clark level-2 (`13x15 -> 2,793` verts, `G13`) | `594.3–979.0 µs` per-call `HashMap` rebuild | **`15.5 µs`** CSR (`12.8 µs` zero-clone SpMV, `29.7 µs` full stitch, `0` runtime `HashMap`s) | **`38.4×–46.4×` faster**, `< 1e-5` exact parity (`4/4` pelvis tests) |

## Independent Release Verification Commands Observed Passing (Gate 3)
All run serially with `CARGO_BUILD_JOBS=2 CARGO_TARGET_DIR=/tmp/maxvalue-fp-target`:
1. `cargo run -p foreplay-motion --release --example instinct_perf_gate` -> **ALL GATES PASSED** (`0` allocs)
2. `cargo test -p foreplay-motion --release --lib crowd_` -> **5 passed; 0 failed**
3. `cargo test -p foreplay-persona --release --lib spectral_optics` -> **5 passed; 0 failed**
4. `cargo test -p foreplay-player --release --lib living_runtime` -> **3 passed; 0 failed**
5. `cargo test -p foreplay-editor --release --lib super_persona_pelvis` -> **4 passed; 0 failed**
6. `cargo test -p foreplay-editor --release --lib super_persona_session` -> **22 passed; 0 failed**
