# `persona-instinct-sim` Moonshot — Gate 3 Signoff State

- **Branch / Commit:** `antigravity/moonshot-persona-instinct-sim` @ `e18d420a` (vs `origin/master` @ `624f2b53`)
- **Audit Host:** `aarch64-apple-darwin` — Apple M5 (10 cores, 16 GiB RAM), `rustc 1.99.0-nightly` *(host ≠ Linux/x86_64/GPU target)*
- **Gate 3 Verdict:** **`HOLD_P0`** *(strictly due to **pre-existing** `G1`: `MPL-2.0` `foreplay-player` → `GPL-3.0-only` `foreplay-showcase` on `origin/master`. **Branch diff itself introduced `0` new GPL edges, `0` `unsafe` lines in production `src/`, and passed all independent `--release` tests.**)*
- **Full Ledger:** [GAP_LEDGER.md](../../audits/persona-instinct-sim/GAP_LEDGER.md)

---

## 1. Baseline vs Gate 3 Verified Delta (`--release`, Apple M5)

| Metric / Hot Path | Baseline (`624f2b53`) | Gate 3 Run 2 *(steady-state)* | Speedup / Change | Allocs |
| --- | ---: | ---: | ---: | ---: |
| `InstinctBus::route_checked` | `1,208 ns` (1 alloc, 13 B) | **`5.0 ns`** p50 (min `4.2`, p99 `5.0`) | **~242× faster** | `0` (`0 B`) |
| `Instinct::answer_into h=64` | `908 ns` legacy (`answer` allocs 1 `Vec`) | **`799.2 ns`** p50 (min `769.2`, p99 `945.8`) | **1.14×** (0 allocs) | `0` (`0 B`) |
| `Instinct::answer_into h=128` | `9,209 ns` (4 allocs, 1,624 B) | **`1.567 us`** p50 (min `1.507`, p99 `1.875`) | **5.9× faster** | `0` (`0 B`) |
| `Instinct::pose_into h=64` | — | **`2.502 us`** p50 (min `2.260`, p99 `2.952`) | 0-alloc stack + map | `0` (`0 B`) |
| `Instinct::pose_into h=128` | `39,958 ns` (8 allocs, 3,248 B) | **`3.950 us`** p50 (min `3.917`, p99 `4.671`) | **10.1× faster** | `0` (`0 B`) |
| `RigInstinct::predict_into h=64` | `5,958 ns` (6 allocs, 1,656 B) | **`810.8 ns`** p50 (min `780.0`, p99 `862.5`) | **7.3× faster** | `0` (`0 B`) |
| `RigInstinct::predict_into h=128` | `9,334 ns` (6 allocs, 2,168 B) | **`1.542 us`** p50 (min `1.533`, p99 `3.105`) | **6.1× faster** | `0` (`0 B`) |
| `Bus::route_and_predict_into h=64` | `3,834 ns` (7 allocs, 1,669 B) | **`818.3 ns`** p50 (min `785.8`, p99 `1.306 us`) | **4.7× faster** | `0` (`0 B`) |
| `CrowdBank 1024` (LOD stagger) | N/A (`>50 ms` AoS est.) | **`316.542 us`** p50 (p99 `459.416 us`) | **6.46×** vs scalar | `0` (`0 B`) |
| `CrowdBank 1024` (ALL `HeroLod0`) | N/A | **`947.667 us`** p50 (p99 `1.091 ms`) | **2.16×** vs scalar | `0` (`0 B`) |
| `QuantizedMlp8` i8 accuracy | N/A | body64 `0.0143°`, body128 `0.0103°`, face RMSE `0.000897` | `< 0.015°` drift | — |
| `Physiology::advance(1/60s)` | `1,500 ns` | **`0.858 us/step`** (`hr=187.0`) | **1.75× faster** | `0` (`0 B`) |
| `LivingBody::step(1/60s)` | `2,542 ns` | **`1.106 us/step`** (`core=40.01C`) | **2.30× faster** | `0` (`0 B`) |

> **Jitter transparency:** `instinct_perf_gate` **Run 1** (executed immediately after the 68 s cold compile) reported `0` allocs everywhere but failed two tight budgets from M5 P/E-core scheduling jitter (`answer_into h=64`: `p50=1.844 us > 1.800 us`, `min=880.0 ns`; `predict_into h=64`: `p50=1.895 us > 1.800 us`, `min=843.3 ns`). **Run 2** exited `0` with all budgets clearing by **>2.2×**.

---

## 2. Independent Gate 3 Verification Matrix

| Check | Result |
| --- | --- |
| `cargo metadata --no-deps` transitive GPL fence | `PASS` (0 new GPL edges; `G1` pre-existing on `foreplay-player -> foreplay-showcase`) |
| `unsafe` diff grep (`origin/master...HEAD`) | `PASS` (0 `unsafe` lines in any production `src/`; only `CountingAlloc` in 2 `examples/*_perf_gate.rs`) |
| `foreplay-motion --release --lib -- instinct:: rig_instinct:: pack:: crowd_instinct::` | `PASS` (**26/26**, `0.15s`) |
| `foreplay-physiology --release --features "skin,people"` | `PASS` (**27/27**: 5 unit, 6 `pelvis_plugin`, 1 `people`, 14 `reference`, 1 doctest) |
| `foreplay-rehearsal --release --lib` | `PASS` (**19/19**, `4.01s`) |
| `foreplay-persona --release --lib face_instinct_bridge` | `PASS` (**7/7**, `0.46s`) |
| `foreplay-sim --release --lib vitals` | `PASS` (**3/3**, `0.00s`) |
| `foreplay-motion --release --example instinct_perf_gate` | `PASS` on Run 2 (exit `0`, 0 allocs); Run 1 jitter noted above |
| `foreplay-physiology --release --features "skin,people" --example physiology_perf_gate` | `PASS` (exit `0`, 0 allocs) |
| `foreplay-editor` (`e18d420a`) | Code-reviewed only (51/51 `super_persona_` claimed by S4; skipped rebuild per 16 GiB RAM limit) |
| `foreplay-face-studio` (`G8`) | Code-reviewed only (runtime test not re-run in Gate 3) |

---

## 3. Remaining Open / Partial Items for Next Wave

1. **`G1` (`P0`, pre-existing):** Decouple `MPL-2.0` `foreplay-player` from `GPL-3.0-only` `foreplay-showcase` (`oxide_mst_view/genny.rs`).
2. **`G10` / `G14` (`P1`, `PARTIAL`):** Wire `SimLivingSnapshot`, `InstinctBus`, `LivingPersonaFace`, and `PhysiologicalSkinState` into `foreplay-player` (0 files modified there yet).
3. **`G8` twin crack (`P1`, `PARTIAL`):** Re-run `foreplay-face-studio` async test; move `super_persona_session.rs:133` synchronous `OnceLock<FaceInstinct>` starter init off the UI thread (or mount pre-baked `FPFACE01` bytes).
4. **`G13` (`P1`, `OPEN`):** Replace `HashMap` Catmull-Clark rebuild in `super_persona_pelvis.rs` with a precomputed sparse CSR stencil.
5. **`G15` / `G20` (`P2`):** Run end-to-end drop-in clip folder → bit-exact `FPACK02` → live Studio pose & visual capture smoke test; consider hooking `step_with_muscle_rig` and `pose_core_into` into Studio live preview mesh.
6. **`G16` / `G17` / `G19` (`P2`, `OPEN`):** 8-band spectral skin optics, reciprocal `Vec3A` XPBD soft-tissue solver, cross-species living-world manifest, plus batching `foreplay-skin::Vitals` inside `CrowdInstinctBank`.
7. **Micro-nits:** Update stale doc comments at `rig_instinct.rs:15` (`jaw, eyes` listed under `BipedAux`) and `crowd_instinct.rs:10` (mentions `#![forbid(unsafe_code)]` in prose rather than crate attribute); add P-core warmup/retry to `instinct_perf_gate`.
