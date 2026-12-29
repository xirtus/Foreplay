# Megawave Plan — `#1058` GPU-Resident Flesh & Sub-Second Outfit Hanging

> Grounded in live `origin/master` @ `a6ccb5423`, `xirtus/savile` @ `c9202781` (includes `#19` BVH `Tree::refit` + `Scratch`), and `/gaps-auditor` scout findings.

## Stage 1 — `REALITY_ANCHOR` (Where We Are + Repetition Radar)
- **Shipped on `master`:** `JiggleBatchGpu` (`#1084`), `ModalJiggleBatchGpu` (`#1118`, `0.869 ms` TS / 100p), fused GPU `Flesh` (`#1134`, `0.918 ms` TS p50 / `1.988 ms` p99 on Apple M5 Metal, `rigid = 0.000000 mm`, `heavy_woman RMS = 0.871 mm`, `lean_man RMS = 0.415 mm`).
- **Brutal truth uncovered by live audit:**
  1. `ModalJiggleBatchGpu` is an **unwired crate island** (`0` callers outside `foreplay-people`). Live game `foreplay-showcase/src/play/flesh.rs` still runs CPU `Flesh::step` on one `std::thread` per person.
  2. `flesh_100p_bench` `roundtrip` is **`9.572 ms`** (`10.4×` worse than `0.918 ms` GPU TS!) because CPU runs `person.skin(&mats)` (`1.844M` verts), packs & uploads `29.5 MB` `skin_buf` + `1.06 MB` `mats_buf`, and reads back `29.5 MB` `out_buf` every frame.
  3. `Hanger::hang` (`< 1 s` target in `#1058`) has **zero benchmark or timing test**.
  4. `foreplay-people` without `--features gpu` emits **2 dead-code warnings** (`flesh.rs:201`, `muscles.rs:793,798`); `flesh_100p_bench.rs` emits `-1.0` instead of JSON `null` when timestamps are absent and only escapes `\` and `"`.
- **Repetition & Toil Radar:** (a) manual `person.skin(&mats)` → `write_buffer` boilerplate before every GPU step; (b) no reusable `hanger_bench` JSON CLI to gate `< 1 s` outfit regressions; (c) no zero-readback `mats`-only bridge for `foreplay-render`/`foreplay-showcase`.

## Stage 2 — `HORIZON_24x7` (Concrete 12-Month Peak)
1. **End-State Capabilities:**
   - **Zero-CPU-Vertex Crowd Flesh:** `100` people (`1.84M` verts) run exact `ArmRaise` + DQS/shoulder-LBS skinning + `MuscleRig::bulge` + `ModalJiggle` + `Hang` breasts + `share[]` rigid mask from **`0.71 MB` `Dual` bone uploads** (no `skin` upload, no CPU vertex loop, no readback), **`<= 1.0 ms` GPU & `<= 1.5 ms` CPU+submit wall on Apple M5**, **`<= 0.5 ms` est on RTX 3070** (unmeasured until x17 run).
   - **Template-Shared Rest Meshes:** Crowd archetypes share one immutable `VertRest` buffer in L2 cache (`5.9 MB` for 10 templates vs `59 MB` duplicated).
   - **Sub-Second Outfit Hanging:** `Hanger::hang` cuts/settles a fresh outfit (`edge = 0.03 m`) in **`< 1.0 s`** and re-dyes / swaps top in **`< 0.35 s`**, continuously gated by `hanger_bench --json`.
   - **Live Cloth Inside `2.0 ms`:** `#1070` GPU NeDO cloth consumes `ModalJiggleBatchGpu::output_buffer()` directly on-GPU with zero CPU round-trip.
2. **Self-Built Factory (Meta-Leverage):** `flesh_100p_bench --json` (extended with `resident_mats_only`) + `hanger_bench --json` give automated regression gates across both halves of `#1058`.
3. **Competitor Horizon:** Unreal MetaHuman / ML Deformer requires gigabytes of assets and heavy frame budgets for crowds; deleting CPU skinning + `skin_buf` + full-vertex spring ping-pong hits **100×** smaller per-frame traffic (`0.71 MB` vs `~30–120 MB`).
4. **Stack Sovereignty:** Zero external runtime physics libs (`wgpu` + pure-Rust `MPL-2.0` `foreplay-people` + in-house `savile`).

## Stage 3 — `TIME_COMPRESSION`
| Bucket | Item | Leverage | Notes |
| --- | --- | :---: | --- |
| **`NOW`** | `S0+S1`: Fused GPU `Dual`+shoulder-LBS+`ArmRaise` skinning (`VertRest` `32 B/v`, `0.71 MB` bone upload, template-deduped, `8/8` SB) in `jiggle_modal.{wgsl,rs}` | `5×5/2 = 12.5` | Deletes `29.5 MB` upload & CPU `person.skin(&mats)` |
| **`NOW`** | `S2`: `examples/hanger_bench.rs` (`--json`) + measure `Hanger` live on `savile c9202781` (with `#19`) & optimize if `> 1.0 s` | `4×4/2 = 8.0` | Closes verification blindness on `< 1 s` target |
| **`NOW`** | `S3`: Kintsugi hygiene: `#[cfg(feature = "gpu")]` on `flesh.rs:201`/`muscles.rs:793,798`, `flesh_100p_bench.rs` JSON `null`/control-char escaping, `AMOK_STATE.md` drift note | `3×3/1 = 9.0` | 0 warnings w/ and w/o `gpu`, valid strict JSON |
| **`NEXT_WAVE`** | Wire `ModalJiggleBatchGpu` (`resident_mats_only`) into `foreplay-showcase/src/play/flesh.rs` (after `#1135` merges) | `5×4/2 = 10.0` | Closes unwired-island gap in live game |
| **`NEXT_WAVE`** | GPU `MovingMuscles::step` (removes final `76 KB` CPU `states` projection) + `savile#20`/NeDO `#1070` GPU cloth binding to `output_buffer()` | `5×5/3 = 8.3` | Needs `#1070` to land weights & WGSL runner |
| **`TRUE_LONG_POLE`** | Live x17 RTX 3070 `TIMESTAMP_QUERY` A/B (`#958` idle) + full 100-person flesh+cloth `<= 2.0 ms` sign-off | `5×4/4 = 5.0` | Today Probe: `flesh_100p_bench --json` ready to run on x17 |

## Stage 4 — `PREMORTEM` + `FLYWHEEL_MANDATE`
1. **Failure Mode — `ArmRaise` / shoulder-LBS mismatch ruins parity:** Quantizing `arm_raise` deltas carelessly could exceed `1 mm` error. **Prevention:** Pack `arm_move`/`arm_lower` at `snorm10_10_10` over `[-0.16, +0.16] m` (step `0.31 mm`, clamped & checked by unit test) AND assert `max_err` vs `Person::skin(&mats)` `< 1.0 mm` across running frames!
2. **Failure Mode — `Dual` quat sign flip / non-unit rounding in WGSL:** If bone matrix contains scale or mirror, `Dual::new` fails. **Prevention:** Assert `n_bones <= 255` and check `det` / match `foreplay-anatomy/src/skinning.rs` verbatim (`turn`, `Dual::new`, `shoulder`, `about`).
3. **Failure Mode — `wgpu::Limits::default()` 8-SB overflow:** Adding a 9th binding breaks strict Vulkan/Metal limits. **Prevention:** Replace `skin_buf` slot (`binding 2` in `modal_reconstruct`, `binding 4` in `modal_solve`/`modal_hang`) and replace `Affine` `mats` (`48 B`) with `Dual` (`32 B`) — **stays `7/8`, `8/8`, `8/8`!**
4. **Failure Mode — Colliding with active PRs (`#1135`, `#1056`, `#1070`):** **Prevention:** Stay strictly inside `crates/foreplay-people/` + `docs/` (zero edits to `foreplay-showcase`, `foreplay-render`, or `xirtus/savile`).
5. **Flywheel Asset (`NOW`):** `examples/hanger_bench.rs` (`--json`) + `flesh_100p_bench.rs` (`--json` extended with `resident_mats_only`).

## Stage 5 — `WAVE_HANDOFF`
- **Moonshot Falsification Check:** Compare `resident_mats_only` (`0.71 MB` upload, `0` CPU `person.skin`, `0` readback) vs legacy `step_flesh` (`30.6 MB` upload + CPU skinning) on Apple M5 Metal — kill/revise if GPU `TIMESTAMP_QUERY` regresses `> 1.5 ms` or skinning parity `max_err > 1.0 mm`!
- **S0+S1:** `crates/foreplay-people/shaders/jiggle_modal.wgsl` + `crates/foreplay-people/src/jiggle_modal_gpu.rs` + `crates/foreplay-people/tests/jiggle_modal_gpu.rs`
- **S2:** `crates/foreplay-people/examples/hanger_bench.rs` (+ targeted speedup in `hanger.rs` only if measured `> 1.0 s`)
- **S3:** `crates/foreplay-people/src/{flesh.rs,muscles.rs}` + `crates/foreplay-people/examples/flesh_100p_bench.rs`
