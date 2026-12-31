# GAP_LEDGER — Instinct `flow_engine` v2

- **Scope:** `crates/foreplay-motion` (`origin/master` @ `a6ccb5423`) vs `instinct-flow-amok` (`src/flow/`, 15 files / 15,339 LOC).
- **Auditor Verdict (Pre-fix):** `HOLD_P0` -> Post-W12 build: `HOLD_P1` -> All `P1`s closed via `SigGuard` `Drop`, `LoopBaseline` `total == 0.0` guard, live `Matcher::with_index`, explicit `try_from_instinct_checked` errors, and `clip < 64` + root/rot/joint checks (`39/39` `--release` tests pass, `verify_open_suite` `13 PASS, 0 FAIL`).

| ID | Class | Sev | EV | File:Line | Gap | Route | Status / Close Proof |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G1 | `REALITY` | `P0` | `62.5` | `lib.rs:145` vs `wt/lib.rs:108` | Hard `E0761` collision: `#969` owns `src/flow.rs` | `kintsugi` | **CLOSED W12:** renamed to `src/flow_engine/`; `src/flow.rs` untouched |
| G2 | `REALITY` | `P0` | `80.0` | `flat_mlp.rs:340,468` | `pub adapters` allows in-place mutation without updating `adapter_sig` (silent stale FiLM cache) | `kintsugi` | **CLOSED W12:** private `adapters` + `Drop`-guarded `mutate_adapters` + deep mutation test |
| G3 | `REALITY` | `P0` | `60.0` | `database.rs:125..215` & `runtime.rs:160,375..465` | Panics on missing legs, empty clips, `from == 0` underflow, zero-weight `LoopBaseline` `NaN` | `kintsugi` | **CLOSED W12:** `try_build` shape checks + `find_loop`/`LoopBaseline` `total == 0.0` guards + tests |
| G4 | `PERF_FLOOR` | `P1` | `40.0` | `runtime.rs:289-370` | Per-frame heap churn in `Matcher::advance` (`db.clone()`, `pose_vel()`, `shown = p.clone()`) | `kintsugi` | **CLOSED W12:** `pose_vel_into` + reusable `scratch`/`next_scratch` `PoseVel` |
| G5 | `PERF_FLOOR` | `P1` | `40.0` | `database.rs:68,278,347` & `runtime.rs:321` | Brute-force `O(N·27)` search + `contains("strafe")` scan; `1u64 << (clip % 64)` aliasing | `kintsugi` | **CLOSED W12:** precomputed `sideways`, `try_build_index` (`clip < 64` + 65-clip test), wired `Matcher::with_index` |
| G6 | `PARITY` | `P1` | `50.0` | `crates/foreplay-motion/examples/` | Verification blindness: no `FPINST03`/`FPPAE001` decoders or `verify_open_suite` on `master` | `megawave` | **CLOSED W12:** `verify_{open_weights,deepphase_weights,open_suite}.rs` verified live (`13 PASS, 0 FAIL`) |
| G7 | `REALITY` | `P1` | `32.0` | `living_runtime.rs:901,931,1211` | `CrowdInstinctBank::agent_body_output` unread outside tests; `let _ = step_vital_lane` | `megawave` | Open (outside `foreplay-motion`; owned by living-runtime thread) |
| G8 | `PERF_FLOOR` | `P1` | `60.0` | `phase.rs:568-634` | Heap allocs inside `DeepPhasePae::encode_window` (2 `Vec`s/call) | `kintsugi` | **CLOSED W12:** zero-alloc `encode_window_into` + bit-exact parity/bounds test |
| G9 | `PARITY` | `P1` | `45.0` | `flat_mlp.rs:350-385` | Non-test `expect("valid Instinct network")` panic on invalid `Instinct` | `kintsugi` | **CLOSED W12:** typed `try_from_instinct_checked` (distinct `InvalidLayerCount`/`InvalidDimension`/`NonFiniteFloat`); `from_instinct` deprecated |
| G10 | `MAX_POTENTIAL` | `P2` | `20.0` | `wt/flow/{carve,impulse}.rs` | Hardcoded 28-joint `own::skeleton()` constants; overlaps `ski.rs`/`ice.rs`/`combat.rs` | `moonshot` | Deferred: Skeleton-compiled branchless kernels (Bet M2) |
