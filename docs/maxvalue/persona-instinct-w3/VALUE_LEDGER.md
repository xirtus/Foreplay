# MaxValue Portfolio Ledger — `persona-instinct-w3`

- **Started / Completed:** 2026-12-27
- **Base Commit:** `xirtus/Foreplay` `origin/master` @ `fae7737e` (post-merge of PR `#1022`) + `xirtus/genny` `main` @ `056f0f9`
- **Branch (Foreplay):** `antigravity/maxvalue-w3-living-gpu-runtime`
- **Host / RAM Guardrail:** Apple M5 (16 GiB RAM) — **strictly serial compilation (`CARGO_BUILD_JOBS=2`, shared `/tmp/maxvalue-fp-w3-target`)**, zero concurrent cargo builds.
- **EV Threshold:** `EV >= 10` (Stop cleanly when exhausted or on human decision boundary).

## Portfolio Ranking & Final Disposition

| ID | Move | Impact | Unlock | Prob | Cost | EV | Route | Status | Commit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `W3-0` | Merge green PR `#1022` (`7/7` CI PASS) to `xirtus/Foreplay` `master` | 5 | 5 | 5 | 1.0 | **125.0** | `ship` | **DONE** | `fae7737e` |
| `W3-1` | **Spectral Skin Optics -> Live GPU Shaders (`SkinWgslUniforms` 0-ABI `.w` pack) + `PersonaFrameGraph` + `PersonaStudio` Live Telemetry/Preview** | 5 | 5 | 5 | 2.0 | **62.5** | `moonshot + kintsugi` | **DONE & VERIFIED** | `4f681388` |
| `W3-2` | **Wire `LivingPlayerActor` + `PlayerLivingRuntime` + `SimLivingSnapshot` into Live `PlayerRuntime`, `PersonaRuntimePool` (0-churn), & Kill `G8` Sync Starter Stall (`living_runtime.rs:455`)** | 5 | 5 | 5 | 2.2 | **56.8** | `kintsugi + fpdev` | **DONE & VERIFIED** | `716adf0a` |
| `W3-3` | **`xirtus/genny` Sync (`foreplay-motion` `crowd_instinct`+`rig_instinct`, `foreplay-physiology/skin.rs`) + `genny-v5` Three.js Showcase Live 8-Band Spectral Skin/Cyanosis & 1k Multi-Species Crowd Telemetry** | 5 | 4 | 5 | 2.0 | **50.0** | `megawave + fpdev` | **NEXT (Phase B, separate `xirtus/genny` repo)** | — |
| `W3-4` | **`foreplay-motion` SIMD `FaceInstinct::predict` & `FaceJepa` Fast Path (`matvec_f32_rows4`) + `LivingPersonaFace::default` Cached Starter (`G8` twin) + `foreplay-rehearsal` Multi-Species `FPACK02` Verification & Procedural Fauna Bridge** | 4 | 4 | 5 | 2.0 | **40.0** | `kintsugi + moonshot` | **DONE & VERIFIED** | `1e221f77` |
| `MV-6` | Pre-existing `G1` (`foreplay-player` -> `foreplay-showcase` GPL edge) | 5 | 4 | 4 | 2.0 | **40.0** | `human_boundary` | **PARKED** (Rule 6 human license decision) | — |
