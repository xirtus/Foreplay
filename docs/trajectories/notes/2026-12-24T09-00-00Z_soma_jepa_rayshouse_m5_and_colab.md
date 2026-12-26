# Trajectory Note: Soma-JEPA × RaysHouse × MatSynth × GCF-RCS × Polyamour (M5 Metal Proof + `xirtus/soma#70` Colab Suite)

- **Date:** 2026-12-24
- **Mode:** ENGINE R&D (`/moonshot`, `MPL-2.0`, `#![forbid(unsafe_code)]`)
- **Repos Audited:** `xirtus/soma` (`#70`), `ursula`, `pms-education/tools/jepa_opt` (`moan-vox`), `pms-physicalmodelingsynthesis`, `fp-engine` (`foreplay-render::rays_house`, `MatSynth`, `GCF-RCS`, `RelightableCausalSplat48`, `Polyamour`)

## Reasoning Summary
1. Synthesized 3 parallel discovery scouts into a unified `16 KiB` `var<workgroup>` causal world model (`SomaJepaCausalLobe16K`):
   - From `soma` v2: Epps–Pulley sketched `SIGReg` (EMA-free $O(BDK)$), Welford epistemic surprise, Modern Hopfield + damped Stormer–Verlet clean-up, `16 B` `ProtoJepaLightRig16B` SLERP, zero-backprop Hadamard-8 ZO fast-weights, and Silent-DOF null-space sleep consolidation with `< 1 ms` FNV-1a rollback.
   - From `ursula` / `vox` / `pms`: zero-runtime-byte negative-space shadow-void loss (`E_sv`), 4-frame causal JEPA residual predictor with J0 falsification controls (`full` vs `shuffled` vs `untrained_random`), and parallel `ModalCavityGiBank` infinite-bounce cavity eigenmodes.
   - From `fp-engine`: direct GPU wiring into `WorldFieldCell32`, `ResponseCardGpu128`, `RelightableCausalSplat48`, `ShadowHandbookTable`, and `RaysHouseLight` combustion emitters.
2. **Repaired defects observed during verification (`repaired: true`):**
   - `soma_jepa_causal.rs`: unwrapped `WgpuRenderDevice::{device(), queue()}`, copied `step_count` before `eval_loss` closure, mapped `CausalMaterialKind::{Debris, Smoke}`, used `WgpuRenderDevice::new_or_fallback()`, unwrapped `wgpu 30` `slice.get_mapped_range().expect(...)`, added `#[derive(Debug)]` on `SomaJepaCausalGpuRunner`, and aligned `.handbook` roof overhang (`x in [-6.0, +0.75]`) with the angled sun ray (`dx/dy ~ 0.55`) so all 32 shaded tiles sit genuinely inside geometric shadow.
   - `soma_jepa_rayshouse_colab_bench.py`: caught dev-overfitting in `ExpB` when using 32-dim cross-channel `lstsq` on 56 dev frames (`steady_fallback_rate=0.717`); switched to per-dim diagonal AR(4) matching Rust `CausalJepaPredictor4F` + dev-split Welford calibration -> `steady_fallback_rate=0.0`, `anomaly_recall=1.0`, `overall_verdict=KEEP`.

## Verifier Gates (`passed: true`)
- **Apple M5 Metal (`--release`):**
  - Command: `cargo test --release -p foreplay-render soma_jepa_causal -- --nocapture`
  - Result: **4 passed; 0 failed; 0 warnings in `soma_jepa_causal.rs`**
  - Observed receipt: `60_frames_ms=34.81`, `bake_rmse=0.0000`, `handbook_leaks=0`, `fallback_rays=0/64 (0.0%)`, `rollback_us=9`, `shaded_moist=0.780 -> sunlit_moist=0.259`, `shaded_mu=0.571 -> sunlit_mu=0.692`, `shaded_qdamp=0.642 -> sunlit_qdamp=0.439`, `splats=64`, `combustion_lights=4`.
- **Colab Suite Local Smoke Test (`uv run --with numpy`):**
  - Command: `SOMA_LEDGER_PATH=/tmp/soma_jepa_local_ledger.jsonl uv run --with numpy python docs/moonshots/soma-jepa-rayshouse/soma_jepa_rayshouse_colab_bench.py`
  - Result: `suite_hash=8bafdb4405dd96c7`, `elapsed_s=0.13`, `overall_verdict=KEEP` (`ExpA=KEEP`, `ExpB=KEEP`, `ExpC=KEEP`).
