# Trajectory Note: Cynic/Megawave Audit + Real PyTorch `16 KiB` MLP `Exp A = KILL` Falsification

- **Date:** 2026-12-24
- **Skills:** `/cynic`, `/kintsugi`, `/moonshot`, `/megawave`, `/amok`
- **Artifacts Written:**
  - `docs/megawaves/rays-house-live-wire-multires/MEGAWAVE_PLAN.md`
  - `docs/moonshots/rays-house/GRAVEYARD.md` (appended `Exp A` killed bet)
  - Public verdict comment: `https://github.com/xirtus/soma/issues/70#issuecomment-8039445637`

## Key Measured Findings (`reasoning_summary`)
1. **Museum-ware & fake-toggle indictment (`rays_house/` = `44,367` LOC):**
   - `6` modules totaling `11,717` LOC (`soma_hologram_rt.rs`, `soma_jepa_causal.rs`, `pathtracing_turbo.rs`, `sms_caustics.rs`, `gpu_hploc.rs`, `handle_table.rs`) have **0 imports** in `pipeline.rs`, `backend.rs`, `foreplay-player`, or `foreplay-editor`.
   - `pipeline.rs:3834-3838` (`soma_hologram_enabled`, `turbo_pt_enabled`) only increment `u64` counters with **0 GPU dispatches**.
   - `pipeline.rs` has **14 `create_bind_group()` sites** and 3 `dead_code` warnings in `tessera/causal_pages.rs:309-341`.
2. **Real PyTorch `16 KiB` MLP falsification (`Exp A = KILL`):**
   - Command: `SOMA_LEDGER_PATH=/tmp/soma_jepa_local_torch_ledger.jsonl uv run --with torch --with numpy python docs/moonshots/soma-jepa-rayshouse/soma_jepa_rayshouse_colab_bench.py`
   - Result (`suite_hash=d9aba71935da9d48`, `3.36s`, `device=cpu-numpy`):
     - `Exp A = KILL`: `lobe_bytes=16384` vs `mlp_bytes=16496` (`7->60->56->4`, `AdamW`): `fit 0.11824 vs 0.11027`, **`held 0.22786 vs 0.11757` (MLP `1.94x` better!)**, `bake 25.85 ms vs train 159.67 ms` (lobe `6.2x` faster bake), `unclamped_leaks 36 vs 54` (`0` strictly from `.handbook`).
     - `Exp B = KEEP`: `sigreg 0.00427 vs 0.34745`, `j0_full=0.12031`, `j0_ratio=14.03`, `steady_fallback_rate=0.0`, `anomaly_recall=1.0`.
     - `Exp C = KEEP`: `zo_gain_ratio=1.0`, `ns_drift=0.00009` vs `naive=0.31596`, `fold_ms=0.007`.
3. **Next Move:** Kill bare point-hash recall, pivot to **Multi-Res Trilinear `f16x2` `16 KiB` Hash Grid**, and run the 4-slice disjoint `/amok` Wave 1 in `docs/megawaves/rays-house-live-wire-multires/MEGAWAVE_PLAN.md` (`S1` multi-res grid, `S2` `PersistentBindTable` + real GPU wiring replacing fake counters in `pipeline.rs`, `S3` `gpu_hploc` + `sms_caustics` wiring in `backend.rs`, `S4` `causal_pages.rs` warnings + `check_rayshouse_wiring.py` honesty gate).

## Verifier Gate (`passed: true` — honest `KILL` recorded)
- Command above exited `0` (`3.36s`), verified real `torch-mlp-16k` baseline numbers and posted transparently to `xirtus/soma#70`.
