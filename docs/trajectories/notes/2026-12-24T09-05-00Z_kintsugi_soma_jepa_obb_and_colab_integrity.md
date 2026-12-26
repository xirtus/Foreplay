# Trajectory Note: Kintsugi Repair — `soma_jepa_causal.rs` OBB Parity & `soma_jepa_rayshouse_colab_bench.py` Leakage/Integrity Fix

- **Date:** 2026-12-24
- **Skill:** `/kintsugi` (`TRACE_THE_CRACK` -> `BLAST_RADIUS` -> `REJECT_GRAY_PUTTY` -> `POUR_THE_GOLD` -> `TEMPER_THE_SEAM` -> `KINTSUGI_RECEIPT`)
- **Files Repaired:**
  - `crates/foreplay-render/src/rays_house/soma_jepa_causal.rs`
  - `docs/moonshots/soma-jepa-rayshouse/soma_jepa_rayshouse_colab_bench.{py,ipynb}`

## Root-Cause Diagnosis (`reasoning_summary`)
1. **OBB `.handbook` parity crack:** `WGSL_SOMA_JEPA_CAUSAL_FIELD_STEP`'s `handbook_occluded` ignored `HANDBOOK_KIND_OBB` (`kind == 1u`) and `axis_x_pad`/`axis_z_pad` and used `select(1e9, 1.0 / dir, abs(dir) > 1e-6)` instead of exact parallel-slab checks. Twin scan confirmed `soma_hologram_rt.rs:2481` already implemented exact `intersects_occluder` for both AABB and OBB.
2. **Boundary & error-swallowing cracks in `run_steps`:** Empty `initial_tiles` caused a 0-byte vs 64-byte buffer mismatch; `let _ = tx.send(res)` and `let _ = device.poll(...)` swallowed real failures; `uniforms.counts[0..2]` could drift from actual slice lengths.
3. **Colab benchmark scientific-integrity cracks (public on `xirtus/soma#70`):**
   - `Exp A` leaked `held_mask` into lobe bake, Hopfield centroids, MLP train, and `w_lin` solve.
   - `Exp A` non-torch fallback fabricated `mlp_inf_ms = max(lobe_inf_ms * 4.0, 1.0)` and emitted `KEEP` against a linear solver instead of a 16 KiB MLP.
   - `Exp A` omitted `lobe_leaks_unclamped`, hiding that `0` leaks came from `.handbook` clamping rather than the HRR lobe itself.
   - `Exp B` used a noiseless pure sinusoid yielding `j0_full_surprise = 0.0` (`j0_ratio = 1,245,617.62×`).
4. **Honest architectural finding surfaced by fixing `Exp A`:** Under strict 80/20 spatial holdout, the discrete point-hash `16 KiB` lobe beats linear on known-cell fit (`0.11824` vs `0.15789`) but trails on unseen spatial keys (`0.22786` vs `0.16011`), proving smooth multi-res/trilinear hashing or fallback-ray cache-miss filling is required for unseen queries.
5. **Unchanged out-of-scope twin warning noted:** `crates/foreplay-render/src/tessera/causal_pages.rs:309-341` has 3 `dead_code` warnings (`DgfCausalPageFault`, `causal_dgf_fault_page_id`, `invalidate_dgf_block_page`) exercised only in tests.

## Verifier Gates (`passed: true`, `repaired: true`)
- `cargo test --release -p foreplay-render soma_jepa_causal -- --nocapture`:
  - 4 passed; 0 failed; 0 warnings in `soma_jepa_causal.rs`
  - `[SOMA-JEPA-M5-PROOF] 60_frames_ms=41.24 bake_rmse=0.0000 handbook_leaks=0 fallback_rays=0/64 (0.0%) rollback_us=9 shaded_moist=0.780 sunlit_moist=0.259 shaded_mu=0.571 sunlit_mu=0.692 shaded_qdamp=0.642 sunlit_qdamp=0.439 splats=64 combustion_lights=4`
  - `[SOMA-JEPA-KINTSUGI-OBB] newly_occluded=2 surprise_triggered=2 parity=PASS`
- `SOMA_LEDGER_PATH=/tmp/soma_jepa_local_ledger_v2.jsonl uv run --with numpy python docs/moonshots/soma-jepa-rayshouse/soma_jepa_rayshouse_colab_bench.py`:
  - `suite_hash=d9aba71935da9d48`, `elapsed_s=0.14`, `overall_verdict=PENDING_TORCH_MLP`
  - `ExpA=PENDING_TORCH_MLP` (`fit 0.11824 vs 0.15789`, `held 0.22786 vs 0.16011`, `unclamped_leaks 36 vs 40`, `post_clamp=0`)
  - `ExpB=KEEP` (`sigreg 0.00427 vs 0.34745`, `j0_full=0.12031`, `j0_ratio=14.03`, `steady_fallback=0.0`, `recall=1.0`)
  - `ExpC=KEEP` (`zo_gain_ratio=1.0`, `naive_drift=0.31596`, `ns_drift=0.00009`, `fold_ms=0.007`)
