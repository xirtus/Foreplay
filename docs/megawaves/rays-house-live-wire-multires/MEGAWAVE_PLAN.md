# Megawave Plan — `rays-house-live-wire-multires` (Kill Museum-Ware, Beat 16 KiB MLP, Halve VRAM)

> **Skills chained:** `/cynic` -> `/kintsugi` -> `/moonshot` -> `/megawave` -> `/amok`  
> **Branch:** `super-persona-wip-2026-12-21` (`MPL-2.0`, `#![forbid(unsafe_code)]`, `0` warnings)

---

## Stage 1: `REALITY_ANCHOR` (Measured Live Facts — 2026-12-24)
- **Codebase bloat:** `crates/foreplay-render/src/rays_house/` = **`44,367` LOC** (`pipeline.rs` `8,588`, `backend.rs` `6,955`, `denoiser.rs` `5,102`).
- **Museum-ware crisis (measured by `rg`):** `6` moonshot modules totaling **`11,717` LOC** (`soma_hologram_rt.rs`, `soma_jepa_causal.rs`, `pathtracing_turbo.rs`, `sms_caustics.rs`, `gpu_hploc.rs`, `handle_table.rs`) have **0 imports** in `pipeline.rs` / `backend.rs` / player / editor.
- **Fake toggle theater:** `pipeline.rs:3834-3838` — `soma_hologram_enabled` and `turbo_pt_enabled` only increment `u64` counters; **0 GPU dispatches**.
- **Per-frame churn:** `14` `create_bind_group()` call sites inside `pipeline.rs`.
- **Caught by Kintsugi + REAL PyTorch `16 KiB` MLP probe (`suite_hash=d9aba71935da9d48`, `3.36s`):** **`Exp A = KILL`!**
  - `16,384 B` bare point-hash HRR lobe vs `16,496 B` PyTorch MLP (`7→60→56→4`, `AdamW`):
    - Known-cell fit RMSE: `0.11824` vs MLP `0.11027` (**MLP wins**)
    - Unseen held-out RMSE: `0.22786` vs MLP **`0.11757`** (**MLP wins by `1.94×`!**)
    - Bake/train time: Lobe **`25.85 ms`** vs MLP `159.67 ms` (**Lobe bakes `6.2×` faster** — real strength!)
    - CPU inference (caveat: NumPy vs PyTorch C++): `0.100 ms` vs `0.040 ms` (still needs GPU Metal/T4 benchmark!)
    - Unclamped leaks: `36` vs `54` (`0` strictly from `.handbook` clamp, which wraps *any* model!)
  - Meanwhile **`Exp B = KEEP`** (`j0_ratio=14.03`, `steady_fallback=0.0`, `recall=1.0`) and **`Exp C = KEEP`** (`zo_gain_ratio=1.0`, `ns_drift=0.00009` vs `naive=0.31596`, `fold_ms=0.007`).
- **Compiler hygiene:** `3` pre-existing `dead_code` warnings in `tessera/causal_pages.rs:309-341`.
- **External / Hardware status:** `a1c609e89` committed locally in `/tmp/sex-nvk-fix` (awaiting X17 `/bin` re-stage); `xirtus/soma#70` awaiting real `16 KiB` PyTorch MLP verdict.

---

## Stage 2: `HORIZON_24x7` (12-Month Peak Across Stack)
1. **End-State Capabilities:**
   - **Zero museum-ware:** Every active toggle in `RayPipeline` drives a real GPU compute/RT pass verified by HDR image diff and frame-time delta.
   - **Smooth `16 KiB` Multi-Res Holographic Causal Field:** Instant-NGP-style trilinear `f16x2` hash grid (`8,192 × f16` in `var<workgroup>`) beating equal-byte MLPs on *both* held-out RMSE and GPU latency, with `.handbook` AABB/OBB hard occlusion (`0` leaks).
   - **Sub-`450 MB` `1080p` VRAM (`>3×` cut from `1,385 MB`):** Packed `f16` G-buffer + transient buffer aliasing + `0` steady-state `BindGroup` rebuilds via `PersistentBindTable`.
   - **Unified Multi-Physics Sim:** One GPU field simultaneously driving shadows/GI, radiative drying, friction `mu`, acoustic `q_damp`, `RelightableCausalSplat48`, and combustion `LightTree` injection in live Fernbank gameplay.
2. **Self-Built Factory (Meta-Leverage):**
   - Automated **Museum-Ware Detector + Toggle Honesty Gate** (CI/test script verifying every `*_enabled` flag in `RayPipeline` actually changes GPU output bytes — impossible to regress to counter-only theater!).
   - Extended `scripts/rays_house_tether_bench.py` verifying SexOS RTX 3070 `nvk_sexos_rayquery_check` (`smoke_build result=0`) once `a1c609e89` is staged.
3. **Competitor Leapfrog:** commercial engines' hardware-RT GI and many-light systems cannot drop OS/driver descriptor rebuilds, cannot share one `16 KiB` workgroup causal latent across rendering + physics + audio, and carry massive multi-GB VRAM footprints.

---

## Stage 3: `TIME_COMPRESSION` (Buckets)
| Tier | Item | Leverage |
|---|---|---|
| **`NOW` (Wave 1, ~1–2 hrs)** | **S1:** Multi-Res Trilinear `16 KiB` `f16x2` Holographic Grid (fix `Exp A` held-out interpolation flaw) | Critical (turns `0.227` loss into win!) |
| **`NOW` (Wave 1)** | **S2:** Wire `PersistentBindTable` into `pipeline.rs` + replace fake `soma_hologram_enabled` counter with **real GPU pass** (or delete fake `turbo_pt_enabled` counter!) | Critical (kills theater & `14` BG churn sites) |
| **`NOW` (Wave 1)** | **S3:** Wire `gpu_hploc` as real opt-in BLAS builder in `backend.rs` + `sms_caustics` as real toggleable GPU pass | High (zero dead islands) |
| **`NOW` (Wave 1)** | **S4:** Clear `3` warnings in `tessera/causal_pages.rs` + add **Museum-Ware Toggle Honesty Gate** test | High (prevents whole class forever) |
| **`NEXT_WAVE` (Wave 2)** | `pipeline.rs` `1080p` VRAM `1,385 MB -> <450 MB` (`f16` packing + transient aliasing) & split `pipeline.rs` monolith | High |
| **`NEXT_WAVE` (Wave 2)** | Full Fernbank `1080p` player capture comparing `SomaJepa Multi-Res` vs baseline (`--rt-verify`) | High |
| **`TRUE_LONG_POLE`** | Bare-metal SexOS RTX 3070 `nvk` re-build/stage of `a1c609e89` + `xirtus/soma#70` Colab T4 verification *(Today Probe: run local PyTorch `Exp A` via `uv` now!)* | External / HW |

---

## Stage 4: `PREMORTEM` & `FLYWHEEL_MANDATE`
- **Top 3 Fatal Risks & Preventions:**
  1. *Merge thrash on `pipeline.rs` (`8,588` LOC):* Only **S2** owns `pipeline.rs`; **S1** owns `soma_jepa_causal.rs` + `soma_hologram_rt.rs`, **S3** owns `backend.rs` + `gpu_hploc.rs` + `sms_caustics.rs`, **S4** owns `tessera/causal_pages.rs` + honesty gate script/test.
  2. *Multi-res hash grid blows `16 KiB` SRAM budget:* Enforce compile-time `const _: () = assert!(size_of::<...>() == 16 * 1024);` and compare at exact `16,384 B` against PyTorch MLP.
  3. *Slow `2m40s` `foreplay-render` recompiles serializing workers:* Each worker uses isolated worktree + `CARGO_TARGET_DIR=/tmp/amok-livewire-<worker>`.
- **Flywheel Asset (`NOW`):** `scripts/check_rayshouse_wiring.py` (or unit gate) enforcing **0 fake counter-only toggles** and **0 unreferenced `rays_house/*.rs` islands**.

---

## Stage 5: `WAVE_HANDOFF` (Disjoint Parallel DAG for `/amok`)
- **Serial Spine (`S0`):** Freeze live-toggle contract + `check_rayshouse_wiring.py` baseline.
- **Wave 1 (4 parallel workers):**
  - `S1`: `crates/foreplay-render/src/rays_house/{soma_hologram_rt.rs,soma_jepa_causal.rs}` + `docs/moonshots/soma-jepa-rayshouse/soma_jepa_rayshouse_colab_bench.py`
  - `S2`: `crates/foreplay-render/src/rays_house/{pipeline.rs,handle_table.rs}`
  - `S3`: `crates/foreplay-render/src/rays_house/{backend.rs,gpu_hploc.rs,sms_caustics.rs}`
  - `S4`: `crates/foreplay-render/src/tessera/causal_pages.rs` + `scripts/check_rayshouse_wiring.py`
- **Gate 2:** Fresh `GAP_AUDITOR` + `cargo test --release -p foreplay-render rays_house` (`0` warnings, `0` fake counters, `Exp A` multi-res beats linear AND MLP on held-out split).
- **Phase 4:** Refresh `docs/amok/rays-house/review.html` with real before/after deltas & Fernbank captures.
