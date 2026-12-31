# MaxValue Portfolio Ledger — `crowd-1056-gsplat` — FINAL

**Date:** 2026-12-27  
**EV Formula:** `EV = (User_Impact × Ecosystem_Unlock × Ship_Probability) / Critical_Path_Cost` (`EV ≥ 10` bar)

| Rank | ID | Item | Repo / Scope | EV | Route | Status |
|---:|---|---|---|---:|---|---|
| 1 | `MV-1` | Squash-merge verified green `Iguazu + MapSynth` live zero-readback Grist crystal PR | `xirtus/Foreplay#1080` | **100** | ship | **MERGED** (`mapsynth` `8b407c5`, 6/6 CI green, branch deleted) |
| 2 | `MV-2` | `#1056` `gsplat` `M1` (**AccuTile** conservative tight silhouette quad) + `M2b` (exact per-material pre-blended G-buffer, tap prune `w < 0.01`) | `crowd_impostor.rs` | **80** | `moonshot` | **DONE** (`overview` `8.50 → 2.46 ms`, `3.46×` faster; all 4 azimuths `< 1.0%`) |
| 3 | `MV-3` | `#1056` `K1` Kintsugi (doc drift, `bake()` batching `16 → 4`, encoder-timeline resets, `b_stats` overflow sync) + `TIMESTAMP_QUERY` pass-isolation profiler | `crowd_impostor.rs`, `crowd_renderer.rs`, `ten_thousand_people_gate.rs` | **60** | `kintsugi` | **DONE** (`bake` `K=4` `4.31×` / `K=1` `12.22×` faster; `cull=0.020 ms`) |
| 4 | `MV-4` | `#1056` `gsplat` `M3` (HiGS `fp16` `48 B` packed instance structs, dead `instance_seed` removed) | `crowd_impostor.rs`, `crowd_renderer.rs` | **45** | `moonshot` | **DONE** (`InstanceBufs` `10.40 → 5.95 MiB`, `-42.8%`) |
| 5 | `MV-5` | `MEGAWAVE_PLAN.md` + `gsplat → mapsynth` architectural transfer brief | `docs/megawaves/crowd-1056-r2/MEGAWAVE_PLAN.md` | **30** | `megawave` | **DONE** |
| 6 | `MV-6` | Read-only triage of open `MERGEABLE` PRs `#944` (`SoftwareOmm256` / `16×18` impostor strips in `foreplay-flora`) & `#943` (`foreplay-polyamour`) | `xirtus/Foreplay#944,#943` | **24** | `gaps-auditor` | **DONE** (both `MERGEABLE`/`CLEAN`, left for owner sign-off) |
| — | `NEXT` | **`skinned_3d` per-instance bone-palette pre-blend** (`4.76–5.13 ms` = `85–87%` of `street`/`closeup` now exposed by `TIMESTAMP_QUERY`!) | `crowd_renderer.rs` | 48 | `moonshot` | **Unlocked for next wave** |
| — | `LP-1` | `#1056` `x17` RTX 3070 Vulkan run | `x17` hardware | — | `TRUE_LONG_POLE` | Blocked: no RTX 3070 locally |
| — | `LP-2` | Fernbank live crowd integration (`play/render.rs`) | `foreplay-showcase` | — | `TRUE_LONG_POLE` | Blocked: `#1055` |
| — | `LP-3` | 3D model sculpting | `foreplay-people`/`fauna` | — | `TRUE_LONG_POLE` | Waits for Claude Dec 31 |
| — | `LP-4` | Colab `pixsoma-cine-t4` (`#1054`) | Colab T4 | — | `DO_NOT_DISTURB` | Untouched |
